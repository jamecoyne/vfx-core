//! The contract for a stateful CPU effect: every render equals a fresh effect's
//! render of the same frames, or under a
//! [fetch budget](FrameSource::fetch_budget) catches up to it. Hosts rely on it
//! (see [`crate::kept`]); an effect crate checks itself with [`check`] in its
//! tests, on a clip that moves.

use std::collections::BTreeSet;

use vfx_core::cpu::{Argb, FrameSource, Image, ImageMut, View, ViewMut};
use vfx_core::{
    Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValues, Processor,
    RenderError,
};

use crate::kept::cpu_effect;

/// Frames of one size, oldest first, as 8-bit ARGB, at `frame_rate` frames a second where
/// the host would say.
#[derive(Clone)]
pub struct Clip {
    pub width: i32,
    pub height: i32,
    pub frames: Vec<Vec<Argb<u8>>>,
    pub frame_rate: Option<f64>,
}

impl Clip {
    fn len(&self) -> i64 {
        self.frames.len() as i64
    }

    /// The clip with only `frame` changed, colours inverted.
    fn edited_at(&self, frame: i64) -> Clip {
        let mut edited = self.clone();
        for p in edited.frames[frame as usize].iter_mut() {
            (p.red, p.green, p.blue) = (255 - p.red, 255 - p.green, 255 - p.blue);
        }
        edited
    }

    /// The clip with every frame before `frame` changed, as a grade or paint fix upstream
    /// would: colours inverted.
    fn edited_before(&self, frame: i64) -> Clip {
        let mut edited = self.clone();
        for pixels in &mut edited.frames[..frame as usize] {
            for p in pixels.iter_mut() {
                (p.red, p.green, p.blue) = (255 - p.red, 255 - p.green, 255 - p.blue);
            }
        }
        edited
    }

    /// The clip's frames over and over, `len` of them.
    fn cycled(&self, len: usize) -> Clip {
        Clip {
            frames: self.frames.iter().cycle().take(len).cloned().collect(),
            ..self.clone()
        }
    }
}

/// Hands out the frames a render at `number` reads, with those in `missing` unavailable.
struct Source<'a> {
    clip: &'a Clip,
    first: i64,
    missing: &'a [i64],
    fetch_budget: Option<usize>,
    /// Whether the frames it hands out never change ([`FrameSource::fixed`]).
    fixed: bool,
    /// The indices of the earlier frames handed out.
    earlier: BTreeSet<usize>,
    /// How often it handed out an earlier frame.
    earlier_reads: usize,
    current: usize,
}

impl FrameSource for Source<'_> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        if index != self.current {
            self.earlier.insert(index);
            self.earlier_reads += 1;
        }
        let frame = self.first + index as i64;
        if self.missing.contains(&frame) || !(0..self.clip.len()).contains(&frame) {
            return f(None);
        }
        let pixels = &self.clip.frames[frame as usize];
        f(Some(Image::U8(View::from_pixels(
            pixels,
            self.clip.width,
            self.clip.height,
        ))))
    }

    fn fixed(&self) -> bool {
        self.fixed
    }

    /// Fixed frames without a budget are After Effects'.
    fn many_at_once(&self) -> bool {
        self.fixed && self.fetch_budget.is_none()
    }

    fn fetch_budget(&self) -> Option<usize> {
        self.fetch_budget
    }
}

/// The earlier frames a render under a fetch budget may read in [`check`]: few
/// enough that catching up takes several renders, and more than 2, so a
/// stream's `budget - 1` new frames a render differs from 1.
const FETCH_BUDGET: usize = 3;

/// The renders a frame held still under a fetch budget of `budget` takes to
/// match a fresh render after a jump, a change to every earlier frame or to the
/// parameters, when one render reads `frames`, the current one included.
pub fn held_catch_up_renders(frames: usize, budget: usize) -> usize {
    frames.div_ceil(budget.max(1)) + 1
}

/// The render from which a stream of fixed frames matches fresh renders after
/// a jump, under a fetch budget of `budget`, at least 2, when one render reads
/// `frames`, the current one included. Each render gains `budget - 1` frames:
/// the frame before it joins those still to read.
pub fn stream_catch_up_renders(frames: usize, budget: usize) -> usize {
    frames.saturating_sub(budget).div_ceil(budget.max(2) - 1) + 1
}

/// The first difference [`check`] found between a kept effect and a fresh one.
#[derive(Debug, thiserror::Error)]
pub enum Mismatch {
    #[error("frame {frame} failed to render: {source}")]
    Failed {
        frame: i64,
        #[source]
        source: RenderError,
    },
    #[error(
        "frame {frame}: a render under a fetch budget of {FETCH_BUDGET} read {read} earlier \
         frames, more than {limit}"
    )]
    OverBudget {
        frame: i64,
        read: usize,
        limit: usize,
    },
    #[error("{what}: frame {frame} differs from a fresh render, first at pixel {pixel}")]
    Differs {
        /// The step of the check that saw it.
        what: &'static str,
        frame: i64,
        pixel: usize,
    },
    #[error("in order under a fetch budget: frame {frame} differs from a fresh render")]
    InOrder { frame: i64 },
    #[error("{what}: frame {frame} matched a fresh render under a fetch budget, then differed")]
    Diverged {
        /// The step of the check that saw it.
        what: &'static str,
        frame: i64,
    },
    #[error(
        "{what}: frame {frame} differs from a fresh render after {renders} renders under a \
         fetch budget of {FETCH_BUDGET}"
    )]
    NoCatchUp {
        /// The step of the check that saw it.
        what: &'static str,
        frame: i64,
        renders: usize,
    },
    #[error(
        "streaming after a jump under a fetch budget of {FETCH_BUDGET}: frame {frame}, render \
         {render}, differs from a fresh render"
    )]
    Stream { frame: i64, render: usize },
    #[error("{what}: frame {frame} in a texture differs from a fresh render")]
    Texture {
        /// The step of the check that saw it.
        what: &'static str,
        frame: i64,
    },
    #[error(
        "values {index} with the same state key: frame {frame} read earlier frames {read} times"
    )]
    ReadAgain {
        /// The index of the values.
        index: usize,
        frame: i64,
        read: usize,
    },
}

fn render(
    effect: &mut dyn CpuEffect,
    clip: &Clip,
    number: i64,
    missing: &[i64],
    values: &ParamValues,
    read_limit: Option<usize>,
    fixed: bool,
) -> Result<Vec<Argb<u8>>, Mismatch> {
    render_counted(effect, clip, number, missing, values, read_limit, fixed).map(|(out, _)| out)
}

/// Renders frame `number`. Returns its pixels and how often it read an earlier frame.
fn render_counted(
    effect: &mut dyn CpuEffect,
    clip: &Clip,
    number: i64,
    missing: &[i64],
    values: &ParamValues,
    read_limit: Option<usize>,
    fixed: bool,
) -> Result<(Vec<Argb<u8>>, usize), Mismatch> {
    let count = (effect.frames_before(values, clip.frame_rate) as i64 + 1).min(number + 1);
    let ctx = Context {
        frame: number,
        frame_rate: clip.frame_rate,
        ..Context::at(number as f64 / clip.frame_rate.unwrap_or(30.0))
    };
    let mut source = Source {
        clip,
        first: number - count + 1,
        missing,
        fetch_budget: read_limit.map(|_| FETCH_BUDGET),
        fixed,
        earlier: BTreeSet::new(),
        earlier_reads: 0,
        current: count as usize - 1,
    };
    let mut out = vec![Argb::default(); clip.frames[0].len()];
    let view = ViewMut::from_pixels(&mut out, clip.width, clip.height);
    let rendered = effect.render(
        &mut source,
        count as usize,
        FrameIn::Pixels,
        FrameOut::Pixels(ImageMut::U8(view)),
        values,
        &ctx,
    );
    rendered.map_err(|source| Mismatch::Failed {
        frame: number,
        source,
    })?;
    if let Some(limit) = read_limit
        && source.earlier.len() > limit
    {
        return Err(Mismatch::OverBudget {
            frame: number,
            read: source.earlier.len(),
            limit,
        });
    }
    Ok((out, source.earlier_reads))
}

/// Compares a kept effect's renders of `clip` with a fresh effect's and
/// returns what differed first.
///
/// Without a budget every frame must match: in several orders, with the
/// parameter sets in `values` taking turns, after edits upstream, with frames
/// missing and after clearing the history.
/// Frames from a [fixed](FrameSource::fixed) source must match in the same orders,
/// also after renders that a host interrupted.
///
/// Under a [fetch budget](FrameSource::fetch_budget) each render reads at most
/// the budget, or twice it while catching up, and:
/// - renders in order match, for every parameter set;
/// - a held frame matches within [`held_catch_up_renders`] after a jump, an
///   edit to every earlier frame, missing frames or another parameter set;
/// - after an edit to one earlier frame, or missing frames coming back, it
///   matches within one render more than the frames a render reads;
/// - a stream of fixed frames after a jump, over the clip repeated past what a
///   render reads, matches from render [`stream_catch_up_renders`] on;
/// - a held frame that matches still matches on its next render.
pub fn check(make: fn() -> Processor, clip: &Clip, values: &[ParamValues]) -> Result<(), Mismatch> {
    assert!(!clip.frames.is_empty() && !values.is_empty());
    let n = clip.len();
    let compare = |kept: &mut dyn CpuEffect,
                   clip: &Clip,
                   number: i64,
                   missing: &[i64],
                   values: &ParamValues,
                   what: &'static str|
     -> Result<(), Mismatch> {
        let got = render(kept, clip, number, missing, values, None, false)?;
        let want = render(
            &mut *cpu_effect(make),
            clip,
            number,
            missing,
            values,
            None,
            false,
        )?;
        if got == want {
            Ok(())
        } else {
            Err(Mismatch::Differs {
                what,
                frame: number,
                pixel: got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0),
            })
        }
    };

    let mut shuffled: Vec<i64> = (0..n).collect();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for i in (1..shuffled.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        shuffled.swap(i, (seed % (i as u64 + 1)) as usize);
    }
    let orders = [
        ("forwards", "forwards, again", (0..n).collect::<Vec<_>>()),
        ("backwards", "backwards, again", (0..n).rev().collect()),
        ("shuffled", "shuffled, again", shuffled),
    ];
    for (name, again, order) in &orders {
        let mut kept = cpu_effect(make);
        for (i, &number) in order.iter().enumerate() {
            let values = &values[i % values.len()];
            compare(&mut *kept, clip, number, &[], values, name)?;
            compare(&mut *kept, clip, number, &[], values, again)?;
        }
    }
    for (_, _, order) in &orders {
        let mut kept = cpu_effect(make);
        for (i, &number) in order.iter().enumerate() {
            let values = &values[i % values.len()];
            // A host can stop handing over frames when the user moves on, and
            // ask for this frame again or go to the next.
            if i % 2 == 1 {
                let interrupted: Vec<i64> = (number - i as i64 * 5 % 17..number).collect();
                render(&mut *kept, clip, number, &interrupted, values, None, true)?;
            }
            if i % 4 == 1 {
                continue;
            }
            let got = render(&mut *kept, clip, number, &[], values, None, true)?;
            let fresh = &mut *cpu_effect(make);
            let want = render(fresh, clip, number, &[], values, None, false)?;
            if let Some(pixel) = got.iter().zip(&want).position(|(a, b)| a != b) {
                return Err(Mismatch::Differs {
                    what: "fixed frames in any order",
                    frame: number,
                    pixel,
                });
            }
        }
    }

    let last = n - 1;
    let (values, values_after) = (&values[0], &values[1..]);
    let edited = clip.edited_before(last);
    let mut kept = cpu_effect(make);
    compare(&mut *kept, clip, last, &[], values, "before an edit")?;
    compare(
        &mut *kept,
        &edited,
        last,
        &[],
        values,
        "earlier frames edited",
    )?;
    if last > 0 {
        let mut kept = cpu_effect(make);
        compare(&mut *kept, clip, last - 1, &[], values, "before an edit")?;
        compare(
            &mut *kept,
            &edited,
            last,
            &[],
            values,
            "next frame, earlier frames edited",
        )?;
    }

    let missing: Vec<i64> = (last.saturating_sub(3).max(0)..last).collect();
    let mut kept = cpu_effect(make);
    compare(&mut *kept, clip, last, &missing, values, "frames missing")?;
    compare(&mut *kept, clip, last, &[], values, "missing frames back")?;

    // A clip loop or new source reuses frame numbers for other pixels.
    let mut kept = cpu_effect(make);
    compare(
        &mut *kept,
        clip,
        last,
        &[],
        values,
        "before clearing history",
    )?;
    if kept.clear_history() {
        for number in 0..=last {
            compare(
                &mut *kept,
                &edited,
                number,
                &[],
                values,
                "after clearing history",
            )?;
        }
    }

    let budget = Some(FETCH_BUDGET);
    let catch_up = Some(2 * FETCH_BUDGET);
    let all_values = std::iter::once(values).chain(values_after);
    let frames_read =
        |values: &ParamValues| cpu_effect(make).frames_before(values, clip.frame_rate) + 1;
    for values in all_values.clone() {
        let mut kept = cpu_effect(make);
        for number in 0..n {
            let got = render(&mut *kept, clip, number, &[], values, budget, false)?;
            if got
                != render(
                    &mut *cpu_effect(make),
                    clip,
                    number,
                    &[],
                    values,
                    None,
                    false,
                )?
            {
                return Err(Mismatch::InOrder { frame: number });
            }
        }
    }
    let catches_up = |kept: &mut dyn CpuEffect,
                      clip: &Clip,
                      missing: &[i64],
                      values: &ParamValues,
                      renders: usize,
                      what: &'static str| {
        let want = render(
            &mut *cpu_effect(make),
            clip,
            last,
            missing,
            values,
            None,
            false,
        )?;
        let mut caught_up = false;
        for _ in 0..renders {
            let matches = render(kept, clip, last, missing, values, catch_up, false)? == want;
            if caught_up && !matches {
                return Err(Mismatch::Diverged { what, frame: last });
            }
            caught_up |= matches;
        }
        if !caught_up {
            return Err(Mismatch::NoCatchUp {
                what,
                frame: last,
                renders,
            });
        }
        match render(kept, clip, last, missing, values, budget, false)? == want {
            true => Ok(()),
            false => Err(Mismatch::Diverged { what, frame: last }),
        }
    };
    let frames = frames_read(values).min(n as usize);
    // One render more than the frames a render reads: a cap, not a promise.
    let (held, changed) = (held_catch_up_renders(frames, FETCH_BUDGET), frames + 1);
    let mut kept = cpu_effect(make);
    catches_up(&mut *kept, clip, &[], values, held, "after a jump")?;
    catches_up(
        &mut *kept,
        &edited,
        &[],
        values,
        held,
        "earlier frames edited",
    )?;
    catches_up(&mut *kept, clip, &missing, values, held, "frames missing")?;
    catches_up(
        &mut *kept,
        clip,
        &[],
        values,
        changed,
        "missing frames back",
    )?;
    for values in values_after
        .iter()
        .chain(values_after.first().map(|_| values))
    {
        let held = held_catch_up_renders(frames_read(values).min(n as usize), FETCH_BUDGET);
        catches_up(&mut *kept, clip, &[], values, held, "parameters changed")?;
    }
    let middle = last - frames_read(values).min(n as usize) as i64 / 2;
    if middle < last {
        let one_edited = clip.edited_at(middle);
        catches_up(
            &mut *kept,
            &one_edited,
            &[],
            values,
            changed,
            "one earlier frame edited",
        )?;
    }

    for values in all_values {
        let frames = frames_read(values);
        let renders = stream_catch_up_renders(frames, FETCH_BUDGET);
        // From a frame with a whole render's frames before it, to a few past the bound.
        let jump = frames as i64;
        let long = clip.cycled(frames + renders + 2);
        let mut kept = cpu_effect(make);
        for (render_index, number) in (jump..long.len()).enumerate() {
            let got = render(&mut *kept, &long, number, &[], values, catch_up, true)?;
            let want = render(
                &mut *cpu_effect(make),
                &long,
                number,
                &[],
                values,
                None,
                false,
            )?;
            if render_index + 1 >= renders && got != want {
                return Err(Mismatch::Stream {
                    frame: number,
                    render: render_index + 1,
                });
            }
        }
    }
    Ok(())
}

/// Checks that a kept effect can change between `values`, which share a
/// [state key](CpuEffect::state_key), without starting over. Its renders of fixed frames
/// must match a fresh effect's and each read earlier frames at most `reread` times, with other
/// values for each render, in order and on a held frame after a jump. A second kept effect renders what the
/// first drew, as two instances on one layer do.
///
/// # Panics
///
/// If the state keys differ, if values after the first read more frames than the first, or if
/// they draw every frame as the first do, since the check would then prove nothing.
pub fn check_state_key(
    make: fn() -> Processor,
    clip: &Clip,
    values: &[ParamValues],
    reread: usize,
) -> Result<(), Mismatch> {
    let effect = cpu_effect(make);
    let frames_before = |values| effect.frames_before(values, clip.frame_rate);
    for other in &values[1..] {
        assert_eq!(effect.state_key(other), effect.state_key(&values[0]));
        assert!(frames_before(other) <= frames_before(&values[0]));
    }
    let compare = |kept: &mut dyn CpuEffect, clip: &Clip, number, index: usize, most_reads| {
        let values = &values[index];
        let (got, read) = render_counted(kept, clip, number, &[], values, None, true)?;
        let fresh = &mut *cpu_effect(make);
        let want = render(fresh, clip, number, &[], values, None, true)?;
        if let Some(pixel) = got.iter().zip(&want).position(|(a, b)| a != b) {
            return Err(Mismatch::Differs {
                what: "values with the same state key",
                frame: number,
                pixel,
            });
        }
        if read > most_reads {
            return Err(Mismatch::ReadAgain {
                index,
                frame: number,
                read,
            });
        }
        Ok(got)
    };

    let mut kept = cpu_effect(make);
    let mut distinct = vec![false; values.len()];
    for number in 0..clip.len() {
        let first = compare(&mut *kept, clip, number, 0, reread)?;
        for (index, distinct) in distinct.iter_mut().enumerate().skip(1) {
            *distinct |= compare(&mut *kept, clip, number, index, reread)? != first;
        }
    }
    let unlike_first = distinct.iter().skip(1).all(|&distinct| distinct);
    assert!(
        unlike_first,
        "values that draw like the first: {distinct:?}"
    );
    let (mut lower, mut upper) = (cpu_effect(make), cpu_effect(make));
    let mut drawn = Clip {
        frames: Vec::new(),
        ..*clip
    };
    for number in 0..clip.len() {
        let index = number as usize % values.len();
        let picture = compare(&mut *lower, clip, number, index, reread)?;
        drawn.frames.push(picture);
        compare(&mut *upper, &drawn, number, index, reread)?;
    }
    let mut kept = cpu_effect(make);
    let last = clip.len() - 1;
    compare(&mut *kept, clip, last, 0, clip.frames.len())?;
    for index in (0..values.len()).chain([0]) {
        compare(&mut *kept, clip, last, index, reread)?;
    }
    Ok(())
}

/// Renders frame `number` into `texture` and returns its bytes. The texture is cleared first,
/// so a render that doesn't write to it shows up.
fn render_into(
    effect: &mut dyn CpuEffect,
    clip: &Clip,
    number: i64,
    values: &ParamValues,
    texture: GpuFrame<'_>,
) -> Result<Vec<u8>, Mismatch> {
    let count = (effect.frames_before(values, clip.frame_rate) as i64 + 1).min(number + 1);
    let ctx = Context {
        frame: number,
        frame_rate: clip.frame_rate,
        ..Context::at(number as f64 / clip.frame_rate.unwrap_or(30.0))
    };
    let mut source = Source {
        clip,
        first: number - count + 1,
        missing: &[],
        fetch_budget: None,
        fixed: false,
        earlier: BTreeSet::new(),
        earlier_reads: 0,
        current: count as usize - 1,
    };
    let frame = texture.frame;
    let cleared = vec![0; (frame.width * frame.height * frame.bytes_per_pixel()) as usize];
    frame.write(texture.gpu, &cleared);
    let rendered = effect.render(
        &mut source,
        count as usize,
        FrameIn::Pixels,
        FrameOut::Texture(texture),
        values,
        &ctx,
    );
    rendered.map_err(|source| Mismatch::Failed {
        frame: number,
        source,
    })?;
    Ok(texture.frame.read(texture.gpu))
}

/// [`check`] for a host whose output is a texture on `gpu`, the device it shared. Every render
/// into the texture must match a fresh effect's. One kept effect renders the clip forwards and
/// backwards. Then its history is cleared and it renders an edited clip, which has different
/// pixels under the same frame numbers.
pub fn check_texture(
    make: fn() -> Processor,
    clip: &Clip,
    values: &ParamValues,
    gpu: &Gpu,
    format: vfx_core::wgpu::TextureFormat,
) -> Result<(), Mismatch> {
    let frame = Frame::new(gpu, clip.width as u32, clip.height as u32, format);
    let texture = GpuFrame { gpu, frame: &frame };
    let n = clip.len();
    let edited = clip.edited_before(n - 1);
    let mut kept = cpu_effect(make);
    let compare = |kept: &mut dyn CpuEffect, clip: &Clip, number: i64, what: &'static str| {
        let got = render_into(kept, clip, number, values, texture)?;
        let want = render_into(&mut *cpu_effect(make), clip, number, values, texture)?;
        match got == want {
            true => Ok(()),
            false => Err(Mismatch::Texture {
                what,
                frame: number,
            }),
        }
    };
    for number in 0..n {
        compare(&mut *kept, clip, number, "forwards")?;
    }
    for number in (0..n).rev() {
        compare(&mut *kept, clip, number, "backwards")?;
    }
    if kept.clear_history() {
        for number in 0..n {
            compare(&mut *kept, &edited, number, "after clearing history")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vfx_core::ParamSpec;

    /// Keeps the sum of every frame it has seen by number, and draws the current frame's sum
    /// plus the one before: right only while what it keeps is checked.
    #[derive(Default)]
    struct Sums {
        seen: std::collections::BTreeMap<i64, u8>,
        trust: bool,
        /// Keeps a missing frame as an empty one.
        keeps_missing: bool,
    }

    impl CpuEffect for Sums {
        fn params(&self) -> &[ParamSpec] {
            &[]
        }
        fn keeps_state(&self) -> bool {
            true
        }
        fn frames_before(&self, _: &ParamValues, _: Option<f64>) -> usize {
            1
        }
        fn render(
            &mut self,
            frames: &mut dyn FrameSource,
            count: usize,
            _: FrameIn<'_>,
            out: FrameOut<'_>,
            _: &ParamValues,
            ctx: &Context,
        ) -> Result<(), RenderError> {
            let mut total = 0u8;
            for index in 0..count {
                let frame = ctx.frame - (count - 1 - index) as i64;
                if self.trust
                    && let Some(&sum) = self.seen.get(&frame)
                {
                    total = total.wrapping_add(sum);
                    continue;
                }
                frames.with_frame(index, &mut |image| {
                    let sum = match image {
                        Some(Image::U8(v)) => v.row(0)[0].red,
                        _ if self.keeps_missing => 0,
                        _ => return,
                    };
                    self.seen.insert(frame, sum);
                    total = total.wrapping_add(sum);
                });
            }
            if let FrameOut::Pixels(ImageMut::U8(mut out)) = out {
                out.row_mut(0)[0].red = total;
            }
            Ok(())
        }
    }

    fn clip() -> Clip {
        let frames = (0..6u8)
            .map(|f| {
                vec![Argb {
                    alpha: 255,
                    red: f * 10,
                    green: 0,
                    blue: 0,
                }]
            })
            .collect();
        Clip {
            width: 1,
            height: 1,
            frames,
            frame_rate: None,
        }
    }

    /// Says it cleared its history, but its next renders differ from a fresh effect's.
    #[derive(Default)]
    struct ClearsBadly {
        cleared: bool,
    }

    impl CpuEffect for ClearsBadly {
        fn params(&self) -> &[ParamSpec] {
            &[]
        }
        fn keeps_state(&self) -> bool {
            true
        }
        fn clear_history(&mut self) -> bool {
            self.cleared = true;
            true
        }
        fn render(
            &mut self,
            _: &mut dyn FrameSource,
            _: usize,
            _: FrameIn<'_>,
            out: FrameOut<'_>,
            _: &ParamValues,
            _: &Context,
        ) -> Result<(), RenderError> {
            if let FrameOut::Pixels(ImageMut::U8(mut out)) = out {
                out.row_mut(0)[0].red = u8::from(self.cleared);
            }
            Ok(())
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        ForgetsOnChange,
        KeepsOldGain,
    }

    /// Draws the frame before the current one plus `gain`, which its state key leaves out.
    #[derive(Default)]
    struct Gain {
        fault: Option<Fault>,
        /// The first pixel of each frame, by number.
        seen: std::collections::BTreeMap<i64, u8>,
        gain: Option<i32>,
    }

    const GAIN: &[ParamSpec] = &[ParamSpec::int("gain", 0, 9, 0)];

    impl CpuEffect for Gain {
        fn params(&self) -> &[ParamSpec] {
            GAIN
        }
        fn keeps_state(&self) -> bool {
            true
        }
        fn state_key(&self, _: &ParamValues) -> String {
            String::new()
        }
        fn frames_before(&self, _: &ParamValues, _: Option<f64>) -> usize {
            1
        }
        fn render(
            &mut self,
            frames: &mut dyn FrameSource,
            count: usize,
            _: FrameIn<'_>,
            out: FrameOut<'_>,
            values: &ParamValues,
            ctx: &Context,
        ) -> Result<(), RenderError> {
            let mut gain = values.int("gain");
            if self.fault == Some(Fault::ForgetsOnChange) && self.gain != Some(gain) {
                self.seen.clear();
            }
            if self.fault == Some(Fault::KeepsOldGain) {
                gain = self.gain.unwrap_or(gain);
            }
            self.gain = Some(gain);
            for index in 0..count {
                let frame = ctx.frame - (count - 1 - index) as i64;
                if self.seen.contains_key(&frame) {
                    continue;
                }
                frames.with_frame(index, &mut |image| {
                    if let Some(Image::U8(v)) = image {
                        self.seen.insert(frame, v.row(0)[0].red);
                    }
                });
            }
            if let FrameOut::Pixels(ImageMut::U8(mut out)) = out {
                let before = self.seen.get(&(ctx.frame - 1)).copied();
                out.row_mut(0)[0].red = before.unwrap_or_default() + gain as u8;
            }
            Ok(())
        }
    }

    mod check_state_key {
        use super::*;

        fn gain_with(fault: Option<Fault>) -> Processor {
            Processor::Cpu(Box::new(Gain {
                fault,
                ..Gain::default()
            }))
        }

        fn check_gains(make: fn() -> Processor) -> Result<(), Mismatch> {
            let gains = [0, 5].map(|gain| {
                let mut values = ParamValues::new(GAIN);
                values.set("gain", vfx_core::ParamValue::Int(gain)).unwrap();
                values
            });
            check_state_key(make, &clip(), &gains, 0)
        }

        #[test]
        fn accepts_kept_frames() {
            check_gains(|| gain_with(None)).unwrap();
        }

        #[test]
        fn rejects_reread() {
            let err =
                check_gains(|| gain_with(Some(Fault::ForgetsOnChange))).expect_err("reads again");
            assert!(matches!(err, Mismatch::ReadAgain { .. }), "{err}");
        }

        #[test]
        fn rejects_old_value() {
            let err = check_gains(|| gain_with(Some(Fault::KeepsOldGain))).expect_err("differs");
            assert!(matches!(err, Mismatch::Differs { .. }), "{err}");
        }
    }

    mod check {
        use super::*;

        #[test]
        fn accepts_rereading_effect() {
            let make = || Processor::Cpu(Box::new(Sums::default()));
            check(make, &clip(), &[ParamValues::new(&[])]).unwrap();
        }

        #[test]
        fn rejects_stale_cache() {
            let make = || {
                Processor::Cpu(Box::new(Sums {
                    trust: true,
                    ..Sums::default()
                }))
            };
            let err = check(make, &clip(), &[ParamValues::new(&[])]).expect_err("stale");
            assert!(
                matches!(&err, Mismatch::Differs { what, .. } if what.contains("edited")),
                "{err}"
            );
        }

        #[test]
        fn rejects_kept_missing_frame() {
            let make = || {
                Processor::Cpu(Box::new(Sums {
                    trust: true,
                    keeps_missing: true,
                    ..Sums::default()
                }))
            };
            let err = check(make, &clip(), &[ParamValues::new(&[])]).expect_err("kept");
            assert!(
                matches!(&err, Mismatch::Differs { what, .. } if what.contains("fixed")),
                "{err}"
            );
        }

        #[test]
        fn rejects_clear_history_unlike_fresh() {
            let make = || Processor::Cpu(Box::new(ClearsBadly::default()));
            let err = check(make, &clip(), &[ParamValues::new(&[])]).expect_err("differs");
            assert!(
                matches!(&err, Mismatch::Differs { what, .. } if *what == "after clearing history"),
                "{err}"
            );
        }
    }
}
