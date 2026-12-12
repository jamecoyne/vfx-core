//! Analysis at about segcam 1.1's rate: which frames are analysed at a frame rate,
//! what the frames between show, and that a seek back starts the count again.

mod motion_only;

use motion_only::motion_only;
use segcam_motion::{
    AnalysisStep, Argb, DetectionMode, OutputMode, RenderSettings, SegcamMotion, SwarmBackground,
    View, ViewMut, previous_frames_needed, render,
};
use vfx_core::cpu::{FrameSource, History, Image, ImageMut};
use vfx_core::{Context, CpuEffect, FrameIn, FrameOut, ParamValue, ParamValues, RenderError};

const W: i32 = 320;
const H: i32 = 180;

type Frame = Vec<Argb<u8>>;

/// A bright square crossing a grey frame, a little further each frame.
fn crossing(count: i32) -> Vec<Frame> {
    (0..count)
        .map(|f| {
            let x0 = 10 + f * 7;
            (0..W * H)
                .map(|i| {
                    let (x, y) = (i % W, i / W);
                    let inside = (x0..x0 + 30).contains(&x) && (60..100).contains(&y);
                    let v = if inside { 235 } else { 60 };
                    Argb {
                        alpha: 255,
                        red: v,
                        green: v,
                        blue: v,
                    }
                })
                .collect()
        })
        .collect()
}

struct Frames<'a>(&'a [Frame]);

impl FrameSource for Frames<'_> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        f(self
            .0
            .get(index)
            .map(|p| Image::U8(View::from_pixels(p, W, H))))
    }
}

/// A cold render of frame `number` from the frames up to it.
fn cold(s: &RenderSettings, frames: &[Frame], number: usize) -> Frame {
    let mut out = vec![Argb::default(); (W * H) as usize];
    let clip = &frames[..=number];
    let view = &mut ViewMut::from_pixels(&mut out, W, H);
    render(s, &mut Frames(clip), clip.len(), number as i64, view).expect("the render draws");
    out
}

#[test]
fn analysis_step_follows_frame_rate() {
    let every = |rate| AnalysisStep::for_frame_rate(rate).every;
    assert_eq!(every(None), 1);
    for rate in [
        23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0, 72.0,
    ] {
        assert_eq!(every(Some(rate)), 1, "{rate}");
    }
    for rate in [89.9, 90.0, 96.0, 100.0, 119.88, 120.0, 149.9] {
        let want = if rate < 90.0 { 1 } else { 2 };
        assert_eq!(every(Some(rate)), want, "{rate}");
    }
    for rate in [150.0, 180.0, 209.9] {
        assert_eq!(every(Some(rate)), 3, "{rate}");
    }
    assert_eq!(every(Some(210.0)), AnalysisStep::MAX_EVERY);
    assert_eq!(every(Some(240.0)), AnalysisStep::MAX_EVERY);
    assert_eq!(every(Some(480.0)), AnalysisStep::MAX_EVERY);
    assert_eq!(every(Some(0.0)), 1);

    let at_120 = AnalysisStep::for_frame_rate(Some(120.0));
    assert_eq!(at_120.analysis_frame(10, 0), 10);
    assert_eq!(at_120.analysis_frame(11, 0), 10);
    // A clip starting on an odd frame analyses its first.
    assert_eq!(at_120.analysis_frame(11, 11), 11);
}

/// Between analyses no window spawns, so the swarm holds still.
#[test]
fn swarm_holds_between_analyses() {
    let frames = crossing(24);
    let s = RenderSettings {
        mode: OutputMode::Swarm,
        background_frames: 4,
        swarm_background: SwarmBackground::Black,
        ..RenderSettings::default()
    };
    let at_120 = RenderSettings {
        analysis_step: AnalysisStep::for_frame_rate(Some(120.0)),
        ..s
    };
    for n in [10, 16, 22] {
        assert!(
            cold(&at_120, &frames, n + 1) == cold(&at_120, &frames, n),
            "{n}"
        );
        assert!(cold(&s, &frames, n + 1) != cold(&s, &frames, n), "{n}");
    }
}

/// A render of frame `number` from only the frames a host hands over for it.
fn as_host(s: &RenderSettings, frames: &[Frame], number: usize) -> Frame {
    let mut out = vec![Argb::default(); (W * H) as usize];
    let clip = &frames[number - previous_frames_needed(s) as usize..=number];
    let view = &mut ViewMut::from_pixels(&mut out, W, H);
    render(s, &mut Frames(clip), clip.len(), number as i64, view).expect("the render draws");
    out
}

/// With no background the trail starts at the first frame handed over. When that frame falls
/// between analyses it spawns nothing, so the oldest windows don't come and go.
#[test]
fn oldest_trail_frame_between_analyses_spawns_no_windows() {
    let frames = crossing(24);
    let n = 21;
    let s = RenderSettings {
        mode: OutputMode::Swarm,
        detection_mode: DetectionMode::Threshold,
        swarm_background: SwarmBackground::Black,
        ..RenderSettings::default()
    };
    let trail = |trail_frames, analysis_step| RenderSettings {
        trail_frames,
        analysis_step,
        ..s
    };
    let at_120 = AnalysisStep::for_frame_rate(Some(120.0));
    assert!(as_host(&trail(11, at_120), &frames, n) == as_host(&trail(10, at_120), &frames, n));
    let every = AnalysisStep::EVERY_FRAME;
    assert!(as_host(&trail(11, every), &frames, n) != as_host(&trail(10, every), &frames, n));
}

/// Background counts analyses: every 2nd frame of a clip at 120 fps finds what the clip of those
/// frames finds at 60.
#[test]
fn background_counts_analyses_not_frames() {
    let frames = crossing(40);
    let at_60: Vec<Frame> = frames.iter().step_by(2).cloned().collect();
    let boxes = |s: &RenderSettings, frames: &[Frame], number: usize| {
        let s = RenderSettings {
            labels: false,
            ..*s
        };
        cold(&s, frames, number)
    };
    let s = RenderSettings {
        background_frames: 6,
        ..RenderSettings::default()
    };
    let doubled = RenderSettings {
        analysis_step: AnalysisStep::for_frame_rate(Some(120.0)),
        ..s
    };
    for n in [8, 12, 16] {
        assert!(
            boxes(&doubled, &frames, 2 * n) == boxes(&s, &at_60, n),
            "{n}"
        );
    }
    assert_eq!(previous_frames_needed(&s), 6);
    assert_eq!(previous_frames_needed(&doubled), 13);
}

/// An effect drawing on the process's device, once it has opened: a live render shows the
/// input until then.
fn gpu_effect() -> SegcamMotion {
    segcam_motion::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
    SegcamMotion::default()
}

/// Renders `frames` through `effect` one at a time, as Resolume and the preview hand them
/// over, at 120 frames a second.
fn stream(effect: &mut SegcamMotion, history: &mut History<u8>, frames: &[Frame]) -> Vec<Frame> {
    let mut values = motion_only(effect.params());
    values
        .set("output", ParamValue::Int(3))
        .expect("output is a choice");
    values
        .set("background", ParamValue::Int(4))
        .expect("background is an int");
    frames
        .iter()
        .map(|frame| {
            let before = effect.frames_before(&values, Some(120.0));
            let held = effect.frames_held(&values, Some(120.0));
            history.push_slot(before, held).copy_from_slice(frame);
            let ctx = Context {
                frame: history.frame_number(),
                frame_rate: Some(120.0),
                ..Context::at(0.0)
            };
            let mut out = vec![Argb::default(); (W * H) as usize];
            let view = ViewMut::from_pixels(&mut out, W, H);
            let count = history.len();
            effect
                .render(
                    history,
                    count,
                    FrameIn::Pixels,
                    FrameOut::Pixels(ImageMut::U8(view)),
                    &values,
                    &ctx,
                )
                .unwrap();
            out
        })
        .collect()
}

/// A seek back starts the frame count over, so the analyses fall on the new frames as they
/// would for a fresh effect.
#[test]
fn seek_back_restarts_analysis_cadence() {
    let frames = crossing(30);
    let mut effect = gpu_effect();
    let mut history = History::default();
    history.resize(W, H);
    let _ = stream(&mut effect, &mut history, &frames[..20]);
    history.clear();
    let after = stream(&mut effect, &mut history, &frames[7..19]);

    let mut fresh = gpu_effect();
    let mut new_history = History::default();
    new_history.resize(W, H);
    let want = stream(&mut fresh, &mut new_history, &frames[7..19]);
    for (i, (a, b)) in after.iter().zip(&want).enumerate() {
        assert!(a == b, "frame {i} after the seek");
    }
    // An odd number of frames in, the swarm still holds the last analysis.
    assert!(after[11] == after[10]);
}

/// Renders `frames` through a kept effect from a history holding `held` of the frames before
/// each, or as many as it asks for. Starts over after a timeout, up to twice: a live render waits
/// 1 s for the GPU, and a shared CI machine can stall for longer.
fn live(
    values: &ParamValues,
    frames: &[Frame],
    rate: Option<f64>,
    held: Option<usize>,
) -> Vec<Frame> {
    let mut retries = 2;
    loop {
        match try_live(values, frames, rate, held) {
            Err(RenderError::Timeout) if retries > 0 => retries -= 1,
            rendered => return rendered.expect("the live renders draw"),
        }
    }
}

fn try_live(
    values: &ParamValues,
    frames: &[Frame],
    rate: Option<f64>,
    held: Option<usize>,
) -> Result<Vec<Frame>, RenderError> {
    let mut effect = gpu_effect();
    let mut history = History::default();
    history.resize(W, H);
    frames
        .iter()
        .map(|frame| {
            let before = effect.frames_before(values, rate);
            let held = held.unwrap_or(before);
            history.push_slot(before, held).copy_from_slice(frame);
            let ctx = Context {
                frame: history.frame_number(),
                frame_rate: rate,
                ..Context::at(0.0)
            };
            let mut out = vec![Argb::default(); (W * H) as usize];
            let view = ViewMut::from_pixels(&mut out, W, H);
            let count = history.len();
            effect
                .render(
                    &mut history,
                    count,
                    FrameIn::Pixels,
                    FrameOut::Pixels(ImageMut::U8(view)),
                    values,
                    &ctx,
                )
                .map(|()| out)
        })
        .collect()
}

/// A kept effect works from what it kept: a host holding only the current frame shows what one
/// holding them all shows, in every mode, at any rate, with tiles pushed out and buried.
#[test]
fn holding_only_current_frame_matches_full_history() {
    let frames = crossing(40);
    for output in 0..4 {
        for (trail, max_tiles) in [(60, 100), (12, 3)] {
            let mut values = motion_only(gpu_effect().params());
            for (name, value) in [
                ("output", output),
                ("background", 4),
                ("trail", trail),
                ("max_tiles", max_tiles),
            ] {
                values.set(name, ParamValue::Int(value)).expect("an int");
            }
            for rate in [None, Some(30.0), Some(60.0)] {
                let full = live(&values, &frames, rate, None);
                let one = live(&values, &frames, rate, Some(0));
                for (n, (a, b)) in full.iter().zip(&one).enumerate() {
                    assert!(
                        a == b,
                        "output {output}, trail {trail}, {rate:?}: frame {n}"
                    );
                }
            }
        }
    }
}

/// Frames whose pixels are gone can't be cut again: a setting changed live reaches new windows
/// only, as in segcam 1.1, and the windows up stay.
#[test]
fn live_setting_change_keeps_windows() {
    let frames = crossing(24);
    let mut effect = gpu_effect();
    let mut values = motion_only(effect.params());
    values.set("output", ParamValue::Int(3)).expect("a choice");
    values
        .set("background", ParamValue::Int(4))
        .expect("an int");
    let mut history = History::default();
    history.resize(W, H);
    let mut last = Vec::new();
    for (n, frame) in frames.iter().enumerate() {
        if n == 20 {
            // Nothing is this big, so no new window.
            values
                .set("min_size", ParamValue::Float(25.0))
                .expect("a float");
        }
        let before = effect.frames_before(&values, None);
        let held = effect.frames_held(&values, None);
        history.push_slot(before, held).copy_from_slice(frame);
        let ctx = Context {
            frame: history.frame_number(),
            ..Context::at(0.0)
        };
        let mut out = vec![Argb::default(); (W * H) as usize];
        let view = ViewMut::from_pixels(&mut out, W, H);
        let count = history.len();
        effect
            .render(
                &mut history,
                count,
                FrameIn::Pixels,
                FrameOut::Pixels(ImageMut::U8(view)),
                &values,
                &ctx,
            )
            .unwrap();
        if n >= 20 {
            assert!(out == last, "frame {n}");
        }
        last = out;
    }
    assert!(last.iter().any(|p| p.alpha != 0), "no windows up");
}
