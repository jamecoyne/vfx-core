//! Colour under transparent pixels, which After Effects hands over for footage under a mask:
//! none of it is found, and none of it reaches the output.
#![cfg(not(target_arch = "wasm32"))]

mod motion_only;

use segcam_motion::pixel::{Channel, Depth, convert};
use segcam_motion::{Argb, SegcamMotion, View, ViewMut};
use vfx_core::cpu::{FrameSource, Image};
use vfx_core::{Context, CpuEffect, FrameIn, FrameOut, ParamValue, ParamValues};

const W: i32 = 320;
const H: i32 = 180;
/// The mask hides the canvas left of this column.
const MASK_EDGE: i32 = 160;
const OVERLAY: i32 = 0;
const MATTE: i32 = 1;
const BOX_MATTE: i32 = 2;
const SWARM: i32 = 3;

type Frame = Vec<Argb<u8>>;

/// How a host hands frames over.
#[derive(Clone, Copy)]
enum Host {
    /// Straight, with colour under transparent pixels.
    AfterEffects,
    /// Straight, with black under transparent pixels.
    Resolume,
    Premultiplied,
}

impl Host {
    fn context(self) -> Context {
        Context {
            premultiplied: matches!(self, Self::Premultiplied),
            hidden_color: matches!(self, Self::AfterEffects),
            ..Context::at(0.0)
        }
    }
}

struct Frames<C>(Vec<Vec<Argb<C>>>);

impl<C: Depth> FrameSource for Frames<C> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        f(Some(C::image(View::from_pixels(&self.0[index], W, H))));
    }
}

/// A 40 pixel square of `square` on grey with its left edge at `x`, `alpha` giving each
/// column's.
fn square_at(x: i32, square: u8, alpha: impl Fn(i32) -> u8) -> Frame {
    let mut frame = Vec::new();
    for y in 0..H {
        for column in 0..W {
            let inside = (x..x + 40).contains(&column) && (70..110).contains(&y);
            let level = if inside { square } else { 77 };
            frame.push(Argb {
                alpha: alpha(column),
                red: level,
                green: level,
                blue: level,
            });
        }
    }
    frame
}

/// A white square that moves right, 6 pixels a frame, from `x`.
fn crossing(x: i32, alpha: impl Fn(i32) -> u8) -> Vec<Frame> {
    Vec::from_iter((0..20).map(|f| square_at(x + f * 6, 255, &alpha)))
}

fn masked(x: i32) -> u8 {
    if x < MASK_EDGE { 0 } else { 255 }
}

fn opaque(_: i32) -> u8 {
    255
}

/// `frames` with black under their transparent pixels.
fn without_hidden_color(frames: &[Frame]) -> Vec<Frame> {
    let mut frames = frames.to_vec();
    for p in frames.iter_mut().flatten().filter(|p| p.alpha == 0) {
        *p = Argb::default();
    }
    frames
}

/// Motion only settings that write `output`, with `changes`.
fn params(output: i32, changes: &[(&str, ParamValue)]) -> ParamValues {
    let mut values = motion_only::motion_only(SegcamMotion::default().params());
    let base = [
        ("output", ParamValue::Int(output)),
        ("background", ParamValue::Int(4)),
    ];
    for (name, value) in base.iter().chain(changes) {
        values.set(name, *value).expect("a segcam parameter");
    }
    values
}

/// The last of `frames` drawn at depth `C`, handed over as `host` does.
fn render<C: Depth>(host: Host, frames: &[Frame], params: &ParamValues) -> Vec<Argb<C>> {
    segcam_motion::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
    let deep = frames
        .iter()
        .map(|frame| frame.iter().map(convert::<u8, C>).collect());
    let mut source = Frames::<C>(deep.collect());
    let mut out = vec![Argb::<C>::default(); (W * H) as usize];
    let ctx = Context {
        frame: frames.len() as i64 - 1,
        ..host.context()
    };
    let view = ViewMut::from_pixels(&mut out, W, H);
    SegcamMotion::default()
        .render(
            &mut source,
            frames.len(),
            FrameIn::Pixels,
            FrameOut::Pixels(C::image_mut(view)),
            params,
            &ctx,
        )
        .expect("the render draws");
    out
}

/// `pixels` with the colour of transparent ones cleared, as a host shows them.
fn shown<C: Channel>(mut pixels: Vec<Argb<C>>) -> Vec<Argb<C>> {
    for p in pixels.iter_mut().filter(|p| p.alpha.to_unit() == 0.0) {
        *p = Argb::default();
    }
    pixels
}

fn assert_masked_square_unseen<C: Depth>() {
    // It stays left of the mask's edge.
    let frames = crossing(0, masked);
    for (output, blank) in [
        (MATTE, true),
        (BOX_MATTE, true),
        (SWARM, true),
        (OVERLAY, false),
    ] {
        let values = params(output, &[]);
        let out = shown(render::<C>(Host::AfterEffects, &frames, &values));
        let unmasked = crossing(0, opaque);
        let found = shown(render::<C>(Host::AfterEffects, &unmasked, &values));
        assert!(
            found.iter().any(|p| p.alpha.to_unit() > 0.0),
            "nothing to hide"
        );
        if blank {
            assert!(out == vec![Argb::default(); out.len()], "output {output}");
        } else {
            let last = frames[19].iter().map(convert::<u8, C>).collect();
            assert!(out == shown(last), "a box over the masked square");
        }
    }
}

#[test]
fn masked_motion_leaves_no_trace() {
    assert_masked_square_unseen::<u8>();
    assert_masked_square_unseen::<u16>();
    assert_masked_square_unseen::<f32>();
}

/// The square moves out from under the mask, so windows and boxes lie across the mask's edge.
fn assert_hidden_color_unseen<C: Depth>() {
    let on = ParamValue::Bool(true);
    let frames = crossing(80, masked);
    let clean = without_hidden_color(&frames);
    for (output, changes) in [
        (OVERLAY, &[][..]),
        (MATTE, &[]),
        (BOX_MATTE, &[]),
        (SWARM, &[]),
        (SWARM, &[("live_windows", on), ("swarm_overlay", on)]),
        (
            SWARM,
            &[("swarm_background", ParamValue::Int(1)), ("mirror", on)],
        ),
    ] {
        let values = params(output, changes);
        let out = shown(render::<C>(Host::AfterEffects, &frames, &values));
        let want = shown(render::<C>(Host::AfterEffects, &clean, &values));
        assert!(out == want, "output {output} with {changes:?}");
        assert!(
            out.iter().any(|p| p.alpha.to_unit() > 0.0),
            "output {output} is empty"
        );
    }
}

#[test]
fn hidden_color_leaves_output_unchanged() {
    assert_hidden_color_unseen::<u8>();
    assert_hidden_color_unseen::<u16>();
    assert_hidden_color_unseen::<f32>();
}

fn assert_opaque_frames_unchanged<C: Depth>() {
    let on = ParamValue::Bool(true);
    let frames = crossing(80, opaque);
    for (output, changes) in [
        (OVERLAY, &[][..]),
        (MATTE, &[]),
        (BOX_MATTE, &[]),
        (SWARM, &[]),
        (SWARM, &[("live_windows", on), ("swarm_overlay", on)]),
        (
            SWARM,
            &[("swarm_background", ParamValue::Int(1)), ("mirror", on)],
        ),
        (
            BOX_MATTE,
            &[("detect", ParamValue::Int(1)), ("auto_level", on)],
        ),
        (BOX_MATTE, &[("detect", ParamValue::Int(1)), ("invert", on)]),
    ] {
        let values = params(output, changes);
        let weighted = render::<C>(Host::AfterEffects, &frames, &values);
        let plain = render::<C>(Host::Resolume, &frames, &values);
        assert!(weighted == plain, "output {output} with {changes:?}");
    }
}

#[test]
fn opaque_frames_match_unweighted_render() {
    assert_opaque_frames_unchanged::<u8>();
    assert_opaque_frames_unchanged::<u16>();
    assert_opaque_frames_unchanged::<f32>();
}

mod threshold {
    use super::*;

    const DETECT: (&str, ParamValue) = ("detect", ParamValue::Int(1));

    #[test]
    fn invert_skips_transparent_cells() {
        let changes = [
            DETECT,
            ("invert", ParamValue::Bool(true)),
            ("level", ParamValue::Int(40)),
        ];
        // Nothing visible is darker than the level.
        let frames = [square_at(20, 0, masked)];
        let out = render::<u8>(Host::AfterEffects, &frames, &params(OVERLAY, &changes));
        assert!(shown(out) == shown(frames[0].clone()), "a box is drawn");
    }

    #[test]
    fn auto_level_skips_transparent_cells() {
        let changes = [DETECT, ("auto_level", ParamValue::Bool(true))];
        // With the transparent half counted, the level splits it from the visible grey.
        let frames = [square_at(220, 255, masked)];
        let out = render::<u8>(Host::AfterEffects, &frames, &params(BOX_MATTE, &changes));
        let boxed = |x: i32| out[(90 * W + x) as usize].alpha == 255;
        assert!(boxed(240), "the square isn't found");
        assert!(!boxed(180), "the grey beside it is found");
    }
}

/// A window over a half transparent picture shows it as dark as premultiplied frames do.
#[test]
fn soft_alpha_matches_premultiplied() {
    let half = |_| 128;
    let straight = crossing(80, half);
    let mut premultiplied = straight.clone();
    for p in premultiplied.iter_mut().flatten() {
        let weigh = |c: u8| (f32::from(c) * 128.0 / 255.0).round() as u8;
        (p.red, p.green, p.blue) = (weigh(p.red), weigh(p.green), weigh(p.blue));
    }
    let values = params(SWARM, &[]);
    let a = render::<u8>(Host::AfterEffects, &straight, &values);
    let b = render::<u8>(Host::Premultiplied, &premultiplied, &values);
    // Straight and premultiplied pixels agree only where the windows are solid.
    let solid = a.iter().zip(&b).filter(|(p, _)| p.alpha == 255);
    let mut count = 0;
    for (p, q) in solid {
        assert_eq!(p.alpha, q.alpha);
        assert!(p.red.abs_diff(q.red) <= 1, "{p:?} {q:?}");
        count += 1;
    }
    assert!(count > 1000, "no windows");
}
