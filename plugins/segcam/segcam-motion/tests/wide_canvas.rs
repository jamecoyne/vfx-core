//! Canvases longer than 8192 pixels, wgpu's default texture limit, as an LED wall has.

mod motion_only;

use segcam_motion::{Argb, SegcamMotion, View, ViewMut};
use vfx_core::cpu::{FrameSource, Image, ImageMut};
use vfx_core::{Context, CpuEffect, FrameIn, FrameOut, ParamValue};

struct Still<'a> {
    pixels: &'a [Argb<u8>],
    size: (i32, i32),
}

impl FrameSource for Still<'_> {
    fn with_frame(&mut self, _: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let (w, h) = self.size;
        f(Some(Image::U8(View::from_pixels(self.pixels, w, h))));
    }
}

/// Renders a frame of `size` in `output`. A band along its whole length passes Threshold, so one
/// window is longer than 8192 pixels.
fn render(output: i32, (w, h): (i32, i32)) -> Vec<Argb<u8>> {
    let level = |i: i32| {
        let (x, y) = (i % w, i / w);
        let (across, breadth) = if w > h { (y, h) } else { (x, w) };
        if (breadth / 4..breadth * 3 / 4).contains(&across) {
            230
        } else {
            20
        }
    };
    let pixels = Vec::from_iter((0..w * h).map(|i| Argb {
        alpha: 255,
        red: level(i),
        green: level(i),
        blue: level(i),
    }));
    let mut effect = SegcamMotion::default();
    let mut params = motion_only::motion_only(effect.params());
    let int = ParamValue::Int;
    for (name, value) in [
        ("output", int(output)),
        ("detect", int(1)),
        ("trail", int(1)),
    ] {
        params.set(name, value).expect("a segcam parameter");
    }
    let mut source = Still {
        pixels: &pixels,
        size: (w, h),
    };
    let mut out = vec![Argb::default(); pixels.len()];
    let view = ImageMut::U8(ViewMut::from_pixels(&mut out, w, h));
    let count = effect.frames_before(&params, None) + 1;
    (effect.render(
        &mut source,
        count,
        FrameIn::Pixels,
        FrameOut::Pixels(view),
        &params,
        &Context::at(0.0),
    ))
    .expect("a render");
    if output == 0 {
        assert!(out != pixels, "no marks");
    }
    out
}

#[test]
fn overlay_draws_long_canvas() {
    for size in [(8200, 640), (640, 8200)] {
        let out = render(0, size);
        assert!(out.iter().all(|p| p.alpha == 255), "{size:?}");
    }
}

#[test]
fn swarm_draws_long_window() {
    for size in [(8200, 640), (640, 8200)] {
        let covered = render(3, size).iter().filter(|p| p.alpha != 0).count();
        let texels = (size.0 * size.1) as usize;
        assert!(
            covered * 3 > texels,
            "{size:?}: {covered} of {texels} pixels"
        );
    }
}
