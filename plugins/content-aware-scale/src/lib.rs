//! Content Aware Scale: seam carving on every frame, then back to the frame's size, the
//! animated content-aware scale look. Set Width and Height below 100% and the background gives
//! way while faces and figures keep their pixels, so stretched back to the frame they come out
//! squashed with big eyes; above 100% they come out thin. Keyframe Width and Height (or give
//! them expressions in the preview) to animate it.
//!
//! The methods, as in Neil Cicierega's Photoshop script that made the look known:
//! - Carve, stretch: carve to the size, then a plain resize back to the frame.
//! - Stretch, carve: a plain resize to the size, then carve back to the frame.
//! - Carve twice: carve to the size, then carve (adding seams) back to the frame. Slower and
//!   less predictable.
//! - Carve only: carve to the size and centre it, with transparency around it.
//!
//! Speed: Detail finds seams on a half or quarter size copy and moves whole blocks of pixels, and
//! Live Passes caps Passes where frames arrive live (the preview, Resolume), so a show keeps its
//! frame rate while a render (After Effects, OpenFX) uses every pass.

mod carve;

pub use carve::{Carver, Picture};
use vfx_core::cpu::{Argb, Depth, FrameSource, ImageMut, ViewMut};
use vfx_core::{Context, CpuEffect, FrameOut, ParamSpec, ParamValues, RenderError, Report, Unit};

vfx_plugin::export!(cpu: ContentAwareScale);

pub const METHODS: &[&str] = &[
    "Carve, stretch",
    "Stretch, carve",
    "Carve twice",
    "Carve only",
];

/// The Detail menu, and the block size of each option.
pub const DETAILS: &[&str] = &["Full", "Half", "Quarter"];
const DETAIL_BLOCKS: [usize; 3] = [1, 2, 4];

const PARAMS: &[ParamSpec] = &[
    ParamSpec::float("width", 1.0, 200.0, 50.0)
        .label("Width")
        .unit(Unit::Percent)
        .slider(5.0, 200.0),
    ParamSpec::float("height", 1.0, 200.0, 100.0)
        .label("Height")
        .unit(Unit::Percent)
        .slider(5.0, 200.0),
    ParamSpec::choice("method", METHODS, 0).label("Method"),
    ParamSpec::toggle("protect_skin", false).label("Protect Skin"),
    ParamSpec::int("passes", 1, 1000, 24)
        .label("Passes")
        .group("Speed")
        .slider(1.0, 128.0),
    ParamSpec::choice("detail", DETAILS, 0)
        .label("Detail")
        .group("Speed"),
    ParamSpec::int("live_passes", 1, 1000, 12)
        .label("Live Passes")
        .group("Speed")
        .slider(1.0, 64.0),
];

#[derive(Default)]
pub struct ContentAwareScale {
    /// What the last render did, for the host's status line.
    last: Option<String>,
}

/// One render's settings, read from the parameters.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Width and height as a fraction of the frame's.
    pub width: f32,
    pub height: f32,
    /// An index into [`METHODS`].
    pub method: i32,
    pub carver: Carver,
    /// The most passes a live host's renders use (`live_passes`).
    pub live_passes: usize,
}

impl Settings {
    pub fn from_params(params: &ParamValues) -> Self {
        let detail = params
            .int("detail")
            .clamp(0, DETAIL_BLOCKS.len() as i32 - 1) as usize;
        Self {
            width: params.float("width") / 100.0,
            height: params.float("height") / 100.0,
            method: params.int("method"),
            carver: Carver {
                passes: params.int("passes").max(1) as usize,
                protect_skin: params.bool("protect_skin"),
                detail: DETAIL_BLOCKS[detail],
            },
            live_passes: params.int("live_passes").max(1) as usize,
        }
    }

    /// These settings for a host whose frames arrive `live`: Passes no more than Live Passes.
    pub fn for_host(mut self, live: bool) -> Self {
        if live {
            self.carver.passes = self.carver.passes.min(self.live_passes);
        }
        self
    }

    /// What a render with these settings does, in a few words.
    pub fn describe(&self, live: bool) -> String {
        let detail = match self.carver.detail {
            1 => "full",
            2 => "half",
            _ => "quarter",
        };
        let live = if live { ", live" } else { "" };
        format!("CPU, {detail} detail, {} passes{live}", self.carver.passes)
    }

    /// `frame` scaled, and brought back to its own size.
    pub fn apply(&self, frame: &Picture) -> Picture {
        let (w, h) = (frame.width, frame.height);
        let size = |n: usize, f: f32| ((n as f32 * f).round() as usize).clamp(1, n * 2);
        let (tw, th) = (size(w, self.width), size(h, self.height));
        let carver = &self.carver;
        match self.method {
            1 => carver.scale(&frame.resized(tw, th), w, h),
            2 => carver.scale(&carver.scale(frame, tw, th), w, h),
            3 => carver.scale(frame, tw, th).centred(w, h),
            _ => carver.scale(frame, tw, th).resized(w, h),
        }
    }
}

impl CpuEffect for ContentAwareScale {
    fn params(&self) -> &[ParamSpec] {
        PARAMS
    }

    fn render(
        &mut self,
        frames: &mut dyn FrameSource,
        count: usize,
        out: FrameOut<'_>,
        params: &ParamValues,
        _ctx: &Context,
    ) -> Result<(), RenderError> {
        let live = frames.live();
        let settings = Settings::from_params(params).for_host(live);
        self.last = Some(settings.describe(live));
        out.with_pixels(|pixels| match pixels {
            ImageMut::U8(out) => run(frames, count, out, &settings),
            ImageMut::U16(out) => run(frames, count, out, &settings),
            ImageMut::F32(out) => run(frames, count, out, &settings),
        })
    }

    fn report(&self) -> Report {
        let mut report = Report::default();
        report.draw = self.last.clone();
        report
    }
}

fn run<C: Depth>(
    frames: &mut dyn FrameSource,
    count: usize,
    mut out: ViewMut<C>,
    settings: &Settings,
) {
    frames.with_frame(count - 1, &mut |image| {
        let Some(input) = image.and_then(C::view) else {
            return;
        };
        if input.is_empty() || out.is_empty() {
            return;
        }
        let (width, height) = (input.width as usize, input.height as usize);
        let mut frame = Picture::new(width, height);
        for y in 0..height {
            for (p, i) in frame.pixels[y * width..(y + 1) * width]
                .iter_mut()
                .zip(input.row(y as i32))
            {
                *p = [
                    i.alpha.to_unit(),
                    i.red.to_unit(),
                    i.green.to_unit(),
                    i.blue.to_unit(),
                ];
            }
        }
        let result = settings.apply(&frame);
        for y in out.rows() {
            let sy = (y as usize).min(result.height - 1);
            for (x, o) in out.row_mut(y).iter_mut().enumerate() {
                let [alpha, red, green, blue] = result.at(x.min(result.width - 1), sy);
                *o = Argb {
                    alpha: C::from_unit(alpha),
                    red: C::from_unit(red),
                    green: C::from_unit(green),
                    blue: C::from_unit(blue),
                };
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use vfx_core::ParamValue;
    use vfx_core::cpu::History;

    #[test]
    fn labels_fit_ffgl() {
        for p in PARAMS {
            assert!(p.display_label().len() < 16, "{}", p.display_label());
        }
        for m in METHODS.iter().chain(DETAILS) {
            assert!(m.len() < 16, "{m}");
        }
    }

    /// Frames as an After Effects or OpenFX render gets them: not live.
    struct Rendered<'a>(&'a mut History<u8>);

    impl FrameSource for Rendered<'_> {
        fn with_frame(
            &mut self,
            index: usize,
            f: &mut dyn FnMut(Option<vfx_core::cpu::Image<'_>>),
        ) {
            self.0.with_frame(index, f);
        }
    }

    fn render_u8(
        width: i32,
        height: i32,
        values: &[(&str, ParamValue)],
    ) -> (Vec<Argb<u8>>, Vec<Argb<u8>>) {
        let (input, out, _) = render_u8_on(true, width, height, values);
        (input, out)
    }

    /// The input, the output and what the effect reported, on a live host or not.
    fn render_u8_on(
        live: bool,
        width: i32,
        height: i32,
        values: &[(&str, ParamValue)],
    ) -> (Vec<Argb<u8>>, Vec<Argb<u8>>, String) {
        let mut history = History::<u8>::default();
        history.resize(width, height);
        let input: Vec<Argb<u8>> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                let v = if (x / 3 + y / 3) % 2 == 0 { 200 } else { 30 };
                Argb {
                    alpha: 255,
                    red: v,
                    green: (x * 4) as u8,
                    blue: (y * 4) as u8,
                }
            })
            .collect();
        history.push_slot(0, 0).copy_from_slice(&input);
        let mut params = ParamValues::new(PARAMS);
        for (name, value) in values {
            params.set(name, *value).unwrap();
        }
        let mut out = vec![Argb::<u8>::default(); (width * height) as usize];
        let mut effect = ContentAwareScale::default();
        let mut rendered = Rendered(&mut history);
        let frames: &mut dyn FrameSource = if live { rendered.0 } else { &mut rendered };
        effect
            .render(
                frames,
                1,
                FrameOut::Pixels(ImageMut::U8(ViewMut::from_pixels(&mut out, width, height))),
                &params,
                &Context::at(0.0),
            )
            .unwrap();
        (input, out, effect.report().draw.unwrap_or_default())
    }

    /// Live Passes caps Passes on a live host only, and the report says what ran.
    #[test]
    fn live_hosts_cap_passes() {
        let values = [
            ("passes", ParamValue::Int(40)),
            ("live_passes", ParamValue::Int(6)),
            ("detail", ParamValue::Int(1)),
        ];
        let (_, _, live) = render_u8_on(true, 30, 20, &values);
        let (_, _, rendered) = render_u8_on(false, 30, 20, &values);
        assert_eq!(live, "CPU, half detail, 6 passes, live");
        assert_eq!(rendered, "CPU, half detail, 40 passes");
    }

    #[test]
    fn full_size_is_unchanged() {
        for method in 0..METHODS.len() as i32 {
            let (input, out) = render_u8(
                24,
                16,
                &[
                    ("width", ParamValue::Float(100.0)),
                    ("height", ParamValue::Float(100.0)),
                    ("method", ParamValue::Int(method)),
                ],
            );
            assert_eq!(input, out, "method {method}");
        }
    }

    #[test]
    fn every_method_fills_the_frame() {
        for detail in 0..DETAILS.len() as i32 {
            for method in 0..METHODS.len() as i32 {
                for (w, h) in [(40.0, 100.0), (150.0, 60.0), (5.0, 5.0)] {
                    let (input, out) = render_u8(
                        33,
                        21,
                        &[
                            ("width", ParamValue::Float(w)),
                            ("height", ParamValue::Float(h)),
                            ("method", ParamValue::Int(method)),
                            ("detail", ParamValue::Int(detail)),
                            ("protect_skin", ParamValue::Bool(true)),
                        ],
                    );
                    let at = format!("method {method}, detail {detail}, {w}x{h}");
                    assert_ne!(input, out, "{at}");
                    if method != 3 {
                        assert!(out.iter().all(|p| p.alpha == 255), "{at}");
                    }
                }
            }
        }
    }
}
