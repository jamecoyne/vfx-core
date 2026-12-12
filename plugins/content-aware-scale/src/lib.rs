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
//!
//! Where there is a GPU with compute shaders the carving runs on it (`gpu.rs`), and the CPU
//! carver (`carve.rs`) takes the frames it can't: in a browser, on a software adapter, while the
//! device opens on a live host, or with `CONTENT_AWARE_GPU=0`. The status line says which ran.
//! Both draw the same pixels: the CPU carver follows the shaders, and the tests compare them.

mod carve;
#[cfg(not(target_arch = "wasm32"))]
mod gpu;
mod plan;

pub use carve::{Carver, Levels, Picture};
use vfx_core::cpu::{Argb, Depth, FrameSource, ImageMut, ViewMut};
use vfx_core::{
    Context, CpuEffect, FrameIn, FrameOut, ParamSpec, ParamValues, RenderError, Report, Unit,
};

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

pub struct ContentAwareScale {
    /// Whether renders try the GPU first.
    pub use_gpu: bool,
    /// What the last render did, for the host's status line.
    last: Option<String>,
    /// Why the last render's GPU pass didn't draw it.
    fault: Option<String>,
}

impl Default for ContentAwareScale {
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let use_gpu = gpu::enabled_by_env();
        #[cfg(target_arch = "wasm32")]
        let use_gpu = false;
        Self {
            use_gpu,
            last: None,
            fault: None,
        }
    }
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

    /// The size the frame is carved (or resized) to before it comes back to its own.
    pub fn target(&self, width: usize, height: usize) -> (usize, usize) {
        let size = |n: usize, f: f32| ((n as f32 * f).round() as usize).clamp(1, n * 2);
        (size(width, self.width), size(height, self.height))
    }

    /// What a render with these settings does on `on` ("CPU"), in a few words.
    pub fn describe(&self, on: &str, live: bool) -> String {
        let detail = match self.carver.detail {
            1 => "full",
            2 => "half",
            _ => "quarter",
        };
        let live = if live { ", live" } else { "" };
        format!("{on}, {detail} detail, {} passes{live}", self.carver.passes)
    }

    /// `frame` scaled, and brought back to its own size, on the CPU.
    pub fn apply(&self, frame: &Picture, levels: Levels) -> Picture {
        let steps = plan::plan(self, frame.width, frame.height);
        carve::run(frame, &steps, levels, self.carver.protect_skin)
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
        #[cfg_attr(target_arch = "wasm32", expect(unused_variables))] input: FrameIn<'_>,
        #[cfg_attr(target_arch = "wasm32", expect(unused_mut))] mut out: FrameOut<'_>,
        params: &ParamValues,
        _ctx: &Context,
    ) -> Result<(), RenderError> {
        let live = frames.live();
        let settings = Settings::from_params(params).for_host(live);
        self.fault = None;
        #[cfg(not(target_arch = "wasm32"))]
        if self.use_gpu {
            match on_gpu(frames, count, input, &mut out, &settings, live) {
                Ok(name) => {
                    self.last = Some(settings.describe(&format!("GPU ({name})"), live));
                    return Ok(());
                }
                // Nothing wrong: the CPU draws until the device is open, or copies the frame.
                Err(Skipped::Gpu(gpu::GpuError::NoDevice(vfx_core::device::NoDevice::Opening)))
                | Err(Skipped::NothingToDo) => {}
                Err(why) => self.fault = Some(why.to_string()),
            }
        }
        self.last = Some(settings.describe("CPU", live));
        out.with_pixels(|pixels| match pixels {
            ImageMut::U8(out) => run(frames, count, out, &settings),
            ImageMut::U16(out) => run(frames, count, out, &settings),
            ImageMut::F32(out) => run(frames, count, out, &settings),
        })
    }

    fn report(&self) -> Report {
        let mut report = Report::default();
        report.draw = self.last.clone();
        report.gpu_fault = self.fault.clone();
        report
    }
}

/// Why the GPU didn't draw a render.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, thiserror::Error)]
enum Skipped {
    #[error(transparent)]
    Gpu(#[from] gpu::GpuError),
    #[error("the settings leave the frame as it is")]
    NothingToDo,
    #[error("the host's frame is on another device, or not the input's size")]
    NotOurs,
    #[error("the host gave no frame")]
    NoFrame,
}

/// Draws the render on the GPU, and returns the adapter's name. `frames` is asked for the frame
/// only when `input` isn't a texture the GPU can start from.
#[cfg(not(target_arch = "wasm32"))]
fn on_gpu(
    frames: &mut dyn FrameSource,
    count: usize,
    input: FrameIn<'_>,
    out: &mut FrameOut<'_>,
    settings: &Settings,
    live: bool,
) -> Result<String, Skipped> {
    let pipelines = gpu::pipelines(live).map_err(gpu::GpuError::from)?;
    let skin = settings.carver.protect_skin;
    let mut draw = |input: gpu::Input<'_>| -> Result<(), Skipped> {
        let (width, height) = input.size();
        let (width, height) = (width.max(0) as usize, height.max(0) as usize);
        let steps = plan::plan(settings, width, height);
        if steps.is_empty() || width == 0 || height == 0 {
            return Err(Skipped::NothingToDo);
        }
        let same = |w: i32, h: i32| (w as usize, h as usize) == (width, height);
        match out {
            FrameOut::Texture(host) => {
                let frame = host.frame;
                if !pipelines.draws_into(host) || !same(frame.width as i32, frame.height as i32) {
                    return Err(Skipped::NotOurs);
                }
                let none = None::<&mut ViewMut<'_, u8>>;
                pipelines.render(input, &steps, skin, Some(frame), none)?;
            }
            FrameOut::Pixels(pixels) => {
                let (w, h) = pixels.size();
                if !same(w, h) {
                    return Err(Skipped::NotOurs);
                }
                match pixels {
                    ImageMut::U8(out) => pipelines.render(input, &steps, skin, None, Some(out))?,
                    ImageMut::U16(out) => pipelines.render(input, &steps, skin, None, Some(out))?,
                    ImageMut::F32(out) => pipelines.render(input, &steps, skin, None, Some(out))?,
                }
            }
        }
        Ok(())
    };
    let drawn = match input {
        FrameIn::Texture(texture) if pipelines.reads(&texture) => {
            draw(gpu::Input::Texture(texture.frame))
        }
        _ => {
            let mut drawn = Err(Skipped::NoFrame);
            frames.with_frame(count - 1, &mut |image| {
                if let Some(image) = image {
                    drawn = draw(gpu::Input::Pixels(image));
                }
            });
            drawn
        }
    };
    drawn.map(|()| pipelines.name().to_owned())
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
        let levels = if size_of::<C>() == 1 {
            Levels::Eight
        } else {
            Levels::Float
        };
        let result = settings.apply(&frame, levels);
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
#[expect(
    clippy::redundant_closure,
    reason = "a variant as a function takes one lifetime, and the helpers need any"
)]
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
    struct Rendered<'a>(&'a mut dyn FrameSource);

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

    fn checks(width: i32, height: i32) -> Vec<Argb<u8>> {
        (0..width * height)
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
            .collect()
    }

    /// The input, the output and what the effect reported, on a live host or not.
    fn render_u8_on(
        live: bool,
        width: i32,
        height: i32,
        values: &[(&str, ParamValue)],
    ) -> (Vec<Argb<u8>>, Vec<Argb<u8>>, String) {
        let input = checks(width, height);
        let mut effect = ContentAwareScale {
            use_gpu: false,
            ..Default::default()
        };
        let out = render_pixels(&mut effect, live, width, &input, values, |v| {
            ImageMut::U8(v)
        });
        (input, out, effect.report().draw.unwrap_or_default())
    }

    fn render_pixels<C: Depth + Default>(
        effect: &mut ContentAwareScale,
        live: bool,
        width: i32,
        input: &[Argb<C>],
        values: &[(&str, ParamValue)],
        wrap: for<'a> fn(ViewMut<'a, C>) -> ImageMut<'a>,
    ) -> Vec<Argb<C>> {
        let height = input.len() as i32 / width;
        let mut history = History::<C>::default();
        history.resize(width, height);
        history.push_slot(0, 0).copy_from_slice(input);
        let mut params = ParamValues::new(PARAMS);
        for (name, value) in values {
            params.set(name, *value).unwrap();
        }
        let mut out = vec![Argb::<C>::default(); (width * height) as usize];
        let mut rendered = Rendered(&mut history);
        let frames: &mut dyn FrameSource = if live { rendered.0 } else { &mut rendered };
        effect
            .render(
                frames,
                1,
                FrameIn::Pixels,
                FrameOut::Pixels(wrap(ViewMut::from_pixels(&mut out, width, height))),
                &params,
                &Context::at(0.0),
            )
            .unwrap();
        out
    }

    /// An effect that draws on the GPU, or `None` on a machine without one for it.
    fn gpu_effect() -> Option<ContentAwareScale> {
        use vfx_core::device::NoDevice;
        match gpu::pipelines(false) {
            Ok(_) => {}
            Err(why @ (NoDevice::NoAdapter(_) | NoDevice::SoftwareOnly(_))) => {
                eprintln!("no GPU test: {why}");
                return None;
            }
            Err(why) => panic!("{why:?}"),
        }
        Some(ContentAwareScale {
            use_gpu: true,
            ..Default::default()
        })
    }

    fn drew_on_gpu(effect: &ContentAwareScale, at: &str) {
        let report = effect.report();
        let draw = report.draw.unwrap_or_default();
        assert!(
            draw.starts_with("GPU ("),
            "{at}: {draw}, {:?}",
            report.gpu_fault
        );
    }

    #[test]
    fn gpu_fills_the_frame_with_every_method() {
        let Some(mut effect) = gpu_effect() else {
            return;
        };
        let input = checks(33, 21);
        for detail in 0..DETAILS.len() as i32 {
            for method in 0..METHODS.len() as i32 {
                for (w, h) in [(40.0, 100.0), (150.0, 60.0), (5.0, 5.0), (200.0, 200.0)] {
                    let values = [
                        ("width", ParamValue::Float(w)),
                        ("height", ParamValue::Float(h)),
                        ("method", ParamValue::Int(method)),
                        ("detail", ParamValue::Int(detail)),
                        ("protect_skin", ParamValue::Bool(true)),
                        ("passes", ParamValue::Int(5)),
                    ];
                    let out =
                        render_pixels(&mut effect, false, 33, &input, &values, |v| ImageMut::U8(v));
                    let at = format!("method {method}, detail {detail}, {w}x{h}");
                    drew_on_gpu(&effect, &at);
                    assert_ne!(input, out, "{at}");
                    if method != 3 {
                        assert!(out.iter().all(|p| p.alpha == 255), "{at}");
                    }
                }
            }
        }
    }

    /// Seams go around a line one pixel wide, and what is left keeps its exact values, at
    /// every depth.
    #[test]
    fn gpu_carves_around_a_stripe() {
        fn stripe<C: Depth + Default + PartialEq + std::fmt::Debug>(
            passes: i32,
            (width, height): (i32, i32),
            wrap: for<'a> fn(ViewMut<'a, C>) -> ImageMut<'a>,
        ) {
            let Some(mut effect) = gpu_effect() else {
                return;
            };
            let grey = |v: f32| Argb {
                alpha: C::from_unit(1.0),
                red: C::from_unit(v),
                green: C::from_unit(v),
                blue: C::from_unit(v),
            };
            let input: Vec<Argb<C>> = (0..width * height)
                .map(|i| {
                    grey(if i % width == width * 5 / 8 {
                        1.0
                    } else {
                        0.25
                    })
                })
                .collect();
            let values = [
                ("width", ParamValue::Float(50.0)),
                ("method", ParamValue::Int(3)),
                ("passes", ParamValue::Int(passes)),
            ];
            let out = render_pixels(&mut effect, false, width, &input, &values, wrap);
            let at = format!("{passes} passes, {width}x{height}");
            drew_on_gpu(&effect, &at);
            let clear = Argb::<C>::default();
            for row in out.chunks(width as usize) {
                // Carve only: half the columns left, centred.
                let (left, right) = (width as usize / 4, width as usize * 3 / 4);
                assert!(
                    row[..left].iter().chain(&row[right..]).all(|p| *p == clear),
                    "{at}"
                );
                let lit = row.iter().filter(|p| **p == grey(1.0)).count();
                let dim = row.iter().filter(|p| **p == grey(0.25)).count();
                assert_eq!((lit, dim), (1, width as usize / 2 - 1), "{at}");
            }
        }
        for passes in [1, 4, 32] {
            stripe(passes, (64, 24), |v| ImageMut::U8(v));
            stripe(passes, (64, 24), |v| ImageMut::U16(v));
            stripe(passes, (64, 24), |v| ImageMut::F32(v));
            // Wider than a workgroup's tile and taller than a band of `cumulate`.
            stripe(passes, (600, 100), |v| ImageMut::U8(v));
        }
    }

    /// A render after a wider, shorter one gets textures tall enough for it.
    #[test]
    fn gpu_reuses_textures_that_fit() {
        let Some(mut effect) = gpu_effect() else {
            return;
        };
        let input = checks(40, 30);
        for (w, h) in [(150.0, 50.0), (140.0, 150.0), (60.0, 180.0), (190.0, 20.0)] {
            let values = [
                ("width", ParamValue::Float(w)),
                ("height", ParamValue::Float(h)),
                ("method", ParamValue::Int(3)),
            ];
            let out = render_pixels(&mut effect, false, 40, &input, &values, |v| ImageMut::U8(v));
            drew_on_gpu(&effect, &format!("{w}x{h}"));
            assert_ne!(input, out, "{w}x{h}");
        }
    }

    /// A busy picture: noise, ramps, a soft edge in alpha and a patch of skin, with floats
    /// above 1 and below 0 where the depth holds them.
    fn busy<C: Depth>(width: i32, height: i32, seed: u32) -> Vec<Argb<C>> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        let mut noise = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1 << 24) as f32
        };
        (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                let (u, v) = (x / width as f32, y / height as f32);
                let skin = (0.3..0.5).contains(&u) && (0.2..0.7).contains(&v);
                let [r, g, b] = if skin {
                    [0.8, 0.55, 0.45]
                } else if u > 0.7 {
                    [noise(), noise(), noise()]
                } else {
                    [u * 1.3 - 0.1, v, (x * 0.37 + y * 0.11).sin() * 0.5 + 0.5]
                };
                let alpha = if v > 0.8 { 1.0 - (v - 0.8) * 4.0 } else { 1.0 };
                Argb {
                    alpha: C::from_unit(alpha),
                    red: C::from_unit(r + noise() * 0.02),
                    green: C::from_unit(g),
                    blue: C::from_unit(b),
                }
            })
            .collect()
    }

    /// The GPU and the CPU draw the same pixels, to the bit, whatever the settings.
    fn same_on_gpu_and_cpu<C: Depth + Default + PartialEq + std::fmt::Debug>(
        wrap: for<'a> fn(ViewMut<'a, C>) -> ImageMut<'a>,
        sizes: &[(i32, i32)],
        cases: u32,
    ) {
        let Some(mut gpu) = gpu_effect() else {
            return;
        };
        let mut cpu = ContentAwareScale {
            use_gpu: false,
            ..Default::default()
        };
        let mut state = 12345u32;
        let mut pick = |n: u32| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) % n
        };
        let scales = [
            5.0, 23.0, 50.0, 77.0, 99.0, 100.0, 101.0, 130.0, 160.0, 200.0,
        ];
        let mut failed = Vec::new();
        for case in 0..cases {
            let (width, height) = sizes[pick(sizes.len() as u32) as usize];
            let values = [
                ("width", ParamValue::Float(scales[pick(10) as usize])),
                ("height", ParamValue::Float(scales[pick(10) as usize])),
                ("method", ParamValue::Int(pick(4) as i32)),
                ("detail", ParamValue::Int(pick(3) as i32)),
                ("protect_skin", ParamValue::Bool(pick(2) == 1)),
                (
                    "passes",
                    ParamValue::Int([1, 2, 7, 24, 150][pick(5) as usize]),
                ),
            ];
            let input = busy::<C>(width, height, case);
            let on_gpu = render_pixels(&mut gpu, false, width, &input, &values, wrap);
            let report = gpu.report();
            let on_cpu = render_pixels(&mut cpu, false, width, &input, &values, wrap);
            let at = format!("case {case}, {width}x{height}, {values:?}");
            if !report
                .draw
                .as_deref()
                .unwrap_or_default()
                .starts_with("GPU (")
            {
                // Nothing to do: both copied the frame.
                assert_eq!(report.gpu_fault, None, "{at}");
                assert_eq!(on_cpu, input, "{at}");
                continue;
            }
            let differ = on_gpu.iter().zip(&on_cpu).filter(|(a, b)| a != b).count();
            if differ > 0 {
                let first = on_gpu
                    .iter()
                    .zip(&on_cpu)
                    .position(|(a, b)| a != b)
                    .unwrap();
                let (x, y) = (first as i32 % width, first as i32 / width);
                failed.push(format!(
                    "{at}: {differ} pixels differ, first at {x},{y}: GPU {:?}, CPU {:?}",
                    on_gpu[first], on_cpu[first]
                ));
            }
        }
        assert!(
            failed.is_empty(),
            "{} of {cases} cases:\n{}",
            failed.len(),
            failed.join("\n")
        );
    }

    const SMALL: &[(i32, i32)] = &[(33, 21), (64, 48), (7, 5), (40, 90), (1, 9), (9, 1)];
    // Wider than a workgroup's tile and taller than two bands of `cumulate`.
    const LARGE: &[(i32, i32)] = &[(300, 290), (517, 143), (141, 400)];

    #[test]
    fn gpu_matches_cpu_at_8_bits() {
        same_on_gpu_and_cpu(|v| ImageMut::U8(v), SMALL, 150);
        same_on_gpu_and_cpu(|v| ImageMut::U8(v), LARGE, 30);
    }

    #[test]
    fn gpu_matches_cpu_at_16_bits() {
        same_on_gpu_and_cpu(|v| ImageMut::U16(v), SMALL, 150);
        same_on_gpu_and_cpu(|v| ImageMut::U16(v), LARGE, 30);
    }

    #[test]
    fn gpu_matches_cpu_in_floats() {
        same_on_gpu_and_cpu(|v| ImageMut::F32(v), SMALL, 150);
        same_on_gpu_and_cpu(|v| ImageMut::F32(v), LARGE, 30);
    }

    /// Growing doubles seams' cells and keeps every cell of the source, in order.
    #[test]
    fn gpu_grows_in_order() {
        let Some(mut effect) = gpu_effect() else {
            return;
        };
        let (width, height) = (40, 12);
        let input: Vec<Argb<u8>> = (0..width * height)
            .map(|i| {
                let v = (i % width * 6) as u8;
                Argb {
                    alpha: 255,
                    red: v,
                    green: v,
                    blue: v,
                }
            })
            .collect();
        // Stretched to half, then carved back: every row still rises left to right.
        let values = [
            ("width", ParamValue::Float(50.0)),
            ("method", ParamValue::Int(1)),
            ("passes", ParamValue::Int(3)),
        ];
        let out = render_pixels(&mut effect, false, width, &input, &values, |v| {
            ImageMut::U8(v)
        });
        drew_on_gpu(&effect, "grow");
        for row in out.chunks(width as usize) {
            assert!(row.is_sorted_by_key(|p| p.red), "{row:?}");
            assert!(row[0].red < 12 && row[39].red > 220, "{row:?}");
        }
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
