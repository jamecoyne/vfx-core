//! Compares every output with stored references, within the [`Bound`] of each mode and
//! depth. Setting `WGPU_ADAPTER_NAME="Microsoft Basic Render Driver"` runs it on WARP,
//! as CI does.

use segcam_motion::pixel::Depth;
use segcam_motion::{
    AnalysisStep, Argb, Channel, DetectionMode, IncrementalRenderer, OutputMode, RenderSettings,
    SwarmBackground, ThresholdSettings, View, ViewMut,
};
use vfx_core::cpu::{FrameSource, Image};

/// How far one frame may be from another of the same depth.
struct Bound {
    /// The most levels any channel is off by.
    levels: f32,
    /// The most pixels in 10,000 off by over half a level.
    over_half_in_10_000: usize,
    /// The most pixels in 10,000 off by over one level.
    over_one_in_10_000: usize,
}

impl Bound {
    const EXACT: Self = Self {
        levels: 0.0,
        over_half_in_10_000: 0,
        over_one_in_10_000: 0,
    };

    const ONE_LEVEL: Self = Self {
        levels: 1.0,
        over_half_in_10_000: 1,
        over_one_in_10_000: 0,
    };

    /// How far any supported adapter's 8 bit draw may be from the stored reference, which
    /// was drawn on WARP. Adapters round to 8 bits at different points, so where windows
    /// and their shadows stack they drift apart.
    const REFERENCE_AT_8_BITS: Self = Self {
        levels: 8.0,
        over_half_in_10_000: 300,
        over_one_in_10_000: 30,
    };

    /// The bound for an adapter's draw of `mode` at depth `C` against the stored reference.
    /// Overlay copies the frame and fills rects, which every adapter does exactly.
    fn of_reference<C>(mode: OutputMode) -> Self {
        match (mode, size_of::<C>()) {
            (OutputMode::Overlay, _) => Self::EXACT,
            (OutputMode::Swarm, 1) => Self::REFERENCE_AT_8_BITS,
            _ => Self::ONE_LEVEL,
        }
    }

    /// `in_10_000` of a frame of `pixels`, and at least 4 where any are allowed.
    fn cap(in_10_000: usize, pixels: usize) -> usize {
        match in_10_000 {
            0 => 0,
            n => (pixels * n / 10_000).max(4),
        }
    }
}

struct Frames<'a, C> {
    frames: &'a [Vec<Argb<C>>],
    width: i32,
    height: i32,
}

impl<C: Depth> FrameSource for Frames<'_, C> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let frame = &self.frames[index];
        f(Some(C::image(View::from_pixels(
            frame,
            self.width,
            self.height,
        ))));
    }
}

/// A textured gradient with two squares crossing it and a patch that flashes bright.
fn clip<C: Channel>(w: i32, h: i32, count: i32) -> Vec<Vec<Argb<C>>> {
    let unit = |v: f32| C::from_unit(v);
    (0..count)
        .map(|f| {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let mut c = [
                        0.2 + 0.3 * x as f32 / w as f32,
                        0.25 + 0.2 * y as f32 / h as f32,
                        0.3 + 0.05 * ((x * 7 + y * 3) % 11) as f32 / 11.0,
                    ];
                    let near = |sx: i32, sy: i32, size: i32| {
                        x >= sx && x < sx + size && y >= sy && y < sy + size
                    };
                    if near(w / 20 + f * w / 40, h / 3, w / 8) {
                        c = [0.95, 0.9 - 0.4 * (x % 5) as f32 / 5.0, 0.2];
                    }
                    if near(w * 3 / 4 - f * w / 60, h / 2, w / 10) {
                        c = [0.1, 0.4, 0.9 * (y % 7) as f32 / 7.0 + 0.1];
                    }
                    if f % 6 < 3 && near(w / 2, h / 8, w / 12) {
                        c = [1.0, 1.0, 1.0];
                    }
                    pixels.push(Argb {
                        alpha: unit(1.0),
                        red: unit(c[0]),
                        green: unit(c[1]),
                        blue: unit(c[2]),
                    });
                }
            }
            pixels
        })
        .collect()
}

/// The clip's frames at 60 % alpha, straight or premultiplied as `s` says the host's are.
fn translucent<C: Channel>(frames: &mut [Vec<Argb<C>>], s: &RenderSettings) {
    for p in frames.iter_mut().flatten() {
        let colour = if s.straight_alpha { 1.0 } else { 0.6 };
        let scale = |c: C| C::from_unit(c.to_unit() * colour);
        *p = Argb {
            alpha: C::from_unit(p.alpha.to_unit() * 0.6),
            red: scale(p.red),
            green: scale(p.green),
            blue: scale(p.blue),
        };
    }
}

/// The cases drawn from [`translucent`] frames.
const TRANSLUCENT_CASES: [&str; 4] = [
    "overlay mirror straight translucent",
    "motion matte translucent",
    "motion matte mirror straight translucent",
    "box matte threshold mirror straight translucent",
];

fn cases() -> Vec<(&'static str, RenderSettings)> {
    let swarm = RenderSettings {
        mode: OutputMode::Swarm,
        background_frames: 4,
        trail_frames: 12,
        max_tiles: 30,
        ..RenderSettings::default()
    };
    let overlay = RenderSettings {
        mode: OutputMode::Overlay,
        background_frames: 4,
        ..RenderSettings::default()
    };
    let matte = RenderSettings {
        mode: OutputMode::Matte,
        ..overlay
    };
    let box_matte = RenderSettings {
        mode: OutputMode::BoxMatte,
        ..overlay
    };
    let threshold = DetectionMode::Threshold;
    // At this level the clip's striped square passes whole, so it becomes a blob; at the
    // default level each stripe is under the minimum size.
    let whole_square = ThresholdSettings {
        level: 140,
        ..ThresholdSettings::default()
    };
    vec![
        ("overlay", overlay),
        (
            "overlay mirror straight translucent",
            RenderSettings {
                mirror: true,
                straight_alpha: true,
                ..overlay
            },
        ),
        (
            "overlay threshold labels only",
            RenderSettings {
                detection_mode: threshold,
                threshold: whole_square,
                boxes: false,
                ..overlay
            },
        ),
        (
            "faces only overlay",
            RenderSettings {
                detection_mode: DetectionMode::FacesOnly,
                ..overlay
            },
        ),
        ("motion matte", matte),
        ("motion matte translucent", matte),
        (
            "motion matte mirror straight translucent",
            RenderSettings {
                mirror: true,
                straight_alpha: true,
                ..matte
            },
        ),
        (
            "threshold motion matte",
            RenderSettings {
                detection_mode: threshold,
                ..matte
            },
        ),
        ("box matte", box_matte),
        (
            "box matte threshold mirror straight translucent",
            RenderSettings {
                detection_mode: threshold,
                threshold: whole_square,
                mirror: true,
                straight_alpha: true,
                ..box_matte
            },
        ),
        ("swarm", swarm),
        (
            "swarm black mirror",
            RenderSettings {
                swarm_background: SwarmBackground::Black,
                mirror: true,
                ..swarm
            },
        ),
        (
            "swarm source live straight",
            RenderSettings {
                swarm_background: SwarmBackground::Source,
                live_windows: true,
                straight_alpha: true,
                ..swarm
            },
        ),
        (
            "threshold swarm straight",
            RenderSettings {
                detection_mode: threshold,
                straight_alpha: true,
                ..swarm
            },
        ),
        (
            "threshold swarm source mirror",
            RenderSettings {
                detection_mode: threshold,
                swarm_background: SwarmBackground::Source,
                mirror: true,
                ..swarm
            },
        ),
        (
            "swarm every 2nd",
            RenderSettings {
                analysis_step: AnalysisStep {
                    every: 2,
                    ..AnalysisStep::EVERY_FRAME
                },
                ..swarm
            },
        ),
    ]
}

/// Blocks until segcam's device has opened. The device opens in the background, and renders
/// before that fail.
fn wait_for_device() {
    segcam_motion::gpu::status().expect("a GPU adapter");
}

/// Renders frame `n` of `frames` into `out`, with the earlier frames `s` needs.
fn render<C: Depth>(
    renderer: &mut IncrementalRenderer,
    s: &RenderSettings,
    frames: &[Vec<Argb<C>>],
    n: usize,
    (w, h): (i32, i32),
    out: &mut [Argb<C>],
) {
    let window_start = n.saturating_sub(segcam_motion::previous_frames_needed(s) as usize);
    let mut source = Frames {
        frames: &frames[window_start..=n],
        width: w,
        height: h,
    };
    let count = n - window_start + 1;
    let out = &mut ViewMut::from_pixels(out, w, h);
    renderer
        .render_frame(s, &mut source, count, n as i64, out)
        .unwrap();
}

/// How far apart two frames were. It holds the most levels a channel was off by, and how
/// many pixels were off by over half a level and by over one.
struct Difference {
    levels: f32,
    over_half: usize,
    over_one: usize,
}

/// Checks `actual` against `expected` within `bound`, in frames `w` wide.
fn assert_within_bound<C: Channel>(
    what: &str,
    bound: &Bound,
    expected: &[Argb<C>],
    actual: &[Argb<C>],
    w: i32,
) -> Difference {
    assert_eq!(expected.len(), actual.len(), "{what}: pixel counts");
    let (mut levels, mut over_half, mut over_one) = (0.0, 0, 0);
    for (i, (p, q)) in expected.iter().zip(actual).enumerate() {
        let pairs = [
            (p.alpha, q.alpha),
            (p.red, q.red),
            (p.green, q.green),
            (p.blue, q.blue),
        ];
        let (x, y) = (i as i32 % w, i as i32 / w);
        let numbers = pairs
            .iter()
            .all(|(a, b)| !a.to_unit().is_nan() && !b.to_unit().is_nan());
        assert!(numbers, "{what} ({x}, {y}): NaN in {p:?} {q:?}");
        let d = pairs
            .iter()
            .map(|(a, b)| (a.to_unit() - b.to_unit()).abs() * 255.0)
            .fold(0.0, f32::max);
        assert!(d <= bound.levels + 0.001, "{what} ({x}, {y}): {p:?} {q:?}");
        levels = f32::max(levels, d);
        over_half += usize::from(d > 0.5);
        over_one += usize::from(d > 1.001);
    }
    let most = Bound::cap(bound.over_half_in_10_000, expected.len());
    assert!(
        over_half <= most,
        "{what}: {over_half} pixels off by over half a level, at most {most}"
    );
    let most = Bound::cap(bound.over_one_in_10_000, expected.len());
    assert!(
        over_one <= most,
        "{what}: {over_one} pixels off by over a level, at most {most}"
    );
    Difference {
        levels,
        over_half,
        over_one,
    }
}

/// Compares the clip's last frame in each case, drawn on WARP and stored in
/// `tests/references`, with a draw on the adapter segcam picks.
mod references {
    use std::io::{Cursor, Read, Write};
    use std::path::{Path, PathBuf};

    use flate2::read::GzDecoder;
    use flate2::write::GzEncoder;

    use super::*;

    const SIZES: [(i32, i32); 2] = [(320, 180), (640, 360)];

    /// The cases that are also stored as float, the depth Resolve hands plugins, at the
    /// first size. Together they draw every option of [`cases`] except the black background.
    const FLOAT_CASES: [&str; 7] = [
        "swarm source live straight",
        "threshold swarm source mirror",
        "swarm every 2nd",
        "overlay mirror straight translucent",
        "motion matte translucent",
        "motion matte mirror straight translucent",
        "box matte threshold mirror straight translucent",
    ];

    /// A depth the references store, and the file format it uses. 8 bit is stored as an
    /// RGBA PNG, and float as the RGBA values in little endian, gzipped.
    trait Stored: Depth {
        const DIR: &str;
        const EXTENSION: &str;
        fn encode(pixels: &[Argb<Self>], width: u32, height: u32) -> Vec<u8>;
        /// Returns the pixels of `file`. It panics unless the file holds `width` by `height`
        /// of them.
        fn decode(file: &[u8], width: u32, height: u32) -> Vec<Argb<Self>>;
    }

    impl Stored for u8 {
        const DIR: &str = "u8";
        const EXTENSION: &str = "png";
        fn encode(pixels: &[Argb<u8>], width: u32, height: u32) -> Vec<u8> {
            let samples: Vec<u8> = pixels.iter().flat_map(rgba).collect();
            let mut file = Vec::new();
            let mut encoder = png::Encoder::new(&mut file, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_compression(png::Compression::High);
            let mut writer = encoder.write_header().expect("a PNG header");
            writer.write_image_data(&samples).expect("PNG rows");
            writer.finish().expect("a whole PNG");
            file
        }
        fn decode(file: &[u8], width: u32, height: u32) -> Vec<Argb<u8>> {
            let mut reader = png::Decoder::new(Cursor::new(file))
                .read_info()
                .expect("a PNG");
            let mut samples = vec![0; reader.output_buffer_size().expect("a PNG that fits")];
            let frame = reader.next_frame(&mut samples).expect("PNG rows");
            assert_eq!(
                (frame.width, frame.height, frame.color_type, frame.bit_depth),
                (width, height, png::ColorType::Rgba, png::BitDepth::Eight)
            );
            samples.as_chunks().0.iter().map(argb).collect()
        }
    }

    impl Stored for f32 {
        const DIR: &str = "f32";
        const EXTENSION: &str = "f32.gz";
        fn encode(pixels: &[Argb<f32>], _width: u32, _height: u32) -> Vec<u8> {
            let bytes: Vec<u8> = pixels
                .iter()
                .flat_map(rgba)
                .flat_map(f32::to_le_bytes)
                .collect();
            let mut file = GzEncoder::new(Vec::new(), flate2::Compression::best());
            file.write_all(&bytes).expect("gzip in memory");
            file.finish().expect("gzip in memory")
        }
        fn decode(file: &[u8], width: u32, height: u32) -> Vec<Argb<f32>> {
            let mut bytes = Vec::new();
            GzDecoder::new(file)
                .read_to_end(&mut bytes)
                .expect("a gzip file");
            let length = (width * height * 16) as usize;
            assert_eq!(bytes.len(), length, "bytes of {width}x{height} RGBA f32");
            let values: Vec<f32> = bytes
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            values.as_chunks().0.iter().map(argb).collect()
        }
    }

    fn rgba<C: Channel>(p: &Argb<C>) -> [C; 4] {
        [p.red, p.green, p.blue, p.alpha]
    }

    fn argb<C: Channel>(&[red, green, blue, alpha]: &[C; 4]) -> Argb<C> {
        Argb {
            alpha,
            red,
            green,
            blue,
        }
    }

    fn reference_path<C: Stored>(name: &str, (w, h): (i32, i32)) -> PathBuf {
        let file = format!("{}-{w}x{h}.{}", name.replace(' ', "-"), C::EXTENSION);
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("references")
            .join(C::DIR)
            .join(file)
    }

    /// The cases of Overlay and the mattes that find nothing to mark, on purpose.
    const UNMARKED_CASES: [&str; 1] = ["faces only overlay"];

    /// Renders the clip of case `name` at `size` and returns its last frame and the adapter
    /// that drew it. It panics if an Overlay or matte case left the frame as it came in, or
    /// cut all of it away.
    fn last_frame<C: Depth>(
        name: &str,
        s: &RenderSettings,
        size: (i32, i32),
    ) -> (Vec<Argb<C>>, wgpu::AdapterInfo) {
        let mut frames = clip::<C>(size.0, size.1, 24);
        if TRANSLUCENT_CASES.contains(&name) {
            translucent(&mut frames, s);
        }
        let mut renderer = IncrementalRenderer::default();
        let mut out = vec![Argb::<C>::default(); (size.0 * size.1) as usize];
        for n in 0..frames.len() {
            render(&mut renderer, s, &frames, n, size, &mut out);
        }
        assert!(renderer.last_draw_on_gpu(), "the last frame left the GPU");
        if s.mode != OutputMode::Swarm && !UNMARKED_CASES.contains(&name) {
            let plain = frames.last().expect("frames");
            assert!(out != *plain, "{name}: nothing was marked");
            let cut_away = out.iter().all(|p| *p == Argb::default());
            assert!(!cut_away, "{name}: nothing was kept");
        }
        let adapter = renderer.drawer().expect("a drawer").adapter().clone();
        (out, adapter)
    }

    /// Compares each of `cases` at each of `sizes` and depth `C` with its stored file,
    /// within [`Bound::of_reference`], and prints the margins. With `store`, it instead
    /// rewrites each file. Only WARP may do that.
    fn check<C: Stored>(store: bool, cases: &[(&str, RenderSettings)], sizes: &[(i32, i32)]) {
        for &size in sizes {
            for (name, s) in cases {
                let path = reference_path::<C>(name, size);
                let (drawn, adapter) = last_frame::<C>(name, s, size);
                let what = format!("{} on {}", path.display(), adapter.name);
                if store {
                    assert_eq!(adapter.device_type, wgpu::DeviceType::Cpu, "{what}");
                    let file = C::encode(&drawn, size.0 as u32, size.1 as u32);
                    std::fs::create_dir_all(path.parent().expect("a folder")).expect("the folder");
                    std::fs::write(&path, file).unwrap_or_else(|e| panic!("{what}: {e}"));
                } else {
                    let file = std::fs::read(&path).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let expected = C::decode(&file, size.0 as u32, size.1 as u32);
                    let bound = Bound::of_reference::<C>(s.mode);
                    let d = assert_within_bound(&what, &bound, &expected, &drawn, size.0);
                    let pixels = expected.len();
                    // These margins are for measuring a new adapter. `--nocapture` shows them.
                    println!(
                        "{what}: {:.3} of {} levels, {} of {} pixels over half a level, {} of {} over one",
                        d.levels,
                        bound.levels,
                        d.over_half,
                        Bound::cap(bound.over_half_in_10_000, pixels),
                        d.over_one,
                        Bound::cap(bound.over_one_in_10_000, pixels),
                    );
                }
            }
        }
    }

    #[test]
    #[cfg_attr(
        not(target_os = "macos"),
        ignore = "needs a GPU adapter segcam draws on: hardware, or the software one WGPU_ADAPTER_NAME names"
    )]
    fn gpu_draws_match() {
        wait_for_device();
        let store = std::env::var_os("SEGCAM_STORE_REFERENCES").is_some();
        let cases = cases();
        check::<u8>(store, &cases, &SIZES);
        let float: Vec<_> = cases
            .into_iter()
            .filter(|(name, _)| FLOAT_CASES.contains(name))
            .collect();
        assert_eq!(float.len(), FLOAT_CASES.len(), "float cases");
        check::<f32>(store, &float, &SIZES[..1]);
    }
}
