//! The effect's render path without After Effects: raw ARGB frames in on stdin, rendered
//! frames out on stdout, through exactly the code the effect runs. Pipe it between two
//! ffmpegs to see what the effect will do to a clip:
//!
//! ```text
//! ffmpeg -i in.mov -f rawvideo -pix_fmt argb - |
//!   segcam-motion 1920 1080 --mode swarm |
//!   ffmpeg -f rawvideo -pix_fmt argb -s 1920x1080 -r 30 -i - -pix_fmt yuv420p out.mp4
//! ```
//!
//! Options and defaults match segcam's own `segcam-motion`, so the two can be compared.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read, Write};

use segcam_motion::pixel::Depth;
use segcam_motion::{
    AnalysisStep, Argb, DetectionMode, IncrementalRenderer, OutputMode, RenderSettings,
    SwarmBackground, View, ViewMut,
};
use vfx_core::cpu::{FrameSource, Image};

const USAGE: &str = "usage: segcam-motion WIDTH HEIGHT [options] < argb-frames > argb-frames
  --mode overlay|matte|boxmatte|swarm   (overlay)
  --sensitivity 0..100                  (86.4)
  --adaptation percent                  (6)
  --background analyses                 (64)
  --min-size percent                    (0.25)
  --max-segments n                      (16)
  --grid columns                        (192)
  --trail frames  --max-tiles n         (60, 100)
  --preset 1.1                          (segcam 1.1's look; later options change it)
  --fps rate                            (the clip's; sets how often it analyses)
  --detect motion|threshold|faces       (motion)
  --face  --eyes  --mouth  --body       (off; segcam-face's models)
  --level 0..255  --auto-level  --invert   (170; threshold)
  --swarm-background transparent|source|black (transparent)
  --live-windows                       (swarm windows show the current frame)
  --swarm-overlay                      (overlay's boxes and labels over the swarm)
  --mirror  --no-boxes  --no-labels
  --float                              (render in float, still raw 8-bit I/O)
  --straight-alpha                     (input and output use straight alpha)
  --hidden-color                       (with it, weigh colour under transparent pixels)
or: segcam-motion --cases, for test harnesses: runs a case for each line of stdin, tab
separated: INPUT OUTPUT WIDTH HEIGHT [options]. Prints `case done CODE` after each.";

/// The last few frames, oldest first: ffmpeg's argb is `Argb<u8>` byte for byte.
struct Ring<C> {
    frames: VecDeque<Vec<Argb<C>>>,
    width: i32,
    height: i32,
    /// Frames only join at the end, so earlier ones never change.
    fixed: bool,
}

impl<C: Depth> FrameSource for Ring<C> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        f(self
            .frames
            .get(index)
            .map(|p| C::image(View::from_pixels(p, self.width, self.height))));
    }

    fn fixed(&self) -> bool {
        self.fixed
    }
}

fn parse(args: &[String]) -> Option<(i32, i32, RenderSettings)> {
    let width: i32 = args.first()?.parse().ok().filter(|&w| w > 0)?;
    let height: i32 = args.get(1)?.parse().ok().filter(|&h| h > 0)?;
    let mut s = RenderSettings::default();
    let mut rest = args[2..].iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().map(String::as_str);
        match arg.as_str() {
            "--mode" => {
                s.mode = match value()? {
                    "overlay" => OutputMode::Overlay,
                    "matte" => OutputMode::Matte,
                    "boxmatte" => OutputMode::BoxMatte,
                    "swarm" => OutputMode::Swarm,
                    _ => return None,
                }
            }
            "--detect" => {
                s.detection_mode = match value()? {
                    "motion" => DetectionMode::Motion,
                    "threshold" => DetectionMode::Threshold,
                    "faces" => DetectionMode::FacesOnly,
                    _ => return None,
                }
            }
            "--level" => s.threshold.level = value()?.parse().ok()?,
            "--auto-level" => s.threshold.auto = true,
            "--invert" => s.threshold.invert = true,
            "--face" => s.faces.face = true,
            "--eyes" => s.faces.eyes = true,
            "--mouth" => s.faces.mouth = true,
            "--body" => s.faces.body = true,
            "--swarm-background" => {
                s.swarm_background = match value()? {
                    "transparent" => SwarmBackground::Transparent,
                    "source" => SwarmBackground::Source,
                    "black" => SwarmBackground::Black,
                    _ => return None,
                }
            }
            "--sensitivity" => s.motion.sensitivity = value()?.parse::<f64>().ok()? / 100.0,
            "--adaptation" => s.motion.adaptation = (value()?.parse::<f64>().ok()? / 100.0) as f32,
            "--background" => s.background_frames = value()?.parse().ok()?,
            "--min-size" => s.motion.min_area_fraction = value()?.parse::<f64>().ok()? / 100.0,
            "--max-segments" => s.motion.max_segments = value()?.parse().ok()?,
            "--grid" => s.grid_width = value()?.parse().ok()?,
            "--trail" => s.trail_frames = value()?.parse().ok()?,
            "--preset" => {
                s = match value()? {
                    "1.1" => RenderSettings {
                        analysis_step: s.analysis_step,
                        ..RenderSettings::segcam_1_1_preset(None)
                    },
                    _ => return None,
                }
            }
            "--fps" => s.analysis_step = AnalysisStep::for_frame_rate(Some(value()?.parse().ok()?)),
            "--max-tiles" => s.max_tiles = value()?.parse().ok()?,
            "--straight-alpha" => s.straight_alpha = true,
            "--hidden-color" => s.hidden_color = true,
            "--mirror" => s.mirror = true,
            "--live-windows" => s.live_windows = true,
            "--swarm-overlay" => s.swarm_overlay = true,
            "--no-boxes" => s.boxes = false,
            "--no-labels" => s.labels = false,
            _ => return None,
        }
    }
    Some((width, height, s))
}

fn main() {
    vfx_core::background::exit(command())
}

/// Runs the command line and returns its exit code.
fn command() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--cases"] {
        return cases();
    }
    render(args, io::stdin().lock(), io::stdout().lock())
}

/// Runs the cases stdin names in this one process, so they share its GPU device.
fn cases() -> i32 {
    for line in io::stdin().lines() {
        let Ok(line) = line else { return 1 };
        let fields: Vec<String> = line.split('\t').map(str::to_owned).collect();
        let [input, output, args @ ..] = &fields[..] else {
            eprintln!("{USAGE}");
            return 2;
        };
        let code = match (File::open(input), File::create(output)) {
            (Ok(input), Ok(output)) => render(args.to_vec(), input, output),
            (Err(e), _) => {
                eprintln!("segcam-motion: {input}: {e}");
                1
            }
            (_, Err(e)) => {
                eprintln!("segcam-motion: {output}: {e}");
                1
            }
        };
        println!("case done {code}");
    }
    0
}

/// Renders `input` into `output` with the options in `args`, and returns the exit code.
fn render(mut args: Vec<String>, input: impl Read, output: impl Write) -> i32 {
    let float = args.iter().any(|a| a == "--float");
    args.retain(|a| a != "--float");
    let Some((width, height, settings)) = parse(&args) else {
        eprintln!("{USAGE}");
        return 2;
    };

    // Every render fails until segcam's device is open, so the CLI waits for it before the
    // first frame.
    if let Err(why) = segcam_motion::gpu::status() {
        eprintln!("segcam-motion: no GPU: {why}");
        return 1;
    }
    let state = IncrementalRenderer::default();
    if float {
        run::<f32>((width, height), settings, state, input, output)
    } else {
        run::<u8>((width, height), settings, state, input, output)
    }
}

fn run<C: Depth>(
    (width, height): (i32, i32),
    settings: RenderSettings,
    mut state: IncrementalRenderer,
    mut input: impl Read,
    mut output: impl Write,
) -> i32 {
    let pixels = width as usize * height as usize;
    let keep = segcam_motion::previous_frames_needed(&settings) as usize + 1;
    let mut ring = Ring {
        frames: VecDeque::new(),
        width,
        height,
        fixed: true,
    };
    let mut out = vec![Argb::<C>::default(); pixels];
    let mut bytes = vec![0u8; pixels * 4];
    let mut frame = 0i64;
    let (mut on_gpu, mut adapter) = (0u64, String::new());
    let levels: [C; 256] = std::array::from_fn(|b| C::from_unit(b as f32 / 255.0));

    while input.read_exact(&mut bytes).is_ok() {
        let argb = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[alpha, red, green, blue]| Argb {
                alpha: levels[usize::from(alpha)],
                red: levels[usize::from(red)],
                green: levels[usize::from(green)],
                blue: levels[usize::from(blue)],
            })
            .collect();
        ring.frames.push_back(argb);
        if ring.frames.len() > keep {
            ring.frames.pop_front();
        }

        let count = ring.frames.len();
        let mut view = ViewMut::from_pixels(&mut out, width, height);
        let rendered = state.render_frame(&settings, &mut ring, count, frame, &mut view);
        if let Err(e) = rendered {
            eprintln!("segcam-motion: frame {frame}: {e}");
            return 1;
        }

        if state.last_draw_on_gpu() {
            on_gpu += 1;
            if let Some(drawer) = state.drawer() {
                let info = drawer.adapter();
                adapter = format!("{}, {}", info.name, info.backend);
            }
        }

        for (dst, p) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&out) {
            *dst = [p.alpha, p.red, p.green, p.blue]
                .map(|c| (c.to_unit().clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        if output.write_all(&bytes).is_err() {
            return 1;
        }
        frame += 1;
    }
    // `cargo vfx bench` reads the path from here.
    let adapter = if on_gpu > 0 {
        format!(" ({adapter})")
    } else {
        String::new()
    };
    eprintln!("segcam-motion: {frame} frames, kept, {on_gpu} on the GPU{adapter}");
    0
}
