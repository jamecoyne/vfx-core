//! Runs the effect on one image, through ffmpeg, and says how long it took:
//!
//! ```text
//! cargo run --release -p content-aware-scale --example still -- in.png out.png WIDTH% HEIGHT% [METHOD] [PASSES] [skin|-] [DETAIL] [cpu]
//! ```
//!
//! METHOD is 0 to 3, as in the Method menu; DETAIL is 0 to 2, as in the Detail menu. It renders
//! as an export does, on the GPU where there is one unless the last argument is `cpu`, twice:
//! the second time is the one a sequence's frames take.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use content_aware_scale::ContentAwareScale;
use vfx_core::cpu::{Argb, FrameSource, History, Image, ImageMut, ViewMut};
use vfx_core::{Context, CpuEffect, FrameOut, ParamValue, ParamValues};

/// Frames as an export gets them: not live, so every pass runs and a render waits for the GPU.
struct Export<'a>(&'a mut History<u8>);

impl FrameSource for Export<'_> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        self.0.with_frame(index, f);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: still IN OUT WIDTH% HEIGHT% [METHOD] [PASSES] [skin|-] [DETAIL] [cpu]");
        std::process::exit(2);
    }
    let number = |i: usize, default: f32| args.get(i).map_or(default, |a| a.parse().unwrap());
    let mut params = ParamValues::new(ContentAwareScale::default().params());
    let values = [
        ("width", ParamValue::Float(number(2, 50.0))),
        ("height", ParamValue::Float(number(3, 100.0))),
        ("method", ParamValue::Int(number(4, 0.0) as i32)),
        ("passes", ParamValue::Int(number(5, 24.0) as i32)),
        (
            "protect_skin",
            ParamValue::Bool(args.get(6).is_some_and(|a| a == "skin")),
        ),
        ("detail", ParamValue::Int(number(7, 0.0) as i32)),
    ];
    for (name, value) in values {
        params.set(name, value).unwrap();
    }
    let mut effect = ContentAwareScale::default();
    effect.use_gpu &= args.get(8).is_none_or(|a| a != "cpu");

    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .args(["stream=width,height", "-of", "csv=p=0", &args[0]])
        .output()
        .expect("ffprobe");
    let size = String::from_utf8(probe.stdout).unwrap();
    let mut size = size.trim().split(',').map(|n| n.parse::<usize>().unwrap());
    let (width, height) = (size.next().unwrap(), size.next().unwrap());

    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-i", &args[0], "-frames:v", "1"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .expect("ffmpeg");
    let input: Vec<Argb<u8>> = (raw.stdout.as_chunks::<4>().0.iter())
        .map(|&[red, green, blue, alpha]| Argb {
            alpha,
            red,
            green,
            blue,
        })
        .collect();
    let (w, h) = (width as i32, height as i32);
    let mut history = History::<u8>::default();
    history.resize(w, h);
    history.push_slot(0, 0).copy_from_slice(&input);
    let mut out = vec![Argb::<u8>::default(); input.len()];
    for _ in 0..2 {
        let start = Instant::now();
        let pixels = ImageMut::U8(ViewMut::from_pixels(&mut out, w, h));
        effect
            .render(
                &mut Export(&mut history),
                1,
                vfx_core::FrameIn::Pixels,
                FrameOut::Pixels(pixels),
                &params,
                &Context::at(0.0),
            )
            .unwrap();
        let report = effect.report();
        eprintln!(
            "{width}x{height}: {:.0} ms, {}{}",
            start.elapsed().as_secs_f64() * 1e3,
            report.draw.unwrap_or_default(),
            report
                .gpu_fault
                .map_or_else(String::new, |why| format!(" ({why})")),
        );
    }

    let bytes: Vec<u8> = (out.iter())
        .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
        .collect();
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .args(["-s", &format!("{width}x{height}"), "-i", "-", &args[1]])
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg");
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    child.wait().unwrap();
}
