//! Runs the effect on one image, through ffmpeg, and says how long it took:
//!
//! ```text
//! cargo run --release -p content-aware-scale --example still -- in.png out.png WIDTH% HEIGHT% [METHOD] [PASSES] [skin|-] [DETAIL]
//! ```
//!
//! METHOD is 0 to 3, as in the Method menu; DETAIL is the block size, 1, 2 or 4.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use content_aware_scale::{Carver, Picture, Settings};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: still IN OUT WIDTH% HEIGHT% [METHOD] [PASSES] [skin|-] [DETAIL]");
        std::process::exit(2);
    }
    let number = |i: usize, default: f32| args.get(i).map_or(default, |a| a.parse().unwrap());
    let settings = Settings {
        width: number(2, 50.0) / 100.0,
        height: number(3, 100.0) / 100.0,
        method: number(4, 0.0) as i32,
        carver: Carver {
            passes: number(5, 24.0) as usize,
            protect_skin: args.get(6).is_some_and(|a| a == "skin"),
            detail: number(7, 1.0) as usize,
        },
        live_passes: usize::MAX,
    };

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
    let mut frame = Picture::new(width, height);
    for (p, c) in frame.pixels.iter_mut().zip(raw.stdout.as_chunks::<4>().0) {
        let unit = |v: u8| f32::from(v) / 255.0;
        *p = [unit(c[3]), unit(c[0]), unit(c[1]), unit(c[2])];
    }

    let start = Instant::now();
    let out = settings.apply(&frame);
    eprintln!(
        "{width}x{height}: {:.0} ms",
        start.elapsed().as_secs_f64() * 1e3
    );

    let bytes: Vec<u8> = out
        .pixels
        .iter()
        .flat_map(|&[a, r, g, b]| [r, g, b, a].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8))
        .collect();
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .args([
            "-s",
            &format!("{}x{}", out.width, out.height),
            "-i",
            "-",
            &args[1],
        ])
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg");
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    child.wait().unwrap();
}
