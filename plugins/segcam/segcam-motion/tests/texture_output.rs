//! Compares a swarm drawn into a host's texture (`FrameOut::Texture`, as FFGL offers on
//! Windows) with the same swarm drawn on the GPU and read back. Every pixel must be the
//! same. This test lives in its own binary, because the host's device has to be shared
//! before segcam opens one. It's ignored except on macOS, where CI has a hardware adapter.

mod motion_only;

use std::sync::OnceLock;

use segcam_motion::{Argb, SegcamMotion, View};
use vfx_core::cpu::{FrameSource, Image, ImageMut, ViewMut};
use vfx_core::wgpu;
use vfx_core::{
    Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValue, ParamValues,
};

const W: i32 = 320;
const H: i32 = 180;

type Pixels = Vec<Argb<u8>>;

/// The device a host shares, shared before anything opens segcam's; `None` without a
/// hardware adapter.
fn shared() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let gpu = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).ok()?;
        let hardware = gpu.device.adapter_info().device_type != wgpu::DeviceType::Cpu;
        hardware.then(|| {
            gpu.share();
            gpu
        })
    })
    .as_ref()
}

/// A square crossing a gradient, a little further each frame, all three channels apart so a
/// channel out of place shows.
fn clip(count: i32) -> Vec<Pixels> {
    (0..count)
        .map(|f| {
            let x0 = 10 + f * 7;
            (0..W * H)
                .map(|i| {
                    let (x, y) = (i % W, i / W);
                    let inside = (x0..x0 + 30).contains(&x) && (60..100).contains(&y);
                    let (red, green, blue) = match inside {
                        true => (230, 120, 30),
                        false => (40 + (x % 50) as u8, 90, 150 - (y % 40) as u8),
                    };
                    Argb {
                        alpha: 255,
                        red,
                        green,
                        blue,
                    }
                })
                .collect()
        })
        .collect()
}

struct Frames<'a>(&'a [Pixels]);

impl FrameSource for Frames<'_> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        f(self
            .0
            .get(index)
            .map(|p| Image::U8(View::from_pixels(p, W, H))))
    }
}

fn values(pairs: &[(&str, ParamValue)]) -> ParamValues {
    let mut values = motion_only::motion_only(SegcamMotion::default().params());
    for &(name, value) in pairs {
        values.set(name, value).expect(name);
    }
    values
}

/// RGBA f32 rows, as read back from the frame, in 8-bit ARGB.
fn argb(bytes: &[u8]) -> Pixels {
    let level = |c: [u8; 4]| (f32::from_le_bytes(c) * 255.0).round() as u8;
    let (pixels, _) = bytes.as_chunks::<16>();
    pixels
        .iter()
        .map(|p| {
            let ([r, g, b, a], _) = p.as_chunks::<4>() else {
                unreachable!("16 bytes are 4 channels")
            };
            Argb {
                red: level(*r),
                green: level(*g),
                blue: level(*b),
                alpha: level(*a),
            }
        })
        .collect()
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn kept_texture_render_matches_fresh() {
    let gpu = shared().expect("a hardware GPU adapter");
    // segcam keeps its context on a host's device while an instance lives; this one
    // spans the test, as a host's layer would.
    let _layer = SegcamMotion::default();
    segcam_motion::gpu::status().expect("segcam draws on the shared device");
    let params = values(&[
        ("output", ParamValue::Int(3)),
        ("background", ParamValue::Int(4)),
        ("trail", ParamValue::Int(12)),
        ("max_tiles", ParamValue::Int(30)),
    ]);
    let clip = vfx_host::contract::Clip {
        width: W,
        height: H,
        frames: clip(16),
        frame_rate: None,
    };
    let make = || vfx_core::Processor::Cpu(Box::new(SegcamMotion::default()));
    let format = wgpu::TextureFormat::Rgba8Unorm;
    vfx_host::contract::check_texture(make, &clip, &params, gpu, format).unwrap();
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn swarm_in_host_frame_matches_readback() {
    let gpu = shared().expect("a hardware GPU adapter");
    // segcam keeps its context on a host's device while an instance lives; this one
    // spans the test, as a host's layer would.
    let _layer = SegcamMotion::default();
    segcam_motion::gpu::status().expect("segcam draws on the shared device");
    let frames = clip(24);
    let swarm = [
        ("output", ParamValue::Int(3)),
        ("background", ParamValue::Int(4)),
        ("trail", ParamValue::Int(12)),
        ("max_tiles", ParamValue::Int(30)),
    ];
    let source_live = [
        ("swarm_background", ParamValue::Int(1)),
        ("live_windows", ParamValue::Bool(true)),
    ];
    let black_mirror = [
        ("swarm_background", ParamValue::Int(2)),
        ("mirror", ParamValue::Bool(true)),
    ];
    let sets = [
        ("swarm", values(&swarm)),
        ("source live", values(&[&swarm[..], &source_live].concat())),
        (
            "black mirror",
            values(&[&swarm[..], &black_mirror].concat()),
        ),
    ];
    let target = Frame::new(gpu, W as u32, H as u32, wgpu::TextureFormat::Rgba32Float);
    for (name, params) in &sets {
        let mut read_back = SegcamMotion::default();
        let mut drawn_into = SegcamMotion::default();
        let needed = read_back.frames_before(params, None);
        let mut want = vec![Argb::default(); (W * H) as usize];
        for n in 0..frames.len() {
            let first = n.saturating_sub(needed);
            let count = n - first + 1;
            let ctx = Context {
                frame: n as i64,
                ..Context::at(0.0)
            };
            let view = ViewMut::from_pixels(&mut want, W, H);
            let source = &mut Frames(&frames[first..=n]);
            read_back
                .render(
                    source,
                    count,
                    FrameIn::Pixels,
                    FrameOut::Pixels(ImageMut::U8(view)),
                    params,
                    &ctx,
                )
                .unwrap();
            let source = &mut Frames(&frames[first..=n]);
            let out = FrameOut::Texture(GpuFrame {
                gpu,
                frame: &target,
            });
            let rendered = drawn_into.render(source, count, FrameIn::Pixels, out, params, &ctx);
            rendered.expect("a render into the host's texture");
            let drew = drawn_into.drew_into_texture();
            assert!(drew, "{name}: frame {n} wasn't drawn into the texture");
            assert!(argb(&target.read(gpu)) == want, "{name}: frame {n}");
        }
        // Over the transparent backdrop the windows are what's opaque.
        assert!(
            *name != "swarm" || want.iter().any(|p| p.alpha == 255),
            "{name}: no windows drawn"
        );
    }
}
