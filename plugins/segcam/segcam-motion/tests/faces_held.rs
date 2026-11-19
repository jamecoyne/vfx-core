//! A held frame rendered from a frame texture takes the face answer that comes back after its
//! first render, as the pixel path does. Faces read the texture only on a hardware adapter,
//! outside macOS.
#![cfg(not(any(target_arch = "wasm32", target_os = "macos")))]

mod motion_only;

use std::time::{Duration, Instant};

use segcam_motion::{Argb, SegcamMotion};
use vfx_core::cpu::History;
use vfx_core::wgpu;
use vfx_core::{Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValue};

const W: i32 = 160;
const H: i32 = 90;

/// A bright bar over a flat background, 5 pixels further right each frame.
fn bar(f: i32) -> Vec<Argb<u8>> {
    (0..W * H)
        .map(|i| {
            let inside = (8 + f * 5..28 + f * 5).contains(&(i % W));
            Argb {
                alpha: 255,
                red: if inside { 230 } else { 50 },
                green: 102,
                blue: 153,
            }
        })
        .collect()
}

fn rgba(pixels: &[Argb<u8>]) -> Vec<u8> {
    (pixels.iter())
        .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
        .collect()
}

#[test]
#[ignore = "needs a hardware GPU adapter"]
fn held_frame_takes_late_answer() {
    let gpu =
        vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("a GPU device");
    assert_ne!(gpu.device.adapter_info().device_type, wgpu::DeviceType::Cpu);
    gpu.share();
    let _unshare = std::mem::DropGuard::new((), |()| Gpu::unshare());
    let mut effect = SegcamMotion::default();
    segcam_motion::gpu::status().expect("segcam draws on the shared device");
    segcam_motion::faces::start();
    segcam_motion::faces::wait();
    let mut params = motion_only::motion_only(effect.params());
    params.set("output", ParamValue::Int(0)).expect("output");
    for name in ["eyes", "mouth"] {
        params.set(name, ParamValue::Bool(true)).expect("a toggle");
    }
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let input = Frame::new(&gpu, W as u32, H as u32, format);
    let output = Frame::new(&gpu, W as u32, H as u32, format);
    let mut history = History::<u8>::default();
    history.resize(W, H);
    // A new frame goes into the history; a held one renders the last frame again.
    let mut render = |effect: &mut SegcamMotion, f: i32, new_frame: bool| {
        if new_frame {
            let before = effect.frames_before(&params, None);
            let pixels = bar(f);
            history.push_slot(before, before).copy_from_slice(&pixels);
            input.write(&gpu, &rgba(&pixels));
        }
        let ctx = Context {
            frame: history.frame_number(),
            ..Context::at(f64::from(f) / 60.0)
        };
        let count = history.len();
        let frame_in = FrameIn::Texture(GpuFrame {
            gpu: &gpu,
            frame: &input,
        });
        let out = FrameOut::Texture(GpuFrame {
            gpu: &gpu,
            frame: &output,
        });
        effect
            .render(&mut history, count, frame_in, out, &params, &ctx)
            .expect("a render");
    };
    // An even frame looks for its own faces.
    let held = 8;
    for f in 0..=held {
        render(&mut effect, f, true);
    }
    assert!(
        effect.report().incomplete,
        "the held frame did not wait for its faces"
    );
    let started = Instant::now();
    while effect.report().incomplete {
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the held frame never took its face answer"
        );
        std::thread::sleep(Duration::from_millis(5));
        render(&mut effect, held, false);
    }
}
