//! With grid waits off, a live render from a frame texture analyses an earlier frame's grid.
//! Vision finds faces in it.
#![cfg(target_os = "macos")]

mod motion_only;
#[expect(dead_code, reason = "the drifting clip is for the contract tests")]
mod portrait;

use std::time::{Duration, Instant};

use segcam_motion::SegcamMotion;
use vfx_core::cpu::History;
use vfx_core::wgpu;
use vfx_core::{Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValue};

use portrait::{H, W};

#[test]
#[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
fn earlier_frame_finds_faces() {
    // SAFETY: this is the only test in its binary, and nothing reads the environment on
    // another thread before the effect reads the wait's settings.
    unsafe { std::env::set_var("SEGCAM_GRID_WAIT", "off") };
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
    for name in ["face", "eyes", "mouth"] {
        params.set(name, ParamValue::Bool(true)).expect("a toggle");
    }
    let portrait = portrait::portrait();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let input = Frame::new(&gpu, W as u32, H as u32, format);
    let output = Frame::new(&gpu, W as u32, H as u32, format);
    let mut history = History::<u8>::default();
    history.resize(W, H);
    let started = Instant::now();
    for f in 0.. {
        let before = effect.frames_before(&params, None);
        let pixels = portrait::frame(&portrait, W / 2 + f % 20, H / 2, None);
        history.push_slot(before, before).copy_from_slice(&pixels);
        let rgba: Vec<u8> = (pixels.iter())
            .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
            .collect();
        input.write(&gpu, &rgba);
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
        (effect.render(&mut history, count, frame_in, out, &params, &ctx)).expect("a render");
        assert!(
            effect.drew_into_texture(),
            "frame {f} left the texture path"
        );
        assert_eq!(effect.grid_waits().waits, 0, "a render waited for its grid");
        if effect.holds_faces() {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "no faces found in {f} frames"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
