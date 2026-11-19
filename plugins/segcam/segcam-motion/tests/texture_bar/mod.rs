//! Overlay rendered live from a frame texture on the host's shared device, over a bar that
//! moves each frame.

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
            let inside = (8 + (f * 5) % W..28 + (f * 5) % W).contains(&(i % W));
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

/// Renders `renders` frames of the bar with Overlay, from a texture to a texture on a
/// hardware adapter's device the host shares, and calls `check` with each frame's index and
/// the effect after its render.
pub fn render_overlay(renders: u64, mut check: impl FnMut(u64, &SegcamMotion)) {
    let gpu =
        vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("a GPU device");
    assert_ne!(gpu.device.adapter_info().device_type, wgpu::DeviceType::Cpu);
    gpu.share();
    let _unshare = std::mem::DropGuard::new((), |()| Gpu::unshare());
    let mut effect = SegcamMotion::default();
    segcam_motion::gpu::status().expect("segcam draws on the shared device");
    let mut params = super::motion_only::motion_only(effect.params());
    params.set("output", ParamValue::Int(0)).expect("output");
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let input = Frame::new(&gpu, W as u32, H as u32, format);
    let output = Frame::new(&gpu, W as u32, H as u32, format);
    let mut history = History::<u8>::default();
    history.resize(W, H);
    for f in 0..renders {
        let before = effect.frames_before(&params, None);
        let pixels = bar(f as i32);
        history.push_slot(before, before).copy_from_slice(&pixels);
        input.write(&gpu, &rgba(&pixels));
        let ctx = Context {
            frame: history.frame_number(),
            ..Context::at(f as f64 / 60.0)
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
        check(f, &effect);
    }
}
