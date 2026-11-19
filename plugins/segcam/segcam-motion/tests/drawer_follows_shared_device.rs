//! Checks that a drawer built on segcam's own device moves to a device a host shares later, as
//! when a host initialises again after sharing ended. This test lives in its own binary, because
//! nothing may share a device before segcam opens its own.

mod motion_only;

use segcam_motion::{Argb, SegcamMotion, View};
use vfx_core::cpu::{FrameSource, Image, ImageMut, ViewMut};
use vfx_core::wgpu;
use vfx_core::{Context, CpuEffect, Frame, FrameIn, FrameOut, GpuFrame, ParamValue};

const W: i32 = 320;
const H: i32 = 180;

struct MovingSquare;

impl FrameSource for MovingSquare {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let frame = index as i32;
        let pixels: Vec<Argb<u8>> = (0..W * H)
            .map(|i| {
                let (x, y) = (i % W, i / W);
                let inside =
                    (10 + frame * 3..40 + frame * 3).contains(&x) && (60..100).contains(&y);
                let v = if inside { 230 } else { 40 };
                Argb {
                    alpha: 255,
                    red: v,
                    green: v,
                    blue: v,
                }
            })
            .collect();
        f(Some(Image::U8(View::from_pixels(&pixels, W, H))));
    }
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn drawer_moves_to_shared_device() {
    segcam_motion::gpu::status().expect("segcam opens a device of its own");
    let mut params = motion_only::motion_only(SegcamMotion::default().params());
    params
        .set("output", ParamValue::Int(3))
        .expect("segcam's output parameter");
    let mut effect = SegcamMotion::default();
    let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
    let ctx = Context {
        frame: 0,
        ..Context::at(0.0)
    };
    let out = FrameOut::Pixels(ImageMut::U8(ViewMut::from_pixels(&mut pixels, W, H)));
    (effect.render(&mut MovingSquare, 1, FrameIn::Pixels, out, &params, &ctx))
        .expect("a render on segcam's own device");

    let host = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env())
        .ok()
        .filter(|gpu| gpu.device.adapter_info().device_type != wgpu::DeviceType::Cpu)
        .expect("a hardware GPU adapter");
    host.share();
    let texture = Frame::new(&host, W as u32, H as u32, wgpu::TextureFormat::Rgba32Float);
    let moved = (1..100).any(|n: i64| {
        let ctx = Context {
            frame: n,
            ..Context::at(0.0)
        };
        let out = FrameOut::Texture(GpuFrame {
            gpu: &host,
            frame: &texture,
        });
        let count = n as usize + 1;
        (effect.render(
            &mut MovingSquare,
            count,
            FrameIn::Pixels,
            out,
            &params,
            &ctx,
        ))
        .expect("a render into the host's texture");
        std::thread::sleep(std::time::Duration::from_millis(30));
        effect.drew_into_texture()
    });
    assert!(moved, "the drawer stayed on segcam's own device");
}
