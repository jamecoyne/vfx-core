//! A host's texture as the input. A file of its own, because sharing a device changes every
//! render in the process.
#![cfg(not(target_arch = "wasm32"))]

use content_aware_scale::ContentAwareScale;
use vfx_core::cpu::{Argb, FrameSource, Image, View};
use vfx_core::device::{self, NoDevice};
use vfx_core::wgpu::{DeviceType, TextureFormat};
use vfx_core::{Context, CpuEffect, Frame, FrameIn, FrameOut, GpuFrame, ParamValue, ParamValues};

/// The frame's pixels, or `None` for a host that must not be asked for them.
struct Source<'a>(Option<Image<'a>>);

impl FrameSource for Source<'_> {
    fn with_frame(&mut self, _: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        f(Some(self.0.expect("pixels asked for beside a texture")));
    }
}

/// Noise with every channel and level in it.
fn noise(width: i32, height: i32) -> Vec<Argb<u8>> {
    Vec::from_fn((width * height) as usize, |i| Argb {
        alpha: (i * 71) as u8,
        red: (i * 13) as u8,
        green: (i / width as usize) as u8,
        blue: (i * 37) as u8,
    })
}

/// Makes a frame in `format` that holds `pixels`.
fn frame_holding(
    gpu: &vfx_core::Gpu,
    pixels: &[Argb<u8>],
    (width, height): (i32, i32),
    format: TextureFormat,
) -> Frame {
    let frame = Frame::new(gpu, width as u32, height as u32, format);
    if format == TextureFormat::Bgra8Unorm {
        let bytes: Vec<u8> = pixels
            .iter()
            .flat_map(|p| [p.blue, p.green, p.red, p.alpha])
            .collect();
        frame.write(gpu, &bytes);
    } else {
        let texture = GpuFrame { gpu, frame: &frame };
        let image = Image::U8(View::from_pixels(pixels, width, height));
        texture.write(image).expect("a working device");
    }
    frame
}

#[test]
fn texture_draws_like_pixels() {
    let device = match device::slot().wait() {
        Ok(device) => device,
        Err(NoDevice::NoAdapter(_)) => return,
        Err(why) => panic!("{why}"),
    };
    // The effect leaves a software adapter to the CPU unless it is named.
    let software = device.adapter_info().device_type == DeviceType::Cpu;
    if software && device::adapter_name_from_env().is_none() {
        return;
    }
    let gpu = device.gpu();
    gpu.share();
    let mut effect = ContentAwareScale::default();
    effect.use_gpu = true;
    let mut params = ParamValues::new(effect.params());
    for (size, width, height, method, detail) in [
        ((33, 21), 50.0, 100.0, 0, 0),
        ((64, 48), 130.0, 77.0, 1, 1),
        ((517, 143), 77.0, 101.0, 2, 2),
        ((7, 5), 160.0, 50.0, 3, 0),
    ] {
        for (name, value) in [
            ("width", ParamValue::Float(width)),
            ("height", ParamValue::Float(height)),
            ("method", ParamValue::Int(method)),
            ("detail", ParamValue::Int(detail)),
            ("protect_skin", ParamValue::Bool(true)),
        ] {
            params.set(name, value).expect("a parameter");
        }
        let pixels = noise(size.0, size.1);
        let image = Image::U8(View::from_pixels(&pixels, size.0, size.1));
        let mut draw = |frames: &mut dyn FrameSource, input: FrameIn<'_>, format| {
            let frame = Frame::new(gpu, size.0 as u32, size.1 as u32, format);
            let out = FrameOut::Texture(GpuFrame { gpu, frame: &frame });
            effect
                .render(frames, 1, input, out, &params, &Context::at(0.0))
                .expect("the render draws");
            let drawn_on = effect.report().draw.unwrap_or_default();
            assert!(drawn_on.starts_with("GPU ("), "{drawn_on}");
            frame.read(gpu)
        };
        for output in [TextureFormat::Rgba8Unorm, TextureFormat::Rgba32Float] {
            let expected = draw(&mut Source(Some(image)), FrameIn::Pixels, output);
            for format in [
                TextureFormat::Rgba8Unorm,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Rgba32Float,
            ] {
                let frame = frame_holding(gpu, &pixels, size, format);
                let input = FrameIn::Texture(GpuFrame { gpu, frame: &frame });
                let drawn = draw(&mut Source(None), input, output);
                assert!(drawn == expected, "{format:?} into {output:?}, {size:?}");
            }
        }
    }
}
