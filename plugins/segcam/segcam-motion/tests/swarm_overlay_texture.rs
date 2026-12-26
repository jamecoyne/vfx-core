//! Swarm overlay on the texture path, as Resolume and the preview render: frames come in and
//! go out as textures on the host's device.
#![cfg(not(any(target_arch = "wasm32", target_os = "macos")))]

mod motion_only;

use segcam_motion::{Argb, SegcamMotion};
use vfx_core::cpu::History;
use vfx_core::wgpu;
use vfx_core::{Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValue};

const W: i32 = 320;
const H: i32 = 180;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A bright square over a flat background, 7 pixels further right each frame.
fn square(f: i32) -> Vec<Argb<u8>> {
    let x0 = 10 + f * 7;
    let level = |i: i32| {
        let inside = (x0..x0 + 40).contains(&(i % W)) && (60..110).contains(&(i / W));
        if inside { 230 } else { 50 }
    };
    (0..W * H)
        .map(|i| Argb {
            alpha: 255,
            red: level(i),
            green: level(i),
            blue: level(i),
        })
        .collect()
}

/// An instance with its settings, its frames and the texture it draws into.
struct Layer {
    effect: SegcamMotion,
    params: vfx_core::ParamValues,
    history: History<u8>,
    output: Frame,
}

impl Layer {
    fn new(gpu: &Gpu, changes: &[(&str, ParamValue)]) -> Self {
        let effect = SegcamMotion::default();
        let mut params = motion_only::motion_only(effect.params());
        // Threshold finds the square whole, so no window covers another's marks.
        params.set("detect", ParamValue::Int(1)).expect("a choice");
        for (name, value) in changes {
            params.set(name, *value).expect("a segcam parameter");
        }
        let mut history = History::default();
        history.resize(W, H);
        Self {
            effect,
            params,
            history,
            output: Frame::new(gpu, W as u32, H as u32, FORMAT),
        }
    }

    fn render(&mut self, gpu: &Gpu, input: &Frame, pixels: &[Argb<u8>]) -> Vec<u8> {
        let before = self.effect.frames_before(&self.params, None);
        self.history
            .push_slot(before, before)
            .copy_from_slice(pixels);
        let ctx = Context {
            frame: self.history.frame_number(),
            ..Context::at(0.0)
        };
        let count = self.history.len();
        let texture = FrameIn::Texture(GpuFrame { gpu, frame: input });
        let out = FrameOut::Texture(GpuFrame {
            gpu,
            frame: &self.output,
        });
        self.effect
            .render(&mut self.history, count, texture, out, &self.params, &ctx)
            .expect("a render");
        assert!(self.effect.drew_into_texture());
        self.output.read(gpu)
    }
}

/// Every frame is Overlay's picture where that has a mark and Swarm's everywhere else, and
/// each layer starts one grid a frame.
#[test]
#[ignore = "needs a hardware GPU adapter"]
fn marks_match_overlay_every_frame() {
    // SAFETY: this is the only test in its binary, and nothing reads the environment on
    // another thread before the effect reads the wait's settings.
    unsafe { std::env::set_var("SEGCAM_GRID_WAIT", "1000") };
    let gpu =
        vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("a GPU device");
    assert_ne!(gpu.device.adapter_info().device_type, wgpu::DeviceType::Cpu);
    gpu.share();
    let _unshare = std::mem::DropGuard::new((), |()| Gpu::unshare());
    let swarm = ("output", ParamValue::Int(3));
    let overlay = ("output", ParamValue::Int(0));
    let off = ParamValue::Bool(false);
    let mut layers = [
        Layer::new(&gpu, &[swarm]),
        Layer::new(&gpu, &[overlay]),
        Layer::new(&gpu, &[overlay, ("boxes", off), ("labels", off)]),
        Layer::new(&gpu, &[swarm, ("swarm_overlay", ParamValue::Bool(true))]),
    ];
    segcam_motion::gpu::status().expect("segcam draws on the shared device");
    let input = Frame::new(&gpu, W as u32, H as u32, FORMAT);
    let mut marked_frames = 0;
    for f in 0..24 {
        let pixels = square(f);
        let rgba: Vec<u8> = (pixels.iter())
            .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
            .collect();
        input.write(&gpu, &rgba);
        let [windows, boxes, frame, got] = layers
            .each_mut()
            .map(|layer| layer.render(&gpu, &input, &pixels));
        let texels = |picture: &[u8]| picture.as_chunks::<4>().0.to_vec();
        let want: Vec<[u8; 4]> = (texels(&windows).iter())
            .zip(texels(&boxes))
            .zip(texels(&frame))
            .map(|((window, mark), plain)| if mark == plain { *window } else { mark })
            .collect();
        assert!(texels(&got) == want, "frame {f}");
        marked_frames += usize::from(boxes != frame);
        let waits = layers.each_ref().map(|layer| layer.effect.grid_waits());
        assert_eq!(
            waits[3], waits[0],
            "frame {f}: grids with and without marks"
        );
    }
    assert!(marked_frames > 20, "only {marked_frames} frames had marks");
}
