//! Settings changed while a clip plays on the texture path, as Resolume and the preview render.
//! A setting reaches new windows only: those already up can't be cut again, and stay.
//! Ignored except on macOS, where CI has a hardware adapter.
#![cfg(not(target_arch = "wasm32"))]

mod motion_only;

use std::sync::OnceLock;

use segcam_motion::{Argb, SegcamMotion};
use vfx_core::cpu::History;
use vfx_core::wgpu;
use vfx_core::{
    Context, CpuEffect, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValue, ParamValues,
};

const W: i32 = 320;
const H: i32 = 180;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The device a host shares, before anything opens segcam's.
fn shared() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let request = vfx_core::device::DeviceRequest::from_env();
        let gpu = vfx_core::device::open(&request).expect("a GPU device");
        gpu.share();
        gpu
    })
}

/// A bright square over a flat background, 7 pixels further right and 2 down each frame.
fn square(f: i32) -> Vec<Argb<u8>> {
    let (left, top) = (10 + f * 7, 20 + f * 2);
    let level = |i: i32| {
        let inside = (left..left + 40).contains(&(i % W)) && (top..top + 50).contains(&(i / W));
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

struct Layer {
    effect: SegcamMotion,
    params: ParamValues,
    history: History<u8>,
    input: Frame,
    output: Frame,
}

impl Layer {
    fn new() -> Self {
        let gpu = shared();
        let effect = SegcamMotion::default();
        segcam_motion::gpu::status().expect("segcam draws on the shared device");
        let mut params = motion_only::motion_only(effect.params());
        set(&mut params, "output", ParamValue::Int(3));
        // Threshold finds the square in every frame.
        set(&mut params, "detect", ParamValue::Int(1));
        let mut history = History::default();
        history.resize(W, H);
        let texture = || Frame::new(gpu, W as u32, H as u32, FORMAT);
        Self {
            effect,
            params,
            history,
            input: texture(),
            output: texture(),
        }
    }

    /// Plays frame `f` and returns which pixels the output covers.
    fn play(&mut self, f: i32) -> Vec<bool> {
        let gpu = shared();
        let pixels = square(f);
        let before = self.effect.frames_before(&self.params, None);
        self.history
            .push_slot(before, before)
            .copy_from_slice(&pixels);
        let rgba = pixels
            .iter()
            .flat_map(|p| [p.red, p.green, p.blue, p.alpha]);
        self.input.write(gpu, &Vec::from_iter(rgba));
        let ctx = Context {
            frame: self.history.frame_number(),
            ..Context::at(0.0)
        };
        let count = self.history.len();
        let frame_in = FrameIn::Texture(GpuFrame {
            gpu,
            frame: &self.input,
        });
        let out = FrameOut::Texture(GpuFrame {
            gpu,
            frame: &self.output,
        });
        (self.effect)
            .render(&mut self.history, count, frame_in, out, &self.params, &ctx)
            .expect("a render");
        assert!(self.effect.drew_into_texture());
        let rgba = self.output.read(gpu);
        rgba.chunks(4).map(|p| p[3] != 0).collect()
    }
}

/// Plays 30 frames of a trail longer than that, with `change` called before each from frame 15
/// on. Every pixel that a window covered has to stay covered.
fn windows_stay(change: impl Fn(&mut ParamValues, i32)) {
    let mut layer = Layer::new();
    let mut covered = vec![false; (W * H) as usize];
    for f in 0..30 {
        if f >= 15 {
            change(&mut layer.params, f);
        }
        let now = layer.play(f);
        let lost = covered.iter().zip(&now).filter(|(was, is)| **was && !**is);
        assert_eq!(lost.count(), 0, "pixels lost their window at frame {f}");
        covered = now;
    }
    assert!(covered.contains(&true), "no windows up");
}

fn set(params: &mut ParamValues, name: &str, value: ParamValue) {
    params.set(name, value).expect("a segcam parameter");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn sensitivity_keeps_windows() {
    windows_stay(|params, _| set(params, "sensitivity", ParamValue::Float(70.0)));
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn mirror_keeps_windows() {
    windows_stay(|params, _| set(params, "mirror", ParamValue::Bool(true)));
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn detect_keeps_windows() {
    // Faces only, with no face parts on, so nothing new comes.
    windows_stay(|params, _| set(params, "detect", ParamValue::Int(2)));
}

/// An LFO in Resolume gives the control another value before every render.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn modulated_sensitivity_keeps_windows() {
    windows_stay(|params, f| {
        let value = 50.0 + 5.0 * (f % 7) as f32;
        set(params, "sensitivity", ParamValue::Float(value));
    });
}

/// Newer windows pushed the older ones out for good, as with frames through RAM.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs a hardware GPU adapter")]
fn higher_max_tiles_brings_nothing_back() {
    let mut layer = Layer::new();
    set(&mut layer.params, "max_tiles", ParamValue::Int(5));
    let covered = |pixels: Vec<bool>| pixels.into_iter().filter(|&p| p).count();
    let before = (0..20)
        .map(|f| covered(layer.play(f)))
        .last()
        .expect("20 frames");
    set(&mut layer.params, "max_tiles", ParamValue::Int(100));
    let after = covered(layer.play(20));
    assert!(before > 0, "no windows up");
    assert!(
        after < before * 3 / 2,
        "{before} pixels covered, then {after}"
    );
}
