//! Runs a [`CpuEffect`] in the preview, one frame at a time. Each render gives the effect the
//! current frame as a texture, reads the frame's pixels back only when the effect asks for them,
//! and has the effect draw into the output texture.
//!
//! `time` names the frame: a render at a new time is the next frame, one at the same time renders
//! that frame again with the parameters as they are now, and an earlier time starts over, as a
//! seek back does. The effect is kept between renders when it keeps state
//! ([`vfx_host::CpuInstance`]).

#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use web_time::Instant;

use crate::effects::{FullscreenPass, RenderOutcome};
use vfx_core::cpu::{Argb, FrameSource, Image, View};
use vfx_core::{Context, Frame, FrameIn, FrameOut, Gpu, GpuFrame, ParamValues};
use vfx_host::{CpuInstance, by_rows};

/// How long reading a frame back may take. The limit applies to the poll and again to the map.
#[cfg(not(target_arch = "wasm32"))]
const READBACK_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Clone, Copy)]
pub enum Input<'a> {
    Gpu(&'a Frame),
    /// A decoded frame in RAM; empty until the first arrives.
    #[cfg(not(target_arch = "wasm32"))]
    Ram(&'a [Argb<u8>]),
}

pub struct CpuStage {
    effect: CpuInstance,
    size: (u32, u32),
    /// The time of the newest frame, and its number since the source started.
    last_time: Option<f64>,
    number: i64,
    /// What the last render was rendered with.
    rendered_with: Option<ParamValues>,
    output: Frame,
    /// The output holds a picture of the current source.
    has_picture: bool,
    /// Draws the input into the output after a failed render.
    show_input: FullscreenPass,
    reader: Option<GpuFrameReader>,
    /// The pixels of a GPU input, read back for an effect that asks for them.
    read_pixels: Vec<Argb<u8>>,
    #[cfg(not(target_arch = "wasm32"))]
    upload: Option<RamUpload>,
    /// The device is a software adapter.
    #[cfg(not(target_arch = "wasm32"))]
    software: bool,
}

/// What [`CpuStage::release`] keeps in RAM: the effect and where the source is.
#[cfg(not(target_arch = "wasm32"))]
pub struct Released {
    effect: CpuInstance,
    size: (u32, u32),
    last_time: Option<f64>,
    number: i64,
}

/// What [`CpuStage::release`] split off on the lost device.
#[cfg(not(target_arch = "wasm32"))]
pub struct OnDevice {
    _output: Frame,
    _show_input: FullscreenPass,
    _reader: Option<GpuFrameReader>,
    _upload: Option<RamUpload>,
}

impl CpuStage {
    pub fn new(gpu: &Gpu, effect: CpuInstance, size: (u32, u32)) -> Self {
        Self {
            effect,
            size,
            last_time: None,
            number: -1,
            rendered_with: None,
            output: Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm),
            has_picture: false,
            show_input: eight_bit_pass(gpu, EIGHT_BIT_WGSL),
            reader: None,
            read_pixels: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            upload: None,
            #[cfg(not(target_arch = "wasm32"))]
            software: gpu.device.adapter_info().device_type == wgpu::DeviceType::Cpu,
        }
    }

    /// Tells the effect the shared device was lost
    /// ([`vfx_core::CpuEffect::device_lost`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn device_lost(&self) {
        self.effect.device_lost();
    }

    /// Splits off what's on the device, for a host whose device was lost. The
    /// effect stays in RAM for [`CpuStage::restore`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn release(self) -> (Released, OnDevice) {
        let released = Released {
            effect: self.effect,
            size: self.size,
            last_time: self.last_time,
            number: self.number,
        };
        let on_device = OnDevice {
            _output: self.output,
            _show_input: self.show_input,
            _reader: self.reader,
            _upload: self.upload,
        };
        (released, on_device)
    }

    /// The stage on `gpu` again after [`CpuStage::release`]. The output is black until the
    /// next render, which draws on the new device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn restore(gpu: &Gpu, released: Released) -> Self {
        let mut stage = Self::new(gpu, released.effect, released.size);
        stage.last_time = released.last_time;
        stage.number = released.number;
        stage
    }

    /// Starts over for a new source, whose first frame may have the time of the last one here.
    pub fn restart(&mut self) {
        self.effect.clear_history();
        self.last_time = None;
        self.number = -1;
        self.rendered_with = None;
        self.has_picture = false;
        // A read on its way, and the last one, belong to the old source.
        self.reader = None;
        self.read_pixels.clear();
    }

    /// Follows a new frame size, keeping the effect and its GPU resources.
    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32)) {
        self.restart();
        self.size = size;
        self.output = Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm);
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.upload = None;
        }
    }

    pub fn output(&self) -> &Frame {
        &self.output
    }

    /// The output read back, for Record; empty until the source's first picture.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_output(&self, gpu: &Gpu) -> Vec<Argb<u8>> {
        if !self.has_picture {
            return Vec::new();
        }
        let rgba = self.output.read_rgba8(gpu);
        let texels = rgba.as_chunks::<4>().0;
        texels
            .iter()
            .map(|&[red, green, blue, alpha]| Argb {
                alpha,
                red,
                green,
                blue,
            })
            .collect()
    }

    pub fn report(&self) -> vfx_core::Report {
        self.effect.report()
    }

    /// Renders the frame at `time` from `input`, unless it is the frame rendered last and the
    /// values are unchanged. A failed render shows the input, and the next render tries again.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        input: Input,
        values: &ParamValues,
        time: f64,
        frame_rate: Option<f64>,
    ) -> RenderOutcome {
        #[cfg(not(target_arch = "wasm32"))]
        if let Input::Ram([]) = input {
            return RenderOutcome::default();
        }
        let new_frame = self.last_time != Some(time);
        if !new_frame && self.rendered_with.as_ref() == Some(values) {
            return RenderOutcome::default();
        }
        if self.last_time.is_some_and(|last| time < last) {
            self.restart();
        }
        if self.last_time != Some(time) {
            self.number += 1;
            self.last_time = Some(time);
        }
        // No frame before the source's first.
        let count =
            (self.effect.frames_before(values, frame_rate) + 1).min(self.number as usize + 1);
        let ctx = Context {
            frame: self.number,
            frame_rate,
            ..Context::at(time)
        };
        let input_pixels: Option<&[Argb<u8>]> = match input {
            #[cfg(not(target_arch = "wasm32"))]
            Input::Ram(pixels) => Some(pixels),
            Input::Gpu(_) => None,
        };
        // The frame as a texture: a decoded frame goes up once, at 8 bits. A software adapter
        // keeps a decoded frame in RAM.
        let texture = match input {
            Input::Gpu(frame) => Some(frame),
            #[cfg(not(target_arch = "wasm32"))]
            Input::Ram(_) if self.software => None,
            #[cfg(not(target_arch = "wasm32"))]
            Input::Ram(pixels) => {
                let size = self.size;
                let upload = self.upload.get_or_insert_with(|| RamUpload::new(gpu, size));
                upload.write(gpu, pixels);
                Some(&upload.rgba)
            }
        };
        let mut source = LiveFrame {
            gpu,
            input,
            size: self.size,
            count,
            time,
            reader: &mut self.reader,
            read_pixels: &mut self.read_pixels,
        };
        let out = FrameOut::Texture(GpuFrame {
            gpu,
            frame: &self.output,
        });
        let input = match texture {
            Some(frame) => FrameIn::Texture(GpuFrame { gpu, frame }),
            None => FrameIn::Pixels,
        };
        let started = Instant::now();
        let rendered = self
            .effect
            .render(&mut source, count, input, out, values, &ctx);
        let render_time = Some(started.elapsed());
        self.has_picture = true;
        // If the render panicked, the effect starts over and the output keeps what it drew.
        if let Err(vfx_host::CpuRenderError::Render(_)) = rendered {
            match (texture, input_pixels) {
                (Some(texture), _) => draw_input(gpu, &self.show_input, texture, &self.output),
                (None, Some(pixels)) => {
                    let rgba: Vec<u8> = (pixels.iter())
                        .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
                        .collect();
                    self.output.write(gpu, &rgba);
                }
                (None, None) => {}
            }
            return RenderOutcome {
                finished: false,
                new_picture: true,
                render_time,
            };
        }
        self.rendered_with = Some(values.clone());
        RenderOutcome {
            finished: true,
            new_picture: true,
            render_time,
        }
    }
}

/// Draws `input` into `output` with `pass`.
fn draw_input(gpu: &Gpu, pass: &FullscreenPass, input: &Frame, output: &Frame) {
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("CPU effect input"),
        layout: &pass.layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&input.view),
        }],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.draw(&mut encoder, &bind, &output.view);
    gpu.queue.submit(Some(encoder.finish()));
}

/// The frame a render reads, its pixels read on demand. Earlier frames aren't kept, which
/// suits an effect whose [`frames_held`](vfx_core::CpuEffect::frames_held) is 0.
struct LiveFrame<'a> {
    gpu: &'a Gpu,
    input: Input<'a>,
    size: (u32, u32),
    count: usize,
    time: f64,
    reader: &'a mut Option<GpuFrameReader>,
    read_pixels: &'a mut Vec<Argb<u8>>,
}

impl FrameSource for LiveFrame<'_> {
    /// Reads a GPU input back. On the desktop that waits for the GPU. A browser can't wait, so
    /// there it hands over, as the current frame, the next earlier frame whose read has
    /// arrived, in order, or else the one it handed over last.
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let (w, h) = (self.size.0 as i32, self.size.1 as i32);
        if index + 1 != self.count {
            return f(None);
        }
        let frame = match self.input {
            #[cfg(not(target_arch = "wasm32"))]
            Input::Ram(pixels) => return f(Some(Image::U8(View::from_pixels(pixels, w, h)))),
            Input::Gpu(frame) => frame,
        };
        let reader = self
            .reader
            .get_or_insert_with(|| GpuFrameReader::new(self.gpu, self.size));
        let pixels = &mut *self.read_pixels;
        let mut read = false;
        reader.read(self.gpu, frame, self.time, |rgba, pitch| {
            pixels.resize(w as usize * h as usize, Argb::default());
            by_rows(pixels, w as usize, |y, dst| {
                let src = &rgba[y * pitch..][..w as usize * 4];
                for (dst, &[red, green, blue, alpha]) in dst.iter_mut().zip(src.as_chunks::<4>().0)
                {
                    *dst = Argb {
                        alpha,
                        red,
                        green,
                        blue,
                    };
                }
            });
            read = true;
        });
        // With no new read in a browser, the frame handed over last stands in.
        let arrived = read || cfg!(target_arch = "wasm32") && !pixels.is_empty();
        match arrived {
            true => f(Some(Image::U8(View::from_pixels(pixels, w, h)))),
            false => f(None),
        }
    }

    fn live(&self) -> bool {
        true
    }

    fn fixed(&self) -> bool {
        true
    }

    fn held(&self) -> usize {
        1
    }
}

/// A fullscreen pass that reads one texture with `textureLoad` and writes RGBA8.
fn eight_bit_pass(gpu: &Gpu, wgsl: &str) -> FullscreenPass {
    FullscreenPass::new(
        &gpu.device,
        wgsl,
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        wgpu::TextureFormat::Rgba8Unorm,
    )
}

const EIGHT_BIT_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(pos.xy), 0);
}
"#;

/// Reads ARGB bytes stored as RGBA8 and writes them in RGBA order.
#[cfg(not(target_arch = "wasm32"))]
const ARGB_TO_RGBA_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(pos.xy), 0).gbar;
}
"#;

/// A decoded frame on the GPU at 8 bits: its ARGB bytes as uploaded, then in RGBA order.
#[cfg(not(target_arch = "wasm32"))]
struct RamUpload {
    argb: Frame,
    rgba: Frame,
    pass: FullscreenPass,
}

#[cfg(not(target_arch = "wasm32"))]
impl RamUpload {
    fn new(gpu: &Gpu, (w, h): (u32, u32)) -> Self {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        Self {
            argb: Frame::new(gpu, w, h, format),
            rgba: Frame::new(gpu, w, h, format),
            pass: eight_bit_pass(gpu, ARGB_TO_RGBA_WGSL),
        }
    }

    fn write(&self, gpu: &Gpu, pixels: &[Argb<u8>]) {
        self.argb.write(gpu, bytemuck::cast_slice(pixels));
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("decoded frame"),
            layout: &self.pass.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&self.argb.view),
            }],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.pass.draw(&mut encoder, &bind, &self.rgba.view);
        gpu.queue.submit(Some(encoder.finish()));
    }
}

/// Frames a browser may have on their way back at once. Each one costs a buffer, and the pixels
/// can run this many frames behind the texture.
#[cfg(target_arch = "wasm32")]
const MAX_IN_FLIGHT: usize = 3;

/// Reads input frames back to the CPU. On the desktop it waits for each one. Browsers can't wait
/// on the GPU, so the web build maps each frame without waiting and hands it over at a later
/// read, in order.
struct GpuFrameReader {
    eight_bit: Frame,
    pass: FullscreenPass,
    #[cfg(not(target_arch = "wasm32"))]
    buffer: wgpu::Buffer,
    pitch: u32,
    /// Oldest first, at most [`MAX_IN_FLIGHT`].
    #[cfg(target_arch = "wasm32")]
    in_flight: std::collections::VecDeque<InFlight>,
    /// Buffers back from a frame, to map again.
    #[cfg(target_arch = "wasm32")]
    free_buffers: Vec<wgpu::Buffer>,
    /// The time of the frame last copied.
    #[cfg(target_arch = "wasm32")]
    newest_copied: Option<f64>,
}

/// A frame copied and being mapped: its buffer and how the map went.
#[cfg(target_arch = "wasm32")]
struct InFlight {
    buffer: wgpu::Buffer,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

#[cfg(target_arch = "wasm32")]
const MAP_PENDING: u8 = 0;
#[cfg(target_arch = "wasm32")]
const MAP_DONE: u8 = 1;
#[cfg(target_arch = "wasm32")]
const MAP_FAILED: u8 = 2;

impl GpuFrameReader {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Self {
        let pitch = (size.0 * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            buffer: new_readback_buffer(gpu, pitch, size.1),
            eight_bit: Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm),
            pass: eight_bit_pass(gpu, EIGHT_BIT_WGSL),
            pitch,
            #[cfg(target_arch = "wasm32")]
            in_flight: Default::default(),
            #[cfg(target_arch = "wasm32")]
            free_buffers: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            newest_copied: None,
        }
    }

    fn copy_to_buffer(&self, gpu: &Gpu, input: &Frame, buffer: &wgpu::Buffer) {
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pass.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&input.view),
            }],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.pass.draw(&mut encoder, &bind, &self.eight_bit.view);
        encoder.copy_texture_to_buffer(
            self.eight_bit.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.pitch),
                    rows_per_image: Some(self.eight_bit.height),
                },
            },
            self.eight_bit.texture.size(),
        );
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// Hands `f` the mapped `buffer` as RGBA rows `pitch` bytes apart, then unmaps it.
    fn with_mapped_rows(&self, buffer: &wgpu::Buffer, f: impl FnOnce(&[u8], usize)) {
        // A device lost since the map skips the frame; the app reports it on its next draw.
        let Ok(data) = buffer.slice(..).get_mapped_range() else {
            return;
        };
        f(&data, self.pitch as usize);
        drop(data);
        buffer.unmap();
    }

    /// Reads the input back and hands it to `f` as RGBA rows `pitch` bytes apart. The buffer
    /// is unmapped again when this returns.
    #[cfg(not(target_arch = "wasm32"))]
    fn read(&mut self, gpu: &Gpu, input: &Frame, _time: f64, f: impl FnOnce(&[u8], usize)) {
        self.copy_to_buffer(gpu, input, &self.buffer);
        let (tx, rx) = std::sync::mpsc::channel();
        self.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        // A frame that isn't back in time, or that comes from a device lost just now, is skipped.
        // The app reports a loss on its next draw. A buffer that is still being mapped can't be
        // mapped again, so the next read needs a new buffer.
        let wait = wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(READBACK_TIMEOUT),
        };
        if vfx_core::poll_device(&gpu.device, wait).is_err() {
            self.buffer = new_readback_buffer(gpu, self.pitch, input.height);
            return;
        }
        match rx.recv_timeout(READBACK_TIMEOUT) {
            Ok(Ok(())) => self.with_mapped_rows(&self.buffer, f),
            _ => self.buffer = new_readback_buffer(gpu, self.pitch, input.height),
        }
    }

    /// Starts reading the input back if it is a frame not copied yet, room permitting, and hands
    /// `f` the oldest frame that has arrived, if any.
    #[cfg(target_arch = "wasm32")]
    fn read(&mut self, gpu: &Gpu, input: &Frame, time: f64, f: impl FnOnce(&[u8], usize)) {
        use std::sync::atomic::{AtomicU8, Ordering};
        if self.newest_copied != Some(time) && self.in_flight.len() < MAX_IN_FLIGHT {
            let buffer = self
                .free_buffers
                .pop()
                .unwrap_or_else(|| new_readback_buffer(gpu, self.pitch, self.eight_bit.height));
            self.copy_to_buffer(gpu, input, &buffer);
            let state = std::sync::Arc::new(AtomicU8::new(MAP_PENDING));
            let done = state.clone();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                done.store(
                    if r.is_ok() { MAP_DONE } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
            self.newest_copied = Some(time);
            self.in_flight.push_back(InFlight { buffer, state });
        }
        while let Some(oldest) = self.in_flight.front() {
            match oldest.state.load(Ordering::Acquire) {
                MAP_PENDING => return, // on its way; a later read looks again
                MAP_DONE => {
                    let flight = self.in_flight.pop_front().expect("just looked");
                    self.with_mapped_rows(&flight.buffer, f);
                    self.free_buffers.push(flight.buffer);
                    return;
                }
                // A lost frame is skipped; its buffer is left to drop, as its state is unknown.
                _ => {
                    self.in_flight.pop_front();
                }
            }
        }
    }
}

fn new_readback_buffer(gpu: &Gpu, pitch: u32, height: u32) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CPU effect readback"),
        size: u64::from(pitch) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vfx_core::cpu::Channel;
    use vfx_core::{ParamValue, Processor};

    /// Shares `gpu` until the guard drops, so a failed assert leaves later tests unshared.
    fn share_until_drop(gpu: &Gpu) -> std::mem::DropGuard<(), impl FnOnce(())> {
        gpu.share();
        std::mem::DropGuard::new((), |()| Gpu::unshare())
    }

    /// Whether segcam's face models read inputs made on `gpu`. Otherwise, on macOS and on a
    /// software adapter, they read the frame's pixels.
    fn faces_on_gpu(gpu: &Gpu) -> bool {
        let software = gpu.device.adapter_info().device_type == wgpu::DeviceType::Cpu;
        cfg!(not(target_os = "macos")) && !software
    }

    /// segcam's values with motion detection, faces off, a background of 4 frames, then
    /// `pairs`.
    fn segcam_values(pairs: &[(&str, ParamValue)]) -> ParamValues {
        let mut controls = crate::controls::Controls::default();
        controls.effect = crate::catalog::find("segcam").unwrap();
        let mut values = controls.values().clone();
        let base = [
            ("detect", ParamValue::Int(0)),
            ("eyes", ParamValue::Bool(false)),
            ("mouth", ParamValue::Bool(false)),
            ("background", ParamValue::Int(4)),
        ];
        for &(name, value) in base.iter().chain(pairs) {
            values.set(name, value).expect(name);
        }
        values
    }

    fn segcam_stage(gpu: &Gpu, size: (u32, u32)) -> CpuStage {
        let effect = crate::catalog::find("segcam").unwrap();
        let make = crate::catalog::entries()[effect].make;
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        CpuStage::new(gpu, effect, size)
    }

    /// Writes 8-bit `pixels` into `frame`, a frame of the preview's float format.
    fn write_pixels(gpu: &Gpu, frame: &Frame, pixels: &[Argb<u8>]) {
        let float: Vec<f32> = (pixels.iter())
            .flat_map(|p| [p.red, p.green, p.blue, p.alpha].map(|c| f32::from(c) / 255.0))
            .collect();
        frame.write(gpu, bytemuck::cast_slice(&float));
    }

    /// A kept CPU effect with a texture on the shared device until `device_lost`.
    #[cfg(windows)]
    struct TextureHolder(Option<wgpu::Texture>);

    #[cfg(windows)]
    impl vfx_core::CpuEffect for TextureHolder {
        fn params(&self) -> &[vfx_core::ParamSpec] {
            &[]
        }

        fn keeps_state(&self) -> bool {
            true
        }

        fn render(
            &mut self,
            _: &mut dyn vfx_core::cpu::FrameSource,
            _: usize,
            _: FrameIn<'_>,
            _: FrameOut<'_>,
            _: &ParamValues,
            _: &Context,
        ) -> Result<(), vfx_core::RenderError> {
            Ok(())
        }

        fn device_lost(&mut self) {
            self.0 = None;
        }
    }

    #[cfg(windows)]
    fn texture_holder() -> vfx_core::Processor {
        let gpu = Gpu::shared().expect("the test shares its device");
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        vfx_core::Processor::Cpu(Box::new(TextureHolder(Some(texture))))
    }

    #[cfg(windows)]
    #[test]
    fn device_lost_frees_removed_adapter() {
        let (_turn, other) = crate::test_gpu();
        drop(other);
        let gpu = crate::warp_gpu();
        let shared = share_until_drop(&gpu);
        let effect = CpuInstance::new(texture_holder, true).expect("a kept CPU effect");
        let stage = CpuStage::new(&gpu, effect, (16, 16));

        vfx_host::remove_d3d12_device(&gpu.device).expect("removed");
        drop(shared);
        let (released, on_device) = stage.release();
        drop((on_device, gpu));
        assert!(!crate::warp_offered(), "the effect doesn't hold the device");
        released.effect.device_lost();
        assert!(crate::wait_for_warp(), "the effect kept the removed device");
    }

    /// Whether the last render of an [`InputKind`] got its frame as a texture.
    #[cfg(windows)]
    static TEXTURE_INPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// A CPU effect that notes the kind of input it renders from.
    #[cfg(windows)]
    struct InputKind;

    #[cfg(windows)]
    impl vfx_core::CpuEffect for InputKind {
        fn params(&self) -> &[vfx_core::ParamSpec] {
            &[]
        }

        fn render(
            &mut self,
            _: &mut dyn vfx_core::cpu::FrameSource,
            _: usize,
            input: FrameIn<'_>,
            _: FrameOut<'_>,
            _: &ParamValues,
            _: &Context,
        ) -> Result<(), vfx_core::RenderError> {
            let texture = matches!(input, FrameIn::Texture(_));
            TEXTURE_INPUT.store(texture, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    #[cfg(windows)]
    #[test]
    fn software_adapter_takes_ram_pixels() {
        let (_turn, other) = crate::test_gpu();
        drop(other);
        let gpu = crate::warp_gpu();
        let make = || Processor::Cpu(Box::new(InputKind));
        let effect = CpuInstance::new(make, false).expect("a CPU effect");
        let mut stage = CpuStage::new(&gpu, effect, (16, 16));
        let pixels = varied_pixels(16, 16);
        stage.render(&gpu, Input::Ram(&pixels), &ParamValues::new(&[]), 0.0, None);
        let texture = TEXTURE_INPUT.load(std::sync::atomic::Ordering::Relaxed);
        assert!(!texture, "the frame went up as a texture");
        assert!(stage.upload.is_none());
    }

    /// A CPU effect whose every render fails, as one does while its device opens.
    struct Failing;

    impl vfx_core::CpuEffect for Failing {
        fn params(&self) -> &[vfx_core::ParamSpec] {
            &[]
        }

        fn render(
            &mut self,
            _: &mut dyn vfx_core::cpu::FrameSource,
            _: usize,
            _: FrameIn<'_>,
            _: FrameOut<'_>,
            _: &ParamValues,
            _: &Context,
        ) -> Result<(), vfx_core::RenderError> {
            Err(vfx_core::RenderError::DeviceOpening)
        }
    }

    #[test]
    fn failed_render_shows_input() {
        let (_turn, gpu) = crate::test_gpu();
        let make = || Processor::Cpu(Box::new(Failing));
        let effect = CpuInstance::new(make, false).expect("a CPU effect");
        let (w, h) = (64usize, 16usize);
        let mut stage = CpuStage::new(&gpu, effect, (w as u32, h as u32));
        let pixels = varied_pixels(w, h);
        let rendered = stage.render(&gpu, Input::Ram(&pixels), &ParamValues::new(&[]), 0.0, None);
        assert!(!rendered.finished);
        assert!(rendered.new_picture);
        assert_eq!(stage.read_output(&gpu), pixels);
    }

    /// Runs segcam's swarm on WARP through a device removed by `RemoveDevice`, with the host's
    /// recovery: release the stage, share the next device, restore. The tests run in a child
    /// process, with `WGPU_ADAPTER_NAME` naming WARP.
    #[cfg(windows)]
    mod removal {
        use super::*;

        const SIZE: (usize, usize) = (160, 90);
        /// How many frames render before the removal, and again after it on the next device:
        /// more than the trail and its background, since the tiles and the grids still on
        /// their way go with the removed device.
        const BEFORE: usize = 10;
        const AFTER: usize = 16;

        fn frame(f: usize) -> Vec<Argb<u8>> {
            let (w, h) = SIZE;
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let inside = (8 + f * 5..28 + f * 5).contains(&x) && (30..60).contains(&y);
                    let v = if inside { 230 } else { 40 + (x % 30) as u8 };
                    Argb {
                        alpha: 255,
                        red: v,
                        green: 90,
                        blue: 255 - v,
                    }
                })
                .collect()
        }

        /// What a removal test streams: segcam's output and where its frames come from. On
        /// WARP, a frame from RAM reaches segcam as pixels and a frame on the GPU reaches it
        /// as a texture.
        #[derive(Clone, Copy)]
        enum Stream {
            SwarmFromRam,
            OverlayFromTexture,
        }

        fn values(stream: Stream) -> ParamValues {
            let output = match stream {
                Stream::SwarmFromRam => 3,
                Stream::OverlayFromTexture => 0,
            };
            segcam_values(&[
                ("output", ParamValue::Int(output)),
                ("trail", ParamValue::Int(8)),
            ])
        }

        fn stage(gpu: &Gpu) -> CpuStage {
            segcam_stage(gpu, (SIZE.0 as u32, SIZE.1 as u32))
        }

        fn render(stage: &mut CpuStage, gpu: &Gpu, f: usize, stream: Stream) -> RenderOutcome {
            let time = f as f64 / 60.0;
            let pixels = frame(f);
            let values = values(stream);
            match stream {
                Stream::SwarmFromRam => {
                    stage.render(gpu, Input::Ram(&pixels), &values, time, Some(60.0))
                }
                Stream::OverlayFromTexture => {
                    let (w, h) = (SIZE.0 as u32, SIZE.1 as u32);
                    let input = Frame::new(gpu, w, h, crate::effects::FRAME_FORMAT);
                    write_pixels(gpu, &input, &pixels);
                    stage.render(gpu, Input::Gpu(&input), &values, time, Some(60.0))
                }
            }
        }

        /// What the stage showed across the removal: the outcome of the render right after it,
        /// the last picture on the next device, and whether a render after the first on the
        /// next device read the frame back.
        struct Removal {
            failed: RenderOutcome,
            recovered: Vec<u8>,
            read_back: bool,
        }

        fn remove_and_recover(stream: Stream) -> Removal {
            let gpu = crate::warp_gpu();
            let shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let mut stage = stage(&gpu);
            for f in 0..BEFORE {
                render(&mut stage, &gpu, f, stream);
            }
            let draw = stage.report().draw.unwrap_or_default();
            assert!(
                draw.starts_with("GPU"),
                "segcam drew on the {draw}, not on WARP"
            );
            vfx_host::remove_d3d12_device(&gpu.device).expect("removed");
            let failed = render(&mut stage, &gpu, BEFORE, stream);
            stage.device_lost();
            drop(shared);
            let (released, on_device) = stage.release();
            drop((on_device, gpu));
            let gpu = crate::warp_gpu();
            let _shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the next device");
            let mut stage = CpuStage::restore(&gpu, released);
            render(&mut stage, &gpu, BEFORE + 1, stream);
            // The first render on the next device can read pixels while segcam opens its
            // drawer, so only the renders after it count as a readback.
            stage.reader = None;
            for f in BEFORE + 2..=BEFORE + AFTER {
                render(&mut stage, &gpu, f, stream);
            }
            let draw = stage.report().draw.unwrap_or_default();
            assert!(
                draw.starts_with("GPU"),
                "segcam drew on the {draw} on the next device"
            );
            let recovered = stage.output().read_rgba8(&gpu);
            Removal {
                failed,
                recovered,
                read_back: stage.reader.is_some(),
            }
        }

        /// Renders every frame on one device and returns the last picture.
        fn uninterrupted(stream: Stream) -> Vec<u8> {
            let gpu = crate::warp_gpu();
            let _shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let mut stage = stage(&gpu);
            for f in 0..=BEFORE + AFTER {
                render(&mut stage, &gpu, f, stream);
            }
            stage.output().read_rgba8(&gpu)
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn removed_device_fails_render() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover(Stream::SwarmFromRam);
            assert!(
                !removal.failed.finished,
                "the render on the removed device drew"
            );
            assert!(removal.failed.new_picture);
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn next_device_refills_trail() {
            let _turn = crate::test_gpu().0;
            let recovered = remove_and_recover(Stream::SwarmFromRam).recovered;
            assert!(
                recovered == uninterrupted(Stream::SwarmFromRam),
                "the picture after the removal"
            );
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn removed_device_fails_overlay() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover(Stream::OverlayFromTexture);
            assert!(
                !removal.failed.finished,
                "the render on the removed device drew"
            );
        }

        /// The analysis lags by a render or two, which may differ between runs, so the picture
        /// is checked for boxes rather than against an uninterrupted run.
        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn next_device_draws_overlay() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover(Stream::OverlayFromTexture);
            let has_box =
                (removal.recovered.as_chunks::<4>().0.iter()).any(|p| p[..3] == texture_input::BOX);
            assert!(has_box, "no box after the removal");
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn next_device_keeps_texture_input() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover(Stream::OverlayFromTexture);
            assert!(
                !removal.read_back,
                "the frame was read back on the next device"
            );
        }

        #[test]
        fn removal_tests_pass_in_child() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--test-threads=1",
                    "cpu_stage::tests::removal::",
                ])
                .env("WGPU_ADAPTER_NAME", "Microsoft Basic Render Driver")
                .env("WGPU_BACKEND", "dx12")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{stdout}");
            let tests = [
                "removed_device_fails_render",
                "next_device_refills_trail",
                "removed_device_fails_overlay",
                "next_device_draws_overlay",
                "next_device_keeps_texture_input",
            ];
            for test in tests {
                let passed = format!("removal::{test} ... ok");
                assert!(stdout.contains(&passed), "{test} didn't run: {stdout}");
            }
        }
    }

    /// Every value of every channel, so a rounding on the way would show.
    fn varied_pixels(width: usize, height: usize) -> Vec<Argb<u8>> {
        (0..width * height)
            .map(|i| Argb {
                alpha: i as u8,
                red: (i * 7) as u8,
                green: (i * 13 + 5) as u8,
                blue: 255 - i as u8,
            })
            .collect()
    }

    /// A source over `input` for a render of one frame.
    fn live_frame<'a>(
        gpu: &'a Gpu,
        input: Input<'a>,
        size: (u32, u32),
        reader: &'a mut Option<GpuFrameReader>,
        read_pixels: &'a mut Vec<Argb<u8>>,
    ) -> LiveFrame<'a> {
        LiveFrame {
            gpu,
            input,
            size,
            count: 1,
            time: 0.0,
            reader,
            read_pixels,
        }
    }

    /// The pixels `source` hands over for its frame, if any.
    fn pixels_of(source: &mut LiveFrame) -> Option<Vec<Argb<u8>>> {
        let mut pixels = None;
        source.with_frame(0, &mut |image| {
            if let Some(Image::U8(view)) = image {
                pixels = Some(
                    (0..view.height)
                        .flat_map(|y| view.row(y).to_vec())
                        .collect(),
                );
            }
        });
        pixels
    }

    #[test]
    fn ram_upload_matches_decoded_frame() {
        let (_turn, gpu) = crate::test_gpu();
        let (w, h) = (64usize, 16usize);
        let pixels = varied_pixels(w, h);
        let upload = RamUpload::new(&gpu, (w as u32, h as u32));
        upload.write(&gpu, &pixels);
        let texture = upload.rgba.read_rgba8(&gpu);
        for (p, rgba) in pixels.iter().zip(texture.as_chunks::<4>().0) {
            assert_eq!([p.red, p.green, p.blue, p.alpha], *rgba);
        }
    }

    /// A frame read from a lost device comes as `None`, on the main thread, with no panic.
    #[test]
    fn lost_device_read_gives_none() {
        let (_turn, gpu) = crate::test_gpu();
        let _faults = vfx_core::DeviceFaults::watch(&gpu.device);
        let input = Frame::new(&gpu, 32, 32, crate::effects::FRAME_FORMAT);
        input.write(&gpu, bytemuck::cast_slice(&vec![0.5f32; 32 * 32 * 4]));
        let (mut reader, mut read) = (None, Vec::new());
        let input = Input::Gpu(&input);
        let mut source = live_frame(&gpu, input, (32, 32), &mut reader, &mut read);
        assert!(pixels_of(&mut source).is_some());
        gpu.device.destroy();
        assert!(pixels_of(&mut source).is_none(), "the frame read back");
    }

    /// Within 1 level of the float readback: the GPU rounds a tie its own way.
    #[test]
    fn float_frame_matches_rgba8_readback() {
        let (_turn, gpu) = crate::test_gpu();
        let (w, h) = (256usize, 64usize);
        let float: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = (i % 4096) as f32 / 4095.0;
                [v, 1.0 - v, v * 0.5, 0.25 + v * 0.75]
            })
            .collect();
        let input = Frame::new(&gpu, w as u32, h as u32, crate::effects::FRAME_FORMAT);
        input.write(&gpu, bytemuck::cast_slice(&float));
        let (mut reader, mut read) = (None, Vec::new());
        let size = (w as u32, h as u32);
        let input = Input::Gpu(&input);
        let mut source = live_frame(&gpu, input, size, &mut reader, &mut read);
        let pixels = pixels_of(&mut source).expect("the frame read back");
        for (i, p) in pixels.iter().enumerate() {
            let f = &float[i * 4..][..4];
            let got = [p.red, p.green, p.blue, p.alpha];
            for (got, &f) in got.into_iter().zip(f) {
                let want = i32::from(u8::from_unit(f));
                assert!((i32::from(got) - want).abs() <= 1, "{got} for {f}");
            }
        }
    }

    /// segcam's swarm through the stage draws windows from a pattern on the GPU, with no
    /// readback of the frame.
    #[test]
    fn swarm_draws_from_texture() {
        draw_swarm_from_texture(false);
    }

    /// Eyes and mouth on: the frame is not read back where face models read inputs made on
    /// the GPU.
    #[test]
    #[cfg(not(any(target_os = "macos", target_arch = "wasm32")))]
    fn face_swarm_draws_from_texture() {
        segcam_motion::faces::start();
        segcam_motion::faces::wait();
        assert!(segcam_motion::faces::runs_on().is_some(), "no face models");
        draw_swarm_from_texture(true);
    }

    fn draw_swarm_from_texture(eyes_and_mouth: bool) {
        let (_turn, gpu) = crate::test_gpu();
        let mut controls = crate::controls::Controls::default();
        controls.effect = crate::catalog::find("segcam").unwrap();
        let mut values = controls.values().clone();
        for (name, value) in [
            ("output", ParamValue::Int(3)),
            ("detect", ParamValue::Int(0)),
            ("eyes", ParamValue::Bool(eyes_and_mouth)),
            ("mouth", ParamValue::Bool(eyes_and_mouth)),
            ("background", ParamValue::Int(4)),
            ("trail", ParamValue::Int(8)),
        ] {
            values.set(name, value).expect(name);
        }
        let make = crate::catalog::entries()[controls.effect].make;
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        let (w, h) = (160u32, 90u32);
        let _shared = share_until_drop(&gpu);
        let mut stage = CpuStage::new(&gpu, effect, (w, h));
        segcam_motion::gpu::status().expect("segcam draws on the shared device");
        let input = Frame::new(&gpu, w, h, crate::effects::FRAME_FORMAT);
        for f in 0..20 {
            let float: Vec<f32> = (0..(w * h) as usize)
                .flat_map(|i| {
                    let x = i % w as usize;
                    let inside = (8 + f * 5..28 + f * 5).contains(&x);
                    [if inside { 0.9 } else { 0.2 }, 0.4, 0.6, 1.0]
                })
                .collect();
            input.write(&gpu, bytemuck::cast_slice(&float));
            let time = f as f64 / 60.0;
            stage.render(&gpu, Input::Gpu(&input), &values, time, Some(60.0));
        }
        let reads_back = eyes_and_mouth && !faces_on_gpu(&gpu);
        assert_eq!(stage.reader.is_some(), reads_back, "frame read back");
        let output = stage.output().read_rgba8(&gpu);
        drop(stage);
        assert!(
            output.as_chunks::<4>().0.iter().any(|t| t[3] != 0),
            "no windows drawn"
        );
    }

    /// segcam's Overlay, mattes and views drawn through the stage from a frame on the GPU.
    mod texture_input {
        use super::*;

        const SIZE: (u32, u32) = (160, 90);
        /// Renders before the first analysis with a background reaches the picture: its grids
        /// come back one or two renders late.
        const WARM_UP: usize = 6;
        /// The default box colour in 8-bit levels.
        pub(super) const BOX: [u8; 3] = [64, 255, 102];

        use super::segcam_values as values;

        fn stage(gpu: &Gpu) -> CpuStage {
            segcam_stage(gpu, SIZE)
        }

        /// A bright bar over a flat background, 5 pixels further right each frame.
        fn bar(f: usize) -> Vec<Argb<u8>> {
            let (w, h) = (SIZE.0 as usize, SIZE.1 as usize);
            (0..w * h)
                .map(|i| {
                    let inside = (8 + f * 5..28 + f * 5).contains(&(i % w));
                    Argb {
                        alpha: 255,
                        red: if inside { 230 } else { 50 },
                        green: 102,
                        blue: 153,
                    }
                })
                .collect()
        }

        /// What the stage showed for frames handed over on the GPU.
        struct TextureRun {
            /// The output after each render.
            outputs: Vec<Vec<u8>>,
            /// The stage read a frame back for segcam.
            read_back: bool,
        }

        fn run_from_texture(values: &ParamValues, frames: &[Vec<Argb<u8>>]) -> TextureRun {
            let (_turn, gpu) = crate::test_gpu();
            let _shared = share_until_drop(&gpu);
            let mut stage = stage(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let input = Frame::new(&gpu, SIZE.0, SIZE.1, crate::effects::FRAME_FORMAT);
            let mut outputs = Vec::new();
            for (f, pixels) in frames.iter().enumerate() {
                write_pixels(&gpu, &input, pixels);
                let time = f as f64 / 60.0;
                stage.render(&gpu, Input::Gpu(&input), values, time, Some(60.0));
                outputs.push(stage.output().read_rgba8(&gpu));
            }
            TextureRun {
                outputs,
                read_back: stage.reader.is_some(),
            }
        }

        /// The stage's output after each render of `frames` handed over on the GPU. It fails
        /// if the stage read a frame back.
        fn from_texture(values: &ParamValues, frames: &[Vec<Argb<u8>>]) -> Vec<Vec<u8>> {
            let run = run_from_texture(values, frames);
            assert!(!run.read_back, "the frame was read back");
            run.outputs
        }

        /// The stage's last output after rendering `frames` from RAM, as segcam's pixels.
        fn from_pixels(values: &ParamValues, frames: &[Vec<Argb<u8>>]) -> Vec<u8> {
            let (_turn, gpu) = crate::test_gpu();
            let _shared = share_until_drop(&gpu);
            let mut stage = stage(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            // A software adapter hands segcam a decoded frame's pixels.
            stage.software = true;
            for (f, pixels) in frames.iter().enumerate() {
                let time = f as f64 / 60.0;
                stage.render(&gpu, Input::Ram(pixels), values, time, Some(60.0));
            }
            stage.output().read_rgba8(&gpu)
        }

        fn has_box(rgba: &[u8]) -> bool {
            rgba.as_chunks::<4>().0.iter().any(|p| p[..3] == BOX)
        }

        /// Whether the picture is partly cut out: some pixels opaque, some transparent.
        fn is_masked(rgba: &[u8]) -> bool {
            let alphas = || rgba.as_chunks::<4>().0.iter().map(|p| p[3]);
            alphas().any(|a| a == 0) && alphas().any(|a| a == 255)
        }

        fn moving_bar() -> Vec<Vec<Argb<u8>>> {
            Vec::from_fn(20, bar)
        }

        #[test]
        fn overlay_draws_boxes_every_frame() {
            let outputs = from_texture(&values(&[("output", ParamValue::Int(0))]), &moving_bar());
            for (f, output) in outputs.iter().enumerate().skip(WARM_UP) {
                assert!(has_box(output), "frame {f} has no box");
            }
        }

        #[test]
        fn motion_matte_masks_every_frame() {
            let outputs = from_texture(&values(&[("output", ParamValue::Int(1))]), &moving_bar());
            for (f, output) in outputs.iter().enumerate().skip(WARM_UP) {
                assert!(is_masked(output), "frame {f} isn't masked");
            }
        }

        #[test]
        fn box_matte_masks_every_frame() {
            let outputs = from_texture(&values(&[("output", ParamValue::Int(2))]), &moving_bar());
            for (f, output) in outputs.iter().enumerate().skip(WARM_UP) {
                assert!(is_masked(output), "frame {f} isn't masked");
            }
        }

        #[test]
        fn threshold_view_draws_boxes() {
            let threshold = [
                ("output", ParamValue::Int(0)),
                ("detect", ParamValue::Int(1)),
                ("level", ParamValue::Int(120)),
            ];
            let outputs = from_texture(&values(&threshold), &moving_bar());
            for (f, output) in outputs.iter().enumerate().skip(WARM_UP) {
                assert!(has_box(output), "frame {f} has no box");
            }
        }

        /// With eyes and mouth on, the frame is read back only where faces read pixels. macOS
        /// runs faces in Vision, outside this test.
        #[cfg(not(target_os = "macos"))]
        #[test]
        fn face_overlay_draws_boxes_every_frame() {
            segcam_motion::faces::start();
            segcam_motion::faces::wait();
            assert!(segcam_motion::faces::runs_on().is_some(), "no face models");
            let faces = [
                ("output", ParamValue::Int(0)),
                ("eyes", ParamValue::Bool(true)),
                ("mouth", ParamValue::Bool(true)),
            ];
            let run = run_from_texture(&values(&faces), &moving_bar());
            let on_gpu = faces_on_gpu(&crate::test_gpu().1);
            assert_eq!(run.read_back, !on_gpu, "frame read back");
            for (f, output) in run.outputs.iter().enumerate().skip(WARM_UP) {
                assert!(has_box(output), "frame {f} has no box");
            }
        }

        mod held_frame {
            use super::*;

            /// The held frame, frame 10 of the moving bar at 60 fps, after Overlay drew frames 0 to
            /// 10. Each render's output is read, which waits for the GPU as a host's frame pacing
            /// does: grids that come back more than two renders late are dropped, and a burst of
            /// renders would leave the analysis without its background.
            struct HeldFrame {
                stage: CpuStage,
                input: Frame,
                time: f64,
            }

            impl HeldFrame {
                fn after_overlay(gpu: &Gpu) -> Self {
                    let mut stage = stage(gpu);
                    segcam_motion::gpu::status().expect("segcam draws on the shared device");
                    let input = Frame::new(gpu, SIZE.0, SIZE.1, crate::effects::FRAME_FORMAT);
                    let overlay = values(&[("output", ParamValue::Int(0))]);
                    let held = 10;
                    for (f, pixels) in moving_bar().iter().enumerate().take(held + 1) {
                        write_pixels(gpu, &input, pixels);
                        let time = f as f64 / 60.0;
                        stage.render(gpu, Input::Gpu(&input), &overlay, time, Some(60.0));
                        stage.output().read_rgba8(gpu);
                    }
                    let time = held as f64 / 60.0;
                    Self { stage, input, time }
                }

                /// Renders Swarm with `mirror`, `level` and `trail`, and returns whether windows show.
                /// Renders Swarm with `mirror`, `level` and `trail`, and returns the output.
                fn swarm(&mut self, gpu: &Gpu, mirror: bool, level: i32, trail: i32) -> Vec<u8> {
                    let swarm = values(&[
                        ("output", ParamValue::Int(3)),
                        ("mirror", ParamValue::Bool(mirror)),
                        ("level", ParamValue::Int(level)),
                        ("trail", ParamValue::Int(trail)),
                    ]);
                    let input = Input::Gpu(&self.input);
                    self.stage.render(gpu, input, &swarm, self.time, Some(60.0));
                    self.stage.output().read_rgba8(gpu)
                }
            }

            /// Whether a swarm output shows windows over its transparent backdrop.
            fn has_windows(rgba: &[u8]) -> bool {
                rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 0)
            }

            /// Renders on the held frame before a change's windows must show: the grid comes back a
            /// render or two after it starts.
            const HELD_TURNS: i32 = 8;

            /// On a held frame after Overlay: Swarm, then Swarm mirrored, then a new detection level,
            /// each draws windows within a few renders. A trail of 8 or 9 frames by turns makes every
            /// turn render. A mirrored output must differ from the plain one of the same trail, so a
            /// plain pile still on screen doesn't pass.
            #[test]
            fn swarm_draws_windows() {
                let (_turn, gpu) = crate::test_gpu();
                let _shared = share_until_drop(&gpu);
                let mut held = HeldFrame::after_overlay(&gpu);
                let trail = |turn: i32| 8 + turn % 2;
                // The plain output of each trail, once windows show.
                let mut plain = [Vec::new(), Vec::new()];
                for turn in 0..HELD_TURNS + 1 {
                    let output = held.swarm(&gpu, false, 170, trail(turn));
                    if has_windows(&output) {
                        plain[(turn % 2) as usize] = output;
                    }
                }
                let both = plain.iter().all(|output| !output.is_empty());
                assert!(
                    both,
                    "no plain windows of both trails in {HELD_TURNS} renders"
                );
                let mirrored = (0..HELD_TURNS).any(|turn| {
                    let output = held.swarm(&gpu, true, 170, trail(turn));
                    has_windows(&output) && output != plain[(turn % 2) as usize]
                });
                assert!(mirrored, "no mirrored windows in {HELD_TURNS} renders");
                let level = (0..HELD_TURNS)
                    .any(|turn| has_windows(&held.swarm(&gpu, true, 120, trail(turn))));
                assert!(level, "no windows for a new level in {HELD_TURNS} renders");
            }

            /// The one render of a switch to Mirror on a held frame never shows the plain pile. It
            /// draws mirrored windows when a grid is back. When the render before took its own grid
            /// back, none is, and it draws an empty swarm.
            #[test]
            fn mirror_switch_hides_plain_pile() {
                let (_turn, gpu) = crate::test_gpu();
                let _shared = share_until_drop(&gpu);
                let mut held = HeldFrame::after_overlay(&gpu);
                let plain = (0..HELD_TURNS)
                    .any(|turn| has_windows(&held.swarm(&gpu, false, 170, 8 + turn % 2)));
                // The plain output of the trail the mirrored renders keep.
                let before = held.swarm(&gpu, false, 170, 8);
                assert!(
                    plain && has_windows(&before),
                    "no windows before the switch"
                );
                let after = held.swarm(&gpu, true, 170, 8);
                assert_ne!(after, before, "the plain pile is still on screen");
            }

            /// The stage renders a held frame with unchanged values once, so a Swarm change must
            /// draw in its own render.
            #[test]
            fn renders_once() {
                let (_turn, gpu) = crate::test_gpu();
                let _shared = share_until_drop(&gpu);
                let mut held = HeldFrame::after_overlay(&gpu);
                let swarm = values(&[("output", ParamValue::Int(3))]);
                let mut render = || {
                    let input = Input::Gpu(&held.input);
                    held.stage
                        .render(&gpu, input, &swarm, held.time, Some(60.0))
                };
                assert!(render().new_picture, "the first Swarm render didn't draw");
                assert!(!render().new_picture, "an unchanged render drew again");
            }
        }

        /// Faces only finds nothing in the bar, so Overlay draws the frame alone.
        #[test]
        fn faces_only_view_draws_opaque_frame() {
            let faces_only = [
                ("output", ParamValue::Int(0)),
                ("detect", ParamValue::Int(2)),
            ];
            let outputs = from_texture(&values(&faces_only), &moving_bar());
            let last = outputs.last().unwrap();
            let opaque = last.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
            assert!(opaque, "the frame isn't the backdrop");
        }

        /// A still frame gives every analysis the same marks, so the texture path's lag
        /// doesn't show and its picture equals the pixel path's. Labels would name the
        /// analysed frame, so they are off.
        mod still {
            use super::*;

            fn pictures(output: i32) -> (Vec<u8>, Vec<u8>) {
                let values = values(&[
                    ("output", ParamValue::Int(output)),
                    ("detect", ParamValue::Int(1)),
                    ("level", ParamValue::Int(120)),
                    ("labels", ParamValue::Bool(false)),
                ]);
                let frames = vec![bar(4); 10];
                let texture = from_texture(&values, &frames).pop().unwrap();
                (texture, from_pixels(&values, &frames))
            }

            #[test]
            fn overlay_matches_pixel_path() {
                let (texture, pixels) = pictures(0);
                assert!(has_box(&pixels), "no box drawn");
                assert!(texture == pixels, "the pictures differ");
            }

            #[test]
            fn motion_matte_matches_pixel_path() {
                let (texture, pixels) = pictures(1);
                assert!(is_masked(&pixels), "the picture isn't masked");
                assert!(texture == pixels, "the pictures differ");
            }

            #[test]
            fn box_matte_matches_pixel_path() {
                let (texture, pixels) = pictures(2);
                assert!(is_masked(&pixels), "the picture isn't masked");
                assert!(texture == pixels, "the pictures differ");
            }
        }
    }
}
