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
    #[cfg(windows)]
    use segcam_motion::SegcamMotion;
    #[cfg(windows)]
    use vfx_core::CpuEffect as _;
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

        fn swarm() -> ParamValues {
            let mut values = ParamValues::new(SegcamMotion::default().params());
            for (name, value) in [
                ("output", ParamValue::Int(3)),
                ("detect", ParamValue::Int(0)),
                ("eyes", ParamValue::Bool(false)),
                ("mouth", ParamValue::Bool(false)),
                ("background", ParamValue::Int(4)),
                ("trail", ParamValue::Int(8)),
            ] {
                values.set(name, value).expect(name);
            }
            values
        }

        fn stage(gpu: &Gpu) -> CpuStage {
            let make = || Processor::Cpu(Box::new(SegcamMotion::default()));
            let effect = CpuInstance::new(make, true).expect("a CPU effect");
            CpuStage::new(gpu, effect, (SIZE.0 as u32, SIZE.1 as u32))
        }

        fn render(stage: &mut CpuStage, gpu: &Gpu, f: usize) -> RenderOutcome {
            let time = f as f64 / 60.0;
            let pixels = frame(f);
            stage.render(gpu, Input::Ram(&pixels), &swarm(), time, Some(60.0))
        }

        /// What the stage showed across the removal: the outcome of the render right after it,
        /// and the last picture on the next device.
        struct Removal {
            failed: RenderOutcome,
            recovered: Vec<u8>,
        }

        fn remove_and_recover() -> Removal {
            let gpu = crate::warp_gpu();
            let shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let mut stage = stage(&gpu);
            for f in 0..BEFORE {
                render(&mut stage, &gpu, f);
            }
            let draw = stage.report().draw.unwrap_or_default();
            assert!(
                draw.starts_with("GPU"),
                "segcam drew on the {draw}, not on WARP"
            );
            vfx_host::remove_d3d12_device(&gpu.device).expect("removed");
            let failed = render(&mut stage, &gpu, BEFORE);
            stage.device_lost();
            drop(shared);
            let (released, on_device) = stage.release();
            drop((on_device, gpu));
            let gpu = crate::warp_gpu();
            let _shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the next device");
            let mut stage = CpuStage::restore(&gpu, released);
            for f in BEFORE + 1..=BEFORE + AFTER {
                render(&mut stage, &gpu, f);
            }
            let draw = stage.report().draw.unwrap_or_default();
            assert!(
                draw.starts_with("GPU"),
                "segcam drew on the {draw} on the next device"
            );
            let recovered = stage.output().read_rgba8(&gpu);
            Removal { failed, recovered }
        }

        /// Renders every frame on one device and returns the last picture.
        fn uninterrupted() -> Vec<u8> {
            let gpu = crate::warp_gpu();
            let _shared = share_until_drop(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let mut stage = stage(&gpu);
            for f in 0..=BEFORE + AFTER {
                render(&mut stage, &gpu, f);
            }
            stage.output().read_rgba8(&gpu)
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn removed_device_fails_render() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover();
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
            let recovered = remove_and_recover().recovered;
            assert!(
                recovered == uninterrupted(),
                "the picture after the removal"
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
            for test in ["removed_device_fails_render", "next_device_refills_trail"] {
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
}
