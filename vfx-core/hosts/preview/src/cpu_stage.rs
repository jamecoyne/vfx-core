//! Runs a [`CpuEffect`] in the preview: each render adds the input to a history of recent
//! frames (the preview hands over one frame at a time, as Resolume does) and renders on the CPU.
//!
//! `time` names the frame: a render at a new time adds the input as the next frame, one at
//! the same time renders that frame again (with whatever the parameters are now), and a
//! time earlier than the last starts the history over, as a seek back does. The effect is
//! kept between renders when it keeps state ([`vfx_host::CpuInstance`]).

#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use web_time::Instant;

use crate::effects::{FullscreenPass, RenderOutcome};
use vfx_core::cpu::{Argb, FrameSource, History, Image, ImageMut, ViewMut};
use vfx_core::{Context, Frame, FrameOut, Gpu, GpuFrame, ParamValues};
use vfx_host::{CpuInstance, by_rows};

/// How long reading a frame back may take. The limit applies to the poll and again to the map.
#[cfg(not(target_arch = "wasm32"))]
const READBACK_TIMEOUT: Duration = Duration::from_secs(1);

pub enum Input<'a> {
    Gpu(&'a Frame),
    /// A decoded frame in RAM; empty until the first arrives.
    #[cfg(not(target_arch = "wasm32"))]
    Ram(&'a [Argb<u8>]),
}

pub struct CpuStage {
    effect: CpuInstance,
    history: History<u8>,
    size: (u32, u32),
    /// The time of the newest frame in the history.
    last_time: Option<f64>,
    /// The last render, and what it was rendered with.
    rendered: Vec<Argb<u8>>,
    rendered_with: Option<ParamValues>,
    /// The last picture in RAM, and the same as RGBA for its upload. Empty when the effect drew
    /// the last picture straight into the output frame.
    shown: Vec<Argb<u8>>,
    upload_rgba: Vec<u8>,
    /// `upload_rgba` holds a picture the output frame doesn't have yet.
    upload_pending: bool,
    output: Frame,
    /// The effect drew the picture in the output frame, so RAM doesn't hold it.
    output_drawn_on_gpu: bool,
    reader: Option<GpuFrameReader>,
}

/// What [`CpuStage::release`] keeps in RAM: the effect, its history and the
/// last picture.
#[cfg(not(target_arch = "wasm32"))]
pub struct Released {
    effect: CpuInstance,
    history: History<u8>,
    size: (u32, u32),
    last_time: Option<f64>,
    rendered: Vec<Argb<u8>>,
    shown: Vec<Argb<u8>>,
    upload_rgba: Vec<u8>,
}

/// The output frame and reader [`CpuStage::release`] split off, on the lost
/// device.
#[cfg(not(target_arch = "wasm32"))]
pub struct OnDevice {
    _output: Frame,
    _reader: Option<GpuFrameReader>,
}

impl CpuStage {
    pub fn new(gpu: &Gpu, effect: CpuInstance, size: (u32, u32)) -> Self {
        let pixels = size.0 as usize * size.1 as usize;
        let mut history = History::default();
        history.resize(size.0 as i32, size.1 as i32);
        Self {
            effect,
            history,
            size,
            last_time: None,
            rendered: vec![Argb::default(); pixels],
            rendered_with: None,
            shown: Vec::new(),
            upload_rgba: vec![0; pixels * 4],
            upload_pending: false,
            output: Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm),
            output_drawn_on_gpu: false,
            reader: None,
        }
    }

    /// Tells the effect the shared device was lost
    /// ([`vfx_core::CpuEffect::device_lost`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn device_lost(&self) {
        self.effect.device_lost();
    }

    /// Splits off what's on the device, for a host whose device was lost. The
    /// effect and the history stay in RAM for [`CpuStage::restore`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn release(self) -> (Released, OnDevice) {
        let CpuStage {
            effect,
            history,
            size,
            last_time,
            rendered,
            rendered_with: _,
            shown,
            upload_rgba,
            upload_pending: _,
            output,
            output_drawn_on_gpu: _,
            reader,
        } = self;
        let released = Released {
            effect,
            history,
            size,
            last_time,
            rendered,
            shown,
            upload_rgba,
        };
        let on_device = OnDevice {
            _output: output,
            _reader: reader,
        };
        (released, on_device)
    }

    /// The stage on `gpu` again after [`CpuStage::release`]. The output starts
    /// black until the next render, which draws for the new device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn restore(gpu: &Gpu, released: Released) -> Self {
        let Released {
            effect,
            history,
            size,
            last_time,
            rendered,
            shown,
            upload_rgba,
        } = released;
        Self {
            effect,
            history,
            size,
            last_time,
            rendered,
            rendered_with: None,
            upload_pending: !shown.is_empty(),
            shown,
            upload_rgba,
            output: Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm),
            output_drawn_on_gpu: false,
            reader: None,
        }
    }

    /// Starts over for a new source, whose first frame may have the time of the last one here.
    pub fn restart(&mut self) {
        self.history.clear();
        self.effect.clear_history();
        self.last_time = None;
        self.rendered_with = None;
        // RAM holds nothing of the new source, so Record skips until it does, and its first picture
        // compares as new even if it equals the old one.
        self.shown.clear();
        self.upload_pending = false;
        self.output_drawn_on_gpu = false;
        // What the reader holds, on the GPU or on its way, belongs to the old source. When a loop
        // lands here the reader is out in `push_input`, and that stays valid.
        self.reader = None;
    }

    /// Follows a new frame size, keeping the effect and its GPU resources.
    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32)) {
        self.restart();
        let pixels = size.0 as usize * size.1 as usize;
        self.history.resize(size.0 as i32, size.1 as i32);
        self.size = size;
        self.rendered = vec![Argb::default(); pixels];
        self.shown = Vec::new();
        self.upload_rgba = vec![0; pixels * 4];
        self.upload_pending = false;
        self.output = Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm);
        self.output_drawn_on_gpu = false;
        self.reader = None;
    }

    pub fn output(&self) -> &Frame {
        &self.output
    }

    /// Whether the effect drew the last picture straight into the output frame.
    pub fn output_drawn_on_gpu(&self) -> bool {
        self.output_drawn_on_gpu
    }

    /// The last picture in RAM; empty until the first, and after one drawn into the output frame.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn shown(&self) -> &[Argb<u8>] {
        &self.shown
    }

    fn next_history_frame(
        &mut self,
        time: f64,
        values: &ParamValues,
        frame_rate: Option<f64>,
    ) -> &mut [Argb<u8>] {
        if self.last_time.is_some_and(|last| time < last) {
            self.restart();
        }
        self.last_time = Some(time);
        self.rendered_with = None;
        let before = self.effect.frames_before(values, frame_rate);
        let held = self.effect.frames_held(values, frame_rate);
        self.history.push_slot(before, held)
    }

    fn push_input(
        &mut self,
        gpu: &Gpu,
        input: Input,
        time: f64,
        values: &ParamValues,
        frame_rate: Option<f64>,
    ) {
        match input {
            Input::Gpu(frame) => {
                let mut reader = self
                    .reader
                    .take()
                    .unwrap_or_else(|| GpuFrameReader::new(gpu, self.size));
                let width = self.size.0 as usize;
                reader.read(gpu, frame, time, self.last_time, |time, rgba, pitch| {
                    let frame = self.next_history_frame(time, values, frame_rate);
                    by_rows(frame, width, |y, dst| {
                        let src = &rgba[y * pitch..][..width * 4];
                        for (dst, &[red, green, blue, alpha]) in
                            dst.iter_mut().zip(src.as_chunks::<4>().0)
                        {
                            *dst = Argb {
                                alpha,
                                red,
                                green,
                                blue,
                            };
                        }
                    });
                    self.history.drop_repeat();
                });
                self.reader = Some(reader);
            }
            #[cfg(not(target_arch = "wasm32"))]
            Input::Ram(pixels) => {
                if !pixels.is_empty() && self.last_time != Some(time) {
                    self.next_history_frame(time, values, frame_rate)
                        .copy_from_slice(pixels);
                    self.history.drop_repeat();
                }
            }
        }
    }

    /// Renders the newest frame again if anything changed since the last render, or if RAM has to
    /// hold a picture only the output frame has. Renders into the output frame when
    /// `texture_output` is set, and into RAM otherwise.
    fn render_newest(
        &mut self,
        gpu: &Gpu,
        values: &ParamValues,
        time: f64,
        frame_rate: Option<f64>,
        texture_output: bool,
    ) -> RenderOutcome {
        if !texture_output && self.output_drawn_on_gpu {
            self.rendered_with = None;
        }
        if self.rendered_with.as_ref() == Some(values) || self.history.is_empty() {
            return RenderOutcome::default();
        }
        let (w, h) = (self.size.0 as i32, self.size.1 as i32);
        let ctx = Context {
            frame: self.history.frame_number(),
            frame_rate,
            ..Context::at(time)
        };
        let count = self.history.len();
        let out = match texture_output {
            true => FrameOut::Texture(GpuFrame {
                gpu,
                frame: &self.output,
            }),
            false => FrameOut::Pixels(ImageMut::U8(ViewMut::from_pixels(&mut self.rendered, w, h))),
        };
        let started = Instant::now();
        let rendered = (self.effect).render(&mut self.history, count, out, values, &ctx);
        let render_time = Some(started.elapsed());
        // If the render panicked, the effect starts over and the stage shows what the render
        // drew. If it failed, the stage shows the input, and the next render tries this frame
        // again.
        if let Err(vfx_host::CpuRenderError::Render(_)) = rendered {
            self.show_newest_frame();
            return RenderOutcome {
                finished: false,
                new_picture: true,
                render_time,
            };
        }
        self.rendered_with = Some(values.clone());
        self.output_drawn_on_gpu = texture_output;
        if texture_output {
            // Empty, so the next picture in RAM compares as new and replaces this one on the GPU.
            self.shown.clear();
            return RenderOutcome {
                finished: true,
                new_picture: true,
                render_time,
            };
        }
        // The same picture again, as Swarm draws between analyses, needs no copy to the GPU.
        let new_picture = bytemuck::cast_slice::<_, u8>(&self.rendered)
            != bytemuck::cast_slice::<_, u8>(&self.shown);
        if new_picture {
            // `shown` starts empty; after that the two buffers trade places.
            std::mem::swap(&mut self.rendered, &mut self.shown);
            self.rendered.resize(self.shown.len(), Argb::default());
            let width = self.size.0 as usize;
            let shown = &self.shown;
            by_rows(&mut self.upload_rgba, width * 4, |y, dst| {
                let src = &shown[y * width..][..width];
                for (dst, p) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    *dst = [p.red, p.green, p.blue, p.alpha];
                }
            });
            self.upload_pending = true;
        }
        RenderOutcome {
            finished: true,
            new_picture,
            render_time,
        }
    }

    /// Shows the newest frame of the history as it came in, after a render failed.
    fn show_newest_frame(&mut self) {
        let width = self.size.0 as usize;
        let upload = &mut self.upload_rgba;
        let newest = self.history.len().saturating_sub(1);
        self.history.with_frame(newest, &mut |image| {
            let Some(Image::U8(frame)) = image else {
                return;
            };
            by_rows(upload, width * 4, |y, dst| {
                let src = frame.row(y as i32);
                for (dst, p) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    *dst = [p.red, p.green, p.blue, p.alpha];
                }
            });
        });
        self.output_drawn_on_gpu = false;
        self.shown.clear();
        self.upload_pending = true;
    }

    pub fn report(&self) -> vfx_core::Report {
        self.effect.report()
    }

    pub fn render(
        &mut self,
        gpu: &Gpu,
        input: Input,
        values: &ParamValues,
        time: f64,
        frame_rate: Option<f64>,
        texture_output: bool,
    ) -> RenderOutcome {
        self.push_input(gpu, input, time, values, frame_rate);
        let rendered = self.render_newest(gpu, values, time, frame_rate, texture_output);
        if self.history.is_empty() {
            // Nothing read back yet (the web build reads a frame late): show the input.
            if let Some(reader) = &self.reader {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.copy_texture_to_texture(
                    reader.eight_bit.texture.as_image_copy(),
                    self.output.texture.as_image_copy(),
                    self.output.texture.size(),
                );
                gpu.queue.submit(Some(encoder.finish()));
            }
        } else if std::mem::take(&mut self.upload_pending) {
            self.output.write(gpu, &self.upload_rgba);
        }
        rendered
    }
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

/// Frames a browser may have on their way back at once. A map takes more than a screen refresh,
/// so with fewer the render rate falls below the source's; each one more costs a buffer, and the
/// output can run this many frames behind the input.
#[cfg(target_arch = "wasm32")]
const MAX_IN_FLIGHT: usize = 3;

/// Reads input frames back to the CPU. On the desktop it waits for each one, so every frame
/// reaches the history. Browsers can't wait on the GPU, so the web build maps each frame without
/// waiting and takes it at a later render, in order.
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

/// A frame copied and being mapped: its time, its buffer and how the map went.
#[cfg(target_arch = "wasm32")]
struct InFlight {
    time: f64,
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
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pitch = (size.0 * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            buffer: new_readback_buffer(gpu, pitch, size.1),
            eight_bit: Frame::new(gpu, size.0, size.1, format),
            pass: FullscreenPass::new(
                &gpu.device,
                EIGHT_BIT_WGSL,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                format,
            ),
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

    /// Hands `f` the mapped `buffer` as RGBA rows `pitch` bytes apart, with the time of the
    /// frame in it, then unmaps it.
    fn with_mapped_rows(
        &self,
        buffer: &wgpu::Buffer,
        time: f64,
        f: impl FnOnce(f64, &[u8], usize),
    ) {
        // A device lost since the map skips the frame; the app reports it on its next draw.
        let Ok(data) = buffer.slice(..).get_mapped_range() else {
            return;
        };
        f(time, &data, self.pitch as usize);
        drop(data);
        buffer.unmap();
    }

    /// Reads the input back if it is a new frame (a time other than `last`) and hands it
    /// to `f` as RGBA rows `pitch` bytes apart, with the time it was rendered at.
    /// The buffer is unmapped again when this returns.
    #[cfg(not(target_arch = "wasm32"))]
    fn read(
        &mut self,
        gpu: &Gpu,
        input: &Frame,
        time: f64,
        last: Option<f64>,
        f: impl FnOnce(f64, &[u8], usize),
    ) {
        if last == Some(time) {
            return;
        }
        self.copy_to_buffer(gpu, input, &self.buffer);
        let (tx, rx) = std::sync::mpsc::channel();
        self.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        // A frame that isn't back in time, or that comes from a device lost just now, is skipped.
        // The app reports a loss on its next draw. D3D12 finishes a poll on a removed device
        // without noticing the loss, so the map may never answer. A buffer that is still being
        // mapped can't be mapped again, so the next read needs a new buffer.
        let wait = wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(READBACK_TIMEOUT),
        };
        if vfx_core::poll_device(&gpu.device, wait).is_err() {
            self.buffer = new_readback_buffer(gpu, self.pitch, input.height);
            return;
        }
        match rx.recv_timeout(READBACK_TIMEOUT) {
            Ok(Ok(())) => self.with_mapped_rows(&self.buffer, time, f),
            _ => self.buffer = new_readback_buffer(gpu, self.pitch, input.height),
        }
    }

    /// Starts reading the input back if it is a new frame, room permitting, and hands `f` the
    /// oldest frame that has arrived, if any.
    #[cfg(target_arch = "wasm32")]
    fn read(
        &mut self,
        gpu: &Gpu,
        input: &Frame,
        time: f64,
        last: Option<f64>,
        f: impl FnOnce(f64, &[u8], usize),
    ) {
        use std::sync::atomic::{AtomicU8, Ordering};
        let new_frame = last != Some(time) && self.newest_copied != Some(time);
        if new_frame && self.in_flight.len() < MAX_IN_FLIGHT {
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
            self.in_flight.push_back(InFlight {
                time,
                buffer,
                state,
            });
        }
        while let Some(oldest) = self.in_flight.front() {
            match oldest.state.load(Ordering::Acquire) {
                MAP_PENDING => return, // on its way; a later render looks again
                MAP_DONE => {
                    let flight = self.in_flight.pop_front().expect("just looked");
                    self.with_mapped_rows(&flight.buffer, flight.time, f);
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
    use crate::catalog::{self, find};
    use segcam_motion::SegcamMotion;
    use vfx_core::cpu::{Channel, FrameSource, Image};
    use vfx_core::{CpuEffect as _, ParamValue, Processor};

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
        gpu.share();
        let effect = CpuInstance::new(texture_holder, true).expect("a kept CPU effect");
        let stage = CpuStage::new(&gpu, effect, (16, 16));

        vfx_host::remove_d3d12_device(&gpu.device).expect("removed");
        Gpu::unshare();
        let (released, on_device) = stage.release();
        drop((on_device, gpu));
        assert!(!crate::warp_offered(), "the effect doesn't hold the device");
        released.effect.device_lost();
        assert!(crate::wait_for_warp(), "the effect kept the removed device");
    }

    /// Runs segcam's swarm on WARP through a device removed by `RemoveDevice`, with the host's
    /// recovery: release the stage, share the next device, restore. The tests run in a child
    /// process, with `WGPU_ADAPTER_NAME` naming WARP.
    #[cfg(windows)]
    mod removal {
        use super::*;

        const SIZE: (usize, usize) = (160, 90);
        /// How many frames render before the removal, and again after it on the next device:
        /// more than the trail, whose tiles go with the removed device.
        const BEFORE: usize = 10;
        const AFTER: usize = 10;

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
            stage.render(gpu, Input::Ram(&pixels), &swarm(), time, Some(60.0), true)
        }

        /// What the stage showed across the removal: the outcome of the render right after it,
        /// the picture that render put up, and the last picture on the next device.
        struct Removal {
            failed: RenderOutcome,
            shown: Vec<u8>,
            recovered: Vec<u8>,
        }

        fn remove_and_recover() -> Removal {
            let gpu = crate::warp_gpu();
            gpu.share();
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
            let shown = stage.upload_rgba.clone();
            stage.device_lost();
            Gpu::unshare();
            let (released, on_device) = stage.release();
            drop((on_device, gpu));
            let gpu = crate::warp_gpu();
            gpu.share();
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
            drop(stage);
            Gpu::unshare();
            Removal {
                failed,
                shown,
                recovered,
            }
        }

        /// Renders every frame on one device and returns the last picture.
        fn uninterrupted() -> Vec<u8> {
            let gpu = crate::warp_gpu();
            gpu.share();
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let mut stage = stage(&gpu);
            for f in 0..=BEFORE + AFTER {
                render(&mut stage, &gpu, f);
            }
            let picture = stage.output().read_rgba8(&gpu);
            drop(stage);
            Gpu::unshare();
            picture
        }

        #[test]
        #[ignore = "run by removal::removal_tests_pass_in_child"]
        fn failed_render_shows_input() {
            let _turn = crate::test_gpu().0;
            let removal = remove_and_recover();
            let input: Vec<u8> = (frame(BEFORE).iter())
                .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
                .collect();
            assert!(
                !removal.failed.finished,
                "the render on the removed device drew"
            );
            assert!(removal.failed.new_picture);
            assert!(removal.shown == input, "the input isn't up");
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
            for test in ["failed_render_shows_input", "next_device_refills_trail"] {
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
                red: (i / 2) as u8,
                green: !(i as u8),
                blue: (i * 7) as u8,
            })
            .collect()
    }

    #[test]
    fn decoded_frame_reaches_history() {
        let (_turn, gpu) = crate::test_gpu();
        let mut controls = crate::controls::Controls::default();
        controls.effect = find("segcam").unwrap();
        let values = controls.values().clone();
        let make = catalog::entries()[controls.effect].make;
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        let mut stage = CpuStage::new(&gpu, effect, (64, 48));
        let decoded = varied_pixels(64, 48);

        stage.push_input(&gpu, Input::Ram(&[]), 0.0, &values, None);
        assert!(stage.history.is_empty(), "nothing has arrived yet");
        stage.push_input(&gpu, Input::Ram(&decoded), 0.0, &values, None);
        stage.push_input(&gpu, Input::Ram(&decoded), 0.0, &values, None);
        assert_eq!(stage.history.frame_number(), 0);

        let mut seen = Vec::new();
        stage.history.with_frame(0, &mut |image| {
            let Some(Image::U8(view)) = image else {
                panic!("8 bit frames");
            };
            for y in 0..view.height {
                seen.extend_from_slice(view.row(y));
            }
        });
        assert_eq!(seen, decoded);
        assert!(stage.reader.is_none(), "RAM frames need no readback");
    }

    /// In a process of its own: the device has to be shared before segcam opens one, and segcam
    /// opens one once per process.
    #[test]
    #[cfg_attr(
        not(target_os = "macos"),
        ignore = "needs a hardware GPU adapter; Windows and Linux CI have only software adapters"
    )]
    fn output_frame_matches_ram_path_in_own_process() {
        let test = "cpu_stage::tests::output_frame_matches_ram_path";
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--ignored"])
            .status()
            .unwrap();
        assert!(status.success());
    }

    /// A segcam stage that showed one grey frame and was then restarted, with its values and the
    /// picture it showed.
    fn restarted_stage(gpu: &Gpu) -> (CpuStage, ParamValues, Vec<Argb<u8>>) {
        segcam_motion::gpu::status().expect("an adapter for segcam");
        let make = || Processor::Cpu(Box::new(SegcamMotion::default()));
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        let mut stage = CpuStage::new(gpu, effect, (32, 32));
        let mut values = ParamValues::new(SegcamMotion::default().params());
        // Overlay: segcam draws nothing until its device is open, which the wait above covers.
        for (name, value) in [
            ("output", ParamValue::Int(0)),
            ("detect", ParamValue::Int(0)),
            ("eyes", ParamValue::Bool(false)),
            ("mouth", ParamValue::Bool(false)),
        ] {
            values.set(name, value).expect(name);
        }
        let input = Frame::new(gpu, 32, 32, crate::effects::FRAME_FORMAT);
        input.write(gpu, bytemuck::cast_slice(&vec![0.5f32; 32 * 32 * 4]));
        stage.render(gpu, Input::Gpu(&input), &values, 0.0, None, false);
        let old = stage.shown().to_vec();
        assert_eq!(old.len(), 32 * 32);
        stage.restart();
        (stage, values, old)
    }

    /// After a switch to a new source of the same size, Record has nothing until a new frame.
    #[test]
    fn restart_clears_shown_picture() {
        let (_turn, gpu) = crate::test_gpu();
        let (mut stage, values, _) = restarted_stage(&gpu);
        assert!(stage.shown().is_empty());
        assert!(stage.reader.is_none());
        let waiting = stage.render(&gpu, Input::Ram(&[]), &values, 0.0, None, false);
        assert!(!waiting.new_picture);
        assert!(stage.shown().is_empty());
    }

    #[test]
    fn restart_accepts_picture_equal_to_old() {
        let (_turn, gpu) = crate::test_gpu();
        let (mut stage, values, old) = restarted_stage(&gpu);
        let first = stage.render(&gpu, Input::Ram(&old), &values, 0.0, None, false);
        assert!(first.new_picture);
        let p = old[0];
        assert_eq!(
            stage.output().read_rgba8(&gpu)[..4],
            [p.red, p.green, p.blue, p.alpha]
        );
    }

    /// An overlay drawn on the CPU and uploaded into the output frame by the effect gives the
    /// same picture as the same render kept in RAM.
    #[test]
    fn overlay_upload_matches_ram_path() {
        let (_turn, gpu) = crate::test_gpu();
        let (w, h) = (96usize, 54usize);
        segcam_motion::gpu::status().expect("an adapter for segcam");
        let make = || Processor::Cpu(Box::new(SegcamMotion::default()));
        let stage = || {
            let effect = CpuInstance::new(make, true).expect("a CPU effect");
            CpuStage::new(&gpu, effect, (w as u32, h as u32))
        };
        let (mut uploaded, mut in_ram) = (stage(), stage());
        let mut values = ParamValues::new(SegcamMotion::default().params());
        for (name, value) in [
            ("output", ParamValue::Int(0)),
            ("detect", ParamValue::Int(0)),
        ] {
            values.set(name, value).expect(name);
        }
        for f in 0..8 {
            let pixels: Vec<Argb<u8>> = (0..w * h)
                .map(|i| {
                    let inside = (10 + f * 6..30 + f * 6).contains(&(i % w));
                    let v = if inside { 230 } else { 40 + (i / w) as u8 };
                    Argb {
                        alpha: 255,
                        red: v,
                        green: v / 2,
                        blue: 255 - v,
                    }
                })
                .collect();
            let time = f as f64 / 60.0;
            uploaded.render(&gpu, Input::Ram(&pixels), &values, time, Some(60.0), true);
            in_ram.render(&gpu, Input::Ram(&pixels), &values, time, Some(60.0), false);
            let want: Vec<u8> = (in_ram.shown().iter())
                .flat_map(|p| [p.red, p.green, p.blue, p.alpha])
                .collect();
            assert!(uploaded.output().read_rgba8(&gpu) == want, "frame {f}");
        }
    }

    /// A swarm drawn straight into the output frame against the same swarm kept in RAM, then the
    /// switch Record makes, to RAM on the frame already shown.
    #[test]
    #[ignore = "run by output_frame_matches_ram_path_in_own_process"]
    fn output_frame_matches_ram_path() {
        let (_turn, gpu) = crate::test_gpu();
        assert_ne!(
            gpu.device.adapter_info().device_type,
            wgpu::DeviceType::Cpu,
            "needs a hardware GPU adapter"
        );
        gpu.share();
        segcam_motion::gpu::status().expect("segcam draws on the shared device");
        let (w, h) = (320usize, 180usize);
        let make = || Processor::Cpu(Box::new(SegcamMotion::default()));
        let stage = || {
            let effect = CpuInstance::new(make, true).expect("a CPU effect");
            CpuStage::new(&gpu, effect, (w as u32, h as u32))
        };
        let (mut drawn, mut in_ram) = (stage(), stage());
        let mut values = ParamValues::new(SegcamMotion::default().params());
        for (name, value) in [
            ("output", ParamValue::Int(3)),
            ("detect", ParamValue::Int(0)),
            ("eyes", ParamValue::Bool(false)),
            ("mouth", ParamValue::Bool(false)),
            ("background", ParamValue::Int(4)),
            ("trail", ParamValue::Int(12)),
            ("max_tiles", ParamValue::Int(30)),
        ] {
            values.set(name, value).expect(name);
        }
        let same_picture = |out: &[u8], ram: &[Argb<u8>], at: &str| {
            assert_eq!(out.len(), ram.len() * 4, "{at}");
            for (rgba, p) in out.as_chunks::<4>().0.iter().zip(ram) {
                let want = [p.red, p.green, p.blue, p.alpha];
                for (got, want) in rgba.iter().zip(want) {
                    assert!(got.abs_diff(want) <= 1, "{at}: {rgba:?} for {want}");
                }
            }
        };

        let mut drawn_frames = 0;
        for f in 0..24 {
            let square = 10 + f * 7;
            let pixels: Vec<Argb<u8>> = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let inside = (square..square + 30).contains(&x) && (60..100).contains(&y);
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
                .collect();
            let time = f as f64 / 60.0;
            drawn.render(&gpu, Input::Ram(&pixels), &values, time, Some(60.0), true);
            in_ram.render(&gpu, Input::Ram(&pixels), &values, time, Some(60.0), false);
            drawn_frames += u32::from(drawn.output_drawn_on_gpu());
            same_picture(
                &drawn.output().read_rgba8(&gpu),
                in_ram.shown(),
                &format!("frame {f}"),
            );
        }
        assert!(drawn_frames > 0, "no frame was drawn into the output frame");
        assert!(drawn.output_drawn_on_gpu(), "the last frame stayed in RAM");
        assert!(drawn.shown().is_empty());

        // Nothing changed, and RAM still has to come up with the picture on screen.
        let frame = vec![Argb::default(); w * h];
        let last = 23.0 / 60.0;
        drawn.render(&gpu, Input::Ram(&frame), &values, last, Some(60.0), false);
        assert!(!drawn.output_drawn_on_gpu());
        same_picture(
            &drawn.output().read_rgba8(&gpu),
            drawn.shown(),
            "back in RAM",
        );
        same_picture(
            &in_ram.output().read_rgba8(&gpu),
            drawn.shown(),
            "the same picture",
        );
    }

    /// A frame read from a lost device is skipped, on the main thread, with no panic.
    #[test]
    fn lost_device_read_skips_frame() {
        let (_turn, gpu) = crate::test_gpu();
        let _faults = vfx_core::DeviceFaults::watch(&gpu.device);
        let make = || Processor::Cpu(Box::new(SegcamMotion::default()));
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        let mut stage = CpuStage::new(&gpu, effect, (32, 32));
        let values = ParamValues::new(SegcamMotion::default().params());
        let input = Frame::new(&gpu, 32, 32, crate::effects::FRAME_FORMAT);
        input.write(&gpu, bytemuck::cast_slice(&vec![0.5f32; 32 * 32 * 4]));
        stage.push_input(&gpu, Input::Gpu(&input), 0.0, &values, None);
        assert_eq!(stage.history.len(), 1);

        // Another picture, so only the failed read keeps it from counting as a frame.
        input.write(&gpu, bytemuck::cast_slice(&vec![0.75f32; 32 * 32 * 4]));
        gpu.device.destroy();
        stage.push_input(&gpu, Input::Gpu(&input), 1.0, &values, None);
        assert_eq!(
            stage.history.frame_number(),
            0,
            "the frame read back nothing"
        );
    }

    /// Within 1 level of the float readback: the GPU rounds a tie its own way.
    #[test]
    fn float_frame_matches_rgba8_readback() {
        let (_turn, gpu) = crate::test_gpu();
        let mut controls = crate::controls::Controls::default();
        controls.effect = find("segcam").unwrap();
        let values = controls.values().clone();
        let make = catalog::entries()[controls.effect].make;
        let effect = CpuInstance::new(make, true).expect("a CPU effect");
        let (w, h) = (256usize, 64usize);
        let mut stage = CpuStage::new(&gpu, effect, (w as u32, h as u32));

        let float: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = (i % 4096) as f32 / 4095.0;
                [v, 1.0 - v, v * 0.5, 0.25 + v * 0.75]
            })
            .collect();
        let input = Frame::new(&gpu, w as u32, h as u32, crate::effects::FRAME_FORMAT);
        input.write(&gpu, bytemuck::cast_slice(&float));
        stage.push_input(&gpu, Input::Gpu(&input), 0.0, &values, None);

        stage.history.with_frame(0, &mut |image| {
            let Some(Image::U8(view)) = image else {
                panic!("8 bit frames");
            };
            for y in 0..view.height {
                for (x, p) in view.row(y).iter().enumerate() {
                    let f = &float[(y as usize * w + x) * 4..][..4];
                    let got = [p.red, p.green, p.blue, p.alpha];
                    for (got, &f) in got.into_iter().zip(f) {
                        let want = i32::from(u8::from_unit(f));
                        assert!((i32::from(got) - want).abs() <= 1, "{got} for {f}");
                    }
                }
            }
        });
    }
}
