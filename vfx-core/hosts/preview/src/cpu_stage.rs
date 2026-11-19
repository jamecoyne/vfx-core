//! Runs a [`CpuEffect`] in the preview, one frame at a time. Each render gives the effect the
//! current frame as a texture, reads the frame's pixels back only when the effect asks for them,
//! and has the effect draw into the output texture.
//!
//! `time` names the frame: a render at a new time is the next frame, one at the same time renders
//! that frame again with the parameters as they are now, and an earlier time starts over, as a
//! seek back does. The effect is kept between renders when it keeps state
//! ([`vfx_host::CpuInstance`]).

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

/// How long after its first incomplete render a held picture keeps rendering again, since
/// the work an effect waits for may never come back. It covers the slowest work that ends, a
/// face model load on an integrated GPU, with room to spare; grids and face detections end
/// far sooner.
const MAX_INCOMPLETE_TIME: Duration = Duration::from_secs(40);

/// How many frame intervals a gap between two frames lasts before it counts as a pause, which
/// leaves the source's frame interval as it was.
const PAUSE_INTERVALS: u32 = 4;

/// The longest first gap of a source with no stated rate that counts as its frame interval.
/// A longer one, as between two dropped stills, is a pause.
const MAX_FRAME_INTERVAL: Duration = Duration::from_secs(1);

pub struct CpuStage {
    effect: CpuInstance,
    size: (u32, u32),
    /// The time of the newest frame, and its number since the source started.
    last_time: Option<f64>,
    number: i64,
    /// What the last render was rendered with.
    rendered_with: Option<ParamValues>,
    /// When the effect first reported the picture of the time and values last rendered
    /// incomplete, `None` once a render of them reported it complete. Until
    /// [`MAX_INCOMPLETE_TIME`] after it, a held picture renders again.
    incomplete_since: Option<Instant>,
    /// When the source's newest frame, the time last rendered, first came.
    frame_arrived: Option<Instant>,
    /// The time between the source's last two frames.
    frame_interval: Option<Duration>,
    /// The time the stage goes by in place of the system's.
    #[cfg(test)]
    clock: Option<Instant>,
    /// How long after its frame came a picture counts as held, in place of one frame interval.
    #[cfg(test)]
    holds_after: Option<Duration>,
    /// The time an incomplete picture keeps rendering, in place of [`MAX_INCOMPLETE_TIME`].
    #[cfg(test)]
    incomplete_for: Option<Duration>,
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
            incomplete_since: None,
            frame_arrived: None,
            frame_interval: None,
            #[cfg(test)]
            clock: None,
            #[cfg(test)]
            holds_after: None,
            #[cfg(test)]
            incomplete_for: None,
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
        self.incomplete_since = None;
        self.frame_arrived = None;
        self.frame_interval = None;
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

    /// Renders the frame at `time` from `input`, unless it is the frame rendered last, the
    /// values are unchanged, and the effect reported that render's picture complete
    /// ([`vfx_core::Report::incomplete`]). A failed render shows the input, and the next render
    /// tries again.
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
        let unchanged = !new_frame && self.rendered_with.as_ref() == Some(values);
        // An incomplete picture renders again only while the source holds it: a playing
        // source brings its next frame first.
        let now = self.now();
        let repeat = unchanged
            && self
                .incomplete_since
                .is_some_and(|since| now.saturating_duration_since(since) < self.incomplete_for())
            && self.source_holds(frame_rate);
        if unchanged && !repeat {
            return RenderOutcome::default();
        }
        if !repeat {
            self.incomplete_since = None;
        }
        // A loop or a backward seek starts over first, so the new first frame keeps its arrival.
        if self.last_time.is_some_and(|last| time < last) {
            self.restart();
        }
        if new_frame {
            let pace = self.frame_interval.or(stated_interval(frame_rate));
            let gap = self
                .frame_arrived
                .map(|at| now.saturating_duration_since(at));
            self.frame_interval = match (gap, pace) {
                // A pause or a seek, not the source's pace.
                (Some(gap), Some(pace)) if gap > pace.saturating_mul(PAUSE_INTERVALS) => {
                    self.frame_interval
                }
                (Some(gap), None) if gap > MAX_FRAME_INTERVAL => None,
                _ => gap,
            };
            self.frame_arrived = Some(now);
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
                repeat,
                render_time,
            };
        }
        self.rendered_with = Some(values.clone());
        if !self.effect.report().incomplete {
            self.incomplete_since = None;
        } else if !repeat {
            self.incomplete_since = Some(self.now());
        }
        RenderOutcome {
            finished: true,
            new_picture: true,
            repeat,
            render_time,
        }
    }

    /// How long an incomplete held picture keeps rendering again.
    fn incomplete_for(&self) -> Duration {
        #[cfg(test)]
        if let Some(bound) = self.incomplete_for {
            return bound;
        }
        MAX_INCOMPLETE_TIME
    }

    /// Whether the source has brought no new frame for twice its frame interval, so a render
    /// of the same time is of a picture that holds. The interval is the one measured between
    /// its last two frames, which also covers a source slower than its stated rate, else the
    /// stated rate's. Twice, so a frame that comes a little late isn't taken for a pause. With
    /// neither, as for a still image or a stream's first frame, the picture counts as held.
    fn source_holds(&self, frame_rate: Option<f64>) -> bool {
        let Some(arrived) = self.frame_arrived else {
            return true;
        };
        let since = self.now().saturating_duration_since(arrived);
        #[cfg(test)]
        if let Some(after) = self.holds_after {
            return since >= after;
        }
        match self.frame_interval.or(stated_interval(frame_rate)) {
            Some(interval) => since > interval.saturating_mul(2),
            None => true,
        }
    }

    /// The time the stage goes by: a clock the test sets, or the system's.
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = self.clock {
            return now;
        }
        Instant::now()
    }
}

/// Draws `input` into `output` with `pass`.
/// The frame interval of `frame_rate`, or `None` for a rate with no interval a `Duration`
/// holds.
fn stated_interval(frame_rate: Option<f64>) -> Option<Duration> {
    let rate = frame_rate.filter(|rate| *rate > 0.0)?;
    Duration::try_from_secs_f64(rate.recip()).ok()
}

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

    /// A kept CPU effect whose renders report their picture incomplete as `incomplete` says
    /// for each render's count, and fail from render `fails_from` on.
    struct Unfinished {
        renders: u32,
        incomplete: fn(u32) -> bool,
        fails_from: u32,
    }

    impl vfx_core::CpuEffect for Unfinished {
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
            self.renders += 1;
            if self.renders >= self.fails_from {
                return Err(vfx_core::RenderError::Timeout);
            }
            Ok(())
        }

        fn report(&self) -> vfx_core::Report {
            let mut report = vfx_core::Report::default();
            report.incomplete = (self.incomplete)(self.renders);
            report
        }
    }

    /// How the stage treats an effect that reports its picture incomplete.
    mod incomplete_picture {
        use super::*;

        /// A stage for `make`'s effect whose picture counts as held after `holds_after`.
        fn stage_holding(gpu: &Gpu, make: fn() -> Processor, holds_after: Duration) -> CpuStage {
            let effect = CpuInstance::new(make, true).expect("a kept CPU effect");
            let mut stage = CpuStage::new(gpu, effect, (16, 16));
            stage.holds_after = Some(holds_after);
            stage
        }

        /// Renders frame 0 with no values until the stage skips a render, at most `limit`
        /// times, and returns the outcomes of the renders after the first.
        fn renders_after_first(stage: &mut CpuStage, gpu: &Gpu, limit: u32) -> Vec<RenderOutcome> {
            let pixels = varied_pixels(16, 16);
            let values = ParamValues::new(&[]);
            let mut render = || stage.render(gpu, Input::Ram(&pixels), &values, 0.0, Some(60.0));
            assert!(render().new_picture, "the first render didn't draw");
            (0..limit)
                .map(|_| render())
                .take_while(|outcome| outcome.new_picture)
                .collect()
        }

        /// A held picture renders again, flagged as a repeat, until it reports itself complete.
        #[test]
        fn held_repeats_until_complete() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |renders| renders <= 3,
                    fails_from: u32::MAX,
                }))
            };
            let mut stage = stage_holding(&gpu, make, Duration::ZERO);
            let repeats = renders_after_first(&mut stage, &gpu, 10);
            assert_eq!(repeats.len(), 3, "the fourth render reported complete");
            assert!(repeats.iter().all(|outcome| outcome.repeat));
        }

        /// A playing source's next frame comes first, so its unchanged render isn't repeated.
        #[test]
        fn playing_source_skips_repeat() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: u32::MAX,
                }))
            };
            let mut stage = stage_holding(&gpu, make, Duration::from_secs(3600));
            assert!(renders_after_first(&mut stage, &gpu, 10).is_empty());
        }

        /// Without a frame rate, as for a stream, the time between the source's last two frames
        /// sets when the picture counts as held: a render before twice that time isn't repeated,
        /// one after it is.
        #[test]
        fn stream_interval_sets_held() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: u32::MAX,
                }))
            };
            let effect = CpuInstance::new(make, true).expect("a kept CPU effect");
            let mut stage = CpuStage::new(&gpu, effect, (16, 16));
            let pixels = varied_pixels(16, 16);
            let values = ParamValues::new(&[]);
            let start = Instant::now();
            let interval = Duration::from_millis(33);
            let mut render_at = |time: f64, after: Duration| {
                stage.clock = Some(start + after);
                stage.render(&gpu, Input::Ram(&pixels), &values, time, None)
            };
            for (n, time) in [0.0, 1.0, 2.0].into_iter().enumerate() {
                assert!(render_at(time, interval * n as u32).new_picture);
            }
            let last = interval * 2;
            let between = render_at(2.0, last + interval);
            assert!(
                !between.new_picture,
                "repeated between two of the stream's frames"
            );
            let held = render_at(2.0, last + 3 * interval);
            assert!(held.repeat, "a held stream wasn't repeated");
        }

        /// A frame stepped to after a long pause counts as held after twice the frame interval
        /// it had before the pause, not twice the pause.
        #[test]
        fn step_after_pause_repeats() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: u32::MAX,
                }))
            };
            let effect = CpuInstance::new(make, true).expect("a kept CPU effect");
            let mut stage = CpuStage::new(&gpu, effect, (16, 16));
            let pixels = varied_pixels(16, 16);
            let values = ParamValues::new(&[]);
            let start = Instant::now();
            let interval = Duration::from_millis(33);
            let mut render_at = |time: f64, after: Duration| {
                stage.clock = Some(start + after);
                stage.render(&gpu, Input::Ram(&pixels), &values, time, Some(30.0))
            };
            for (n, time) in [0.0, 1.0, 2.0].into_iter().enumerate() {
                assert!(render_at(time, interval * n as u32).new_picture);
            }
            let step = interval * 2 + Duration::from_secs(60);
            assert!(render_at(3.0, step).new_picture, "the step didn't draw");
            let held = render_at(3.0, step + 3 * interval);
            assert!(held.repeat, "the stepped frame wasn't repeated");
        }

        /// A stage for a kept effect whose pictures never complete.
        fn never_complete(gpu: &Gpu) -> CpuStage {
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: u32::MAX,
                }))
            };
            let effect = CpuInstance::new(make, true).expect("a kept CPU effect");
            CpuStage::new(gpu, effect, (16, 16))
        }

        /// A source with no stated rate whose second frame comes long after its first, as a
        /// second still dropped after a while, holds that frame at once.
        #[test]
        fn late_second_frame_repeats() {
            let (_turn, gpu) = crate::test_gpu();
            let mut stage = never_complete(&gpu);
            let pixels = varied_pixels(16, 16);
            let values = ParamValues::new(&[]);
            let start = Instant::now();
            let mut render_at = |time: f64, after: Duration| {
                stage.clock = Some(start + after);
                stage.render(&gpu, Input::Ram(&pixels), &values, time, None)
            };
            assert!(render_at(0.0, Duration::ZERO).new_picture);
            let second = Duration::from_secs(30);
            assert!(
                render_at(1.0, second).new_picture,
                "the second frame didn't draw"
            );
            let held = render_at(1.0, second + Duration::from_millis(100));
            assert!(
                held.repeat,
                "the second frame waits for twice the gap before it"
            );
        }

        /// A loop of a playing file starts with a playing frame: its render again within a
        /// frame interval isn't a repeat.
        #[test]
        fn loop_start_plays() {
            let (_turn, gpu) = crate::test_gpu();
            let mut stage = never_complete(&gpu);
            let pixels = varied_pixels(16, 16);
            let values = ParamValues::new(&[]);
            let start = Instant::now();
            let interval = Duration::from_millis(33);
            let mut render_at = |time: f64, after: Duration| {
                stage.clock = Some(start + after);
                stage.render(&gpu, Input::Ram(&pixels), &values, time, Some(30.0))
            };
            for n in 0..3 {
                assert!(render_at(f64::from(n) / 30.0, interval * n).new_picture);
            }
            let looped = interval * 3;
            assert!(
                render_at(0.0, looped).new_picture,
                "the loop's first frame didn't draw"
            );
            let again = render_at(0.0, looped + interval / 2);
            assert!(!again.new_picture, "the loop's first frame counted as held");
        }

        /// The time an incomplete picture keeps rendering in the bound tests.
        const TEST_BOUND: Duration = Duration::from_millis(50);

        /// Renders after the first that a test allows before it counts the repeats as endless.
        const ENDLESS: u32 = 100_000;

        /// A picture that never completes stops rendering once the bound has passed since its
        /// first incomplete render.
        #[test]
        fn repeats_stop_at_bound() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: u32::MAX,
                }))
            };
            let mut stage = stage_holding(&gpu, make, Duration::ZERO);
            stage.incomplete_for = Some(TEST_BOUND);
            let started = Instant::now();
            let repeats = renders_after_first(&mut stage, &gpu, ENDLESS);
            assert!((repeats.len() as u32) < ENDLESS, "the repeats never ended");
            assert!(
                started.elapsed() >= TEST_BOUND,
                "the repeats ended before the bound"
            );
        }

        /// Repeats that fail stop at the bound too.
        #[test]
        fn failed_repeats_stop_at_bound() {
            let (_turn, gpu) = crate::test_gpu();
            let make = || {
                Processor::Cpu(Box::new(Unfinished {
                    renders: 0,
                    incomplete: |_| true,
                    fails_from: 2,
                }))
            };
            let mut stage = stage_holding(&gpu, make, Duration::ZERO);
            stage.incomplete_for = Some(TEST_BOUND);
            let started = Instant::now();
            let repeats = renders_after_first(&mut stage, &gpu, ENDLESS);
            assert!((repeats.len() as u32) < ENDLESS, "the repeats never ended");
            assert!(
                started.elapsed() >= TEST_BOUND,
                "the repeats ended before the bound"
            );
            assert!(repeats.iter().all(|outcome| !outcome.finished));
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

        /// While the source plays, segcam with faces renders each frame once: a render of the
        /// same time half a frame interval later isn't a repeat.
        #[test]
        fn playing_faces_skip_repeats() {
            let (_turn, gpu) = crate::test_gpu();
            let _shared = share_until_drop(&gpu);
            let mut stage = stage(&gpu);
            segcam_motion::gpu::status().expect("segcam draws on the shared device");
            let input = Frame::new(&gpu, SIZE.0, SIZE.1, crate::effects::FRAME_FORMAT);
            let faces = values(&[
                ("output", ParamValue::Int(3)),
                ("detect", ParamValue::Int(2)),
            ]);
            let start = Instant::now();
            let interval = Duration::from_millis(16);
            for f in 0..24 {
                write_pixels(&gpu, &input, &bar(f));
                let time = f as f64 / 60.0;
                let arrived = start + interval * f as u32;
                stage.clock = Some(arrived);
                let first = stage.render(&gpu, Input::Gpu(&input), &faces, time, Some(60.0));
                assert!(first.new_picture, "frame {f} wasn't drawn");
                stage.clock = Some(arrived + interval / 2);
                let again = stage.render(&gpu, Input::Gpu(&input), &faces, time, Some(60.0));
                assert!(
                    !again.new_picture,
                    "frame {f} was drawn twice while playing"
                );
            }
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
                frame_rate: f64,
            }

            impl HeldFrame {
                fn after_overlay(gpu: &Gpu) -> Self {
                    Self::held_at(gpu, 60.0, 10)
                }

                /// Frame `held` of the moving bar at `frame_rate`, after Overlay drew the
                /// frames up to it.
                fn held_at(gpu: &Gpu, frame_rate: f64, held: usize) -> Self {
                    let mut stage = stage(gpu);
                    // The renders come faster than a frame interval, and the picture holds.
                    stage.holds_after = Some(Duration::ZERO);
                    segcam_motion::gpu::status().expect("segcam draws on the shared device");
                    let input = Frame::new(gpu, SIZE.0, SIZE.1, crate::effects::FRAME_FORMAT);
                    let overlay = values(&[("output", ParamValue::Int(0))]);
                    for (f, pixels) in moving_bar().iter().enumerate().take(held + 1) {
                        write_pixels(gpu, &input, pixels);
                        let time = f as f64 / frame_rate;
                        stage.render(gpu, Input::Gpu(&input), &overlay, time, Some(frame_rate));
                        stage.output().read_rgba8(gpu);
                    }
                    let time = held as f64 / frame_rate;
                    Self {
                        stage,
                        input,
                        time,
                        frame_rate,
                    }
                }

                /// Renders Swarm with `mirror`, `level` and `trail`, and returns the output.
                fn swarm(&mut self, gpu: &Gpu, mirror: bool, level: i32, trail: i32) -> Vec<u8> {
                    self.render_swarm(gpu, mirror, level, trail);
                    self.stage.output().read_rgba8(gpu)
                }

                /// Renders Swarm with `mirror`, `level` and `trail`, and returns what the stage did.
                fn render_swarm(
                    &mut self,
                    gpu: &Gpu,
                    mirror: bool,
                    level: i32,
                    trail: i32,
                ) -> RenderOutcome {
                    let swarm = values(&[
                        ("output", ParamValue::Int(3)),
                        ("mirror", ParamValue::Bool(mirror)),
                        ("level", ParamValue::Int(level)),
                        ("trail", ParamValue::Int(trail)),
                    ]);
                    let input = Input::Gpu(&self.input);
                    self.stage
                        .render(gpu, input, &swarm, self.time, Some(self.frame_rate))
                }

                /// Renders plain Swarm by turns of trail 8 and 9 until windows show, at most
                /// [`HELD_TURNS`] times, and returns the output of trail 8, which the mirrored
                /// renders keep.
                fn plain_pile(&mut self, gpu: &Gpu) -> Vec<u8> {
                    for turn in 0..HELD_TURNS {
                        if has_windows(&self.swarm(gpu, false, 170, 8 + turn % 2)) {
                            break;
                        }
                    }
                    self.swarm(gpu, false, 170, 8)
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

            /// The held frame with plain windows showing, and that output.
            fn with_plain_windows(gpu: &Gpu) -> (HeldFrame, Vec<u8>) {
                let mut held = HeldFrame::after_overlay(gpu);
                let pile = held.plain_pile(gpu);
                assert!(has_windows(&pile), "no windows before the switch");
                (held, pile)
            }

            /// The one render of a switch to Mirror on a held frame never shows the plain pile.
            #[test]
            fn mirror_switch_hides_plain_pile() {
                let (_turn, gpu) = crate::test_gpu();
                let _shared = share_until_drop(&gpu);
                let (mut held, before) = with_plain_windows(&gpu);
                let after = held.swarm(&gpu, true, 170, 8);
                assert_ne!(after, before, "the plain pile is still on screen");
            }

            /// The renders of a switch to Mirror on a held frame, with nothing changing after it.
            mod incomplete {
                use super::*;

                /// Each render reports itself incomplete exactly while its output lacks windows:
                /// one whose render before took its own grid back has none to cut from.
                #[test]
                fn matches_missing_windows() {
                    let (_turn, gpu) = crate::test_gpu();
                    let _shared = share_until_drop(&gpu);
                    let (mut held, _) = with_plain_windows(&gpu);
                    for _ in 0..HELD_TURNS {
                        let output = held.swarm(&gpu, true, 170, 8);
                        let incomplete = held.stage.report().incomplete;
                        assert_eq!(incomplete, !has_windows(&output), "the report is wrong");
                        if !incomplete {
                            return;
                        }
                    }
                    panic!("still incomplete after {HELD_TURNS} renders");
                }

                /// The stage renders the switch again until the mirrored windows show.
                #[test]
                fn renders_until_windows() {
                    let (_turn, gpu) = crate::test_gpu();
                    let _shared = share_until_drop(&gpu);
                    let (mut held, before) = with_plain_windows(&gpu);
                    let shown = (0..HELD_TURNS)
                        .map(|_| held.swarm(&gpu, true, 170, 8))
                        .find(|output| has_windows(output));
                    let shown = shown.expect("no mirrored windows after the switch");
                    assert_ne!(shown, before, "the plain pile is still on screen");
                }

                /// After the render that reports itself complete, the stage skips the unchanged
                /// values.
                #[test]
                fn complete_stops_renders() {
                    let (_turn, gpu) = crate::test_gpu();
                    let _shared = share_until_drop(&gpu);
                    let (mut held, _) = with_plain_windows(&gpu);
                    let mut renders = 0;
                    while held.render_swarm(&gpu, true, 170, 8).new_picture {
                        held.stage.output().read_rgba8(&gpu);
                        renders += 1;
                        assert!(
                            renders <= HELD_TURNS,
                            "still rendering after {renders} renders"
                        );
                    }
                    assert!(
                        !held.stage.report().incomplete,
                        "it stopped while incomplete"
                    );
                }

                /// With no read between the renders, as a loop under load runs them, the
                /// repeats still end with the mirrored windows on screen.
                #[test]
                fn unread_renders_reach_windows() {
                    let (_turn, gpu) = crate::test_gpu();
                    let _shared = share_until_drop(&gpu);
                    let (mut held, before) = with_plain_windows(&gpu);
                    // The time bound ends the repeats if the windows never come.
                    let mut renders = 0;
                    while held.render_swarm(&gpu, true, 170, 8).new_picture {
                        renders += 1;
                    }
                    let shown = held.stage.output().read_rgba8(&gpu);
                    assert!(
                        has_windows(&shown),
                        "no mirrored windows after {renders} renders"
                    );
                    assert_ne!(shown, before, "the plain pile is still on screen");
                }

                /// A held frame between analyses, frame 11 at 120 fps, where frame 10 is the
                /// analysis frame.
                mod between_analyses {
                    use super::*;

                    /// Renders `values` on `held` until the stage stops, and returns the last
                    /// output.
                    fn settle(held: &mut HeldFrame, gpu: &Gpu, values: &ParamValues) -> Vec<u8> {
                        let input = Input::Gpu(&held.input);
                        while held
                            .stage
                            .render(gpu, input, values, held.time, Some(held.frame_rate))
                            .new_picture
                        {}
                        held.stage.output().read_rgba8(gpu)
                    }

                    /// At 120 fps a switch to Mirror on a held frame between analyses draws the
                    /// mirrored windows within the stage's repeats: the held frame is analysed
                    /// itself, since its analysis frame's copy is gone.
                    #[test]
                    fn mirror_shows() {
                        let (_turn, gpu) = crate::test_gpu();
                        let _shared = share_until_drop(&gpu);
                        let mut held = HeldFrame::held_at(&gpu, 120.0, 11);
                        let before = held.plain_pile(&gpu);
                        assert!(has_windows(&before), "no windows before the switch");
                        held.render_swarm(&gpu, true, 170, 8);
                        let shown = settle(&mut held, &gpu, &mirrored_swarm());
                        assert!(has_windows(&shown), "no mirrored windows after the switch");
                        assert_ne!(shown, before, "the plain pile is still on screen");
                        assert!(
                            !held.stage.report().incomplete,
                            "it stopped while incomplete"
                        );
                    }

                    /// At 120 fps a key change in Overlay on a held frame between analyses draws
                    /// the new marks within the stage's repeats.
                    #[test]
                    fn key_change_shows() {
                        let (_turn, gpu) = crate::test_gpu();
                        let _shared = share_until_drop(&gpu);
                        let mut held = HeldFrame::held_at(&gpu, 120.0, 11);
                        let before = held.stage.output().read_rgba8(&gpu);
                        assert!(has_marks(&before), "no marks before the change");
                        // Threshold detection reads the frame alone, with no background; the
                        // bar is above level 100 and the backdrop below it.
                        let threshold = values(&[
                            ("output", ParamValue::Int(0)),
                            ("detect", ParamValue::Int(1)),
                            ("level", ParamValue::Int(100)),
                        ]);
                        let shown = settle(&mut held, &gpu, &threshold);
                        assert!(has_marks(&shown), "no marks of the new detection");
                        assert_ne!(
                            shown, before,
                            "the marks of the old grid are still on screen"
                        );
                        assert!(
                            !held.stage.report().incomplete,
                            "it stopped while incomplete"
                        );
                    }

                    /// At 120 fps a key change on the render that arrives at a frame between
                    /// analyses draws the new marks within the stage's repeats, as a change on
                    /// a frame already held does.
                    #[test]
                    fn key_change_on_arrival_shows() {
                        let (_turn, gpu) = crate::test_gpu();
                        let _shared = share_until_drop(&gpu);
                        let threshold = values(&[
                            ("output", ParamValue::Int(0)),
                            ("detect", ParamValue::Int(1)),
                            ("level", ParamValue::Int(100)),
                        ]);
                        let mut held = HeldFrame::held_at(&gpu, 120.0, 11);
                        let want = settle(&mut held, &gpu, &threshold);
                        let mut arrived = HeldFrame::held_at(&gpu, 120.0, 10);
                        write_pixels(&gpu, &arrived.input, &moving_bar()[11]);
                        arrived.time = 11.0 / 120.0;
                        let shown = settle(&mut arrived, &gpu, &threshold);
                        assert_eq!(shown, want, "the marks aren't the held frame's own");
                        assert!(
                            !arrived.stage.report().incomplete,
                            "it stopped while incomplete"
                        );
                    }

                    /// Whether an Overlay output shows marks in the default box colour, which
                    /// the moving bar doesn't contain.
                    fn has_marks(rgba: &[u8]) -> bool {
                        rgba.as_chunks::<4>()
                            .0
                            .iter()
                            .any(|p| p[1] == 255 && p[0] < 128)
                    }

                    /// At 120 fps a held frame between analyses with nothing changed shows its
                    /// analysis frame's analysis and reports itself complete.
                    #[test]
                    fn unchanged_complete() {
                        let (_turn, gpu) = crate::test_gpu();
                        let _shared = share_until_drop(&gpu);
                        let held = HeldFrame::held_at(&gpu, 120.0, 11);
                        assert!(
                            !held.stage.report().incomplete,
                            "it waits with nothing changed"
                        );
                    }

                    fn mirrored_swarm() -> ParamValues {
                        values(&[
                            ("output", ParamValue::Int(3)),
                            ("mirror", ParamValue::Bool(true)),
                            ("level", ParamValue::Int(170)),
                            ("trail", ParamValue::Int(8)),
                        ])
                    }
                }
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
