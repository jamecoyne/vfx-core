//! Everything on the effects side of the preview: a test-pattern pattern_pass (or an image
//! or video someone dropped on the window), the one effect being shown, and a pass that
//! turns the result into an 8-bit texture egui can draw.

#[cfg(not(target_arch = "wasm32"))]
use vfx_core::Readback;
#[cfg(not(target_arch = "wasm32"))]
use vfx_core::cpu::{Argb, Channel};
use vfx_core::effects::PixelConvert;
#[cfg(gpu_input)]
use vfx_core::readback::ReadbackRing;
use vfx_core::{EffectChain, Frame, Gpu, ParamValues, Processor};

use crate::catalog;
use crate::controls::Controls;
use crate::cpu_stage::{self, CpuStage};
#[cfg(not(target_arch = "wasm32"))]
use crate::video::Video;

/// GPU frames are straight-alpha, gamma-encoded RGBA32F, as in the plugins.
pub const FRAME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Generated patterns render at this size; dropped images keep their own.
pub const PATTERN_SIZE: (u32, u32) = (1280, 720);
/// Dropped images and video frames are scaled down to fit this, to keep the demo interactive.
pub const MAX_IMAGE_SIDE: u32 = 1920;
/// egui samples "normal" (not sRGB-aware) textures holding gamma-encoded colour,
/// which is what the pipeline produces.
const DISPLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub const PATTERNS: &[&str] = &[
    "Moving disc",
    "Colour bars",
    "Checker",
    "Soft shapes (alpha)",
];

const PATTERN_WGSL: &str = r#"
struct U { p: vec4<f32> } // x: pattern, y: time, zw: size
@group(0) @binding(0) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn disc(p: vec2<f32>, c: vec2<f32>, r: f32) -> f32 {
    return clamp(r - distance(p, c), 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = u.p.zw;
    let t = u.p.y;
    let uv = pos.xy / size;
    let pattern = i32(u.p.x);
    if pattern == 1 {
        // Eight colour bars with a white line sweeping across.
        let bars = array<vec3<f32>, 8>(
            vec3(0.75), vec3(0.75, 0.75, 0.0), vec3(0.0, 0.75, 0.75), vec3(0.0, 0.75, 0.0),
            vec3(0.75, 0.0, 0.75), vec3(0.75, 0.0, 0.0), vec3(0.0, 0.0, 0.75), vec3(0.05));
        var c = bars[min(i32(uv.x * 8.0), 7)];
        let line = fract(t * 0.25) * size.x;
        if abs(pos.x - line) < 3.0 { c = vec3(1.0); }
        return vec4<f32>(c, 1.0);
    }
    if pattern == 2 {
        // Scrolling 64 px checker.
        let q = floor((pos.xy + vec2(t * 60.0, t * 25.0)) / 64.0);
        let on = (i32(q.x) + i32(q.y)) % 2 == 0;
        return select(vec4(0.08, 0.08, 0.1, 1.0), vec4(0.92, 0.9, 0.85, 1.0), on);
    }
    if pattern == 3 {
        // Soft coloured discs on a transparent background.
        let a = disc(pos.xy, size * vec2(0.3 + 0.1 * sin(t), 0.45), 180.0);
        let b = disc(pos.xy, size * vec2(0.65, 0.5 + 0.1 * cos(t * 0.7)), 220.0);
        let soft_a = smoothstep(0.0, 1.0, a / 60.0);
        let soft_b = smoothstep(0.0, 1.0, b / 60.0) * 0.6;
        let alpha = max(soft_a, soft_b);
        let c = select(vec3(0.2, 0.5, 1.0), vec3(1.0, 0.45, 0.15), soft_a >= soft_b);
        return vec4<f32>(c, alpha);
    }
    // Gradient with a bright disc moving around it.
    let c = size * vec2(0.5 + 0.35 * cos(t * 0.8), 0.5 + 0.35 * sin(t * 0.6));
    let d = disc(pos.xy, c, 60.0);
    let base = vec3(uv.x, uv.y, 0.15);
    return vec4<f32>(mix(base, vec3(1.0, 0.95, 0.8), clamp(d, 0.0, 1.0)), 1.0);
}
"#;

const DISPLAY_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(src, vec2<i32>(pos.xy), 0);
    // Show transparency over a dark checkerboard. The pipeline's output is straight
    // alpha and already gamma-encoded, as egui expects.
    let q = vec2<i32>(pos.xy) / 16;
    let bg = select(vec3(0.16), vec3(0.22), (q.x + q.y) % 2 == 0);
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(mix(bg, clamp(c.rgb, vec3(0.0), vec3(1.0)), a), 1.0);
}
"#;

/// A fullscreen-triangle pass with one bind group.
pub struct FullscreenPass {
    pipeline: wgpu::RenderPipeline,
    pub layout: wgpu::BindGroupLayout,
}

impl FullscreenPass {
    pub fn new(
        device: &wgpu::Device,
        wgsl: &str,
        entry: wgpu::BindingType,
        target: wgpu::TextureFormat,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: entry,
                count: None,
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, layout }
    }

    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind: &wgpu::BindGroup,
        target: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Whether `pixels` is one float RGBA frame of `size`.
#[cfg(not(target_arch = "wasm32"))]
pub fn frame_fits(pixels: &[f32], size: (u32, u32)) -> bool {
    pixels.len() == (size.0 * size.1 * 4) as usize
}

#[cfg(not(target_arch = "wasm32"))]
fn argb_to_float(pixels: &[Argb<u8>], width: usize, float: &mut Vec<f32>) {
    float.resize(pixels.len() * 4, 0.0);
    let table: [f32; 256] = std::array::from_fn(|b| (b as u8).to_unit());
    vfx_host::by_rows(float, width * 4, |y, dst| {
        let src = &pixels[y * width..][..width];
        for (dst, p) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *dst = [p.red, p.green, p.blue, p.alpha].map(|b| table[usize::from(b)]);
        }
    });
}

/// A video's newest frame in RAM, uploaded as float only while a GPU effect is shown.
#[cfg(not(target_arch = "wasm32"))]
struct VideoFrame {
    /// Empty until the first arrives.
    pixels: Vec<Argb<u8>>,
    time: f64,
    on_gpu: bool,
    /// The newest frame, when the GPU decoded it, in place of `pixels`.
    drawn: Option<DrawnFrame>,
}

/// A frame decoded on the GPU.
#[cfg(not(target_arch = "wasm32"))]
struct DrawnFrame {
    rgba: Frame,
    /// A frame was drawn into `rgba`.
    has_picture: bool,
    /// Copies it into a float frame.
    to_float: Option<FullscreenPass>,
    /// Brings it to RAM for the face tracker.
    #[cfg(gpu_input)]
    readback: ReadbackRing<()>,
    /// The newest frame that got there.
    #[cfg(gpu_input)]
    pixels: Vec<Argb<u8>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub enum Output {
    Cpu(Vec<Argb<u8>>),
    Gpu(Vec<f32>),
}

/// Size-dependent frames, rebuilt when the source size changes.
struct SizedFrames {
    size: (u32, u32),
    source: Frame,
    layer: Frame,
    output: Frame,
    /// Keeps its texture alive.
    display_view: wgpu::TextureView,
}

impl SizedFrames {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Self {
        let display = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview display"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DISPLAY_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let display_view = display.create_view(&Default::default());
        Self {
            size,
            source: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
            layer: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
            output: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
            display_view,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl DrawnFrame {
    fn copy_to_float(&mut self, gpu: &Gpu, target: &Frame) {
        let pass = self.to_float.get_or_insert_with(|| {
            FullscreenPass::new(
                &gpu.device,
                cpu_stage::EIGHT_BIT_WGSL,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                target.format,
            )
        });
        cpu_stage::draw_input(gpu, pass, &self.rgba, target);
    }
}

#[cfg(gpu_input)]
impl VideoFrame {
    /// Draws the next frame the GPU decoded. With `read`, returns the newest one read back.
    fn draw_next(
        &mut self,
        gpu: &Gpu,
        video: &mut Video,
        size: (u32, u32),
        read: bool,
    ) -> Option<&[Argb<u8>]> {
        let drawn = self.drawn.get_or_insert_with(|| DrawnFrame {
            rgba: Frame::new(gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm),
            has_picture: false,
            to_float: None,
            readback: ReadbackRing::new(gpu.device.clone()),
            pixels: Vec::new(),
        });
        let time = video.draw_oldest(gpu, &drawn.rgba);
        if let Some(time) = time {
            self.time = time;
            self.on_gpu = false;
            drawn.has_picture = true;
        }
        (read && drawn.read_back(gpu, time.is_some())).then_some(&drawn.pixels)
    }
}

#[cfg(gpu_input)]
impl DrawnFrame {
    /// Starts reading the frame back if it is `new`; returns whether an earlier one reached
    /// `pixels`. Never waits.
    fn read_back(&mut self, gpu: &Gpu, new: bool) -> bool {
        let (width, height) = (self.rgba.width, self.rgba.height);
        let pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let texture = &self.rgba.texture;
        if new {
            let _ = (self.readback).submit(&gpu.queue, u64::from(pitch * height), |_, buffer| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.copy_texture_to_buffer(
                    texture.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(pitch),
                            rows_per_image: None,
                        },
                    },
                    texture.size(),
                );
                ((), encoder.finish())
            });
        }
        let pixels = &mut self.pixels;
        let read = self.readback.newest_finished(|(), bytes| {
            pixels.clear();
            for row in bytes.chunks(pitch as usize) {
                let texels = row[..width as usize * 4].as_chunks::<4>().0;
                pixels.extend(texels.iter().map(|&[red, green, blue, alpha]| Argb {
                    alpha,
                    red,
                    green,
                    blue,
                }));
            }
        });
        matches!(read, Ok(Some(_)))
    }
}

/// The effect being shown, prepared for the current size: a GPU effect in a chain, with
/// the alpha conversions around it that its catalog entry asks for, or a CPU effect.
struct EffectStage {
    /// Index into the catalog.
    effect: usize,
    /// How many extra layers it reads.
    layers: usize,
    run: EffectRun,
}

enum EffectRun {
    Gpu {
        chain: Box<EffectChain>,
        /// The effect's own position in `chain`.
        index: usize,
        /// What it last drew with: the same again is the same picture.
        drawn: Option<(f64, ParamValues)>,
    },
    Cpu(Box<CpuStage>),
}

impl EffectStage {
    fn new(gpu: &Gpu, effect: usize, size: (u32, u32)) -> Self {
        let entry = &catalog::entries()[effect];
        match (entry.make)() {
            Processor::Gpu(made) => {
                let layers = made.layer_inputs();
                let mut chain = EffectChain::new();
                if entry.premultiplied {
                    chain.push(Box::new(PixelConvert::premultiply()));
                }
                let index = chain.push(made);
                if entry.premultiplied {
                    chain.push(Box::new(PixelConvert::unpremultiply()));
                }
                chain.prepare(gpu, FRAME_FORMAT, size);
                Self {
                    effect,
                    layers,
                    run: EffectRun::Gpu {
                        chain: Box::new(chain),
                        index,
                        drawn: None,
                    },
                }
            }
            Processor::Cpu(_) => {
                let made = vfx_host::CpuInstance::new(entry.make, true).expect("a CPU effect");
                Self {
                    effect,
                    layers: 0,
                    run: EffectRun::Cpu(Box::new(CpuStage::new(gpu, made, size))),
                }
            }
        }
    }
}

/// What the last [`Effects::render`] did, for the stats.
#[derive(Clone, Copy, Default)]
pub struct RenderOutcome {
    pub finished: bool,
    pub new_picture: bool,
    /// The render was of the same time and values again, for a held picture the effect
    /// reported incomplete. The stats don't count it as a rendered frame.
    pub repeat: bool,
    /// How long a CPU effect's finished render took. A GPU effect's work ends later, on
    /// the GPU, so it has none.
    pub render_time: Option<std::time::Duration>,
}

impl RenderOutcome {
    /// Whether the stats count this render as a frame rendered: a finished render that isn't
    /// a repeat.
    pub fn counts_as_rendered(&self) -> bool {
        self.finished && !self.repeat
    }

    /// The render time the stats take: none for a repeat.
    pub fn counted_time(&self) -> Option<std::time::Duration> {
        self.render_time.filter(|_| !self.repeat)
    }
}

pub struct Effects {
    last_outcome: RenderOutcome,
    frames: SizedFrames,
    /// A loaded image, or a stream's frame on the GPU, with its name, used in place of the
    /// generated pattern.
    loaded_source: Option<(String, Frame)>,
    /// With a playing video as the source, its frame; `loaded_source` is that frame for a GPU effect.
    #[cfg(not(target_arch = "wasm32"))]
    video: Option<VideoFrame>,
    /// A still source's pixels, since a lost device takes `loaded_source`'s with it.
    #[cfg(not(target_arch = "wasm32"))]
    still_pixels: Vec<f32>,
    /// The time a CPU effect sees for the still, set by the first render after its write: a
    /// write carries no time, so the clock of the render that first shows it names the frame.
    #[cfg(not(target_arch = "wasm32"))]
    still_time: Option<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    layer_pixels: Vec<Argb<u8>>,
    /// A decoded frame as float, kept for the next.
    #[cfg(not(target_arch = "wasm32"))]
    float_scratch: Vec<f32>,
    /// The fed layer's name, when a video, webcam or image is its source; its pixels are
    /// written into `frames.layer` (see [`Effects::write_layer`]).
    layer_name: Option<String>,
    /// The streamed video's frames a second, for effects that pace their work by it.
    frame_rate: Option<f64>,
    /// Reads results back for recording; made on first use for the current size.
    #[cfg(not(target_arch = "wasm32"))]
    readback: Option<Readback>,
    pattern_pass: FullscreenPass,
    display_pass: FullscreenPass,
    stage: EffectStage,
    /// The size generated patterns render at.
    pattern_size: (u32, u32),
}

/// What [`Effects::release`] keeps in RAM while there is no device.
#[cfg(not(target_arch = "wasm32"))]
pub struct Released {
    /// Index into the catalog.
    effect: usize,
    /// A CPU effect, which goes on with its history on the next device.
    cpu_stage: Option<cpu_stage::Released>,
    size: (u32, u32),
    source_name: Option<String>,
    video: Option<VideoFrame>,
    still_pixels: Vec<f32>,
    layer_pixels: Vec<Argb<u8>>,
    layer_name: Option<String>,
    frame_rate: Option<f64>,
    pattern_size: (u32, u32),
}

#[cfg(not(target_arch = "wasm32"))]
impl Released {
    /// Takes a playing video's next frame, so the source keeps pace while nothing
    /// can show it.
    pub fn take_video_frame(&mut self, video: &Video) {
        if let Some(frame) = &mut self.video
            && let Some(time) = video.take_oldest(&mut frame.pixels)
        {
            frame.time = time;
        }
    }

    /// Takes the layer video's newest frame so it doesn't back up, while nothing
    /// can show it.
    pub fn discard_layer_frame(&mut self, video: &Video) {
        let _ = video.take_newest(&mut self.layer_pixels);
    }
}

/// The objects [`Effects::release`] split off, all on the lost device, to drop
/// where the host drops that device.
#[cfg(not(target_arch = "wasm32"))]
pub struct OnDevice {
    _drawn: Option<DrawnFrame>,
    _frames: SizedFrames,
    _source: Option<Frame>,
    _readback: Option<Readback>,
    _passes: (FullscreenPass, FullscreenPass),
    _stage: StageOnDevice,
}

/// A CPU stage's output and reader, or a GPU effect's whole chain.
#[cfg(not(target_arch = "wasm32"))]
struct StageOnDevice {
    _cpu: Option<cpu_stage::OnDevice>,
    _gpu: Option<Box<EffectChain>>,
}

impl Effects {
    /// The pattern and display passes.
    fn passes(gpu: &Gpu) -> (FullscreenPass, FullscreenPass) {
        let pattern_pass = FullscreenPass::new(
            &gpu.device,
            PATTERN_WGSL,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            FRAME_FORMAT,
        );
        let display_pass = FullscreenPass::new(
            &gpu.device,
            DISPLAY_WGSL,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            DISPLAY_FORMAT,
        );
        (pattern_pass, display_pass)
    }

    pub fn new(gpu: &Gpu) -> Self {
        let (pattern_pass, display_pass) = Self::passes(gpu);
        Self {
            frames: SizedFrames::new(gpu, PATTERN_SIZE),
            loaded_source: None,
            #[cfg(not(target_arch = "wasm32"))]
            video: None,
            #[cfg(not(target_arch = "wasm32"))]
            still_pixels: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            still_time: None,
            #[cfg(not(target_arch = "wasm32"))]
            layer_pixels: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            float_scratch: Vec::new(),
            layer_name: None,
            frame_rate: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback: None,
            pattern_pass,
            display_pass,
            last_outcome: RenderOutcome::default(),
            stage: EffectStage::new(gpu, 0, PATTERN_SIZE),
            pattern_size: PATTERN_SIZE,
        }
    }

    /// Tells a CPU effect the shared device was lost, so it lets go of what it holds
    /// on it. Called before [`Effects::release`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn device_lost(&self) {
        if let EffectRun::Cpu(stage) = &self.stage.run {
            stage.device_lost();
        }
    }

    /// Splits off everything on the device, for a host whose device was lost. A CPU
    /// effect stays, with its history; a GPU effect's state was on the device and
    /// goes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn release(self) -> (Released, OnDevice) {
        let Effects {
            last_outcome: _,
            frames,
            loaded_source,
            mut video,
            still_pixels,
            still_time: _,
            layer_pixels,
            float_scratch: _,
            layer_name,
            frame_rate,
            readback,
            pattern_pass,
            display_pass,
            stage,
            pattern_size,
        } = self;
        let drawn = video.as_mut().and_then(|video| video.drawn.take());
        let size = frames.size;
        let (source_name, source) = loaded_source.unzip();
        let EffectStage { effect, run, .. } = stage;
        let (cpu_stage, stage_on_device) = match run {
            EffectRun::Cpu(stage) => {
                let (released, on_device) = stage.release();
                let on_device = StageOnDevice {
                    _cpu: Some(on_device),
                    _gpu: None,
                };
                (Some(released), on_device)
            }
            EffectRun::Gpu { chain, .. } => {
                let on_device = StageOnDevice {
                    _cpu: None,
                    _gpu: Some(chain),
                };
                (None, on_device)
            }
        };
        let released = Released {
            effect,
            cpu_stage,
            size,
            source_name,
            video,
            still_pixels,
            layer_pixels,
            layer_name,
            frame_rate,
            pattern_size,
        };
        let on_device = OnDevice {
            _drawn: drawn,
            _frames: frames,
            _source: source,
            _readback: readback,
            _passes: (pattern_pass, display_pass),
            _stage: stage_on_device,
        };
        (released, on_device)
    }

    /// Effects on `gpu` again after [`Effects::release`], with the source, sizes,
    /// layer and a CPU effect kept in RAM. A GPU effect is made new.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn restore(gpu: &Gpu, released: Released) -> Self {
        let Released {
            effect,
            cpu_stage,
            size,
            source_name,
            video,
            still_pixels,
            layer_pixels,
            layer_name,
            frame_rate,
            pattern_size,
        } = released;
        let loaded_source = source_name.map(|name| {
            let frame = Frame::new(gpu, size.0, size.1, FRAME_FORMAT);
            if !still_pixels.is_empty() {
                frame.write(gpu, bytemuck::cast_slice(&still_pixels));
            }
            (name, frame)
        });
        let (pattern_pass, display_pass) = Self::passes(gpu);
        Self {
            last_outcome: RenderOutcome::default(),
            frames: SizedFrames::new(gpu, size),
            loaded_source,
            video: video.map(|frame| VideoFrame {
                on_gpu: false,
                ..frame
            }),
            still_pixels,
            still_time: None,
            layer_pixels,
            float_scratch: Vec::new(),
            layer_name,
            frame_rate,
            readback: None,
            pattern_pass,
            display_pass,
            stage: match cpu_stage {
                Some(released) => EffectStage {
                    effect,
                    layers: 0,
                    run: EffectRun::Cpu(Box::new(CpuStage::restore(gpu, released))),
                },
                None => EffectStage::new(gpu, effect, size),
            },
            pattern_size,
        }
    }

    /// How many extra layers the shown effect reads.
    pub fn layers(&self) -> usize {
        self.stage.layers
    }

    /// The shown effect's name.
    pub fn name(&self) -> &'static str {
        &catalog::entries()[self.stage.effect].name
    }

    /// The shown effect as `--effect` names it.
    pub fn slug(&self) -> &'static str {
        &catalog::entries()[self.stage.effect].slug
    }

    /// Whether the shown effect renders on the CPU (a `CpuEffect`) rather than in a chain
    /// of GPU passes.
    pub fn on_cpu(&self) -> bool {
        matches!(self.stage.run, EffectRun::Cpu(_))
    }

    pub fn report(&self) -> vfx_core::Report {
        match &self.stage.run {
            EffectRun::Cpu(stage) => stage.report(),
            _ => vfx_core::Report::default(),
        }
    }

    fn set_size(&mut self, gpu: &Gpu, size: (u32, u32)) {
        if self.frames.size != size {
            self.frames = SizedFrames::new(gpu, size);
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.readback = None;
            }
            match &mut self.stage.run {
                EffectRun::Cpu(stage) => stage.resize(gpu, size),
                EffectRun::Gpu { .. } => {
                    self.stage = EffectStage::new(gpu, self.stage.effect, size)
                }
            }
        }
    }

    pub fn size(&self) -> (u32, u32) {
        self.frames.size
    }

    /// Makes the shown effect forget earlier frames, as a new source would, and leaves the source
    /// playing. A motion effect also forgets its background, so motion takes a moment to come
    /// back.
    pub fn clear_history(&mut self, gpu: &Gpu) {
        match &mut self.stage.run {
            EffectRun::Cpu(stage) => stage.restart(),
            // A GPU effect's state is in its chain.
            EffectRun::Gpu { .. } => {
                self.stage = EffectStage::new(gpu, self.stage.effect, self.frames.size);
            }
        }
    }

    /// The frame holding the last render's output.
    #[cfg(target_arch = "wasm32")]
    pub fn output_frame(&self) -> &Frame {
        match &self.stage.run {
            EffectRun::Gpu { .. } => &self.frames.output,
            EffectRun::Cpu(stage) => stage.output(),
        }
    }

    /// The texture egui shows. Changes identity when the size changes.
    pub fn display_view(&self) -> &wgpu::TextureView {
        &self.frames.display_view
    }

    /// The fed layer's name (a video, webcam or image), if one is set.
    pub fn layer_name(&self) -> Option<&str> {
        self.layer_name.as_deref()
    }

    /// Names the fed layer, which the next frames' writes fill. Its frames are the
    /// current size (see [`Effects::size`]), so a feed must be fitted to that.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_layer_name(&mut self, name: String) {
        self.layer_name = Some(name);
    }

    /// Goes back to the generated patterns for the layer.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn clear_layer(&mut self) {
        self.layer_name = None;
    }

    /// Replaces the fed layer's pixels (float RGBA at the current size).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_layer(&self, gpu: &Gpu, pixels: &[f32]) {
        if frame_fits(pixels, self.frames.size) {
            self.frames.layer.write(gpu, bytemuck::cast_slice(pixels));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn take_layer_frame(&mut self, gpu: &Gpu, video: &Video) {
        let fresh = video.take_newest(&mut self.layer_pixels).is_some();
        if fresh && self.stage.layers > 0 && video.info.size == self.frames.size {
            argb_to_float(
                &self.layer_pixels,
                video.info.size.0 as usize,
                &mut self.float_scratch,
            );
            self.write_layer(gpu, &self.float_scratch);
        }
    }

    pub fn source_name(&self) -> Option<&str> {
        self.loaded_source.as_ref().map(|(name, _)| name.as_str())
    }

    /// Loads a PNG or JPEG as the source, scaled to fit MAX_IMAGE_SIDE.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_image(&mut self, gpu: &Gpu, path: &std::path::Path) -> image::ImageResult<()> {
        let img = image::open(path)?;
        let img = if img.width().max(img.height()) > MAX_IMAGE_SIDE {
            img.resize(
                MAX_IMAGE_SIDE,
                MAX_IMAGE_SIDE,
                image::imageops::FilterType::Triangle,
            )
        } else {
            img
        };
        // Straight alpha, gamma-encoded: the pipeline's input convention.
        let rgba = img.to_rgba32f();
        let size = rgba.dimensions();
        self.set_size(gpu, size);
        self.clear_history(gpu);
        self.frame_rate = None;
        let frame = Frame::new(gpu, size.0, size.1, FRAME_FORMAT);
        frame.write(gpu, bytemuck::cast_slice(rgba.as_raw()));
        self.still_pixels = rgba.into_raw();
        self.still_time = None;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.loaded_source = Some((name, frame));
        self.video = None;
        Ok(())
    }

    /// Makes a `size` source called `name` that the caller fills with
    /// [`Effects::write_source`] (in the browser, through [`Effects::source_frame`]), as
    /// video does. Black until the first write.
    pub fn start_stream(
        &mut self,
        gpu: &Gpu,
        name: String,
        size: (u32, u32),
        frame_rate: Option<f64>,
    ) {
        self.set_size(gpu, size);
        self.frame_rate = frame_rate;
        let frame = Frame::new(gpu, size.0, size.1, FRAME_FORMAT);
        self.loaded_source = Some((name, frame));
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.video = None;
            self.still_pixels = Vec::new();
        }
        if let EffectRun::Cpu(stage) = &mut self.stage.run {
            stage.restart();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_video(&mut self, gpu: &Gpu, name: String, size: (u32, u32), frame_rate: f64) {
        self.start_stream(gpu, name, size, Some(frame_rate));
        self.video = Some(VideoFrame {
            pixels: Vec::new(),
            time: 0.0,
            on_gpu: false,
            drawn: None,
        });
    }

    /// Takes the video's next frame. Returns its pixels, or with `read_drawn`, when the GPU decodes
    /// the video, those of the newest frame that reached RAM.
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg_attr(not(gpu_input), allow(unused_variables))]
    pub fn take_video_frame(
        &mut self,
        gpu: &Gpu,
        video: &mut Video,
        read_drawn: bool,
    ) -> Option<&[Argb<u8>]> {
        let frame = self.video.as_mut()?;
        #[cfg(gpu_input)]
        if video.on_gpu() {
            return frame.draw_next(gpu, video, self.frames.size, read_drawn);
        }
        frame.time = video.take_oldest(&mut frame.pixels)?;
        frame.on_gpu = false;
        frame.drawn = None;
        Some(&frame.pixels)
    }

    /// Replaces the source's pixels (float RGBA at the source size) with a still's.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_source(&mut self, gpu: &Gpu, pixels: &[f32]) {
        if let Some((_, frame)) = &self.loaded_source {
            frame.write(gpu, bytemuck::cast_slice(pixels));
            self.still_pixels = pixels.to_vec();
            self.still_time = None;
        }
    }

    /// The source made by [`Effects::start_stream`], for frames copied in on the GPU: the
    /// browser's video, a Spout sender's, a Syphon server's.
    #[cfg(any(target_arch = "wasm32", target_os = "macos", windows))]
    pub fn source_frame(&self) -> Option<&Frame> {
        self.loaded_source.as_ref().map(|(_, frame)| frame)
    }

    /// What the last render did.
    pub fn last_outcome(&self) -> RenderOutcome {
        self.last_outcome
    }

    /// Goes back to the generated patterns.
    pub fn use_pattern_source(&mut self, gpu: &Gpu) {
        self.frame_rate = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.video = None;
            self.still_pixels = Vec::new();
        }
        if self.loaded_source.take().is_some() {
            self.set_size(gpu, self.pattern_size);
            self.clear_history(gpu);
        }
    }

    /// Renders generated patterns at `size` from now on.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_pattern_size(&mut self, gpu: &Gpu, size: (u32, u32)) {
        self.pattern_size = size;
        if self.loaded_source.is_none() {
            self.set_size(gpu, size);
        }
    }

    fn draw_pattern(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pattern: usize,
        time: f64,
        target: &Frame,
    ) {
        let (w, h) = self.frames.size;
        // Each pattern gets its own small buffer write; queue writes land before the
        // encoder's commands, so source and layer can't share one buffer in a frame.
        let uniform = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pattern uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(
            &uniform,
            0,
            bytemuck::bytes_of(&[pattern as f32, time as f32, w as f32, h as f32]),
        );
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pattern_pass.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        self.pattern_pass.draw(encoder, &bind, &target.view);
    }

    /// Renders one frame of `controls`' effect with `values` (its parameters, after
    /// expressions). A video's frame has its own time, in place of `time`.
    pub fn render(&mut self, gpu: &Gpu, controls: &Controls, values: &ParamValues, time: f64) {
        if self.stage.effect != controls.effect {
            self.stage = EffectStage::new(gpu, controls.effect, self.frames.size);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let time = self.video.as_ref().map_or(time, |video| video.time);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let source = match &self.loaded_source {
            Some((_, frame)) => frame,
            None => {
                let target = &self.frames.source;
                self.draw_pattern(gpu, &mut encoder, controls.pattern, time, target);
                target
            }
        };
        // A fed layer (a video, webcam or image) takes the place of a generated pattern.
        let layer_is_fed = self.layer_name.is_some() && self.stage.layers > 0;
        let layer = controls
            .layer()
            .filter(|_| self.stage.layers > 0 && !layer_is_fed);
        if let Some(pattern) = layer {
            let target = &self.frames.layer;
            self.draw_pattern(gpu, &mut encoder, pattern, time, target);
        }
        gpu.queue.submit(Some(encoder.finish()));

        let layers: &[&Frame] = if layer_is_fed || layer.is_some() {
            &[&self.frames.layer]
        } else {
            &[]
        };
        match &mut self.stage.run {
            EffectRun::Gpu {
                chain,
                index,
                drawn,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(video) = &mut self.video
                    && !video.on_gpu
                    && let Some(drawn) = &mut video.drawn
                    && drawn.has_picture
                {
                    video.on_gpu = true;
                    drawn.copy_to_float(gpu, source);
                } else if let Some(video) = &mut self.video
                    && !video.on_gpu
                    && !video.pixels.is_empty()
                {
                    video.on_gpu = true;
                    argb_to_float(
                        &video.pixels,
                        source.width as usize,
                        &mut self.float_scratch,
                    );
                    source.write(gpu, bytemuck::cast_slice(&self.float_scratch));
                }
                *chain.params_mut(*index) = values.clone();
                chain.render_with_layers(gpu, source, layers, &self.frames.output, time);
                let new_picture = drawn
                    .as_ref()
                    .is_none_or(|(at, with)| *at != time || with != values);
                if new_picture {
                    *drawn = Some((time, values.clone()));
                }
                self.last_outcome = RenderOutcome {
                    finished: true,
                    new_picture,
                    repeat: false,
                    render_time: None,
                };
            }
            EffectRun::Cpu(stage) => {
                #[cfg(not(target_arch = "wasm32"))]
                let input = match &self.video {
                    Some(VideoFrame {
                        drawn: Some(drawn), ..
                    }) if drawn.has_picture => cpu_stage::Input::Gpu(&drawn.rgba),
                    Some(video) => cpu_stage::Input::Ram(&video.pixels),
                    None => cpu_stage::Input::Gpu(source),
                };
                // A still is one frame until the next write, whatever the clock says.
                #[cfg(not(target_arch = "wasm32"))]
                let time = match self.still_pixels.is_empty() {
                    true => time,
                    false => *self.still_time.get_or_insert(time),
                };
                #[cfg(target_arch = "wasm32")]
                let input = cpu_stage::Input::Gpu(source);
                self.last_outcome = stage.render(gpu, input, values, time, self.frame_rate);
            }
        }

        let result = match &self.stage.run {
            EffectRun::Gpu { .. } => &self.frames.output,
            EffectRun::Cpu(stage) => stage.output(),
        };
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.display_pass.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&result.view),
            }],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.display_pass
            .draw(&mut encoder, &bind, &self.frames.display_view);
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// The last render's output read back, blocking: a CPU effect's as 8 bit pixels, empty
    /// before its first picture, a GPU effect's as float.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn output(&mut self, gpu: &Gpu) -> Output {
        match &self.stage.run {
            EffectRun::Gpu { .. } => {
                let result = &self.frames.output;
                let pixels = self
                    .readback
                    .get_or_insert_with(|| Readback::new(gpu, result))
                    .read_f32(gpu, result)
                    .expect("GPU readback");
                Output::Gpu(pixels)
            }
            EffectRun::Cpu(stage) => Output::Cpu(stage.read_output(gpu)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::find;
    use vfx_core::ParamValue;

    /// A repeat of an incomplete held picture adds neither a frame nor a time to the stats.
    #[test]
    fn repeat_counts_nothing() {
        let render_time = Some(std::time::Duration::from_millis(5));
        let first = RenderOutcome {
            finished: true,
            new_picture: true,
            repeat: false,
            render_time,
        };
        let repeat = RenderOutcome {
            repeat: true,
            ..first
        };
        assert!(first.counts_as_rendered() && first.counted_time() == render_time);
        assert!(!repeat.counts_as_rendered());
        assert_eq!(repeat.counted_time(), None);
    }

    /// Turns off what would load segcam's face models. Their device trial runs on a thread of its
    /// own past the end of a test, where a turn can't cover it.
    fn without_face_models(controls: &mut Controls) {
        for (name, value) in [
            ("detect", ParamValue::Int(0)),
            ("eyes", ParamValue::Bool(false)),
            ("mouth", ParamValue::Bool(false)),
        ] {
            // Other effects have no such parameters.
            let _ = controls.params[controls.effect].set(name, value);
        }
    }

    fn shown(name: &str) -> (Controls, ParamValues) {
        let mut controls = Controls::default();
        controls.animate = false;
        controls.effect = find(name).unwrap();
        without_face_models(&mut controls);
        let values = controls.values().clone();
        (controls, values)
    }

    /// segcam with Overlay output, which passes its input through on the first render (its
    /// default is Swarm).
    fn segcam_overlay() -> (Controls, ParamValues) {
        let (controls, mut values) = shown("segcam");
        values.set("output", ParamValue::Int(0)).unwrap();
        (controls, values)
    }

    fn render_to_float(
        effects: &mut Effects,
        gpu: &Gpu,
        controls: &Controls,
        values: &ParamValues,
        time: f64,
    ) -> Vec<f32> {
        effects.render(gpu, controls, values, time);
        match effects.output(gpu) {
            Output::Gpu(pixels) => pixels,
            Output::Cpu(pixels) => pixels
                .iter()
                .flat_map(|p| [p.red, p.green, p.blue, p.alpha].map(Channel::to_unit))
                .collect(),
        }
    }

    /// Renders the moving-disc pattern (a left-to-right red gradient underneath) through
    /// Flip, off and then on, and checks the result is mirrored.
    #[test]
    fn flip_x_mirrors_output() {
        let (_turn, gpu) = crate::test_gpu();
        let mut effects = Effects::new(&gpu);
        let (controls, mut values) = shown("Flip");
        let plain = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);
        values.set("flip_x", ParamValue::Float(1.0)).unwrap();
        let flipped = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);

        let (w, h) = PATTERN_SIZE;
        let at = |pixels: &[f32], x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [pixels[i], pixels[i + 1], pixels[i + 2]]
        };
        for (x, y) in [(10, 10), (300, 200), (900, 650), (w - 1, h / 2)] {
            assert_eq!(at(&flipped, x, y), at(&plain, w - 1 - x, y), "at {x},{y}");
        }
        assert_ne!(
            at(&flipped, 10, 10),
            at(&plain, 10, 10),
            "pattern is symmetric?"
        );
    }

    /// Every effect in the catalog renders with its defaults but face models, and switching
    /// between them
    /// works. segcam's first frame is a reference, so it shows the input unchanged.
    #[test]
    fn every_effect_renders() {
        let (_turn, gpu) = crate::test_gpu();
        // segcam's default, Swarm, draws nothing in a live render while its device opens.
        segcam_motion::gpu::status().expect("a device for segcam");
        let mut effects = Effects::new(&gpu);
        for (i, entry) in catalog::entries().iter().enumerate() {
            let mut controls = Controls::default();
            controls.effect = i;
            without_face_models(&mut controls);
            let values = controls.values().clone();
            let out = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);
            assert_eq!(out.len(), (PATTERN_SIZE.0 * PATTERN_SIZE.1 * 4) as usize);
            assert!(out.iter().all(|v| v.is_finite()), "{}", entry.name);
        }
    }

    /// segcam through the preview: the disc pattern moves, so after a few frames the
    /// motion matte is opaque somewhere and clear somewhere else.
    #[test]
    fn segcam_matte_separates_moving_disc() {
        let (_turn, gpu) = crate::test_gpu();
        let mut effects = Effects::new(&gpu);
        let (controls, mut values) = shown("segcam");
        values.set("output", ParamValue::Int(1)).unwrap();
        values.set("detect", ParamValue::Int(0)).unwrap();
        values.set("eyes", ParamValue::Bool(false)).unwrap();
        values.set("mouth", ParamValue::Bool(false)).unwrap();
        let mut out = Vec::new();
        for f in 0..6 {
            out = render_to_float(&mut effects, &gpu, &controls, &values, f64::from(f) * 0.2);
        }
        let alpha: Vec<f32> = out.iter().skip(3).step_by(4).copied().collect();
        assert!(alpha.contains(&1.0), "nothing moved");
        assert!(alpha.contains(&0.0), "everything moved");
    }

    /// A clear starts the history over at the next frame, with the source still there.
    #[test]
    fn clear_history_restarts_next_frame() {
        let (_turn, gpu) = crate::test_gpu();
        segcam_motion::gpu::status().expect("an adapter for segcam");
        let mut effects = Effects::new(&gpu);
        let (controls, values) = segcam_overlay();
        effects.start_stream(&gpu, "clip".into(), (64, 64), None);
        for (f, shade) in [0.25, 0.75, 0.25].into_iter().enumerate() {
            effects.write_source(&gpu, &vec![shade; 64 * 64 * 4]);
            render_to_float(&mut effects, &gpu, &controls, &values, f as f64);
        }
        effects.clear_history(&gpu);
        effects.write_source(&gpu, &vec![0.75; 64 * 64 * 4]);
        let first = render_to_float(&mut effects, &gpu, &controls, &values, 3.0);
        assert!(effects.last_outcome().finished);
        // segcam's first render shows its input.
        assert!(first.iter().all(|v| (v - 0.75).abs() < 0.01));
    }

    #[test]
    fn image_starts_without_history() {
        let (_turn, gpu) = crate::test_gpu();
        segcam_motion::gpu::status().expect("an adapter for segcam");
        let name = format!("vfx-preview-image-{}.png", std::process::id());
        let path = std::env::temp_dir().join(name);
        let grey = image::Rgba([191, 191, 191, 255]);
        image::RgbaImage::from_pixel(64, 64, grey)
            .save(&path)
            .unwrap();
        let mut effects = Effects::new(&gpu);
        let (controls, values) = segcam_overlay();
        effects.start_stream(&gpu, "clip".into(), (64, 64), None);
        for (f, shade) in [0.25, 0.75, 0.25].into_iter().enumerate() {
            effects.write_source(&gpu, &vec![shade; 64 * 64 * 4]);
            render_to_float(&mut effects, &gpu, &controls, &values, f as f64);
        }
        effects.load_image(&gpu, &path).unwrap();
        let _ = std::fs::remove_file(&path);
        let first = render_to_float(&mut effects, &gpu, &controls, &values, 3.0);
        assert!(effects.last_outcome().finished);
        // segcam's first render shows its input.
        let shade = 191.0 / 255.0;
        assert!(
            first
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| (p[0] - shade).abs() < 0.01)
        );
    }

    /// A CPU effect goes on after a loss with its source and its history.
    #[test]
    fn new_device_keeps_source_and_history() {
        let (_turn, lost) = crate::test_gpu();
        segcam_motion::gpu::status().expect("an adapter for segcam");
        let mut effects = Effects::new(&lost);
        let (controls, values) = segcam_overlay();
        effects.start_stream(&lost, "still".into(), (64, 64), None);
        effects.write_source(&lost, &vec![0.25; 64 * 64 * 4]);
        let picture = render_to_float(&mut effects, &lost, &controls, &values, 0.0);
        effects.device_lost();
        let (released, on_device) = effects.release();
        lost.device.destroy();
        drop(on_device);

        let gpu = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).unwrap();
        let mut effects = Effects::restore(&gpu, released);
        segcam_motion::gpu::status().expect("segcam's next device");
        assert_eq!(effects.source_name(), Some("still"));
        assert_eq!(effects.size(), (64, 64));
        // The same time, so no new frame: this draws what the history holds on the new device.
        let same = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);
        assert!(effects.last_outcome().finished, "nothing rendered");
        assert_eq!(picture, same);
        // A new frame reads the still, whose pixels were only on the lost device.
        render_to_float(&mut effects, &gpu, &controls, &values, 1.0);
        let settled = render_to_float(&mut effects, &gpu, &controls, &values, 2.0);
        assert_eq!(picture, settled, "the still didn't reach the new device");
    }

    #[cfg(windows)]
    #[test]
    fn release_on_device_frees_removed_adapter() {
        let (_turn, other) = crate::test_gpu();
        drop(other);
        let gpu = crate::warp_gpu();
        let mut effects = Effects::new(&gpu);
        let (mut controls, values) = shown("Gaussian Blur");
        controls.pattern = 1;
        render_to_float(&mut effects, &gpu, &controls, &values, 0.0);

        vfx_host::remove_d3d12_device(&gpu.device).expect("removed");
        let (_released, on_device) = effects.release();
        drop(gpu);
        assert!(
            !crate::warp_offered(),
            "the effects' objects don't hold the removed device"
        );
        drop(on_device);
        assert!(crate::wait_for_warp(), "something kept the removed device");
    }

    /// A GPU effect's state was on the device, so it's rebuilt and draws the same frame again.
    #[test]
    fn gpu_effect_redraws_same_frame_on_new_device() {
        let (_turn, lost) = crate::test_gpu();
        let mut effects = Effects::new(&lost);
        let (mut controls, values) = shown("Gaussian Blur");
        controls.pattern = 1;
        let picture = render_to_float(&mut effects, &lost, &controls, &values, 0.0);
        let (released, on_device) = effects.release();
        lost.device.destroy();
        drop(on_device);

        let gpu = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).unwrap();
        let mut effects = Effects::restore(&gpu, released);
        let same = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);
        assert_eq!(picture, same);
    }

    /// segcam Overlay on a 64 x 64 still of grey `shade`, rendered once at time 0, with the
    /// picture it gave.
    fn rendered_still(gpu: &Gpu, shade: f32) -> (Effects, Controls, ParamValues, Vec<f32>) {
        // A live render fails while segcam's device opens, and the first one must finish.
        segcam_motion::gpu::status().expect("a device for segcam");
        let mut effects = Effects::new(gpu);
        let (controls, values) = segcam_overlay();
        effects.start_stream(gpu, "still".into(), (64, 64), None);
        effects.write_source(gpu, &vec![shade; 64 * 64 * 4]);
        let picture = render_to_float(&mut effects, gpu, &controls, &values, 0.0);
        assert!(effects.last_outcome().finished && effects.last_outcome().new_picture);
        (effects, controls, values, picture)
    }

    /// A still stays one frame for a CPU effect while the clock runs.
    #[test]
    fn still_holds_while_clock_runs() {
        let (_turn, gpu) = crate::test_gpu();
        let (mut effects, controls, values, picture) = rendered_still(&gpu, 0.25);
        for time in [0.0, 2.0] {
            let same = render_to_float(&mut effects, &gpu, &controls, &values, time);
            let outcome = effects.last_outcome();
            assert!(!outcome.finished && !outcome.new_picture, "at {time}");
            assert_eq!(picture, same);
        }
    }

    /// The next write to a still is the next frame.
    #[test]
    fn still_write_starts_next_frame() {
        let (_turn, gpu) = crate::test_gpu();
        let (mut effects, controls, values, picture) = rendered_still(&gpu, 0.25);
        effects.write_source(&gpu, &vec![0.75; 64 * 64 * 4]);
        let after = render_to_float(&mut effects, &gpu, &controls, &values, 4.0);
        let outcome = effects.last_outcome();
        assert!(outcome.finished && outcome.new_picture);
        assert_ne!(picture, after);
    }

    /// segcam's first render shows its input, so a frame in RAM comes out unchanged.
    #[test]
    fn video_frame_passes_unchanged() {
        let (_turn, gpu) = crate::test_gpu();
        let mut effects = Effects::new(&gpu);
        let (controls, values) = segcam_overlay();
        let pixels: Vec<Argb<u8>> = (0..64 * 64)
            .map(|i: usize| Argb {
                alpha: 255,
                red: i as u8,
                green: (i / 3) as u8,
                blue: !(i as u8),
            })
            .collect();
        effects.start_video(&gpu, "clip".into(), (64, 64), 60.0);
        effects.render(&gpu, &controls, &values, 0.0);
        assert!(!effects.last_outcome().finished, "no frame has arrived");

        effects.video.as_mut().unwrap().pixels = pixels.clone();
        effects.render(&gpu, &controls, &values, 0.0);
        let Output::Cpu(out) = effects.output(&gpu) else {
            panic!("segcam is a CPU effect");
        };
        assert_eq!(out, pixels);
        // The texture the display pass reads holds the same picture in RGBA order.
        let EffectRun::Cpu(stage) = &effects.stage.run else {
            panic!("segcam is a CPU effect");
        };
        let on_gpu = stage.output().read_rgba8(&gpu);
        for (p, rgba) in pixels.iter().zip(on_gpu.as_chunks::<4>().0) {
            assert_eq!([p.red, p.green, p.blue, p.alpha], *rgba);
        }

        let (controls, values) = shown("Flip");
        let out = render_to_float(&mut effects, &gpu, &controls, &values, 0.0);
        let want: Vec<f32> = pixels
            .iter()
            .flat_map(|p| [p.red, p.green, p.blue, p.alpha].map(|b| f32::from(b) / 255.0))
            .collect();
        assert_eq!(out, want);
    }

    /// Both videos' first frames have time 0, which must not read as the same frame.
    #[test]
    fn new_video_replaces_picture() {
        let (_turn, gpu) = crate::test_gpu();
        let mut effects = Effects::new(&gpu);
        let (controls, values) = segcam_overlay();
        for shade in [64, 192] {
            let grey = Argb {
                alpha: 255,
                red: shade,
                green: shade,
                blue: shade,
            };
            effects.start_video(&gpu, "clip".into(), (64, 64), 60.0);
            effects.video.as_mut().unwrap().pixels = vec![grey; 64 * 64];
            effects.render(&gpu, &controls, &values, 0.0);
            let Output::Cpu(out) = effects.output(&gpu) else {
                panic!("segcam is a CPU effect");
            };
            assert!(out.iter().all(|p| *p == grey), "shade {shade}");
        }
    }
}

#[cfg(test)]
mod frame_size_tests {
    use super::frame_fits;

    #[test]
    fn frame_fits_compares_length_to_size() {
        let frame = vec![0.0f32; 4 * 3 * 4];
        assert!(frame_fits(&frame, (4, 3)));
        assert!(!frame_fits(&frame, (4, 2)));
    }
}
