//! The effect on the GPU: the steps of a [`crate::plan`] as compute and render passes, in one
//! submit. The frame is the host's texture where the host has one on this device, and otherwise
//! goes up as one. Each carve works on storage buffers (`carve.wgsl`)
//! and draws its picture (`draw.wgsl`), and the last step draws into the host's frame where
//! the host offers one on this device, or into a frame that is read back.
//!
//! The CPU carver (`carve.rs`) follows the shaders stage by stage and draws the same pixels, to
//! the bit: `gpu_matches_cpu` in `lib.rs` holds them to it.
//!
//! It needs compute shaders, so a device without them (WebGL2), a software adapter, or any
//! failure leaves the render to the CPU carver.

use std::num::NonZeroU64;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use vfx_core::cpu::{Argb, Depth, Image, ViewMut};
use vfx_core::device::{Device, DeviceBuild, NoDevice};
use vfx_core::{DeviceFaults, Frame, Gpu, GpuFrame, poll_device, wgpu};

use crate::plan::{Carve, Kind, Step};

/// How long a render waits for the GPU before the CPU takes the frame.
const TIMEOUT: Duration = Duration::from_secs(5);
/// The bytes of one `Params` block in a shader.
const PARAMS_BYTES: u64 = 64;
/// How many renders' buffers and textures are kept for the next ones.
const KEPT: usize = 2;
/// The lines one dispatch of `cumulate` covers, and the columns one of its workgroups owns: as
/// `BAND` and `TILE` in `carve.wgsl`.
const BAND: u32 = 64;
const TILE: u32 = 128;
const COMPUTE_STAGES: [&str; 9] = [
    "features", "energy", "cumulate", "join", "rank", "starts", "march", "spread", "apply",
];
const FORMATS: [wgpu::TextureFormat; 2] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgba32Float,
];

/// Why the GPU didn't draw a frame.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error(transparent)]
    NoDevice(#[from] NoDevice),
    #[error("the frame is too large for this GPU")]
    TooLarge,
    #[error("the GPU device was lost")]
    Lost,
    #[error("the GPU didn't finish in time")]
    Timeout,
    #[error("the GPU reported an error: {0}")]
    Device(String),
}

/// Why a device can't run the effect.
#[derive(Debug, thiserror::Error)]
#[error("the device can't run the carving shaders: {0}")]
pub struct Unsupported(&'static str);

static BUILD: LazyLock<DeviceBuild<Pipelines>> = LazyLock::new(|| {
    let declines_software = vfx_core::device::adapter_name_from_env().is_none();
    DeviceBuild::new(vfx_core::device::slot(), Pipelines::build)
        .declining_software(declines_software)
});

/// The pipelines on the process's device. A `live` caller gets [`NoDevice::Opening`] at once
/// while the device opens or the pipelines build; another waits for them.
pub fn pipelines(live: bool) -> Result<Arc<Pipelines>, NoDevice> {
    if live { BUILD.try_wait() } else { BUILD.wait() }
}

/// Whether `CONTENT_AWARE_GPU` leaves the GPU on: anything but `0`.
pub fn enabled_by_env() -> bool {
    std::env::var("CONTENT_AWARE_GPU").map_or(true, |v| v != "0")
}

/// The effect's shaders on one device, and what recent renders left to reuse.
pub struct Pipelines {
    compute: [wgpu::ComputePipeline; 9],
    /// For each of [`FORMATS`], the pipelines that draw into it.
    gather: [wgpu::RenderPipeline; 2],
    blit: [wgpu::RenderPipeline; 2],
    compute_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    kept: Mutex<Vec<Scratch>>,
    faults: DeviceFaults,
    /// "Apple M5, metal".
    name: String,
    // Dropped after everything made on it.
    device: Arc<Device>,
}

/// One render's buffers and textures.
#[derive(Default)]
struct Scratch {
    buffers: Option<Buffers>,
    input: Option<Source>,
    /// The pictures between steps, by turns.
    between: [Option<Source>; 2],
    /// The last step's picture, when it is read back.
    out: Option<Frame>,
    readback: Option<Readback>,
}

struct Buffers {
    room: Room,
    uniform: wgpu::Buffer,
    /// Reading `idx` buffer 0 and writing 1, and the reverse.
    compute: [wgpu::BindGroup; 2],
    /// Reading `idx` buffer 0, and 1.
    draw: [wgpu::BindGroup; 2],
}

/// What a render's buffers have to hold.
#[derive(Clone, Copy, Default, PartialEq)]
struct Room {
    cells: u64,
    /// Seams in a pass times lines.
    seams: u64,
    /// Cells in a line.
    line: u64,
    /// `Params` blocks.
    blocks: u64,
}

impl Room {
    fn of(steps: &[Step]) -> Self {
        let mut room = Self::default();
        for step in steps {
            let Kind::Carve(c) = &step.kind else {
                room.blocks += 1;
                continue;
            };
            let lines = u64::from(c.lines);
            let most = c.seams.iter().copied().max().unwrap_or(0);
            room.cells = room.cells.max(u64::from(c.stride) * lines);
            room.seams = room.seams.max(u64::from(most) * lines);
            room.line = room.line.max(u64::from(c.stride));
            // A block for a pass and each of its bands, and one each for the cells and the picture.
            room.blocks += 2 + c.seams.len() as u64 * (1 + u64::from(row_blocks(c.lines)));
        }
        room
    }

    fn holds(&self, other: &Self) -> bool {
        self.cells >= other.cells
            && self.seams >= other.seams
            && self.line >= other.line
            && self.blocks >= other.blocks
    }

    fn max(self, other: Self) -> Self {
        Self {
            cells: self.cells.max(other.cells),
            seams: self.seams.max(other.seams),
            line: self.line.max(other.line),
            blocks: self.blocks.max(other.blocks),
        }
    }
}

/// The picture a render starts from.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Pixels(Image<'a>),
    /// A live host's frame on this device ([`Pipelines::reads`]). Live hosts hand out 8-bit
    /// pixels, so a float frame is worked on at 8 bits too and draws what its pixels would.
    Texture(&'a Frame),
}

impl Input<'_> {
    pub fn size(&self) -> (i32, i32) {
        match self {
            Self::Pixels(image) => image.size(),
            Self::Texture(frame) => (frame.width as i32, frame.height as i32),
        }
    }
}

/// A picture a step reads.
struct Source {
    frame: Frame,
    bind: wgpu::BindGroup,
}

struct Readback {
    buffer: wgpu::Buffer,
    /// Bytes from one row to the next.
    pitch: u32,
    size: (u32, u32, wgpu::TextureFormat),
}

/// The `Params` blocks of a render, each at a multiple of the device's uniform alignment.
struct Blocks {
    bytes: Vec<u8>,
    align: usize,
}

impl Blocks {
    /// Adds a block and returns its offset.
    fn push(&mut self, words: [u32; 16]) -> u32 {
        let offset = self.bytes.len();
        self.bytes.extend_from_slice(bytemuck::bytes_of(&words));
        self.bytes.resize(offset + self.align, 0);
        offset as u32
    }
}

/// The `Params` blocks of a pass that give `cumulate` a band's first line: a band of the lines
/// above the middle and one of those below share one.
fn row_blocks(lines: u32) -> u32 {
    lines.div_ceil(2).div_ceil(BAND)
}

fn format_index(format: wgpu::TextureFormat) -> Option<usize> {
    FORMATS.iter().position(|&f| f == format)
}

impl Pipelines {
    fn build(device: &Arc<Device>) -> Result<Self, Unsupported> {
        let gpu = device.gpu();
        let limits = gpu.device.limits();
        if limits.max_compute_workgroups_per_dimension == 0 {
            return Err(Unsupported("no compute shaders"));
        }
        if limits.max_compute_invocations_per_workgroup < 256
            || limits.max_compute_workgroup_size_x < 256
        {
            return Err(Unsupported("workgroups smaller than 256"));
        }
        if limits.max_storage_buffers_per_shader_stage < 7 {
            return Err(Unsupported("fewer than 7 storage buffers a stage"));
        }
        let d = &gpu.device;
        let buffer = |binding, visibility, ty, min: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: ty == wgpu::BufferBindingType::Uniform,
                min_binding_size: NonZeroU64::new(min),
            },
            count: None,
        };
        let (compute, fragment) = (wgpu::ShaderStages::COMPUTE, wgpu::ShaderStages::FRAGMENT);
        let uniform = wgpu::BufferBindingType::Uniform;
        let mut entries = vec![buffer(0, compute, uniform, 56)];
        entries.extend((1..=7).map(|binding| {
            let ty = wgpu::BufferBindingType::Storage { read_only: false };
            buffer(binding, compute, ty, 4)
        }));
        let compute_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("content aware carve"),
            entries: &entries,
        });
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let draw_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("content aware draw"),
            entries: &[
                buffer(0, fragment, uniform, 56),
                buffer(1, fragment, read, 4),
            ],
        });
        let texture_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("content aware picture"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: compute | fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let module = |label, source: &str| {
            d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let layout = |label, first| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(first), Some(&texture_layout)],
                immediate_size: 0,
            })
        };
        let carve = module("content aware carve", include_str!("carve.wgsl"));
        let carve_layout = layout("content aware carve", &compute_layout);
        let compute = COMPUTE_STAGES.map(|stage| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(stage),
                layout: Some(&carve_layout),
                module: &carve,
                entry_point: Some(stage),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let draw = module("content aware draw", include_str!("draw.wgsl"));
        let draw_pipeline_layout = layout("content aware draw", &draw_layout);
        let render = |stage, format| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(stage),
                layout: Some(&draw_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &draw,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &draw,
                    entry_point: Some(stage),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let info = device.adapter_info();
        Ok(Self {
            compute,
            gather: FORMATS.map(|format| render("gather", format)),
            blit: FORMATS.map(|format| render("blit", format)),
            compute_layout,
            draw_layout,
            texture_layout,
            kept: Mutex::new(Vec::new()),
            faults: gpu.faults(),
            name: format!("{}, {}", info.name, info.backend),
            device: device.clone(),
        })
    }

    /// The adapter and backend, for a status line.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether `frame` is on this device and in a format the last step can draw into.
    pub fn draws_into(&self, frame: &GpuFrame<'_>) -> bool {
        self.device.host_shared()
            && self.faults.same_device(&frame.gpu.faults())
            && format_index(frame.frame.format).is_some()
    }

    /// Whether a render can start from `frame` ([`Input::Texture`]): it is on this device and in
    /// a format hosts share frames in.
    pub fn reads(&self, frame: &GpuFrame<'_>) -> bool {
        self.device.host_shared()
            && self.faults.same_device(&frame.gpu.faults())
            && (format_index(frame.frame.format).is_some()
                || frame.frame.format == wgpu::TextureFormat::Bgra8Unorm)
    }

    /// Runs `steps` on `input` and draws the result into `host`, a frame on this device, or
    /// reads it back into `pixels`.
    pub fn render<C: Depth>(
        &self,
        input: Input<'_>,
        steps: &[Step],
        protect_skin: bool,
        host: Option<&Frame>,
        pixels: Option<&mut ViewMut<'_, C>>,
    ) -> Result<(), GpuError> {
        if self.device.lost().is_some() {
            return Err(GpuError::Lost);
        }
        let errors_before = self.faults.error_count();
        let mut scratch = self.kept().pop().unwrap_or_default();
        self.run(&mut scratch, input, steps, protect_skin, host, pixels)?;
        if self.device.lost().is_some() {
            return Err(GpuError::Lost);
        }
        if self.faults.error_count() != errors_before {
            let error = self.faults.last_error();
            return Err(GpuError::Device(
                error.map_or_else(|| "unknown".to_owned(), |e| e.to_string()),
            ));
        }
        let mut kept = self.kept();
        if kept.len() < KEPT {
            kept.push(scratch);
        }
        Ok(())
    }

    fn kept(&self) -> std::sync::MutexGuard<'_, Vec<Scratch>> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run<C: Depth>(
        &self,
        scratch: &mut Scratch,
        input: Input<'_>,
        steps: &[Step],
        protect_skin: bool,
        host: Option<&Frame>,
        pixels: Option<&mut ViewMut<'_, C>>,
    ) -> Result<(), GpuError> {
        let gpu = self.device.gpu();
        let limits = gpu.device.limits();
        let (width, height) = input.size();
        let frame = [width as u32, height as u32];
        let Some(last) = steps.last() else {
            return Ok(());
        };
        debug_assert_eq!(last.size, frame);
        let work = match input {
            Input::Pixels(Image::U8(_)) | Input::Texture(_) => wgpu::TextureFormat::Rgba8Unorm,
            Input::Pixels(_) => wgpu::TextureFormat::Rgba32Float,
        };
        // What the shaders count a pixel's levels in.
        let quantum: u32 = if work == wgpu::TextureFormat::Rgba8Unorm {
            255
        } else {
            65535
        };

        // Room for everything, before anything is made.
        let room = Room::of(steps);
        let align = u64::from(limits.min_uniform_buffer_offset_alignment).max(PARAMS_BYTES);
        let largest = (room.cells * 4)
            .max(room.seams * 4)
            .max(room.blocks * align);
        let side = (steps.iter().flat_map(|s| s.size).chain(frame))
            .max()
            .unwrap_or(0);
        if largest > limits.max_storage_buffer_binding_size
            || largest > limits.max_buffer_size
            || side > limits.max_texture_dimension_2d
        {
            return Err(GpuError::TooLarge);
        }
        if !(scratch.buffers.as_ref()).is_some_and(|b| b.room.holds(&room)) {
            let room = scratch.buffers.take().map_or(room, |b| b.room.max(room));
            scratch.buffers = Some(self.buffers(room, align));
        }
        let fits = |s: &Option<Source>, size: [u32; 2], exact: bool| {
            s.as_ref().is_some_and(|s| {
                let has = [s.frame.width, s.frame.height];
                let holds = has[0] >= size[0] && has[1] >= size[1];
                s.frame.format == work && if exact { has == size } else { holds }
            })
        };
        if matches!(input, Input::Pixels(_)) && !fits(&scratch.input, frame, true) {
            scratch.input = Some(self.source(frame, work));
        }
        // The pictures between steps share two textures, as large as the largest of them.
        let between = steps[..steps.len() - 1].iter().fold([0, 0], |size, s| {
            [size[0].max(s.size[0]), size[1].max(s.size[1])]
        });
        for (i, slot) in scratch.between.iter_mut().enumerate() {
            let used = steps.len() > i + 1;
            if used && !fits(slot, between, false) {
                let has = slot.as_ref().map_or([0, 0], |s| {
                    if s.frame.format == work {
                        [s.frame.width, s.frame.height]
                    } else {
                        [0, 0]
                    }
                });
                let size = [between[0].max(has[0]), between[1].max(has[1])];
                *slot = Some(self.source(size, work));
            }
        }
        if host.is_none() {
            let fits = (scratch.out.as_ref())
                .is_some_and(|f| (f.width, f.height, f.format) == (frame[0], frame[1], work));
            if !fits {
                scratch.out = Some(Frame::new(gpu, frame[0], frame[1], work));
            }
        }

        let buffers = scratch.buffers.as_ref().expect("made above");
        let host_input;
        let first = match input {
            Input::Pixels(image) => {
                let upload = scratch.input.as_ref().expect("made above");
                let frame = &upload.frame;
                (GpuFrame { gpu, frame }.write(image)).map_err(|_| GpuError::Lost)?;
                &upload.bind
            }
            Input::Texture(frame) => {
                host_input = self.bind(frame);
                &host_input
            }
        };

        let out = host.or(scratch.out.as_ref()).expect("made above");
        let mut blocks = Blocks {
            bytes: Vec::with_capacity((room.blocks * align) as usize),
            align: align as usize,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let (mut source, mut size) = (first, frame);
        for (i, step) in steps.iter().enumerate() {
            let target = if i + 1 == steps.len() {
                out
            } else {
                &scratch.between[i % 2].as_ref().expect("made above").frame
            };
            let format = format_index(target.format).ok_or(GpuError::TooLarge)?;
            let (pipeline, bind, offset) = match &step.kind {
                Kind::Carve(c) => {
                    let words = |width: u32, seams: u32, row: u32| {
                        let most = c.seams.iter().copied().max().unwrap_or(1);
                        let mut words = [0u32; 16];
                        words[..14].copy_from_slice(&[
                            c.stride,
                            c.lines,
                            width,
                            width - u32::from(c.keep_last),
                            seams,
                            most,
                            c.block,
                            c.axis as u32,
                            size[c.axis],
                            size[1 - c.axis],
                            u32::from(c.grow),
                            u32::from(protect_skin),
                            row,
                            quantum,
                        ]);
                        words
                    };
                    let kept = self.carve(&mut encoder, &mut blocks, buffers, source, c, &words);
                    let left = c.stride - c.seam_count();
                    let offset = blocks.push(words(left, 0, 0));
                    (&self.gather[format], &buffers.draw[kept], offset)
                }
                kind => {
                    let mut words = [0u32; 16];
                    let mode = u32::from(matches!(kind, Kind::Centre));
                    words[..6].copy_from_slice(&[
                        size[0],
                        size[1],
                        step.size[0],
                        step.size[1],
                        mode,
                        quantum,
                    ]);
                    (&self.blit[format], &buffers.draw[0], blocks.push(words))
                }
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("content aware picture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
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
            let [w, h] = step.size;
            pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, w, h);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[offset]);
            pass.set_bind_group(1, source, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            size = step.size;
            if let Some(next) = &scratch.between[i % 2] {
                source = &next.bind;
            }
        }
        gpu.queue.write_buffer(&buffers.uniform, 0, &blocks.bytes);

        let Some(pixels) = pixels else {
            gpu.queue.submit(Some(encoder.finish()));
            return Ok(());
        };
        let fits = (scratch.readback.as_ref())
            .is_some_and(|r| r.size == (out.width, out.height, out.format));
        if !fits {
            scratch.readback = Some(Readback::new(gpu, out));
        }
        let readback = scratch.readback.as_ref().expect("made above");
        let read = readback.read(gpu, out, encoder, pixels);
        if read.is_err() {
            // Its map may still be pending.
            scratch.readback = None;
        }
        read
    }

    /// Records one carve's passes, and returns which `idx` buffer holds what they left.
    fn carve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        blocks: &mut Blocks,
        buffers: &Buffers,
        source: &wgpu::BindGroup,
        c: &Carve,
        words: &dyn Fn(u32, u32, u32) -> [u32; 16],
    ) -> usize {
        let [
            features,
            energy,
            cumulate,
            join,
            rank,
            starts,
            march,
            spread,
            apply,
        ] = &self.compute;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("content aware carve"),
            timestamp_writes: None,
        });
        let grid = |width: u32| (width.div_ceil(8), c.lines.div_ceil(8), 1);
        pass.set_bind_group(1, source, &[]);
        pass.set_bind_group(
            0,
            &buffers.compute[0],
            &[blocks.push(words(c.stride, 0, 0))],
        );
        pass.set_pipeline(features);
        let (x, y, z) = grid(c.stride);
        pass.dispatch_workgroups(x, y, z);
        let (mut width, mut current) = (c.stride, 0);
        for &seams in &c.seams {
            let open = width - u32::from(c.keep_last);
            pass.set_bind_group(
                0,
                &buffers.compute[current],
                &[blocks.push(words(width, seams, 0))],
            );
            pass.set_pipeline(energy);
            let (x, y, z) = grid(width);
            pass.dispatch_workgroups(x, y, z);
            // From the first line down and the last line up at once, to meet in the middle: a
            // band of lines at a time, each reading the band before.
            pass.set_pipeline(cumulate);
            for row in (0..c.lines.div_ceil(2)).step_by(BAND as usize) {
                if row > 0 {
                    let offset = blocks.push(words(width, seams, row));
                    pass.set_bind_group(0, &buffers.compute[current], &[offset]);
                }
                pass.dispatch_workgroups(width.div_ceil(TILE), 2, 1);
            }
            if row_blocks(c.lines) > 1 {
                // Back to the pass's first block.
                let offset = blocks.push(words(width, seams, 0));
                pass.set_bind_group(0, &buffers.compute[current], &[offset]);
            }
            pass.set_pipeline(join);
            pass.dispatch_workgroups(open.div_ceil(64), 1, 1);
            pass.set_pipeline(rank);
            pass.dispatch_workgroups(open.div_ceil(64), 1, 1);
            pass.set_pipeline(starts);
            pass.dispatch_workgroups(open.div_ceil(64), 1, 1);
            // A thread to each half of a seam, then a thread to a line.
            pass.set_pipeline(march);
            pass.dispatch_workgroups(seams.div_ceil(64), 2, 1);
            pass.set_pipeline(spread);
            pass.dispatch_workgroups(c.lines.div_ceil(64), 1, 1);
            pass.set_pipeline(apply);
            let (x, y, z) = grid(width - seams);
            pass.dispatch_workgroups(x, y, z);
            width -= seams;
            current ^= 1;
        }
        current
    }

    fn buffers(&self, room: Room, align: u64) -> Buffers {
        let d = &self.device.gpu().device;
        let buffer = |label, size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(8),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let uniform = buffer(
            "content aware params",
            room.blocks * align,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let feat = buffer("content aware cells", room.cells * 4, storage);
        let idx = [0, 1].map(|_| buffer("content aware columns", room.cells * 4, storage));
        let cost = buffer("content aware cost", room.cells * 4, storage);
        let seam = buffer("content aware seams", room.seams * 4, storage);
        let total = buffer("content aware totals", room.cells * 4, storage);
        let sel = buffer("content aware ends", room.line * 4, storage);
        let params = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniform,
            offset: 0,
            size: NonZeroU64::new(PARAMS_BYTES),
        });
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let compute = [0, 1].map(|from: usize| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("content aware carve"),
                layout: &self.compute_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.clone(),
                    },
                    entry(1, &feat),
                    entry(2, &idx[from]),
                    entry(3, &idx[1 - from]),
                    entry(4, &cost),
                    entry(5, &seam),
                    entry(6, &sel),
                    entry(7, &total),
                ],
            })
        });
        let draw = [0, 1].map(|from: usize| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("content aware draw"),
                layout: &self.draw_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.clone(),
                    },
                    entry(1, &idx[from]),
                ],
            })
        });
        Buffers {
            room,
            uniform,
            compute,
            draw,
        }
    }

    fn source(&self, size: [u32; 2], format: wgpu::TextureFormat) -> Source {
        let frame = Frame::new(self.device.gpu(), size[0], size[1], format);
        let bind = self.bind(&frame);
        Source { frame, bind }
    }

    fn bind(&self, frame: &Frame) -> wgpu::BindGroup {
        let device = &self.device.gpu().device;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("content aware picture"),
            layout: &self.texture_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&frame.view),
            }],
        })
    }
}

impl Readback {
    fn new(gpu: &Gpu, frame: &Frame) -> Self {
        let row = frame.width * frame.bytes_per_pixel();
        let pitch = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("content aware readback"),
            size: u64::from(pitch) * u64::from(frame.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            pitch,
            size: (frame.width, frame.height, frame.format),
        }
    }

    /// Submits `encoder` with a copy of `frame` after it, waits, and converts into `pixels`.
    fn read<C: Depth>(
        &self,
        gpu: &Gpu,
        frame: &Frame,
        mut encoder: wgpu::CommandEncoder,
        pixels: &mut ViewMut<'_, C>,
    ) -> Result<(), GpuError> {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.pitch),
                    rows_per_image: Some(frame.height),
                },
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
        let submission_index = gpu.queue.submit(Some(encoder.finish()));
        let (sent, mapped) = std::sync::mpsc::channel();
        (self.buffer.slice(..)).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sent.send(result);
        });
        let wait = wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: Some(TIMEOUT),
        };
        poll_device(&gpu.device, wait).map_err(|_| GpuError::Timeout)?;
        // Another thread's poll may be the one that calls back, a moment later.
        match mapped.recv_timeout(TIMEOUT) {
            Ok(Ok(())) => {}
            Err(RecvTimeoutError::Timeout) => return Err(GpuError::Timeout),
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => return Err(GpuError::Lost),
        }
        {
            let data = (self.buffer.slice(..).get_mapped_range()).map_err(|_| GpuError::Lost)?;
            let rows = data.chunks(self.pitch as usize);
            for (y, row) in pixels.rows().zip(rows) {
                store(frame.format, row, pixels.row_mut(y));
            }
        }
        self.buffer.unmap();
        Ok(())
    }
}

/// Converts a row read back in `format` into `out`.
fn store<C: Depth>(format: wgpu::TextureFormat, row: &[u8], out: &mut [Argb<C>]) {
    if format == wgpu::TextureFormat::Rgba8Unorm {
        // A `u8` output takes the bytes as they are.
        let channel = |byte: u8| match bytemuck::try_cast::<u8, C>(byte) {
            Ok(same) => same,
            Err(_) => C::from_unit(f32::from(byte) / 255.0),
        };
        for (o, &[r, g, b, a]) in out.iter_mut().zip(row.as_chunks::<4>().0) {
            *o = Argb {
                alpha: channel(a),
                red: channel(r),
                green: channel(g),
                blue: channel(b),
            };
        }
    } else {
        for (o, p) in out.iter_mut().zip(row.as_chunks::<16>().0) {
            let channel = |i: usize| {
                let bytes = [p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]];
                C::from_unit(f32::from_le_bytes(bytes))
            };
            *o = Argb {
                alpha: channel(3),
                red: channel(0),
                green: channel(1),
                blue: channel(2),
            };
        }
    }
}
