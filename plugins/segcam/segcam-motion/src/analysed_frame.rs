//! The analysed frames of a live source whose frames are textures. The newest finished grid
//! is analysed, one or two renders after its frame, so the frame is kept as an RGBA8 copy
//! until its tiles are cut from it: windows trail the backdrop, crops never trail their
//! analysis.

use std::collections::BTreeMap;

use vfx_core::wgpu;

use crate::grid_pass::{GridError, GridReadback};
use crate::motion::LumaGrid;

/// A frame whose grid came back, with the copy its tiles are cut from.
pub(crate) struct FinishedFrame {
    pub number: i64,
    pub grid: LumaGrid,
    /// RGBA8 holding the frame's ARGB bytes, the layout the tile cut reads.
    pub copy: wgpu::TextureView,
}

struct FrameCopy {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Copies each analysed frame and reads its grid back through a [`GridReadback`], so a live
/// render takes the newest finished grid without waiting.
pub(crate) struct AnalysedFrames {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    grids: GridReadback,
    /// Frame numbers by the index of their grid's readback.
    in_flight: BTreeMap<u64, i64>,
    copies: BTreeMap<i64, FrameCopy>,
    /// Copies released, for the next frames of the same size.
    free: Vec<FrameCopy>,
    /// The copy [`Self::current`] made of a frame `submit` didn't copy.
    latest: Option<FrameCopy>,
}

impl AnalysedFrames {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, grids: GridReadback) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("segcam analysed frame"),
            source: wgpu::ShaderSource::Wgsl(include_str!("analysed_frame.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("segcam analysed frame"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("segcam analysed frame"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("segcam analysed frame"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("argb"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            pipeline,
            grids,
            in_flight: BTreeMap::new(),
            copies: BTreeMap::new(),
            free: Vec::new(),
            latest: None,
        }
    }

    /// Starts the grid of `frame`, frame `number`, at `grid_width` cells across, and copies the
    /// frame for its cut. When every readback slot is busy, the frame gets neither.
    pub(crate) fn submit(
        &mut self,
        frame: &vfx_core::Frame,
        number: i64,
        grid_width: i32,
    ) -> Result<(), GridError> {
        let Some(index) = self.grids.submit(&frame.texture, grid_width)? else {
            return Ok(());
        };
        let copy = self.copy_to_argb(frame);
        self.in_flight.insert(index, number);
        self.copies.insert(number, copy);
        Ok(())
    }

    /// Copies `frame` into an RGBA8 texture of its ARGB bytes, one released earlier if its size
    /// fits.
    fn copy_to_argb(&mut self, frame: &vfx_core::Frame) -> FrameCopy {
        let size = wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        };
        self.free.retain(|copy| copy.texture.size() == size);
        let copy = self.free.pop().unwrap_or_else(|| self.new_copy(size));
        self.draw_copy(frame, &copy.view);
        copy
    }

    /// The RGBA8 copy of `frame`, frame `number`, for a draw that reads the current frame:
    /// the one [`Self::submit`] made, or one kept for draws.
    pub(crate) fn current(&mut self, frame: &vfx_core::Frame, number: i64) -> wgpu::TextureView {
        if let Some(copy) = self.copies.get(&number) {
            return copy.view.clone();
        }
        let size = wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        };
        let copy = match self.latest.take() {
            Some(copy) if copy.texture.size() == size => copy,
            _ => self.new_copy(size),
        };
        self.draw_copy(frame, &copy.view);
        let view = copy.view.clone();
        self.latest = Some(copy);
        view
    }

    fn new_copy(&self, size: wgpu::Extent3d) -> FrameCopy {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("segcam analysed frame"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        FrameCopy { texture, view }
    }

    /// Draws `frame` into `target` in ARGB order.
    fn draw_copy(&self, frame: &vfx_core::Frame, target: &wgpu::TextureView) {
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("segcam analysed frame"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&frame.view),
            }],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("segcam analysed frame"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        self.queue.submit(Some(encoder.finish()));
    }

    /// Returns the newest frame whose grid is back, without waiting. Frames older than it that
    /// are still on their way are dropped with their copies. Its own copy stays until
    /// [`Self::release`].
    pub(crate) fn newest_finished(&mut self) -> Result<Option<FinishedFrame>, GridError> {
        let Some(finished) = self.grids.newest_finished()? else {
            return Ok(None);
        };
        let Some(number) = self.in_flight.remove(&finished.index) else {
            return Ok(None);
        };
        self.in_flight.retain(|_, &mut later| later > number);
        let older: Vec<i64> = self.copies.range(..number).map(|(&n, _)| n).collect();
        for n in older {
            self.release(n);
        }
        Ok(self.copies.get(&number).map(|copy| FinishedFrame {
            number,
            grid: finished.grid,
            copy: copy.view.clone(),
        }))
    }

    /// Lets the copy of frame `number` go. The queue orders a later frame's copy into the same
    /// texture after the cut that reads it.
    pub(crate) fn release(&mut self, number: i64) {
        if let Some(copy) = self.copies.remove(&number) {
            self.free.push(copy);
        }
    }

    /// Forgets every frame on its way and lets its copy go. No grid submitted before comes
    /// back from [`Self::newest_finished`].
    pub(crate) fn clear(&mut self) {
        self.in_flight.clear();
        let numbers: Vec<i64> = self.copies.keys().copied().collect();
        for n in numbers {
            self.release(n);
        }
    }
}
