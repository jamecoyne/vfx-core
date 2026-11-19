//! The analysed frames of a live source whose frames are textures. The newest finished grid
//! is analysed, one or two renders after its frame, so the frame is kept as an RGBA8 copy
//! until its tiles are cut from it: windows trail the backdrop, crops never trail their
//! analysis.

use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

use vfx_core::wgpu;

#[cfg(not(target_arch = "wasm32"))]
use crate::face_inputs::{FaceInputPass, FaceInputReadback};
use crate::grid_pass::{GridError, GridReadback};
use crate::motion::LumaGrid;

/// A frame whose grid came back, with the copy its tiles are cut from.
pub(crate) struct FinishedFrame {
    pub number: i64,
    pub grid: LumaGrid,
    pub copy: Arc<FrameCopy>,
}

/// An RGBA8 texture holding a frame's ARGB bytes, the layout the tile cut reads. A face
/// detection keeps its frame's copy, which then stays out of the pool until
/// [`AnalysedFrames::recycle`] gets it back.
pub(crate) struct FrameCopy {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl FrameCopy {
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }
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
    copies: BTreeMap<i64, Arc<FrameCopy>>,
    /// Copies released, for the next frames of the same size.
    free: Vec<FrameCopy>,
    /// The copy [`Self::current`] made of a frame `submit` didn't copy.
    latest: Option<FrameCopy>,
    /// Made on the first detection that asks for it.
    #[cfg(not(target_arch = "wasm32"))]
    face_inputs: Option<Arc<Mutex<FaceInputReadback>>>,
    #[cfg(test)]
    copies_made: std::cell::Cell<usize>,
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
            #[cfg(not(target_arch = "wasm32"))]
            face_inputs: None,
            #[cfg(test)]
            copies_made: Default::default(),
        }
    }

    /// The readback that makes face model inputs from these frames' copies, on their device.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn face_inputs(&mut self) -> &Arc<Mutex<FaceInputReadback>> {
        self.face_inputs.get_or_insert_with(|| {
            let pass = FaceInputPass::new(&self.device, &self.queue);
            Arc::new(Mutex::new(FaceInputReadback::new(pass)))
        })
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
        self.forget_unreturnable();
        let copy = self.copy_to_argb(frame);
        self.in_flight.insert(index, number);
        self.copies.insert(number, Arc::new(copy));
        Ok(())
    }

    /// Drops the frames whose grids the ring can no longer return, and lets their copies go.
    /// A held picture submits one number twice, so a copy a newer grid still needs stays.
    fn forget_unreturnable(&mut self) {
        let oldest = self.grids.oldest_returnable();
        let returnable = self.in_flight.split_off(&oldest);
        let gone = std::mem::replace(&mut self.in_flight, returnable);
        for number in gone.into_values() {
            if !self.in_flight.values().any(|&n| n == number) {
                self.release_copy(number);
            }
        }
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
        #[cfg(test)]
        self.copies_made.set(self.copies_made.get() + 1);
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
            self.forget_unreturnable();
            return Ok(None);
        };
        let Some(number) = take_in_flight(&mut self.in_flight, finished.index) else {
            return Ok(None);
        };
        let older: Vec<i64> = self.copies.range(..number).map(|(&n, _)| n).collect();
        for n in older {
            self.release_copy(n);
        }
        Ok(self.copies.get(&number).map(|copy| FinishedFrame {
            number,
            grid: finished.grid,
            copy: Arc::clone(copy),
        }))
    }

    /// Lets `finished`'s copy go. The queue orders a later frame's copy into the same texture
    /// after the cut that reads it. A copy a detection keeps stays out of the pool.
    pub(crate) fn release(&mut self, finished: FinishedFrame) {
        let FinishedFrame { number, copy, .. } = finished;
        drop(copy);
        self.release_copy(number);
    }

    fn release_copy(&mut self, number: i64) {
        if let Some(copy) = self.copies.remove(&number) {
            self.recycle(copy);
        }
    }

    /// Puts `copy` back in the pool if nothing else holds it.
    pub(crate) fn recycle(&mut self, copy: Arc<FrameCopy>) {
        if let Ok(copy) = Arc::try_unwrap(copy) {
            self.free.push(copy);
        }
    }

    /// Forgets every frame on its way and lets its copy go. No grid submitted before comes
    /// back from [`Self::newest_finished`].
    pub(crate) fn clear(&mut self) {
        self.in_flight.clear();
        let numbers: Vec<i64> = self.copies.keys().copied().collect();
        for n in numbers {
            self.release_copy(n);
        }
    }
}

/// Removes the grid `index` that came back from `in_flight` and returns its frame number. Grids
/// submitted before it are dropped too: the ring returns none of them now. A held picture
/// submits one number on every render, so the grids after it stay whatever their number.
fn take_in_flight(in_flight: &mut BTreeMap<u64, i64>, index: u64) -> Option<i64> {
    let number = in_flight.remove(&index)?;
    in_flight.retain(|&later, _| later > index);
    Some(number)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::gpu;

    /// A held picture's next grid is still taken after its first one came back.
    #[test]
    fn held_frame_keeps_next_grid() {
        let mut in_flight = BTreeMap::from([(4, 10), (5, 10)]);
        assert_eq!(take_in_flight(&mut in_flight, 4), Some(10));
        assert_eq!(take_in_flight(&mut in_flight, 5), Some(10));
    }

    /// Grids submitted before the one that came back are dropped with it.
    #[test]
    fn older_grids_dropped_on_return() {
        let mut in_flight = BTreeMap::from([(3, 8), (4, 9), (5, 10)]);
        assert_eq!(take_in_flight(&mut in_flight, 4), Some(9));
        assert_eq!(in_flight, BTreeMap::from([(5, 10)]));
    }

    /// A frame whose copies are released after each analysis takes one copy from the pool
    /// again and again.
    #[test]
    fn released_copy_is_reused() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let frame = small_frame(device);
        let grids = GridReadback::new(context.swarm.grid_pass());
        let mut frames = AnalysedFrames::new(device, queue, grids);
        for number in 0..6 {
            frames.submit(&frame, number, 16).expect("the grid starts");
            vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely()).expect("a device");
            let finished = frames
                .newest_finished()
                .expect("a grid")
                .expect("its frame");
            frames.release(finished);
        }
        assert_eq!(frames.copies_made.get(), 1);
    }

    /// Every grid comes back 3 submits late, past the ring's age limit, so none is returned.
    #[test]
    fn late_grids_release_copies() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let frame = small_frame(device);
        let grids = GridReadback::new(context.swarm.grid_pass());
        let mut frames = AnalysedFrames::new(device, queue, grids);
        for number in 0..102 {
            // Three submits fill the ring, and the next three are skipped.
            frames.submit(&frame, number, 16).expect("the grid starts");
            if number % 6 == 5 {
                vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely())
                    .expect("a device");
                assert!(frames.newest_finished().expect("a grid").is_none());
            }
        }
        assert!(
            frames.copies.len() <= 3,
            "{} copies kept",
            frames.copies.len()
        );
    }

    fn small_frame(device: &wgpu::Device) -> vfx_core::Frame {
        let size = wgpu::Extent3d {
            width: 64,
            height: 36,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        vfx_core::Frame {
            view: texture.create_view(&Default::default()),
            texture,
            width: size.width,
            height: size.height,
            format: wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}
