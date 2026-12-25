//! The analysed frames of a live source whose frames are textures. The newest finished grid
//! is analysed, one or two renders after its frame, so the frame is kept as an RGBA8 copy
//! until its tiles are cut from it: windows trail the backdrop, crops never trail their
//! analysis. Each grid's readback owns its frame's copy until the grid comes back or can't
//! be returned.

use std::sync::{Arc, Mutex};

use vfx_core::wgpu;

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

/// What a grid's readback carries from its submit to its result: the frame it was drawn from.
pub(crate) struct GridFrame {
    number: i64,
    copy: Arc<FrameCopy>,
}

/// Makes the frames' RGBA8 copies, and keeps the released ones for the next frames of the same
/// size.
struct CopyPool {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    free: Vec<FrameCopy>,
    /// The copy [`Self::scratch_copy`] draws into.
    scratch: Option<FrameCopy>,
    #[cfg(test)]
    copies_made: std::cell::Cell<usize>,
    /// Makes the next copy's texture come back refused.
    #[cfg(test)]
    refuse_next_copy: std::cell::Cell<bool>,
}

impl CopyPool {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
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
            free: Vec::new(),
            scratch: None,
            #[cfg(test)]
            copies_made: Default::default(),
            #[cfg(test)]
            refuse_next_copy: Default::default(),
        }
    }

    /// An RGBA8 texture for a copy of `frame`, one released earlier if its size fits. Nothing
    /// is drawn into it yet.
    fn copy_target(&mut self, frame: &vfx_core::Frame) -> FrameCopy {
        let size = extent(frame);
        self.free.retain(|copy| copy.texture.size() == size);
        self.free.pop().unwrap_or_else(|| self.new_copy(size))
    }

    /// A copy of `frame` in the scratch texture, for a draw of a frame no submit copied.
    fn scratch_copy(&mut self, frame: &vfx_core::Frame) -> wgpu::TextureView {
        let size = extent(frame);
        let copy = match self.scratch.take() {
            Some(copy) if copy.texture.size() == size => copy,
            _ => self.new_copy(size),
        };
        self.draw_copy(frame, &copy.view);
        let view = copy.view.clone();
        self.scratch = Some(copy);
        view
    }

    fn new_copy(&self, size: wgpu::Extent3d) -> FrameCopy {
        #[cfg(test)]
        self.copies_made.set(self.copies_made.get() + 1);
        #[cfg(not(test))]
        let mip_level_count = 1;
        // Without a mip level the texture is invalid, as one the GPU refused is.
        #[cfg(test)]
        let mip_level_count = u32::from(!self.refuse_next_copy.take());
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("segcam analysed frame"),
            size,
            mip_level_count,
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

    /// Puts `copy` back in the pool if nothing else holds it.
    fn recycle(&mut self, copy: Arc<FrameCopy>) {
        if let Ok(copy) = Arc::try_unwrap(copy) {
            self.free.push(copy);
        }
    }
}

fn extent(frame: &vfx_core::Frame) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: frame.width,
        height: frame.height,
        depth_or_array_layers: 1,
    }
}

/// Copies each analysed frame and reads its grid back through a [`GridReadback`], so a live
/// render takes the newest finished grid without waiting.
pub(crate) struct AnalysedFrames {
    pool: CopyPool,
    grids: GridReadback<GridFrame>,
    /// The frame number and view of the copy the last accepted [`Self::submit`] made.
    submitted: Option<(i64, wgpu::TextureView)>,
    /// The frame number, grid width and readback index of the last grid [`Self::submit`]
    /// started.
    last_grid: Option<(i64, i32, u64)>,
    /// How many grids [`Self::submit`] has started.
    #[cfg(test)]
    grids_started: usize,
    /// Both are made on the first detection that asks for the inputs.
    face_input_pass: Option<Arc<FaceInputPass>>,
    face_inputs: Option<Arc<Mutex<FaceInputReadback>>>,
}

impl AnalysedFrames {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grids: GridReadback<GridFrame>,
    ) -> Self {
        Self {
            pool: CopyPool::new(device, queue),
            grids,
            submitted: None,
            last_grid: None,
            #[cfg(test)]
            grids_started: 0,
            face_input_pass: None,
            face_inputs: None,
        }
    }

    /// Drops every texture and buffer and the frames on their way, so the next frames make them
    /// again. The pipelines stay.
    pub(crate) fn drop_textures(&mut self) {
        self.grids.reset();
        (self.submitted, self.last_grid) = (None, None);
        self.pool.free.clear();
        self.pool.scratch = None;
        self.face_inputs = None;
    }

    #[cfg(test)]
    pub(crate) fn refuse_next_copy(&mut self) {
        self.pool.refuse_next_copy.set(true);
    }

    /// The readback that makes face model inputs from these frames' copies, on their device.
    pub(crate) fn face_inputs(&mut self) -> &Arc<Mutex<FaceInputReadback>> {
        let pool = &self.pool;
        self.face_inputs.get_or_insert_with(|| {
            let pass = (self.face_input_pass)
                .get_or_insert_with(|| FaceInputPass::new(&pool.device, &pool.queue));
            Arc::new(Mutex::new(FaceInputReadback::new(Arc::clone(pass))))
        })
    }

    /// Starts the grid of `frame`, frame `number`, at `grid_width` cells across, and copies the
    /// frame for its cut. Returns the grid's index, for [`Self::wait_for`]. When every readback
    /// slot is busy, the frame gets neither and this returns `None`. The copy is drawn after
    /// the grid's commands go on the queue, so the grid's readback doesn't wait behind it and
    /// can come back within the same render.
    ///
    /// While the grid of a held frame at this width is on its way, submitting the frame again
    /// starts nothing and returns that grid's index: it serves the frame, since the other
    /// settings apply when the grid is analysed. Once it came back, was forgotten or was lost,
    /// the next submit starts another.
    pub(crate) fn submit(
        &mut self,
        frame: &vfx_core::Frame,
        number: i64,
        grid_width: i32,
    ) -> Result<Option<u64>, GridError> {
        if let Some((last, width, index)) = self.last_grid
            && last == number
            && width == grid_width
            && self.grids.pending(index)
        {
            return Ok(Some(index));
        }
        let pool = &mut self.pool;
        let mut copy = None;
        let submitted = self.grids.submit_with(&frame.texture, grid_width, || {
            let grid_copy = Arc::new(pool.copy_target(frame));
            copy = Some(Arc::clone(&grid_copy));
            GridFrame {
                number,
                copy: grid_copy,
            }
        });
        if let Some(copy) = copy {
            self.pool.draw_copy(frame, &copy.view);
            self.submitted = Some((number, copy.view.clone()));
        }
        self.recycle_expired();
        let index = submitted?;
        if let Some(index) = index {
            self.last_grid = Some((number, grid_width, index));
            #[cfg(test)]
            {
                self.grids_started += 1;
            }
        }
        Ok(index)
    }

    /// Waits up to `timeout` for grid `index`, one [`Self::submit`] returned, and returns its
    /// frame. The copies of older grids go back to the pool. Returns `None` when that grid
    /// isn't back in time; it then stays for a later [`Self::newest_finished`]. When the
    /// readback has no submission of that index, this also returns `None`, and the wait counts
    /// as a timeout. That is deliberate: an error here would fail a render in a show.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait_for(
        &mut self,
        index: u64,
        timeout: std::time::Duration,
    ) -> Result<Option<FinishedFrame>, GridError> {
        use vfx_core::readback::ReadbackError;

        let waited = self.grids.wait_for(index, timeout);
        self.recycle_expired();
        let finished = match waited {
            Ok(finished) => finished,
            Err(GridError::Readback(ReadbackError::Timeout | ReadbackError::NoSubmission)) => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        Ok(Some(FinishedFrame {
            number: finished.payload.number,
            grid: finished.grid,
            copy: finished.payload.copy,
        }))
    }

    /// The RGBA8 copy of `frame`, frame `number`, for a draw that reads the current frame:
    /// the one [`Self::submit`] made, or one kept for draws.
    pub(crate) fn current(&mut self, frame: &vfx_core::Frame, number: i64) -> wgpu::TextureView {
        match &self.submitted {
            Some((submitted, view)) if *submitted == number => view.clone(),
            _ => self.pool.scratch_copy(frame),
        }
    }

    /// Returns the newest frame whose grid is back, without waiting. The copies of older grids
    /// go back to the pool. Its own copy stays until [`Self::release`].
    pub(crate) fn newest_finished(&mut self) -> Result<Option<FinishedFrame>, GridError> {
        let finished = self.grids.newest_finished();
        self.recycle_expired();
        Ok(finished?.map(|finished| FinishedFrame {
            number: finished.payload.number,
            grid: finished.grid,
            copy: finished.payload.copy,
        }))
    }

    /// Lets `finished`'s copy go. The queue orders a later frame's copy into the same texture
    /// after the cut that reads it. A copy a detection keeps stays out of the pool.
    pub(crate) fn release(&mut self, finished: FinishedFrame) {
        self.pool.recycle(finished.copy);
    }

    /// Puts `copy` back in the pool if nothing else holds it.
    pub(crate) fn recycle(&mut self, copy: Arc<FrameCopy>) {
        self.pool.recycle(copy);
    }

    /// Forgets every frame on its way and lets its copy go. No grid submitted before comes
    /// back from [`Self::newest_finished`].
    pub(crate) fn clear(&mut self) {
        self.grids.forget_submitted();
        self.submitted = None;
        self.recycle_expired();
    }

    /// Puts the copies of grids too old to come back in the pool.
    fn recycle_expired(&mut self) {
        for expired in self.grids.take_expired() {
            self.pool.recycle(expired.copy);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::gpu;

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
        assert_eq!(frames.pool.copies_made.get(), 1);
    }

    /// Grids read back only every sixth submit, most of them past the ring's age limit, give
    /// their copies back to the pool. At most four copies are made: one for each of the
    /// ring's three slots, and one for the submit that frees a slot, whose old copy reaches
    /// the pool after that submit takes its own.
    #[test]
    fn late_grids_release_copies() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let frame = small_frame(device);
        let grids = GridReadback::new(context.swarm.grid_pass());
        let mut frames = AnalysedFrames::new(device, queue, grids);
        for number in 0..102 {
            frames.submit(&frame, number, 16).expect("the grid starts");
            if number % 6 == 5 {
                vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely())
                    .expect("a device");
                if let Some(finished) = frames.newest_finished().expect("a grid") {
                    frames.release(finished);
                }
            }
        }
        let made = frames.pool.copies_made.get();
        assert!(made <= 4, "{made} copies made");
    }

    /// A held frame's two submissions, at two grid widths, each carry a copy of their own,
    /// and both go back to the pool: the older one when the newer comes back, the newer one
    /// when released.
    #[test]
    fn held_frame_copies_return_to_pool() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let frame = small_frame(device);
        let grids = GridReadback::new(context.swarm.grid_pass());
        let mut frames = AnalysedFrames::new(device, queue, grids);
        for grid_width in [16, 32] {
            frames
                .submit(&frame, 10, grid_width)
                .expect("the grid starts");
            vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely()).expect("a device");
        }
        let finished = frames
            .newest_finished()
            .expect("a grid")
            .expect("its frame");
        assert_eq!(finished.number, 10);
        frames.release(finished);
        assert_eq!(frames.pool.copies_made.get(), 2);
        assert_eq!(
            frames.pool.free.len(),
            2,
            "a held frame's copy left the pool"
        );
    }

    /// When a held frame's submit starts a grid.
    mod held_submit {
        use super::*;

        /// Frames on the test device, and a frame to submit.
        fn frames() -> (AnalysedFrames, vfx_core::Frame, wgpu::Device) {
            let context = gpu::test_context();
            let (device, queue) = (context.swarm.device(), context.swarm.queue());
            let frame = small_frame(device);
            let grids = GridReadback::new(context.swarm.grid_pass());
            let frames = AnalysedFrames::new(device, queue, grids);
            (frames, frame, device.clone())
        }

        /// Submits of a held frame while its grid is on its way start one grid.
        #[test]
        fn starts_one_while_out() {
            let _lock = gpu::gpu_test_lock();
            let (mut frames, frame, _) = frames();
            for _ in 0..3 {
                frames.submit(&frame, 10, 16).expect("the grid starts");
            }
            assert_eq!(frames.grids_started, 1);
        }

        /// A held frame's submit while its grid is on its way returns that grid, for a render
        /// to wait for.
        #[test]
        fn returns_pending_grid() {
            let _lock = gpu::gpu_test_lock();
            let (mut frames, frame, _) = frames();
            let first = frames.submit(&frame, 10, 16).expect("the grid starts");
            let again = frames.submit(&frame, 10, 16).expect("the grid starts");
            assert!(first.is_some());
            assert_eq!(again, first);
        }

        /// Once its grid came back, the held frame's next submit starts another.
        #[test]
        fn starts_after_return() {
            let _lock = gpu::gpu_test_lock();
            let (mut frames, frame, device) = frames();
            frames.submit(&frame, 10, 16).expect("the grid starts");
            vfx_core::poll_device(&device, wgpu::PollType::wait_indefinitely()).expect("a device");
            let finished = frames
                .newest_finished()
                .expect("a grid")
                .expect("its frame");
            frames.release(finished);
            frames.submit(&frame, 10, 16).expect("the grid starts");
            assert_eq!(frames.grids_started, 2);
        }

        /// Once its grid was forgotten, as a rewind does, the next submit starts another.
        #[test]
        fn starts_after_forget() {
            let _lock = gpu::gpu_test_lock();
            let (mut frames, frame, _) = frames();
            frames.submit(&frame, 10, 16).expect("the grid starts");
            frames.clear();
            frames.submit(&frame, 10, 16).expect("the grid starts");
            assert_eq!(frames.grids_started, 2);
        }

        /// A new grid width needs a grid of its own.
        #[test]
        fn starts_for_new_width() {
            let _lock = gpu::gpu_test_lock();
            let (mut frames, frame, _) = frames();
            frames.submit(&frame, 10, 16).expect("the grid starts");
            frames.submit(&frame, 10, 32).expect("the grid starts");
            assert_eq!(frames.grids_started, 2);
        }
    }

    /// Each wait gives the frame just submitted while the grid comes back in time.
    #[test]
    fn wait_returns_submitted_frame() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let frame = small_frame(device);
        let grids = GridReadback::new(context.swarm.grid_pass());
        let mut frames = AnalysedFrames::new(device, queue, grids);
        for number in 0..20 {
            let index = frames.submit(&frame, number, 16).expect("the grid starts");
            let timeout = std::time::Duration::from_secs(10);
            let finished = frames
                .wait_for(index.expect("a free slot"), timeout)
                .expect("a grid")
                .expect("back in time");
            assert_eq!(finished.number, number);
            frames.release(finished);
        }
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
