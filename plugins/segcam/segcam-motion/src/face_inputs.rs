//! Face model inputs made on the GPU from an analysed frame's RGBA8 copy, so a live source
//! whose frames are textures reads back the models' small inputs and not the frame.
//!
//! [`FaceInputReadback::read`] draws YuNet's, PicoDet's, a Face Mesh crop's or Vision's input
//! bytes with one render pass each and waits for them through a [`ReadbackRing`]. The face
//! worker calls it, never a render. A browser awaits them with `read_in_page`. YuNet's,
//! PicoDet's and Vision's bytes equal what they make from the frame's pixels; a crop's sample
//! points are computed in single precision.

use std::sync::Arc;
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use segcam_face::{mesh, picodet, yunet};
use vfx_core::{ReadbackError, ReadbackRing, wgpu};

/// The width of an input target in bytes: 256 RGBA8 texels, a multiple of
/// [`wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`].
const ROW_BYTES: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    frame_width: u32,
    frame_height: u32,
    side: u32,
    model: u32,
    crop: [f32; 4],
    turn: [f32; 4],
}

/// A model input the pass makes.
#[derive(Clone, Copy)]
pub(crate) enum ModelInput<'a> {
    YuNet,
    PicoDet,
    #[cfg_attr(
        all(target_os = "macos", not(test)),
        expect(dead_code, reason = "Vision finds eyes and mouths itself")
    )]
    Mesh(&'a mesh::Crop),
    #[cfg(target_os = "macos")]
    Vision(VisionInput),
}

/// Vision's input: the frame in BGRA order, every `step`th pixel of every `step`th row, as
/// Vision scales a frame down to [`segcam_face::vision::MAX_WIDTH`]. Its target holds one
/// pixel a texel, and each row read back is padded to [`wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`].
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(crate) struct VisionInput {
    step: u32,
    width: u32,
    height: u32,
}

#[cfg(target_os = "macos")]
impl VisionInput {
    /// The input for a frame of `frame_width` by `frame_height`.
    pub(crate) fn for_frame((frame_width, frame_height): (u32, u32)) -> Self {
        let max_width = segcam_face::vision::MAX_WIDTH as u32;
        let step = frame_width.div_ceil(max_width).max(1);
        Self {
            step,
            width: frame_width / step,
            height: frame_height / step,
        }
    }

    /// The bytes from the start of one row read back to the next.
    fn row_bytes(&self) -> u32 {
        (4 * self.width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
    }

    /// The input as an image over `bytes`, as [`FaceInputReadback::read`] returns them.
    pub(crate) fn image<'a>(&self, bytes: &'a [u8]) -> segcam_face::Image<'a> {
        segcam_face::Image {
            pixels: segcam_face::Pixels::Bgra8(bytes),
            width: self.width as usize,
            height: self.height as usize,
            stride: self.row_bytes() as usize / 4,
        }
    }
}

impl ModelInput<'_> {
    /// The side of a square input, or a Vision input's width.
    fn side(&self) -> u32 {
        match self {
            Self::YuNet => yunet::INPUT as u32,
            Self::PicoDet => picodet::INPUT as u32,
            Self::Mesh(_) => mesh::INPUT as u32,
            #[cfg(target_os = "macos")]
            Self::Vision(vision) => vision.width,
        }
    }

    /// The input's size in bytes: three channels of `side` squared, or a Vision input's
    /// padded rows.
    fn bytes(&self) -> u32 {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(vision) => vision.row_bytes() * vision.height,
            _ => 3 * self.side() * self.side(),
        }
    }

    /// The width and height of the input's target: rows of [`ROW_BYTES`] for the models,
    /// a texel a pixel for Vision.
    fn target_size(&self) -> (u32, u32) {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(vision) => (vision.width, vision.height),
            _ => (ROW_BYTES / 4, self.bytes() / ROW_BYTES),
        }
    }

    /// The bytes a target row is read back into.
    fn row_bytes(&self) -> u32 {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(vision) => vision.row_bytes(),
            _ => ROW_BYTES,
        }
    }

    fn params(&self, (frame_width, frame_height): (u32, u32)) -> Params {
        let (model, crop, turn) = match self {
            Self::YuNet => (0, [0.0; 4], [0.0; 4]),
            Self::PicoDet => (1, [0.0; 4], [0.0; 4]),
            Self::Mesh(crop) => {
                let (sin, cos) = crop.angle.sin_cos();
                let (x, y) = crop.centre;
                let at = [x as f32, y as f32, crop.size as f32, 0.0];
                (2, at, [cos as f32, sin as f32, 0.0, 0.0])
            }
            #[cfg(target_os = "macos")]
            Self::Vision(vision) => (3, [vision.step as f32, 0.0, 0.0, 0.0], [0.0; 4]),
        };
        Params {
            frame_width,
            frame_height,
            side: self.side(),
            model,
            crop,
            turn,
        }
    }
}

/// The input pass's pipeline, shared by every [`FaceInputReadback`] on one device.
pub(crate) struct FaceInputPass {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl FaceInputPass {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Arc<Self> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("segcam face inputs"),
            source: wgpu::ShaderSource::Wgsl(include_str!("face_inputs.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("segcam face inputs"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("segcam face inputs"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("segcam face inputs"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("input"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Arc::new(Self {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            pipeline,
        })
    }

    /// Records `input`'s bytes from `copy`, a frame of `frame_size`, into `target`, and their
    /// copy into `buffer` at `offset`.
    fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        copy: &wgpu::TextureView,
        frame_size: (u32, u32),
        input: ModelInput<'_>,
        target: &InputTarget,
        (buffer, offset): (&wgpu::Buffer, u64),
    ) {
        let params = input.params(frame_size);
        self.queue
            .write_buffer(&target.params, 0, bytemuck::bytes_of(&params));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("segcam face inputs"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(copy),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target.params.as_entire_binding(),
                },
            ],
        });
        let view = target.texture.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("segcam face inputs"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(input.row_bytes()),
                    rows_per_image: None,
                },
            },
            target.texture.size(),
        );
    }
}

/// One model's input texture and its parameters.
struct InputTarget {
    texture: wgpu::Texture,
    params: wgpu::Buffer,
}

impl InputTarget {
    fn new(device: &wgpu::Device, input: ModelInput<'_>) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("segcam face input"),
            size: wgpu::Extent3d {
                width: input.target_size().0,
                height: input.target_size().1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segcam face input params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { texture, params }
    }
}

/// The targets a detection's readback keeps: the detectors' inputs, one crop's, or Vision's.
#[derive(Default)]
struct InputTargets {
    yunet: Option<InputTarget>,
    picodet: Option<InputTarget>,
    mesh: Option<InputTarget>,
    #[cfg(target_os = "macos")]
    vision: Option<InputTarget>,
}

impl InputTargets {
    fn get(&mut self, device: &wgpu::Device, input: ModelInput<'_>) -> &InputTarget {
        let slot = match input {
            ModelInput::YuNet => &mut self.yunet,
            ModelInput::PicoDet => &mut self.picodet,
            ModelInput::Mesh(_) => &mut self.mesh,
            #[cfg(target_os = "macos")]
            ModelInput::Vision(_) => &mut self.vision,
        };
        // A Vision input's size follows the frame's.
        let (width, height) = input.target_size();
        if slot
            .as_ref()
            .is_some_and(|kept| (kept.texture.width(), kept.texture.height()) != (width, height))
        {
            *slot = None;
        }
        slot.get_or_insert_with(|| InputTarget::new(device, input))
    }
}

/// Makes one instance's model inputs on one device. The detectors' inputs, the crops and
/// Vision's inputs each have a ring, so each ring's buffers keep one size.
pub(crate) struct FaceInputReadback {
    pass: Arc<FaceInputPass>,
    detectors: ReadbackRing<InputTargets>,
    crops: ReadbackRing<InputTargets>,
    #[cfg(target_os = "macos")]
    vision: ReadbackRing<InputTargets>,
    /// Makes every read time out, as a stalled GPU does.
    #[cfg(test)]
    pub(crate) times_out: bool,
    /// The reads asked for.
    #[cfg(test)]
    pub(crate) reads: usize,
}

impl FaceInputReadback {
    pub(crate) fn new(pass: Arc<FaceInputPass>) -> Self {
        let device = pass.device.clone();
        Self {
            pass,
            detectors: ReadbackRing::new(device.clone()),
            #[cfg(target_os = "macos")]
            vision: ReadbackRing::new(device.clone()),
            crops: ReadbackRing::new(device),
            #[cfg(test)]
            times_out: false,
            #[cfg(test)]
            reads: 0,
        }
    }

    /// Draws `inputs` from `copy`, an analysed frame's RGBA8 copy of `frame_size`, and waits
    /// up to `timeout` for their bytes, one input after the other. YuNet and PicoDet go
    /// through one ring, a crop through another and Vision's input through a third; `inputs`
    /// must not mix them.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read(
        &mut self,
        copy: &wgpu::TextureView,
        frame_size: (u32, u32),
        inputs: &[ModelInput<'_>],
        timeout: Duration,
    ) -> Result<Vec<u8>, ReadbackError> {
        #[cfg(test)]
        {
            self.reads += 1;
            if self.times_out {
                return Err(ReadbackError::Timeout);
            }
        }
        self.submit(copy, frame_size, inputs)?;
        let used: usize = inputs.iter().map(|input| input.bytes() as usize).sum();
        let ring = self.ring(inputs);
        Ok(ring.wait(timeout, |_, bytes| bytes[..used].to_vec())?.value)
    }

    /// The ring `inputs` are read through.
    fn ring(&mut self, inputs: &[ModelInput<'_>]) -> &mut ReadbackRing<InputTargets> {
        match inputs {
            [ModelInput::Mesh(_), ..] => &mut self.crops,
            #[cfg(target_os = "macos")]
            [ModelInput::Vision(_), ..] => &mut self.vision,
            _ => &mut self.detectors,
        }
    }

    /// Draws `inputs`, as [`Self::read`], and starts reading them back. Returns the result's
    /// index in its ring.
    fn submit(
        &mut self,
        copy: &wgpu::TextureView,
        frame_size: (u32, u32),
        inputs: &[ModelInput<'_>],
    ) -> Result<u64, ReadbackError> {
        let crops = inputs
            .iter()
            .any(|input| matches!(input, ModelInput::Mesh(_)));
        #[cfg(target_os = "macos")]
        let vision = inputs
            .iter()
            .any(|input| matches!(input, ModelInput::Vision(_)));
        #[cfg(not(target_os = "macos"))]
        let vision = false;
        // A ring keeps a buffer only for the size it was made for, so the detectors' ring
        // always asks for room for both detectors.
        let size = match (crops, vision) {
            (false, false) => ModelInput::YuNet.bytes() + ModelInput::PicoDet.bytes(),
            _ => inputs.iter().map(ModelInput::bytes).sum(),
        };
        let pass = &self.pass;
        let ring = match (crops, vision) {
            (true, _) => &mut self.crops,
            #[cfg(target_os = "macos")]
            (false, true) => &mut self.vision,
            _ => &mut self.detectors,
        };
        let record = |kept: Option<InputTargets>, buffer: &wgpu::Buffer| {
            let mut targets = kept.unwrap_or_default();
            let mut encoder = pass.device.create_command_encoder(&Default::default());
            let mut offset = 0;
            for &input in inputs {
                let target = targets.get(&pass.device, input);
                pass.record(
                    &mut encoder,
                    copy,
                    frame_size,
                    input,
                    target,
                    (buffer, offset),
                );
                offset += u64::from(input.bytes());
            }
            (targets, encoder.finish())
        };
        let size = u64::from(size);
        if let Some(index) = ring.submit(&pass.queue, size, record)? {
            return Ok(index);
        }
        // Reads that timed out left every slot taken. Taking their finished results
        // frees those slots; slots still in flight stay taken.
        ring.newest_finished(|_, _| ())?;
        ring.submit(&pass.queue, size, record)?
            .ok_or(ReadbackError::Timeout)
    }
}

/// [`FaceInputReadback::read`] for a page: it lets the page run while the GPU works.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn read_in_page(
    readback: &std::sync::Mutex<FaceInputReadback>,
    copy: &wgpu::TextureView,
    frame_size: (u32, u32),
    inputs: &[ModelInput<'_>],
    timeout: Duration,
) -> Result<Vec<u8>, ReadbackError> {
    use crate::faces::lock_readback;

    /// Browsers wait at least 4 ms in a chain of timers.
    const POLL_INTERVAL: Duration = Duration::from_millis(4);

    let deadline = web_time::Instant::now() + timeout;
    let used: usize = inputs.iter().map(|input| input.bytes() as usize).sum();
    let index = lock_readback(readback).submit(copy, frame_size, inputs)?;
    while web_time::Instant::now() < deadline {
        if segcam_face::web::sleep(POLL_INTERVAL).await.is_err() {
            break;
        }
        let finished = lock_readback(readback)
            .ring(inputs)
            .newest_finished(|_, bytes| bytes[..used].to_vec())?;
        // An earlier read that timed out may finish first.
        if let Some(finished) = finished.filter(|finished| finished.index == index) {
            return Ok(finished.value);
        }
    }
    Err(ReadbackError::Timeout)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests {
    use segcam_face::{Image, Pixels};

    use super::*;
    use crate::analysed_frame::FrameCopy;
    use crate::gpu;

    const TIMEOUT: Duration = Duration::from_secs(30);

    /// A frame's copy as [`AnalysedFrames`](crate::analysed_frame::AnalysedFrames) makes it:
    /// RGBA8 texels holding `argb`'s bytes.
    pub(crate) fn frame_copy(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        argb: &[u8],
        (width, height): (u32, u32),
    ) -> FrameCopy {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: None,
        };
        queue.write_texture(texture.as_image_copy(), argb, layout, size);
        let view = texture.create_view(&Default::default());
        FrameCopy { texture, view }
    }

    /// ARGB bytes of `(width, height)` pixels of noise.
    pub(crate) fn noise((width, height): (u32, u32)) -> Vec<u8> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        Vec::from_fn((width * height * 4) as usize, |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
    }

    /// The portrait `SEGCAM_FACE_PORTRAIT` names, a binary PPM (P6), as ARGB bytes and its size.
    pub(crate) fn portrait() -> (Vec<u8>, (u32, u32)) {
        let path = std::env::var("SEGCAM_FACE_PORTRAIT")
            .expect("SEGCAM_FACE_PORTRAIT names a P6 PPM of a face");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let text = String::from_utf8_lossy(&bytes[..bytes.len().min(64)]).into_owned();
        let fields: Vec<&str> = text.split_ascii_whitespace().take(4).collect();
        assert_eq!(fields[0], "P6", "{path}: not a binary PPM");
        let (width, height) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
        let rgb = &bytes[bytes.len() - (width * height * 3) as usize..];
        let argb = rgb.as_chunks::<3>().0.iter();
        (
            argb.flat_map(|&[r, g, b]| [255, r, g, b]).collect(),
            (width, height),
        )
    }

    fn image(argb: &[u8], (width, height): (u32, u32)) -> Image<'_> {
        Image {
            pixels: Pixels::Argb8(argb),
            width: width as usize,
            height: height as usize,
            stride: width as usize,
        }
    }

    /// `inputs`' bytes made on `device` from a copy of `argb`, in one read.
    fn read_on(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        argb: &[u8],
        size: (u32, u32),
        inputs: &[ModelInput<'_>],
    ) -> Vec<u8> {
        let copy = frame_copy(device, queue, argb, size);
        let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
        readback
            .read(&copy.view, size, inputs, TIMEOUT)
            .expect("the inputs read back")
    }

    /// `input`'s bytes made on the test device from a copy of `argb`.
    fn gpu_bytes(argb: &[u8], size: (u32, u32), input: ModelInput<'_>) -> Vec<u8> {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let device = (context.swarm.device(), context.swarm.queue());
        read_on(device, argb, size, &[input])
    }

    fn assert_yunet_bytes(argb: &[u8], size: (u32, u32), bytes: &[u8]) {
        let mut cpu = vec![0.0; 3 * yunet::INPUT.pow(2)];
        yunet::fill_input(&image(argb, size), &mut cpu).expect("a usable frame");
        let mut gpu = vec![-1.0; cpu.len()];
        yunet::fill_input_from_bytes(bytes, &mut gpu).expect("all bytes");
        let first = cpu.iter().zip(&gpu).position(|(a, b)| a != b);
        assert!(first.is_none(), "{size:?}: first differs at {first:?}");
    }

    fn assert_picodet_bytes(argb: &[u8], size: (u32, u32), bytes: &[u8]) {
        let mut cpu = vec![0.0; 3 * picodet::INPUT.pow(2)];
        picodet::fill_input(&image(argb, size), &mut cpu).expect("a usable frame");
        let mut gpu = vec![f32::NAN; cpu.len()];
        picodet::fill_input_from_bytes(bytes, &mut gpu).expect("all bytes");
        let first = cpu.iter().zip(&gpu).position(|(a, b)| a != b);
        assert!(first.is_none(), "{size:?}: first differs at {first:?}");
    }

    fn assert_yunet_equal(argb: &[u8], size: (u32, u32)) {
        assert_yunet_bytes(argb, size, &gpu_bytes(argb, size, ModelInput::YuNet));
    }

    fn assert_picodet_equal(argb: &[u8], size: (u32, u32)) {
        assert_picodet_bytes(argb, size, &gpu_bytes(argb, size, ModelInput::PicoDet));
    }

    /// YuNet's and PicoDet's inputs read in one call on `device`, as a detection that looks
    /// for bodies reads them, each equal to the CPU's.
    pub(crate) fn assert_detector_inputs_equal(device: (&wgpu::Device, &wgpu::Queue)) {
        let size = (997, 613);
        let argb = noise(size);
        let bytes = read_on(
            device,
            &argb,
            size,
            &[ModelInput::YuNet, ModelInput::PicoDet],
        );
        let (yunet, picodet) = bytes.split_at(ModelInput::YuNet.bytes() as usize);
        assert_eq!(picodet.len(), ModelInput::PicoDet.bytes() as usize);
        assert_yunet_bytes(&argb, size, yunet);
        assert_picodet_bytes(&argb, size, picodet);
    }

    /// Reads that timed out leave their slots mapped or in flight, and a later read still
    /// gets its inputs.
    #[test]
    fn read_after_timeouts_succeeds() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (64, 36);
        let copy = frame_copy(device, queue, &noise(size), size);
        let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
        let bytes = u64::from(ModelInput::YuNet.bytes() + ModelInput::PicoDet.bytes());
        for _ in 0..3 {
            let abandoned = readback.detectors.submit(queue, bytes, |kept, _| {
                let encoder = device.create_command_encoder(&Default::default());
                (kept.unwrap_or_default(), encoder.finish())
            });
            assert!(abandoned.expect("a submit").is_some(), "a free slot");
        }
        vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely()).expect("a device");
        let read = readback.read(&copy.view, size, &[ModelInput::YuNet], TIMEOUT);
        assert!(read.is_ok(), "{read:?}");
    }

    #[test]
    fn detectors_read_together_equal_cpu() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        assert_detector_inputs_equal((context.swarm.device(), context.swarm.queue()));
    }

    mod yunet_input {
        use super::*;

        #[test]
        fn wide_frame_equals_cpu() {
            assert_yunet_equal(&noise((997, 613)), (997, 613));
        }

        #[test]
        fn tall_frame_equals_cpu() {
            assert_yunet_equal(&noise((613, 997)), (613, 997));
        }

        #[test]
        fn full_hd_equals_cpu() {
            assert_yunet_equal(&noise((1920, 1080)), (1920, 1080));
        }

        #[test]
        #[ignore = "needs SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
        fn portrait_equals_cpu() {
            let (argb, size) = portrait();
            assert_yunet_equal(&argb, size);
        }
    }

    /// Vision's input against the frame scaled as `vision.rs` scales it on the CPU.
    #[cfg(target_os = "macos")]
    mod vision_input {
        use super::*;

        /// BGRA bytes of every `step`th pixel of every `step`th row of `argb`, rows unpadded.
        fn scaled_bgra(argb: &[u8], (width, height): (u32, u32)) -> Vec<u8> {
            let step = width.div_ceil(segcam_face::vision::MAX_WIDTH as u32).max(1);
            let mut bgra = Vec::new();
            for y in 0..height / step {
                for x in 0..width / step {
                    let at = (((y * step) * width + x * step) * 4) as usize;
                    let [_, red, green, blue] =
                        [argb[at], argb[at + 1], argb[at + 2], argb[at + 3]];
                    bgra.extend([blue, green, red, 255]);
                }
            }
            bgra
        }

        fn assert_equal(size: (u32, u32)) {
            let argb = noise(size);
            let input = VisionInput::for_frame(size);
            let bytes = gpu_bytes(&argb, size, ModelInput::Vision(input));
            let image = input.image(&bytes);
            let segcam_face::Pixels::Bgra8(padded) = image.pixels else {
                panic!("not BGRA");
            };
            let rows = padded.chunks(image.stride * 4).take(image.height);
            let unpadded: Vec<u8> = rows
                .flat_map(|row| &row[..image.width * 4])
                .copied()
                .collect();
            let cpu = scaled_bgra(&argb, size);
            assert_eq!(unpadded.len(), cpu.len(), "{size:?}: input size");
            let first = cpu.iter().zip(&unpadded).position(|(a, b)| a != b);
            assert!(first.is_none(), "{size:?}: first differs at {first:?}");
        }

        #[test]
        fn hd_equals_cpu() {
            assert_equal((1920, 1080));
        }

        #[test]
        fn uneven_size_equals_cpu() {
            assert_equal((1283, 721));
        }

        #[test]
        fn narrow_frame_equals_cpu() {
            assert_equal((640, 360));
        }

        /// Taller than 8192 rows of 256 texels: a portrait composition.
        #[test]
        fn portrait_equals_cpu() {
            assert_equal((1200, 1920));
        }

        #[test]
        fn tall_portrait_equals_cpu() {
            assert_equal((1080, 2400));
        }
    }

    mod picodet_input {
        use super::*;

        #[test]
        fn wide_frame_equals_cpu() {
            assert_picodet_equal(&noise((997, 613)), (997, 613));
        }

        #[test]
        fn tall_frame_equals_cpu() {
            assert_picodet_equal(&noise((613, 997)), (613, 997));
        }

        #[test]
        #[ignore = "needs SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
        fn portrait_equals_cpu() {
            let (argb, size) = portrait();
            assert_picodet_equal(&argb, size);
        }
    }

    /// A turned crop made on the GPU picks the CPU's pixel nearly everywhere: single precision
    /// moves only sample points that fall within a rounding step of a pixel edge.
    #[test]
    fn mesh_crop_within_1_percent() {
        let size = (640, 360);
        let argb = noise(size);
        let crop = mesh::Crop {
            centre: (300.5, 170.25),
            size: 410.0,
            angle: 0.3,
        };
        let mut cpu = vec![0.0; 3 * mesh::INPUT.pow(2)];
        mesh::fill_input(&image(&argb, size), &crop, &mut cpu).expect("a usable frame");
        let mut gpu = vec![f32::NAN; cpu.len()];
        let bytes = gpu_bytes(&argb, size, ModelInput::Mesh(&crop));
        mesh::fill_input_from_bytes(&bytes, &mut gpu).expect("all bytes");
        let pixels = cpu.as_chunks::<3>().0.iter().zip(gpu.as_chunks::<3>().0);
        let differ = pixels.filter(|(a, b)| a != b).count();
        assert!(differ * 100 < mesh::INPUT.pow(2), "{differ} pixels differ");
    }
}
