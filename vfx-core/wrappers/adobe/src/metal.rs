//! Rendering on After Effects' own Metal device (macOS).
//!
//! After Effects' GPU worlds are `MTLBuffer`s of BGRA floats. A wgpu device on
//! the same `MTLDevice` wraps them without a copy, and shaders convert them to
//! and from the chain's textures.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};
use vfx_core::Gpu;
use vfx_core::wgpu::{self, hal};

use vfx_core::{Context, ParamValues, ReadbackError, RenderError};
use vfx_host::pipeline::{self, FRAME_FORMAT, Lease, Spec};

/// Bytes per pixel in After Effects' GPU worlds (`PF_PixelFormat_GPU_BGRA128`).
pub const BYTES_PER_PIXEL: usize = 16;

/// Why After Effects' Metal device or a GPU world can't be used.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("After Effects reported no Metal device")]
    NoDevice,
    #[error("no wgpu adapter matches After Effects' Metal device")]
    NoAdapter,
    #[error(transparent)]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("After Effects returned no buffer")]
    NoBuffer,
    #[error("After Effects returned an empty buffer")]
    EmptyBuffer,
}

/// Draws a BGRA buffer with a row pitch in pixels into an RGBA canvas texture at an
/// offset. Canvas pixels the buffer doesn't cover are transparent.
const IMPORT_WGSL: &str = r#"
struct U {
    src: vec4<i32>,    // x: width, y: height, z: row pitch in pixels
    offset: vec4<i32>, // xy: canvas position of the source's top-left pixel
}
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy) - u.offset.xy;
    if (p.x < 0 || p.y < 0 || p.x >= u.src.x || p.y >= u.src.y) {
        return vec4<f32>(0.0);
    }
    let c = src[u32(p.y * u.src.z + p.x)];
    return c.zyxw;
}
"#;

/// Writes an RGBA canvas texture into a BGRA buffer with a row pitch in pixels.
const EXPORT_WGSL: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: vec4<u32>; // x: width, y: height, z: row pitch in pixels

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.x || id.y >= u.y) {
        return;
    }
    let c = textureLoad(tex, vec2<i32>(id.xy), 0);
    dst[id.y * u.z + id.x] = c.zyxw;
}
"#;

/// The plugin's wgpu device on one of After Effects' GPUs, with the import and export
/// pipelines.
/// Stored as After Effects' per-device GPU data, so it lives as long as the device.
pub struct AeDevice {
    pub gpu: Gpu,
    /// Pool key, so chains built on this device are only reused here.
    pub pool_key: usize,
    import: wgpu::RenderPipeline,
    import_layout: wgpu::BindGroupLayout,
    export: wgpu::ComputePipeline,
    export_layout: wgpu::BindGroupLayout,
}

impl AeDevice {
    /// Opens a wgpu device on After Effects' `MTLDevice`.
    ///
    /// # Safety
    /// `mtl_device` must be the `id<MTLDevice>` After Effects reports for this device.
    pub unsafe fn open(mtl_device: *mut c_void, device_index: usize) -> Result<Self, Error> {
        if mtl_device.is_null() {
            return Err(Error::NoDevice);
        }
        // SAFETY: the caller passes a live `id<MTLDevice>`, checked non-null
        // above, and the reference ends with this function.
        let target = unsafe { &*mtl_device.cast::<ProtocolObject<dyn MTLDevice>>() };
        let target_id = target.registryID();

        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::METAL));
        // Match by registry ID, which identifies the physical GPU, not the object.
        let adapter = adapters
            .into_iter()
            .find(|adapter| {
                // SAFETY: the raw device is only read, never destroyed.
                unsafe { adapter.as_hal::<hal::api::Metal>() }
                    .is_some_and(|hal| hal.raw_device().registryID() == target_id)
            })
            .ok_or(Error::NoAdapter)?;
        // The adapter's own limits: the defaults cap a storage buffer at 128 MiB,
        // about one 4K float frame (3840 x 2160 x 16 bytes).
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vfx-ae on After Effects GPU"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))?;
        let gpu = Gpu::from_parts(device, queue);
        gpu.watch_faults();
        Ok(Self::with_pipelines(gpu, device_index + 1))
    }

    fn with_pipelines(gpu: Gpu, pool_key: usize) -> Self {
        let device = &gpu.device;
        let storage = |read_only: bool, binding: u32, visibility: wgpu::ShaderStages| {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        };
        let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let import_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("import"),
            entries: &[
                storage(true, 0, wgpu::ShaderStages::FRAGMENT),
                uniform(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let import_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("import"),
            source: wgpu::ShaderSource::Wgsl(IMPORT_WGSL.into()),
        });
        let import_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("import"),
                bind_group_layouts: &[Some(&import_layout)],
                immediate_size: 0,
            });
        let import = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("import"),
            layout: Some(&import_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &import_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &import_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FRAME_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let export_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("export"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(false, 1, wgpu::ShaderStages::COMPUTE),
                uniform(2, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let export_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("export"),
            source: wgpu::ShaderSource::Wgsl(EXPORT_WGSL.into()),
        });
        let export_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("export"),
                bind_group_layouts: &[Some(&export_layout)],
                immediate_size: 0,
            });
        let export = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("export"),
            layout: Some(&export_pipeline_layout),
            module: &export_module,
            entry_point: Some("cs"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            gpu,
            pool_key,
            import,
            import_layout,
            export,
            export_layout,
        }
    }

    /// Wraps an After Effects GPU world's buffer. No copy is made.
    ///
    /// # Safety
    /// `raw` must be null or a live `id<MTLBuffer>` on this device, of at least
    /// `size` bytes.
    pub unsafe fn wrap_buffer(&self, raw: *mut c_void, size: u64) -> Result<wgpu::Buffer, Error> {
        // SAFETY: the caller passes null or a live `id<MTLBuffer>`.
        let mtl: Retained<ProtocolObject<dyn MTLBuffer>> =
            unsafe { Retained::retain(raw.cast()) }.ok_or(Error::NoBuffer)?;
        if size == 0 {
            return Err(Error::EmptyBuffer);
        }
        // SAFETY: the caller promises `size` bytes in `mtl`.
        let hal_buffer = unsafe { hal::metal::Device::buffer_from_raw(mtl, size) };
        // SAFETY: the caller promises a live buffer on this device of `size` bytes.
        let buffer = unsafe {
            self.gpu.device.create_buffer_from_hal::<hal::api::Metal>(
                hal_buffer,
                &wgpu::BufferDescriptor {
                    label: Some("After Effects GPU world"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        Ok(buffer)
    }
}

/// An After Effects GPU world: its buffer and geometry.
pub struct World {
    pub buffer: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    /// Row pitch in pixels: row bytes over [`BYTES_PER_PIXEL`].
    pub pitch: u32,
    /// Buffer origin in layer pixel coordinates.
    pub origin: [i32; 2],
}

/// Renders one frame on After Effects' GPU and waits for it. Point values in
/// `values` must already be in the output canvas's normalised coordinates.
pub fn render(
    device: &AeDevice,
    values: &ParamValues,
    ctx: Context,
    input: &World,
    layer: Option<&World>,
    output: &World,
) -> Result<(), RenderError> {
    let gpu = &device.gpu;
    let spec = Spec {
        values,
        ctx,
        width: output.width,
        height: output.height,
        has_layer: layer.is_some(),
    };
    let submitted = catch_unwind(AssertUnwindSafe(|| {
        pipeline::checked(gpu, || submit(device, &spec, input, layer, output))
    }));
    // Also after an error: After Effects reuses the buffers as soon as the render returns, and
    // part of the work may have been submitted.
    let waited = vfx_core::poll_device(&gpu.device, wgpu::PollType::wait_indefinitely());
    // wgpu refuses work on a lost device without an error.
    if gpu.faults().lost().is_some() {
        return Err(RenderError::DeviceLost);
    }
    let lease = submitted.map_err(|_| RenderError::Internal("the render panicked".into()))??;
    waited.map_err(ReadbackError::from)?;
    lease.keep();
    Ok(())
}

fn submit<'a>(
    device: &AeDevice,
    spec: &'a Spec,
    input: &World,
    layer: Option<&World>,
    output: &World,
) -> Lease<'a> {
    let gpu = &device.gpu;
    let mut lease = Lease::new(gpu, device.pool_key, spec);

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    // Uniform buffers live until the submit below, so each import gets its own.
    let mut uniform_buffers = Vec::new();
    for (world, target) in [(Some(input), lease.input()), (layer, lease.layer())] {
        let Some(world) = world else { continue };
        let uniforms: [i32; 8] = [
            world.width as i32,
            world.height as i32,
            world.pitch as i32,
            0,
            world.origin[0] - output.origin[0],
            world.origin[1] - output.origin[1],
            0,
            0,
        ];
        let uniform_buffer = new_uniform_buffer(gpu, bytemuck::bytes_of(&uniforms));
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("import"),
            layout: &device.import_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: world.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform_buffer.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("import"),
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
            pass.set_pipeline(&device.import);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        uniform_buffers.push(uniform_buffer);
    }
    gpu.queue.submit(Some(encoder.finish()));

    lease.render(gpu);

    let uniforms: [u32; 4] = [output.width, output.height, output.pitch, 0];
    let uniform_buffer = new_uniform_buffer(gpu, bytemuck::bytes_of(&uniforms));
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("export"),
        layout: &device.export_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&lease.output().view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&device.export);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(output.width.div_ceil(8), output.height.div_ceil(8), 1);
    }
    gpu.queue.submit(Some(encoder.finish()));
    lease
}

fn new_uniform_buffer(gpu: &Gpu, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu world params"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&buffer, 0, bytes);
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_matches_metal_device() {
        let mtl = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
        let ptr = Retained::as_ptr(&mtl) as *mut c_void;
        // SAFETY: `mtl` is a live `id<MTLDevice>` for the whole test.
        let device = unsafe { AeDevice::open(ptr, 0) }.expect("open on that device");
        // SAFETY: the raw device is only read, never destroyed.
        let same = unsafe { device.gpu.device.as_hal::<hal::api::Metal>() }
            .is_some_and(|hal| hal.raw_device().registryID() == mtl.registryID());
        assert!(same, "wgpu device is on the given GPU");
        assert_eq!(device.pool_key, 1);
    }

    // wgpu buffers stand in for After Effects' GPU worlds.
    #[test]
    fn buffer_round_trip_swizzles_and_offsets() {
        let gpu =
            vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("GPU");
        let device = AeDevice::with_pipelines(gpu, 1000);
        let storage_buffer = |data: &[f32]| {
            let buffer = device.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (data.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            device
                .gpu
                .queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
            buffer
        };
        // Input: one BGRA pixel (b=0.25, g=0.5, r=1.0, a=1.0), in a 2-pixel-wide row.
        let input = World {
            buffer: storage_buffer(&[0.25, 0.5, 1.0, 1.0, 9.0, 9.0, 9.0, 9.0]),
            width: 1,
            height: 1,
            pitch: 2,
            origin: [1, 0],
        };
        // Output: 2x1 with origin 0, so the input lands at x = 1.
        let output = World {
            buffer: storage_buffer(&[7.0; 8]),
            width: 2,
            height: 1,
            pitch: 2,
            origin: [0, 0],
        };
        crate::tests::register_test_plugin();
        let values = vfx_host::plugin().defaults();
        render(&device, &values, Context::at(0.0), &input, None, &output).expect("a render");

        let out = read_back(&device, &output.buffer);
        // x = 0 is uncovered canvas: transparent. x = 1 is the input, back in BGRA order.
        assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn render_reports_gpu_error() {
        let gpu =
            vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("GPU");
        let device = AeDevice::with_pipelines(gpu, 1001);
        // The shaders can't bind a buffer without the storage usage.
        let world = || World {
            buffer: device.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            width: 1,
            height: 1,
            pitch: 1,
            origin: [0, 0],
        };
        crate::tests::register_test_plugin();
        let values = vfx_host::plugin().defaults();
        let rendered = render(&device, &values, Context::at(0.0), &world(), None, &world());
        assert!(matches!(rendered, Err(RenderError::Gpu(_))), "{rendered:?}");
    }

    #[test]
    fn render_reports_lost_device() {
        let mtl = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
        // SAFETY: `mtl` is a live `id<MTLDevice>` for the whole test.
        let device = unsafe { AeDevice::open(Retained::as_ptr(&mtl) as *mut c_void, 1002) }
            .expect("open on that device");
        let world = || World {
            buffer: device.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            width: 1,
            height: 1,
            pitch: 1,
            origin: [0, 0],
        };
        let (input, output) = (world(), world());
        device.gpu.device.destroy();
        crate::tests::register_test_plugin();
        let values = vfx_host::plugin().defaults();
        let rendered = render(&device, &values, Context::at(0.0), &input, None, &output);
        assert!(
            matches!(rendered, Err(RenderError::DeviceLost)),
            "{rendered:?}"
        );
    }

    fn read_back(device: &AeDevice, buffer: &wgpu::Buffer) -> Vec<f32> {
        let gpu = &device.gpu;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
        gpu.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        bytemuck::pod_collect_to_vec(&slice.get_mapped_range().unwrap())
    }

    mod wrap_buffer {
        use super::*;

        #[test]
        fn shares_metal_memory() {
            let mtl = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
            // SAFETY: `mtl` is a live `id<MTLDevice>` for the whole test.
            let device = unsafe { AeDevice::open(Retained::as_ptr(&mtl) as *mut c_void, 0) }
                .expect("open on that device");
            let data: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let bytes = std::mem::size_of_val(&data);
            // SAFETY: `data` is valid for `bytes` bytes, which Metal copies.
            let raw = unsafe {
                mtl.newBufferWithBytes_length_options(
                    std::ptr::NonNull::from(&data).cast(),
                    bytes,
                    objc2_metal::MTLResourceOptions::StorageModeShared,
                )
            }
            .expect("a Metal buffer");
            let ptr = Retained::as_ptr(&raw) as *mut c_void;
            // SAFETY: `raw` is a live buffer of `bytes` bytes on the device `device` opened on.
            let buffer = unsafe { device.wrap_buffer(ptr, bytes as u64) }.expect("wrap");
            assert_eq!(read_back(&device, &buffer), data);

            let written: [f32; 8] = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
            device
                .gpu
                .queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(&written));
            device.gpu.queue.submit(None);
            device
                .gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            // SAFETY: the buffer is shared storage of `bytes` bytes and the GPU is idle.
            let contents =
                unsafe { std::slice::from_raw_parts(raw.contents().as_ptr().cast::<f32>(), 8) };
            assert_eq!(contents, written);
        }

        #[test]
        fn rejects_null() {
            let gpu =
                vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("GPU");
            let device = AeDevice::with_pipelines(gpu, 1);
            // SAFETY: null is allowed and nothing is wrapped.
            let err = unsafe { device.wrap_buffer(std::ptr::null_mut(), 32) }.unwrap_err();
            assert!(matches!(err, Error::NoBuffer), "{err}");
        }

        #[test]
        fn rejects_empty() {
            let mtl = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
            // SAFETY: `mtl` is a live `id<MTLDevice>` for the whole test.
            let device = unsafe { AeDevice::open(Retained::as_ptr(&mtl) as *mut c_void, 0) }
                .expect("open on that device");
            let raw = mtl
                .newBufferWithLength_options(16, objc2_metal::MTLResourceOptions::StorageModeShared)
                .expect("a Metal buffer");
            let ptr = Retained::as_ptr(&raw) as *mut c_void;
            // SAFETY: `raw` is a live buffer on the device `device` opened on.
            let err = unsafe { device.wrap_buffer(ptr, 0) }.unwrap_err();
            assert!(matches!(err, Error::EmptyBuffer), "{err}");
        }
    }
}
