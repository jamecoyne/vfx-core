//! An exact compare, on the device, of a CPU effect's new input with the last one.

use vfx_core::Gpu;
use vfx_core::wgpu;

const COMPARE_WGSL: &str = "
@group(0) @binding(0) var new_input: texture_2d<f32>;
@group(0) @binding(1) var last_input: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> changed: atomic<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(new_input);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let at = vec2<i32>(id.xy);
    if any(textureLoad(new_input, at, 0) != textureLoad(last_input, at, 0)) {
        atomicStore(&changed, 1u);
    }
}
";

/// Compares two 8 bit textures of one size texel by texel, and reads back one flag that says
/// whether any texel differs.
pub struct InputCompare {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    changed: wgpu::Buffer,
    readback: wgpu::Buffer,
    size: (u32, u32),
}

impl InputCompare {
    /// A compare of `new` with `last`, both 8 bit with `TEXTURE_BINDING` and of the same size.
    pub fn new(gpu: &Gpu, new: &wgpu::Texture, last: &wgpu::Texture) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ffgl input compare"),
            source: wgpu::ShaderSource::Wgsl(COMPARE_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ffgl input compare"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let changed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ffgl input changed"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ffgl input changed readback"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ffgl input compare"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view(new)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view(last)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: changed.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline,
            bind_group,
            changed,
            readback,
            size: (new.width(), new.height()),
        }
    }

    /// Records the compare into `encoder`, ahead of anything that writes either texture.
    pub fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.changed, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.size.0.div_ceil(16), self.size.1.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&self.changed, 0, &self.readback, 0, 4);
    }

    /// Asks for the flag of the submit that holds [`Self::record`]. The caller then waits for
    /// the device and calls [`Self::changed`].
    pub fn map(&self) {
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
    }

    /// Whether any texel differed, once the device finished the mapped submit. `None` if the
    /// flag isn't mapped, as after a lost device. Unmaps the flag either way, so the next
    /// [`Self::map`] can map it again.
    pub fn changed(&self) -> Option<bool> {
        let flag = self
            .readback
            .get_mapped_range(..)
            .ok()
            .map(|bytes| bytes.iter().any(|&byte| byte != 0));
        self.readback.unmap();
        flag
    }
}

#[cfg(test)]
mod tests {
    use vfx_core::Frame;

    use super::*;

    const SIZE: (u32, u32) = (37, 21);

    /// Compares `new` with `last`, both RGBA8 frames of [`SIZE`].
    fn changed(new: &[u8], last: &[u8]) -> bool {
        let gpu = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env())
            .expect("a GPU adapter");
        let frame = |pixels: &[u8]| {
            let frame = Frame::new(&gpu, SIZE.0, SIZE.1, wgpu::TextureFormat::Rgba8Unorm);
            frame.write(&gpu, pixels);
            frame
        };
        let (new, last) = (frame(new), frame(last));
        let compare = InputCompare::new(&gpu, &new.texture, &last.texture);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        compare.record(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        compare.map();
        vfx_core::poll_device(&gpu.device, wgpu::PollType::wait_indefinitely()).expect("a poll");
        compare.changed().expect("a mapped flag")
    }

    fn picture() -> Vec<u8> {
        Vec::from_fn((SIZE.0 * SIZE.1 * 4) as usize, |i| (i * 7) as u8)
    }

    #[test]
    fn equal_pictures_clear_flag() {
        assert!(!changed(&picture(), &picture()));
    }

    #[test]
    fn one_level_sets_flag() {
        let mut new = picture();
        *new.last_mut().unwrap() ^= 1;
        assert!(changed(&new, &picture()));
    }
}
