//! What the host's output last showed, so a repeat of it can be shown without a render.

use vfx_core::{DeviceFaults, ParamValues, wgpu};

/// The render whose output the host last showed. A call with the same frame, values and size,
/// drawing into the same output texture (or both through RAM), can show that output again.
#[derive(Clone)]
pub struct Shown {
    pub frame: i64,
    pub values: ParamValues,
    pub size: (u32, u32),
    /// The texture the effect drew into and its device, `None` on the RAM path. A texture made
    /// anew, on a new device or for a new interop, is empty until the next render.
    pub output: Option<(wgpu::Texture, DeviceFaults)>,
}

impl Shown {
    /// Whether `self` and `other` are the same frame, values and size, drawn into the same
    /// texture. Textures are compared by id together with their device, since two devices
    /// opened from different instances can hand out equal ids.
    pub fn matches(&self, other: &Self) -> bool {
        let same_output = match (&self.output, &other.output) {
            (Some((texture, device)), Some((other_texture, other_device))) => {
                texture == other_texture && device.same_device(other_device)
            }
            (None, None) => true,
            _ => false,
        };
        self.frame == other.frame
            && self.values == other.values
            && self.size == other.size
            && same_output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open() -> vfx_core::Gpu {
        vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env()).expect("a GPU adapter")
    }

    /// The record of frame 3 drawn into the first texture made on `gpu`.
    fn drawn(gpu: &vfx_core::Gpu) -> Shown {
        let frame = vfx_core::Frame::new(gpu, 8, 8, wgpu::TextureFormat::Rgba8Unorm);
        Shown {
            frame: 3,
            values: ParamValues::new(&[]),
            size: (8, 8),
            output: Some((frame.texture, gpu.faults())),
        }
    }

    mod matches {
        use super::*;

        #[test]
        fn accepts_same_texture() {
            let shown = drawn(&open());
            assert!(shown.matches(&shown.clone()));
        }

        /// Each device comes from an instance of its own, so the two textures may have equal
        /// ids.
        #[test]
        fn rejects_other_device() {
            assert!(!drawn(&open()).matches(&drawn(&open())));
        }

        #[test]
        fn rejects_ram_against_texture() {
            let on_gpu = drawn(&open());
            let through_ram = Shown {
                output: None,
                ..on_gpu.clone()
            };
            assert!(!through_ram.matches(&on_gpu));
        }
    }
}
