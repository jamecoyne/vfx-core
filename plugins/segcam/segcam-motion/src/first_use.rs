//! The first use of a new atlas texture, off the render thread.
//!
//! macOS prepares a texture when the GPU first uses it, which takes longer the larger it is. On a
//! command queue of its own that doesn't hold up the renders.

use std::thread::JoinHandle;

use vfx_core::wgpu;

/// A texture's first use on another thread, if one was started. Dropping it waits for the thread.
#[derive(Default)]
pub(crate) struct FirstUse(Option<JoinHandle<()>>);

impl FirstUse {
    /// Starts it for a Metal array texture of two layers or more, and overwrites the first layer.
    /// Nothing else may use the texture before it is over.
    #[cfg(target_os = "macos")]
    pub(crate) fn start(texture: &wgpu::Texture) -> Self {
        if !metal::is_backend_of(texture) {
            return Self::default();
        }
        let texture = texture.clone();
        let thread = std::thread::Builder::new().name("segcam atlas texture".into());
        Self(thread.spawn(move || metal::copy_layer(&texture)).ok())
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn start(_: &wgpu::Texture) -> Self {
        Self::default()
    }

    pub(crate) fn is_over(&self) -> bool {
        self.0.as_ref().is_none_or(JoinHandle::is_finished)
    }

    pub(crate) fn wait(&mut self) {
        if let Some(thread) = self.0.take() {
            // After a panic there the renders use the texture first, as without the thread.
            let _ = thread.join();
        }
    }
}

impl Drop for FirstUse {
    fn drop(&mut self) {
        self.wait();
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use objc2::Message;
    use objc2::rc::autoreleasepool;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
        MTLOrigin, MTLResource, MTLSize,
    };
    use vfx_core::wgpu::{self, hal};

    pub(super) fn is_backend_of(texture: &wgpu::Texture) -> bool {
        // SAFETY: the texture is only looked at.
        unsafe { texture.as_hal::<hal::api::Metal>() }.is_some()
    }

    /// Copies the second layer to the first on a new command queue and waits for it.
    pub(super) fn copy_layer(texture: &wgpu::Texture) {
        autoreleasepool(|_| {
            let size = MTLSize {
                width: texture.width() as usize,
                height: texture.height() as usize,
                depth: 1,
            };
            // The guard would block the renders' `destroy` calls, so it goes before the copy.
            // SAFETY: the handle is retained, never destroyed.
            let raw = unsafe { texture.as_hal::<hal::api::Metal>() };
            let Some(texture) = raw.map(|raw| raw.raw_handle().retain()) else {
                return;
            };
            let Some(queue) = texture.device().newCommandQueue() else {
                return;
            };
            let Some(commands) = queue.commandBuffer() else {
                return;
            };
            let Some(encoder) = commands.blitCommandEncoder() else {
                return;
            };
            let origin = MTLOrigin { x: 0, y: 0, z: 0 };
            // SAFETY: both layers exist and are `size`, nothing else uses the texture yet, and it
            // outlives the wait below.
            unsafe {
                encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &texture, 1, 0, origin, size, &texture, 0, 0, origin,
                );
            }
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
        });
    }
}
