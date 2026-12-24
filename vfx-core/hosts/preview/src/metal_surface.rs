//! IOSurfaces as textures on wgpu's Metal device: memory that another app or
//! the video decoder writes, sampled with no copy.

use objc2::rc::autoreleasepool;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{
    MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};
use vfx_core::Gpu;
use vfx_core::wgpu::{self, hal};

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("the preview's device isn't Metal")]
    NotMetal,
    #[error("the preview's device has no {0:?} textures")]
    Format(wgpu::TextureFormat),
    #[error("Metal made no texture for the picture")]
    NoTexture,
}

/// The size of a plane of `surface`, or of all of it when it has none.
pub fn plane_size(surface: &IOSurfaceRef, plane: usize) -> (u32, u32) {
    let (width, height) = match surface.plane_count() {
        0 => (surface.width(), surface.height()),
        _ => (
            surface.width_of_plane(plane),
            surface.height_of_plane(plane),
        ),
    };
    (width as u32, height as u32)
}

/// A plane of `surface` as a texture to sample, whose texels are `format`. It
/// keeps the surface alive, but its owner may still write to it.
pub fn import(
    gpu: &Gpu,
    surface: &IOSurfaceRef,
    plane: usize,
    format: wgpu::TextureFormat,
) -> Result<wgpu::TextureView, ImportError> {
    use wgpu::TextureFormat::{Bgra8Unorm, R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm};
    let metal_format = match format {
        Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        R8Unorm => MTLPixelFormat::R8Unorm,
        Rg8Unorm => MTLPixelFormat::RG8Unorm,
        R16Unorm => MTLPixelFormat::R16Unorm,
        Rg16Unorm => MTLPixelFormat::RG16Unorm,
        _ => return Err(ImportError::Format(format)),
    };
    if !(gpu.device.features()).contains(format.required_features()) {
        return Err(ImportError::Format(format));
    }
    let (width, height) = plane_size(surface, plane);
    // SAFETY: the raw device is only used to make a texture.
    let device = unsafe { gpu.device.as_hal::<hal::api::Metal>() }
        .ok_or(ImportError::NotMetal)?
        .raw_device()
        .clone();
    let raw = autoreleasepool(|_| {
        // SAFETY: a descriptor constructor taking plain values.
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_format,
                width as usize,
                height as usize,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(match device.hasUnifiedMemory() {
            true => MTLStorageMode::Shared,
            false => MTLStorageMode::Managed,
        });
        device.newTextureWithDescriptor_iosurface_plane(&desc, surface, plane)
    })
    .ok_or(ImportError::NoTexture)?;
    let size = hal::CopyExtent {
        width,
        height,
        depth: 1,
    };
    // SAFETY: `raw` is a 2D texture of this size and format on wgpu's device,
    // and wgpu only samples it.
    let texture = unsafe {
        gpu.device.create_texture_from_hal::<hal::api::Metal>(
            hal::metal::Device::texture_from_raw(
                raw,
                format,
                MTLTextureType::Type2D,
                1,
                1,
                size,
                None,
            ),
            &wgpu::TextureDescriptor {
                label: Some("shared surface"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::TextureUses::RESOURCE,
        )
    };
    Ok(texture.create_view(&Default::default()))
}
