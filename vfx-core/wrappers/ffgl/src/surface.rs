//! Zero-copy frames on macOS: two IOSurfaces shared between the host's OpenGL context
//! and the plugin's Metal device, which wgpu renders on.
//!
//! Per frame:
//!   1. GL draws the host's texture into the input surface, unpremultiplied and flipped
//!      top-down, so the surface holds exactly what the pipeline's canvas expects.
//!   2. wgpu copies the input surface into the chain, renders, and copies the result to
//!      the output surface.
//!   3. GL draws the output surface into the host's framebuffer, premultiplied and
//!      flipped back.
//!
//! A CPU effect that draws on the GPU takes the input surface in place of step 2's copy
//! and draws into the output surface, on the device [`share_device_with_cpu_effects`] shares.
//!
//! The surfaces are RGBA f32, the pipeline's own format, so the copies are plain GPU
//! texture copies. GL and Metal don't share a queue: GL finishes before Metal reads,
//! and Metal finishes before GL reads.

use std::fmt;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString};
use objc2_core_video::{kCVPixelFormatType_32BGRA, kCVPixelFormatType_128RGBAFloat};
use objc2_io_surface::{
    IOSurfaceLockOptions, IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceHeight,
    kIOSurfacePixelFormat, kIOSurfaceWidth,
};
use objc2_metal::{
    MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};
use vfx_core::cpu::Argb;
use vfx_core::device::Device;
use vfx_core::wgpu::{self, hal};
use vfx_core::{Context, ParamValues};
use vfx_core::{Frame, Gpu};
use vfx_host::pipeline::{FRAME_FORMAT, Lease, Spec};

use crate::gl;

/// How long a frame waits for the device before it fails, as long as a live render waits for
/// its draw elsewhere.
const PRESENT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// How a surface stores its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFormat {
    /// RGBA f32, the GPU pipeline's own format.
    Rgba32Float,
    /// 8-bit BGRA, the input surface of a CPU effect.
    Bgra8,
}

impl SurfaceFormat {
    fn bytes_per_pixel(self) -> i32 {
        match self {
            Self::Rgba32Float => 16,
            Self::Bgra8 => 4,
        }
    }

    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba32Float => FRAME_FORMAT,
            Self::Bgra8 => wgpu::TextureFormat::Bgra8Unorm,
        }
    }
}

/// Why the zero-copy surfaces couldn't be set up.
#[derive(Debug)]
pub enum InteropError {
    /// IOSurfaceCreate returned no surface.
    IoSurface,
    /// CGL couldn't bind the surface to a GL texture: its `CGLError` code.
    CglTexture(u32),
    /// The plugin's wgpu device isn't on Metal.
    NotMetal,
    /// Metal couldn't wrap the surface as a texture.
    MetalTexture,
    /// The input framebuffer or a blit program failed to build.
    Gl(gl::Error),
    /// The render caused a GPU validation error.
    Gpu(wgpu::Error),
    /// The device didn't finish the frame in time, or was lost while drawing it.
    Wait(vfx_core::PollFailure),
    /// IOSurfaceLock failed with this `kern_return_t`, so the surface couldn't be read.
    Lock(i32),
}

impl fmt::Display for InteropError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IoSurface => f.write_str("IOSurfaceCreate failed"),
            Self::CglTexture(code) => write!(f, "CGLTexImageIOSurface2D failed ({code})"),
            Self::NotMetal => f.write_str("the plugin's GPU device isn't Metal"),
            Self::MetalTexture => f.write_str("newTextureWithDescriptor:iosurface: failed"),
            Self::Gl(error) => write!(f, "{error}"),
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Wait(error) => write!(f, "waiting for the GPU: {error}"),
            Self::Lock(code) => write!(f, "IOSurfaceLock failed ({code})"),
        }
    }
}

impl std::error::Error for InteropError {}

/// One IOSurface, seen as a GL rectangle texture and as a wgpu frame.
struct Shared {
    surface: CFRetained<IOSurfaceRef>,
    gl_texture: gl::GLuint,
    frame: Frame,
}

impl Shared {
    /// Calls `f` with each row of the surface's bytes, top first, while it's locked for
    /// reading. GL finished writing it ([`Interop::fill_input`]).
    fn with_rows(&self, mut f: impl FnMut(usize, &[u8])) -> Result<(), InteropError> {
        let (w, h) = (self.frame.width as usize, self.frame.height as usize);
        let bpp = self.frame.bytes_per_pixel() as usize;
        // SAFETY: a null seed is allowed; the guard below undoes the lock.
        let locked = unsafe {
            self.surface
                .lock(IOSurfaceLockOptions::ReadOnly, std::ptr::null_mut())
        };
        if locked != 0 {
            return Err(InteropError::Lock(locked));
        }
        let _unlock = std::mem::DropGuard::new(&self.surface, |surface| {
            // SAFETY: the surface was locked above with the same options.
            unsafe { surface.unlock(IOSurfaceLockOptions::ReadOnly, std::ptr::null_mut()) };
        });
        let base = self.surface.base_address().as_ptr().cast::<u8>();
        let stride = self.surface.bytes_per_row();
        for y in 0..h {
            // SAFETY: the locked surface holds `h` rows of `stride` bytes, each starting with
            // `w` pixels, and stays mapped until the unlock.
            let row = unsafe { std::slice::from_raw_parts(base.add(y * stride), w * bpp) };
            f(y, row);
        }
        Ok(())
    }

    /// # Safety
    /// The host's GL context must be current.
    unsafe fn new(
        gpu: &Gpu,
        size: (u32, u32),
        format: SurfaceFormat,
    ) -> Result<Self, InteropError> {
        let surface = create_surface(size, format).ok_or(InteropError::IoSurface)?;
        let (internal, pixel_format, ty) = match format {
            SurfaceFormat::Rgba32Float => (gl::RGBA32F as u32, gl::RGBA, gl::FLOAT),
            SurfaceFormat::Bgra8 => (gl::RGBA8 as u32, gl::BGRA, gl::UNSIGNED_INT_8_8_8_8_REV),
        };
        #[expect(
            deprecated,
            reason = "FFGL hosts share frames through OpenGL, which Apple deprecated"
        )]
        // SAFETY: the caller has the context current; the surface outlives the texture.
        let gl_texture = unsafe {
            let t = gl::gen_texture();
            gl::nearest_rectangle(t);
            crate::gl::bind_rectangle(t);
            let err = objc2_open_gl::CGLTexImageIOSurface2D(
                objc2_open_gl::CGLGetCurrentContext(),
                gl::TEXTURE_RECTANGLE,
                internal,
                size.0 as i32,
                size.1 as i32,
                pixel_format,
                ty,
                &surface,
                0,
            );
            crate::gl::bind_rectangle(0);
            if err != objc2_open_gl::CGLError::NoError {
                gl::delete_texture(t);
                return Err(InteropError::CglTexture(err.0));
            }
            t
        };
        // SAFETY: `surface` is the live IOSurface just made; `gpu` is the plugin's Metal device.
        let texture = match unsafe { metal_texture(gpu, &surface, size, format) } {
            Ok(t) => t,
            Err(e) => {
                // SAFETY: the context is still current.
                unsafe { gl::delete_texture(gl_texture) };
                return Err(e);
            }
        };
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            surface,
            gl_texture,
            frame: Frame {
                texture,
                view,
                width: size.0,
                height: size.1,
                format: format.texture_format(),
            },
        })
    }

    /// # Safety
    /// The context the GL texture was made in must be current.
    unsafe fn delete(&self) {
        // SAFETY: the caller has the context current.
        unsafe { gl::delete_texture(self.gl_texture) };
    }
}

fn create_surface(size: (u32, u32), format: SurfaceFormat) -> Option<CFRetained<IOSurfaceRef>> {
    // SAFETY: framework constants, valid for the process.
    let keys: [&CFString; 4] = unsafe {
        [
            kIOSurfaceWidth,
            kIOSurfaceHeight,
            kIOSurfaceBytesPerElement,
            kIOSurfacePixelFormat,
        ]
    };
    let values = [
        CFNumber::new_i32(size.0 as i32),
        CFNumber::new_i32(size.1 as i32),
        CFNumber::new_i32(format.bytes_per_pixel()),
        CFNumber::new_i32(match format {
            SurfaceFormat::Rgba32Float => kCVPixelFormatType_128RGBAFloat,
            SurfaceFormat::Bgra8 => kCVPixelFormatType_32BGRA,
        } as i32),
    ];
    let values: Vec<&CFNumber> = values.iter().map(|v| &**v).collect();
    let properties = CFDictionary::from_slices(&keys, &values);
    // SAFETY: a dictionary of the documented IOSurface properties.
    unsafe { IOSurfaceRef::new(properties.as_opaque()) }
}

/// Wraps an IOSurface as a wgpu texture on the plugin's Metal device.
unsafe fn metal_texture(
    gpu: &Gpu,
    surface: &IOSurfaceRef,
    size: (u32, u32),
    format: SurfaceFormat,
) -> Result<wgpu::Texture, InteropError> {
    // SAFETY: the plugin's device is a Metal device (macOS), used only for this call.
    let device: Retained<ProtocolObject<dyn MTLDevice>> = unsafe {
        gpu.device
            .as_hal::<hal::api::Metal>()
            .map(|d| d.raw_device().clone())
            .ok_or(InteropError::NotMetal)?
    };
    // SAFETY: a descriptor constructor taking plain values.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            match format {
                SurfaceFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
                SurfaceFormat::Bgra8 => MTLPixelFormat::BGRA8Unorm,
            },
            size.0 as usize,
            size.1 as usize,
            false,
        )
    };
    desc.setUsage(
        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget,
    );
    // IOSurface-backed textures are shared on unified memory, managed on discrete GPUs.
    desc.setStorageMode(if device.hasUnifiedMemory() {
        MTLStorageMode::Shared
    } else {
        MTLStorageMode::Managed
    });
    let raw = device
        .newTextureWithDescriptor_iosurface_plane(&desc, surface, 0)
        .ok_or(InteropError::MetalTexture)?;
    let extent = wgpu::Extent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: 1,
    };
    // SAFETY: `raw` is a 2D texture of `size` in `format` on the device wgpu uses, made with
    // the usages declared here.
    let texture = unsafe {
        let hal_texture = hal::metal::Device::texture_from_raw(
            raw,
            format.texture_format(),
            MTLTextureType::Type2D,
            1,
            1,
            hal::CopyExtent {
                width: size.0,
                height: size.1,
                depth: 1,
            },
            None,
        );
        gpu.device.create_texture_from_hal::<hal::api::Metal>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some("ffgl iosurface"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: format.texture_format(),
                // A CPU effect samples the input and renders into the output.
                usage: wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            },
            wgpu::TextureUses::UNINITIALIZED,
        )
    };
    Ok(texture)
}

/// Opens a device and shares it with CPU effects ([`Gpu::share`]), so one that draws on the
/// GPU draws on the device the surfaces are made on. A device the slot already opened is
/// dropped.
pub fn share_device_with_cpu_effects() -> Result<(), vfx_core::device::NoDevice> {
    if Gpu::shared().is_some() {
        return Ok(());
    }
    let gpu = vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env())?;
    gpu.share();
    vfx_host::release_own_device();
    Ok(())
}

/// The zero-copy path for one plugin instance.
pub struct Interop {
    /// The device the surfaces' textures were made on, kept open for as long as they are used.
    device: Arc<Device>,
    size: (u32, u32),
    input: Shared,
    output: Shared,
    input_target: gl::TextureFramebuffer,
    to_canvas: gl::Blit,
    from_canvas: gl::Blit,
}

impl Interop {
    /// # Safety
    /// The host's GL context must be current.
    pub unsafe fn new(
        device: Arc<Device>,
        size: (u32, u32),
        input_format: SurfaceFormat,
    ) -> Result<Self, InteropError> {
        let gpu = device.gpu();
        // SAFETY: the caller has the context current. Each step cleans up after the
        // ones before it if it fails.
        unsafe {
            let input = Shared::new(gpu, size, input_format)?;
            let output = Shared::new(gpu, size, SurfaceFormat::Rgba32Float)
                .inspect_err(|_| input.delete())?;
            let cleanup = || {
                input.delete();
                output.delete();
            };
            let input_target =
                gl::TextureFramebuffer::new(input.gl_texture, gl::TEXTURE_RECTANGLE, size)
                    .map_err(InteropError::Gl)
                    .inspect_err(|_| cleanup())?;
            let to_canvas = gl::Blit::new(gl::TO_CANVAS)
                .map_err(InteropError::Gl)
                .inspect_err(|_| {
                    input_target.delete();
                    cleanup();
                })?;
            let from_canvas = gl::Blit::new(gl::FROM_CANVAS)
                .map_err(InteropError::Gl)
                .inspect_err(|_| {
                    to_canvas.delete();
                    input_target.delete();
                    cleanup();
                })?;
            Ok(Self {
                device,
                size,
                input,
                output,
                input_target,
                to_canvas,
                from_canvas,
            })
        }
    }

    /// Keeps `slot`'s surfaces if they are on `device` at `size` with `input_format`, else
    /// makes them there.
    ///
    /// # Safety
    /// The host's GL context must be current, and `slot`'s surfaces were made in it.
    pub unsafe fn keep_or_make(
        slot: &mut Option<Self>,
        device: &Arc<Device>,
        size: (u32, u32),
        input_format: SurfaceFormat,
    ) -> Result<(), InteropError> {
        let fits = |i: &Self| {
            i.size == size
                && i.renders_on(device)
                && i.input.frame.format == input_format.texture_format()
        };
        if slot.as_ref().is_some_and(fits) {
            return Ok(());
        }
        if let Some(old) = slot.take() {
            // SAFETY: the caller has the context the old surfaces were made in current.
            unsafe { old.delete() };
        }
        // SAFETY: as above.
        *slot = Some(unsafe { Self::new(device.clone(), size, input_format) }?);
        Ok(())
    }

    /// Whether this was made on `device`. One made on a device since replaced must be rebuilt.
    fn renders_on(&self, device: &Arc<Device>) -> bool {
        Arc::ptr_eq(&self.device, device)
    }

    /// The device the surfaces are on.
    pub fn gpu(&self) -> &Gpu {
        self.device.gpu()
    }

    /// The input surface, which [`Self::fill_input`] fills with the host's frame.
    pub fn input(&self) -> &Frame {
        &self.input.frame
    }

    /// The output surface, which [`Self::present`] draws into the host's framebuffer.
    pub fn output(&self) -> &Frame {
        &self.output.frame
    }

    /// Draws the host's texture into the input surface, straight and top down, and waits
    /// for GL.
    ///
    /// # Safety
    /// The host's GL context must be current; `texture` is the host's input texture
    /// with image size `self.size()` and allocated size `hardware`.
    pub unsafe fn fill_input(
        &self,
        texture: gl::GLuint,
        hardware: (u32, u32),
        host_fbo: gl::GLuint,
    ) {
        let (w, h) = self.size;
        // SAFETY: the caller has the context current.
        unsafe {
            self.input_target.draw_into(host_fbo, || {
                self.to_canvas.draw(
                    texture,
                    gl::TEXTURE_2D,
                    [w as f32 / hardware.0 as f32, h as f32 / hardware.1 as f32],
                );
            });
            gl::finish();
        }
    }

    /// Reads the input surface as straight, top down pixels, after [`Self::fill_input`]. The
    /// input surface is 8-bit BGRA, so this is one locked copy.
    pub fn read_input(&self, pixels: &mut [Argb<u8>]) -> Result<(), InteropError> {
        let width = self.size.0 as usize;
        self.input.with_rows(|y, row| {
            let out = &mut pixels[y * width..][..width];
            for (p, &[blue, green, red, alpha]) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *p = Argb {
                    alpha,
                    red,
                    green,
                    blue,
                };
            }
        })
    }

    /// Appends the bytes of the input surface's `rows`, which ascend, to `sample`, after
    /// [`Self::fill_input`].
    pub fn sample_input(
        &self,
        rows: impl Iterator<Item = u32>,
        sample: &mut Vec<u8>,
    ) -> Result<(), InteropError> {
        let mut rows = rows.map(|y| y as usize).peekable();
        self.input.with_rows(|y, row| {
            if rows.next_if_eq(&y).is_some() {
                sample.extend_from_slice(row);
            }
        })
    }

    /// Waits for the device, at most [`PRESENT_TIMEOUT`], then draws the output surface
    /// into the bound framebuffer, premultiplied and bottom up. If the device doesn't
    /// finish in time or is lost, nothing is drawn and the frame fails.
    ///
    /// # Safety
    /// The host's GL context must be current.
    pub unsafe fn present(&self) -> Result<(), InteropError> {
        let wait = wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(PRESENT_TIMEOUT),
        };
        // An effect that only uploaded its output, as `FrameOut::with_pixels` does, left the
        // copy queued: submit it before waiting.
        self.gpu().queue.submit([]);
        vfx_core::poll_device(&self.gpu().device, wait).map_err(InteropError::Wait)?;
        let (w, h) = self.size;
        // SAFETY: the caller has the context current; Metal has finished writing.
        unsafe {
            self.from_canvas.draw(
                self.output.gl_texture,
                gl::TEXTURE_RECTANGLE,
                [w as f32, h as f32],
            );
        }
        Ok(())
    }

    /// Renders one frame from the host's texture into its bound framebuffer. Fails if the
    /// pipeline causes a validation error, or the device doesn't finish the frame.
    ///
    /// # Safety
    /// As for [`Self::fill_input`].
    pub unsafe fn render(
        &self,
        values: &ParamValues,
        ctx: Context,
        texture: gl::GLuint,
        hardware: (u32, u32),
        host_fbo: gl::GLuint,
    ) -> Result<(), InteropError> {
        let gpu = self.device.gpu();
        let (w, h) = self.size;
        // SAFETY: the caller's context and texture, passed on.
        unsafe { self.fill_input(texture, hardware, host_fbo) };
        vfx_host::pipeline::checked(gpu, || {
            let spec = Spec {
                values,
                ctx,
                width: w,
                height: h,
                has_layer: false,
            };
            let mut lease = Lease::new(gpu, vfx_host::pool_key(&self.device), &spec);
            let extent = wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_texture(
                self.input.frame.texture.as_image_copy(),
                lease.input().texture.as_image_copy(),
                extent,
            );
            gpu.queue.submit(Some(encoder.finish()));
            lease.render(gpu);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_texture(
                lease.output().texture.as_image_copy(),
                self.output.frame.texture.as_image_copy(),
                extent,
            );
            gpu.queue.submit(Some(encoder.finish()));
        })
        .map_err(InteropError::Gpu)?;
        // SAFETY: the caller has the context current.
        unsafe { self.present() }
    }

    /// # Safety
    /// The context the interop was made in must be current.
    pub unsafe fn delete(&self) {
        // SAFETY: the caller has the context current.
        unsafe {
            self.from_canvas.delete();
            self.to_canvas.delete();
            self.input_target.delete();
            self.input.delete();
            self.output.delete();
        }
    }
}
