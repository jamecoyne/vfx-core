//! Windows GPU frames: two Vulkan images exported to the host's OpenGL context, an input and an
//! RGBA32F output. Semaphores and EXTERNAL queue family barriers hand ownership of both images
//! between the APIs, one direction at a time. No frame pixels are mapped or read on the CPU.
//!
//! A GPU effect renders between the two images. A CPU effect that draws on the GPU draws on the
//! same device, shared with it ([`share_device_with_cpu_effects`]). Its input image is 8 bit and
//! is copied into a frame it samples ([`Interop::take_input`]), and its output is copied into the
//! output image ([`Interop::present`]).

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use ash::vk::Handle;
use ash::{khr, vk};
use vfx_core::wgpu::{self, hal};
use vfx_core::{Context, ParamValues, background};
use vfx_core::{DeviceFaults, Frame, Gpu, PollFailure, ReopenBackoff};
use vfx_host::pipeline::{self, FRAME_FORMAT, Lease, Spec};

use crate::imported_memory::{ImageMemory, MemoryPool, Request};
use crate::input_compare::InputCompare;
use crate::{LOG, float_transfer, gl};

/// How long a frame waits for the GPU before the instance goes through RAM, so a GPU that hangs
/// without being lost stalls a show for a bounded time: this wait once, then whatever the effect's
/// own draws wait before they stop using that GPU (segcam: this limit per draw, three times).
const FRAME_GPU_WAIT: Duration = Duration::from_secs(1);
/// How long setup and teardown wait for the GPU, which no frame is waiting on as closely.
const SETUP_GPU_WAIT: Duration = Duration::from_secs(5);
/// How long after a failure that may clear (a device short of memory, a hang) setup is tried again.
/// An FFGL instance can live a whole show, and a try costs a stall on the host's render thread.
const RETRY_AFTER: Duration = Duration::from_secs(60);
/// The shortest time between two drops of the frames a CPU effect reads and draws into.
const FRAME_DROP_INTERVAL: Duration = Duration::from_secs(1);

/// Why the interop can't be used.
#[derive(Debug)]
pub enum InteropError {
    /// This machine can't share frames between OpenGL and Vulkan. Trying again can't help.
    Unsupported(String),
    /// Something failed that may not fail next time.
    Failed(String),
    /// The GPU didn't finish in time. Vulkan may still own the images and its work may still be
    /// running, so GL must not wait on the semaphore and nothing may be deleted until it is idle.
    Hung,
    /// The device is lost: nothing on it runs any more, and it stays lost for the process.
    Lost(String),
}

/// Why a shared device, image or semaphore couldn't be made.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    #[error(transparent)]
    Gl(#[from] gl::Error),
    #[error("{operation}: {source}")]
    Vulkan {
        operation: &'static str,
        source: vk::Result,
    },
    #[error(transparent)]
    OpenDevice(#[from] hal::DeviceError),
    #[error(transparent)]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("{0}")]
    Unavailable(&'static str),
}

impl SetupError {
    /// For `map_err`: the failed Vulkan call named `operation`.
    pub(crate) fn vulkan(operation: &'static str) -> impl FnOnce(vk::Result) -> Self {
        move |source| Self::Vulkan { operation, source }
    }
}

impl From<SetupError> for InteropError {
    fn from(error: SetupError) -> Self {
        Self::Failed(error.to_string())
    }
}

impl From<gl::Error> for InteropError {
    fn from(error: gl::Error) -> Self {
        Self::Failed(error.to_string())
    }
}

impl std::fmt::Display for InteropError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(message) | Self::Failed(message) => f.write_str(message),
            Self::Hung => f.write_str("the GPU did not finish in time"),
            Self::Lost(reason) => write!(f, "device lost: {reason}"),
        }
    }
}

/// One working device per GL device LUID: instances share it. A lost one is replaced when an
/// instance next sets up. Held only to read or change the list, so the render thread can look.
static OPEN_DEVICES: Mutex<Vec<Arc<SharedDevice>>> = Mutex::new(Vec::new());
/// Held for a whole open, which can take seconds while a driver comes back from a reset, so that
/// instances waiting for the same device get one between them.
static OPENING: Mutex<()> = Mutex::new(());
/// `GL_LAYOUT_TRANSFER_SRC_EXT` for the input image, `GL_LAYOUT_TRANSFER_DST_EXT` for the output.
const GL_TRANSFER_LAYOUTS: [u32; 2] = [0x9592, 0x9593];

struct SharedDevice {
    /// First, so its memory is freed before the device goes.
    memory: MemoryPool,
    gpu: Gpu,
    luid: [u8; 8],
    raw: ash::Device,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    /// See [`supports_texture_input`].
    texture_input: bool,
    /// See [`keeps_imported_memory`].
    reuses_memory: bool,
    /// Held from adding a semaphore to the queue until the submission that carries it, because
    /// instances share this queue and its semaphore lists.
    queue_lock: Mutex<()>,
}

/// Whether a CPU effect may take its frames as textures on a GPU of this PCI vendor. Only NVIDIA's
/// may. On any other the effect's input goes through RAM, and its output can still stay on the
/// GPU.
fn supports_texture_input(vendor: u32) -> bool {
    vendor == hal::auxil::db::nvidia::VENDOR
}

/// Whether the OpenGL driver of this PCI vendor keeps imported memory after its memory object is
/// deleted, so shared images reuse it.
fn keeps_imported_memory(vendor: u32) -> bool {
    vendor == hal::auxil::db::nvidia::VENDOR
}

/// Where the device of a GL device LUID stands.
enum DeviceState {
    /// None has been opened in this process, so the first open is still to come.
    NeverOpened,
    Working(Arc<SharedDevice>),
    /// It was lost and not replaced yet, which may be under way.
    Lost,
}

impl SharedDevice {
    /// Doesn't wait for an open.
    fn state(luid: [u8; 8]) -> DeviceState {
        let devices = OPEN_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        let mut on_luid = devices.iter().filter(|d| d.luid == luid).peekable();
        if on_luid.peek().is_none() {
            return DeviceState::NeverOpened;
        }
        on_luid
            .find(|d| d.gpu.faults().lost().is_none())
            .map_or(DeviceState::Lost, |d| DeviceState::Working(Arc::clone(d)))
    }

    /// Opens the device, blocking for as long as the driver takes. On the render thread only for
    /// the process's first open of a LUID, which comes with an instance's first frames and not
    /// during a reset.
    fn open(luid: [u8; 8]) -> Result<Arc<Self>, SetupError> {
        Self::open_with(luid, || Self::make(luid))
    }

    /// A lost device stays on the list until `make` has its replacement. Through a try, and after
    /// one that failed, [`Self::state`] goes on saying `Lost`: a new instance doesn't open on the
    /// render thread, and whichever try works shares its device with a CPU effect left on the old.
    fn open_with(
        luid: [u8; 8],
        make: impl FnOnce() -> Result<Arc<Self>, SetupError>,
    ) -> Result<Arc<Self>, SetupError> {
        let _opening = OPENING.lock().unwrap_or_else(|e| e.into_inner());
        let replaces_lost = match Self::state(luid) {
            DeviceState::Working(device) => return Ok(device),
            DeviceState::Lost => true,
            DeviceState::NeverOpened => false,
        };
        let device = make()?;
        // A CPU effect that was on the lost device is waiting for its replacement.
        if replaces_lost && Gpu::shared_faults().lost().is_some() {
            device.gpu.share();
            vfx_host::release_own_device();
        }
        let lost: Vec<_> = {
            let mut devices = OPEN_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
            let lost = devices.extract_if(.., |d| d.luid == luid).collect();
            devices.push(Arc::clone(&device));
            lost
        };
        for device in lost {
            retire(device);
        }
        Ok(device)
    }

    /// A new device on the adapter with this LUID.
    fn make(luid: [u8; 8]) -> Result<Arc<Self>, SetupError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters
            .into_iter()
            .find(|adapter| vfx_core::device::luid(adapter) == Some(luid))
            .ok_or(SetupError::Unavailable(
                "no Vulkan adapter matches the OpenGL device LUID (single node required)",
            ))?;
        let features = wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32;
        if !adapter.features().contains(features) {
            return Err(SetupError::Unavailable(
                "Vulkan adapter lacks VULKAN_EXTERNAL_MEMORY_WIN32",
            ));
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("ffgl shared Vulkan device"),
            required_features: features,
            required_limits: vfx_core::device::frame_limits(&adapter.limits()),
            memory_hints: Gpu::memory_hints(),
            ..Default::default()
        };
        // SAFETY: this HAL adapter is the selected wgpu adapter. The callback only adds
        // the supported semaphore extension; it leaves all wgpu features unchanged.
        let (device, queue) = unsafe {
            let a = adapter
                .as_hal::<hal::api::Vulkan>()
                .ok_or(SetupError::Unavailable("not a Vulkan adapter"))?;
            if !a
                .physical_device_capabilities()
                .supports_extension(khr::external_semaphore_win32::NAME)
            {
                return Err(SetupError::Unavailable(
                    "Vulkan adapter lacks VK_KHR_external_semaphore_win32",
                ));
            }
            let opened = a.open_with_callback(
                features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(Box::new(|args| {
                    args.extensions.push(khr::external_semaphore_win32::NAME)
                })),
            )?;
            adapter.create_device_from_hal::<hal::api::Vulkan>(opened, &desc)?
        };
        let gpu = Gpu::from_parts(device, queue);
        // Only CPU effects share it, and a GPU effect's instance has to learn of a loss too.
        gpu.watch_faults();
        // SAFETY: this device was opened exclusively with the Vulkan backend.
        let (raw, instance, physical_device, queue_family) = unsafe {
            let d = gpu.device.as_hal::<hal::api::Vulkan>().unwrap();
            (
                d.raw_device().clone(),
                d.shared_instance().raw_instance().clone(),
                d.raw_physical_device(),
                d.queue_family_index(),
            )
        };
        Ok(Arc::new(Self {
            memory: MemoryPool::default(),
            gpu,
            luid,
            raw,
            instance,
            physical_device,
            queue_family,
            texture_input: supports_texture_input(adapter.get_info().vendor),
            reuses_memory: keeps_imported_memory(adapter.get_info().vendor),
            queue_lock: Mutex::new(()),
        }))
    }

    fn lock_queue(&self) -> MutexGuard<'_, ()> {
        self.queue_lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Polls the device, with a lost device as [`InteropError::Lost`] however it shows up.
    fn poll(&self, poll_type: wgpu::PollType) -> Result<wgpu::PollStatus, InteropError> {
        match vfx_core::poll_device(&self.gpu.device, poll_type) {
            Ok(status) => match self.gpu.faults().lost() {
                Some(reason) => Err(InteropError::Lost(reason)),
                None => Ok(status),
            },
            Err(PollFailure::Other(wgpu::PollError::Timeout)) => Err(InteropError::Hung),
            Err(PollFailure::Other(e)) => Err(InteropError::Failed(e.to_string())),
            Err(failure @ PollFailure::DeviceLost) => Err(InteropError::Lost(
                self.gpu
                    .faults()
                    .lost()
                    .unwrap_or_else(|| failure.to_string()),
            )),
        }
    }

    /// Whether a device that was just opened gets through a submission. A driver coming back from a
    /// reset is asked here, off the render thread, so that the setup's own wait there is short.
    fn answers(&self) -> Result<(), InteropError> {
        {
            let _queue = self.lock_queue();
            self.gpu.queue.submit([]);
        }
        let wait = wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(SETUP_GPU_WAIT),
        };
        match self.poll(wait) {
            Err(InteropError::Hung) => {
                Err(InteropError::Failed("the new device did not answer".into()))
            }
            other => other.map(|_| ()),
        }
    }
}

/// Drops a lost device once its last interop has gone, off the render thread: wgpu's queue waits
/// when it drops and panics on anything but a loss from that wait. If it panics, what's left of the
/// device leaks.
fn retire(device: Arc<SharedDevice>) {
    let _ = background::spawn("FFGL GPU retire", move || {
        while Arc::strong_count(&device) > 1 {
            std::thread::sleep(Duration::from_millis(100));
        }
        if catch_unwind(AssertUnwindSafe(move || drop(device))).is_err() {
            LOG.note("warning: dropping a lost device panicked; it stays allocated");
        }
    });
}

/// Opens the device that shares frames with the current context and shares it with CPU
/// effects ([`Gpu::share`]), so one that draws on the GPU draws where [`Interop::present`] can
/// show its output. Before the effect's first render, which picks its device.
///
/// # Safety
/// The host's GL context must be current, with the GL functions loaded.
pub unsafe fn share_device_with_cpu_effects() -> Result<(), SetupError> {
    // SAFETY: the caller has the context current.
    let luid = unsafe { gl::shared_memory_luid() }?;
    match SharedDevice::state(luid) {
        DeviceState::Working(device) => device.gpu.share(),
        DeviceState::NeverOpened => SharedDevice::open(luid)?.gpu.share(),
        // Its replacement shares itself, and a new instance mustn't wait for a driver to come back.
        DeviceState::Lost => return Ok(()),
    }
    vfx_host::release_own_device();
    Ok(())
}

/// The pixel format of a shared image.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageFormat {
    /// What a GPU effect's pipeline reads and writes, and every output image.
    Rgba32Float,
    /// A CPU effect's input: its frames are 8 bit.
    Rgba8,
}

impl ImageFormat {
    fn vulkan(self) -> vk::Format {
        match self {
            Self::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
            Self::Rgba8 => vk::Format::R8G8B8A8_UNORM,
        }
    }

    fn gl(self) -> u32 {
        match self {
            Self::Rgba32Float => gl::RGBA32F as u32,
            Self::Rgba8 => gl::RGBA8 as u32,
        }
    }

    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba32Float => FRAME_FORMAT,
            Self::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

struct SharedImage {
    texture: wgpu::Texture,
    image: vk::Image,
    format: ImageFormat,
    gl_texture: u32,
    /// Dropped after the texture bound to it.
    memory: ImageMemory,
}

impl SharedImage {
    /// The Vulkan image and its memory, on any thread. [`Self::import_to_gl`] finishes it.
    /// `context` is the current OpenGL context, whose freed memory it may reuse.
    fn new(
        device: &SharedDevice,
        size: (u32, u32),
        format: ImageFormat,
        input: bool,
        context: Option<usize>,
    ) -> Result<Self, SetupError> {
        let d = &device.raw;
        let usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED;
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
        let info = vk::ImageCreateInfo::default()
            .push_next(&mut external)
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format.vulkan())
            .extent(vk::Extent3D {
                width: size.0,
                height: size.1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: all handles belong to the matching device.
        // Every error before ownership moves to wgpu releases the image and memory.
        unsafe {
            let mut external_format = vk::PhysicalDeviceExternalImageFormatInfo::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let query = vk::PhysicalDeviceImageFormatInfo2::default()
                .push_next(&mut external_format)
                .format(info.format)
                .ty(info.image_type)
                .tiling(info.tiling)
                .usage(usage)
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
            let mut external_properties = vk::ExternalImageFormatProperties::default();
            let mut properties =
                vk::ImageFormatProperties2::default().push_next(&mut external_properties);
            device
                .instance
                .get_physical_device_image_format_properties2(
                    device.physical_device,
                    &query,
                    &mut properties,
                )
                .map_err(SetupError::vulkan("external image format"))?;
            let external_features =
                (external_properties.external_memory_properties).external_memory_features;
            if !external_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) {
                return Err(SetupError::Unavailable(
                    "OPAQUE_WIN32 image memory isn't exportable",
                ));
            }
            let image = d
                .create_image(&info, None)
                .map_err(SetupError::vulkan("vkCreateImage"))?;
            let requirements = d.get_image_memory_requirements(image);
            let types = device
                .instance
                .get_physical_device_memory_properties(device.physical_device);
            let request = Request {
                image,
                requirements,
                dedicated: !device.reuses_memory
                    || external_features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
                context,
            };
            let memory = (device.memory)
                .allocate(&request, &types, &device.instance, d, device.gpu.faults())
                .inspect_err(|_| d.destroy_image(image, None))?;
            if let Err(e) = d.bind_image_memory(image, memory.raw(), 0) {
                d.destroy_image(image, None);
                return Err(SetupError::Vulkan {
                    operation: "vkBindImageMemory",
                    source: e,
                });
            }
            let uses = if input {
                wgpu::TextureUses::COPY_SRC | wgpu::TextureUses::RESOURCE
            } else {
                wgpu::TextureUses::COPY_DST
            };
            let desc = wgpu::TextureDescriptor {
                label: Some("ffgl shared image"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: format.texture_format(),
                usage: if input {
                    wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING
                } else {
                    wgpu::TextureUsages::COPY_DST
                },
                view_formats: &[],
            };
            let hal = device.gpu.device.as_hal::<hal::api::Vulkan>().unwrap();
            let texture = hal.texture_from_raw(
                image,
                &hal::TextureDescriptor {
                    label: desc.label,
                    size: desc.size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: desc.dimension,
                    format: format.texture_format(),
                    usage: uses,
                    memory_flags: hal::MemoryFlags::empty(),
                    view_formats: vec![],
                },
                None,
                hal::vulkan::TextureMemory::External,
            );
            // Ownership of the image moves to wgpu. Its copy layout is set by the first
            // ownership transfer, before GL or wgpu touches a pixel, so wgpu starts from it.
            let copy_state = if input {
                wgpu::TextureUses::COPY_SRC
            } else {
                wgpu::TextureUses::COPY_DST
            };
            let texture = device
                .gpu
                .device
                .create_texture_from_hal::<hal::api::Vulkan>(texture, &desc, copy_state);
            Ok(Self {
                texture,
                image,
                format,
                gl_texture: 0,
                memory,
            })
        }
    }

    /// Imports the image into GL. On a failure nothing of it is left in GL.
    ///
    /// # Safety
    /// The host's context must be current and optional GL interop functions loaded.
    unsafe fn import_to_gl(&mut self, size: (u32, u32)) -> Result<(), gl::Error> {
        // SAFETY: the caller has the context current, and the handle stays open until deletion.
        unsafe {
            let imported = self.memory.import_to_gl().and_then(|gl_memory| {
                self.gl_texture = gl::gen_texture();
                gl::bind_2d(self.gl_texture);
                gl::glTexStorageMem2DEXT(
                    gl::TEXTURE_2D,
                    1,
                    self.format.gl(),
                    size.0 as i32,
                    size.1 as i32,
                    gl_memory,
                    0,
                );
                gl::nearest_2d(self.gl_texture);
                gl::bind_2d(0);
                gl::finish_shared();
                gl::check_error("bind shared texture")
            });
            if imported.is_err() {
                self.delete();
            }
            imported
        }
    }

    /// # Safety
    /// The GL context that imported the image must be current, with GPU work on it
    /// finished.
    unsafe fn delete(&self) {
        // SAFETY: the owning context is current; GPU accesses have finished.
        unsafe {
            gl::delete_texture(self.gl_texture);
            self.memory.delete_from_gl();
        }
    }
}

struct SharedSemaphore {
    raw: vk::Semaphore,
    gl: u32,
    device: ash::Device,
    handle: Option<OwnedHandle>,
}

impl SharedSemaphore {
    /// The Vulkan semaphore, on any thread. [`Self::import_to_gl`] finishes it.
    fn new(device: &SharedDevice) -> Result<Self, SetupError> {
        // SAFETY: the extension is supported and enabled on this device.
        unsafe {
            let mut properties = vk::ExternalSemaphoreProperties::default();
            device
                .instance
                .get_physical_device_external_semaphore_properties(
                    device.physical_device,
                    &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
                    &mut properties,
                );
            if !properties
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            {
                return Err(SetupError::Unavailable(
                    "OPAQUE_WIN32 semaphore isn't exportable",
                ));
            }
            let mut export = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let raw = device
                .raw
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut export),
                    None,
                )
                .map_err(SetupError::vulkan("vkCreateSemaphore"))?;
            let mut semaphore = Self {
                raw,
                gl: 0,
                device: device.raw.clone(),
                handle: None,
            };
            let export = khr::external_semaphore_win32::Device::new(&device.instance, &device.raw);
            let handle = export
                .get_semaphore_win32_handle(
                    &vk::SemaphoreGetWin32HandleInfoKHR::default()
                        .semaphore(raw)
                        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
                )
                .map_err(SetupError::vulkan("vkGetSemaphoreWin32HandleKHR"))?;
            semaphore.handle = Some(OwnedHandle::from_raw_handle(handle as *mut _));
            Ok(semaphore)
        }
    }

    /// Imports the semaphore into GL. On a failure nothing of it is left in GL.
    ///
    /// # Safety
    /// The host's GL context must be current.
    unsafe fn import_to_gl(&mut self) -> Result<(), gl::Error> {
        let handle = self.handle.as_ref().expect("made with its handle");
        // SAFETY: the caller has the context current. NT handles stay application-owned after GL
        // import and are closed by OwnedHandle.
        unsafe {
            gl::glGenSemaphoresEXT(1, &mut self.gl);
            gl::glImportSemaphoreWin32HandleEXT(
                self.gl,
                gl::HANDLE_TYPE_OPAQUE_WIN32_EXT,
                handle.as_raw_handle(),
            );
            let imported = gl::check_error("import Vulkan semaphore");
            if imported.is_err() {
                self.delete();
            }
            imported
        }
    }

    /// # Safety
    /// The GL context the semaphore was imported into must be current, with no GL work
    /// left that uses it.
    unsafe fn delete(&self) {
        // SAFETY: no GL work remains and the semaphore belongs to the current context.
        unsafe { gl::glDeleteSemaphoresEXT(1, &self.gl) };
    }
}

impl Drop for SharedSemaphore {
    fn drop(&mut self) {
        // SAFETY: the interop waits before deletion; the device outlives this object.
        unsafe { self.device.destroy_semaphore(self.raw, None) };
    }
}

/// One queue family ownership transfer of both shared images.
#[derive(Clone, Copy, PartialEq)]
enum OwnershipTransfer {
    /// The first release to GL. The images have no contents yet, so they start in UNDEFINED.
    FirstRelease,
    /// Vulkan takes the images from GL.
    Acquire,
    /// Vulkan gives the images to GL.
    Release,
}

/// What a setup makes without GL, which a reopen does off the render thread: the device, its images
/// and semaphores. Dropped unfinished on any thread, since nothing of it is in GL yet.
struct VulkanParts {
    size: (u32, u32),
    input: SharedImage,
    output: SharedImage,
    vulkan_finished: SharedSemaphore,
    gl_finished: SharedSemaphore,
    /// Last, to drop after what was made on it.
    device: Arc<SharedDevice>,
}

impl VulkanParts {
    fn new(
        device: Arc<SharedDevice>,
        size: (u32, u32),
        input_format: ImageFormat,
        context: Option<usize>,
    ) -> Result<Self, InteropError> {
        let limit = device.gpu.device.limits().max_texture_dimension_2d;
        if size.0 > limit || size.1 > limit {
            return Err(InteropError::Failed(format!(
                "shared frame exceeds the device's {limit}-pixel texture limit"
            )));
        }
        Ok(Self {
            size,
            input: SharedImage::new(&device, size, input_format, true, context)?,
            output: SharedImage::new(&device, size, ImageFormat::Rgba32Float, false, context)?,
            vulkan_finished: SharedSemaphore::new(&device)?,
            gl_finished: SharedSemaphore::new(&device)?,
            device,
        })
    }

    /// A first setup's Vulkan half, on the render thread.
    ///
    /// # Safety
    /// The host's GL context must be current.
    unsafe fn open_here(size: (u32, u32), input_format: ImageFormat) -> Result<Self, InteropError> {
        // SAFETY: the caller has the current context.
        let luid = unsafe { gl::shared_memory_luid() }
            .map_err(|e| InteropError::Unsupported(e.to_string()))?;
        let device =
            SharedDevice::open(luid).map_err(|e| InteropError::Unsupported(e.to_string()))?;
        Self::new(device, size, input_format, Some(gl::current_context()))
    }

    /// All of a reopen's work that can leave the render thread. A panic is a failed try.
    fn open_and_make(
        luid: [u8; 8],
        size: (u32, u32),
        input_format: ImageFormat,
    ) -> Result<Self, InteropError> {
        catch_unwind(|| {
            let device =
                SharedDevice::open(luid).map_err(|e| InteropError::Unsupported(e.to_string()))?;
            device.answers()?;
            Self::new(device, size, input_format, None)
        })
        .unwrap_or_else(|_| Err(InteropError::Failed("opening the device panicked".into())))
    }
}

/// A reopen's setup running off the render thread.
struct SetupOnThread {
    size: (u32, u32),
    started: Instant,
    answer: Receiver<Result<VulkanParts, InteropError>>,
}

impl SetupOnThread {
    fn start(
        luid: [u8; 8],
        size: (u32, u32),
        input_format: ImageFormat,
    ) -> Result<Self, InteropError> {
        let (send, answer) = channel();
        // Nobody may be waiting by the end, which drops what it made.
        let open = move || drop(send.send(VulkanParts::open_and_make(luid, size, input_format)));
        background::spawn("FFGL GPU open", open)
            .map_err(|e| InteropError::Failed(format!("no thread to open a device on: {e}")))?;
        Ok(Self {
            size,
            started: Instant::now(),
            answer,
        })
    }
}

/// The frames a CPU effect reads and draws into, each made when first asked for.
#[derive(Default)]
struct EffectFrames {
    /// The effect's copy of the input image, which it samples.
    input: OnceLock<Frame>,
    /// Compares the input image with `input` before [`Interop::take_input`] copies it over.
    input_compare: OnceLock<InputCompare>,
    /// Whether `input` holds the input of an earlier [`Interop::take_input`].
    input_taken: AtomicBool,
    output: OnceLock<Frame>,
    dropped_at: Option<Instant>,
}

impl EffectFrames {
    /// Drops the frames, so the next use makes them again, unless the last drop was less than
    /// [`FRAME_DROP_INTERVAL`] before `now`.
    fn drop_all(&mut self, now: Instant) {
        if (self.dropped_at).is_none_or(|at| now.duration_since(at) >= FRAME_DROP_INTERVAL) {
            *self = Self {
                dropped_at: Some(now),
                ..Self::default()
            };
        }
    }
}

/// The shared images and semaphores of one plugin instance at one frame size.
///
/// One API owns both images at a time, and `device_owns_images` says which. GL owns them
/// between frames, and only then may it draw into them or delete them.
/// [`Self::take_input`] hands them to the device and sets the flag. [`Self::present`] and
/// [`Self::return_images`] hand them back and clear it, and each first reads it to know
/// whether a handover to the device is still due. A frame that fails in between leaves the
/// flag set on an interop its slot then stops using.
pub struct Interop {
    size: (u32, u32),
    /// [`FRAME_GPU_WAIT`], or `VFX_FFGL_GPU_WAIT_MS` when set, which tests the hang path.
    frame_gpu_wait: Duration,
    input: SharedImage,
    output: SharedImage,
    /// Signalled by Vulkan when it releases the images, waited on by GL.
    vulkan_finished: SharedSemaphore,
    /// Signalled by GL when it releases the images, waited on by Vulkan.
    gl_finished: SharedSemaphore,
    input_framebuffer: gl::TextureFramebuffer,
    host_to_canvas: gl::Blit,
    canvas_to_host: gl::Blit,
    /// Set on an interop a reopen made, until [`Self::present`] has shown a frame the effect drew
    /// on the new device. The log line it leaves is how a test tells that the effect draws on the
    /// GPU again, and not only that the interop is back. The line also says whether that frame
    /// went in as a texture.
    first_present_after_reopen: AtomicBool,
    frames: EffectFrames,
    /// Whether the device owns both images. See the type's doc.
    device_owns_images: AtomicBool,
    /// Last, to drop after what was made on it.
    device: Arc<SharedDevice>,
}

impl Interop {
    /// The GL half of a setup: the imports, the framebuffer and shaders, and the first handoff.
    ///
    /// # Safety
    /// The host's GL context must be current.
    unsafe fn finish(parts: VulkanParts) -> Result<Self, InteropError> {
        let VulkanParts {
            size,
            device,
            mut input,
            mut output,
            mut vulkan_finished,
            mut gl_finished,
        } = parts;
        // SAFETY: the caller has the current context; each failed step cleans earlier GL objects.
        unsafe {
            input.import_to_gl(size)?;
            output.import_to_gl(size).inspect_err(|_| input.delete())?;
            let cleanup = || {
                input.delete();
                output.delete();
            };
            vulkan_finished.import_to_gl().inspect_err(|_| cleanup())?;
            gl_finished.import_to_gl().inspect_err(|_| {
                vulkan_finished.delete();
                cleanup();
            })?;
            let cleanup = || {
                gl_finished.delete();
                vulkan_finished.delete();
                cleanup();
            };
            let input_framebuffer =
                gl::TextureFramebuffer::new(input.gl_texture, gl::TEXTURE_2D, size)
                    .inspect_err(|_| cleanup())?;
            let host_to_canvas = gl::Blit::new(gl::TO_CANVAS).inspect_err(|_| {
                input_framebuffer.delete();
                cleanup();
            })?;
            let canvas_to_host = gl::Blit::new(float_transfer::FROM_CANVAS).inspect_err(|_| {
                host_to_canvas.delete();
                input_framebuffer.delete();
                cleanup();
            })?;
            let frame_gpu_wait = std::env::var("VFX_FFGL_GPU_WAIT_MS")
                .ok()
                .and_then(|ms| ms.parse().ok())
                .map_or(FRAME_GPU_WAIT, Duration::from_millis);
            let interop = Self {
                size,
                frame_gpu_wait,
                device,
                input,
                output,
                vulkan_finished,
                gl_finished,
                input_framebuffer,
                host_to_canvas,
                canvas_to_host,
                first_present_after_reopen: AtomicBool::new(false),
                frames: EffectFrames::default(),
                device_owns_images: AtomicBool::new(false),
            };
            let handoff = {
                let _queue = interop.lock_queue();
                let gpu = &interop.device.gpu;
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                interop.barrier(&mut encoder, OwnershipTransfer::FirstRelease);
                interop.signal_vulkan_finished();
                gpu.queue.submit([encoder.finish()]);
                interop.wait_for_gpu(SETUP_GPU_WAIT).and_then(|()| {
                    interop.gl_wait_for_vulkan();
                    gl::finish_shared();
                    gl::check_error("initial shared image handoff").map_err(InteropError::from)
                })
            };
            match handoff {
                Ok(()) => Ok(interop),
                Err(InteropError::Hung) => {
                    // Vulkan may still be using all of this, and no later frame will know of it.
                    std::mem::forget(interop);
                    Err(InteropError::Hung)
                }
                Err(e) => {
                    interop.delete_objects();
                    Err(e)
                }
            }
        }
    }

    /// The device both images are on.
    pub fn gpu(&self) -> &Gpu {
        &self.device.gpu
    }

    /// See [`supports_texture_input`]. Without it, only [`Self::output`] is used.
    pub fn supports_texture_input(&self) -> bool {
        self.device.texture_input
    }

    fn lock_queue(&self) -> MutexGuard<'_, ()> {
        self.device.lock_queue()
    }

    fn poll(&self, poll_type: wgpu::PollType) -> Result<wgpu::PollStatus, InteropError> {
        self.device.poll(poll_type)
    }

    /// Waits for everything submitted to the queue. A lost device can finish a wait without doing
    /// the work, so on an error GL mustn't wait on the semaphore it would have signalled.
    fn wait_for_gpu(&self, timeout: Duration) -> Result<(), InteropError> {
        self.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(timeout),
        })
        .map(|_| ())
    }

    /// Whether nothing submitted to the queue is still running. Doesn't wait.
    fn gpu_is_idle(&self) -> bool {
        matches!(
            self.poll(wgpu::PollType::Poll),
            Ok(wgpu::PollStatus::QueueEmpty) | Err(InteropError::Lost(_))
        )
    }

    fn extent(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.size.0,
            height: self.size.1,
            depth_or_array_layers: 1,
        }
    }

    /// The frame a CPU effect samples, which [`Self::take_input`] fills. In the input image's
    /// format, at this interop's size.
    pub fn input(&self) -> &Frame {
        self.frames.input.get_or_init(|| {
            let format = self.input.format.texture_format();
            Frame::new(&self.device.gpu, self.size.0, self.size.1, format)
        })
    }

    /// The frame a CPU effect draws its output into, which [`Self::present`] shows.
    pub fn output(&self) -> &Frame {
        self.frames
            .output
            .get_or_init(|| Frame::new(&self.device.gpu, self.size.0, self.size.1, FRAME_FORMAT))
    }

    /// Draws the host's texture into the input image, straight and top down.
    ///
    /// # Safety
    /// The host's context must be current and GL must own both images; `texture` is the host's
    /// input texture with this interop's image size and allocated size `hardware`.
    pub unsafe fn fill_input(&self, texture: u32, hardware: (u32, u32), host_fbo: u32) {
        let max_uv = [
            self.size.0 as f32 / hardware.0.max(1) as f32,
            self.size.1 as f32 / hardware.1.max(1) as f32,
        ];
        // SAFETY: the caller has the context current and supplies valid host objects.
        unsafe {
            gl::clear_errors();
            self.input_framebuffer.draw_into(host_fbo, || {
                self.host_to_canvas.draw(texture, gl::TEXTURE_2D, max_uv)
            });
        }
    }

    /// Hands both images to the device and copies the input image into [`Self::input`], after
    /// [`Self::fill_input`]. The device then owns the images until [`Self::present`] or
    /// [`Self::return_images`], so GL must not touch them in between.
    ///
    /// Returns whether the input differs from the last call's in any texel, or there was no
    /// last call. It waits for the device to know.
    ///
    /// # Safety
    /// The host's context must be current and GL must own both images.
    pub unsafe fn take_input(&self) -> Result<bool, InteropError> {
        let input = self.input();
        let compare = (self.frames.input_compare).get_or_init(|| {
            InputCompare::new(&self.device.gpu, &self.input.texture, &input.texture)
        });
        let _queue = self.lock_queue();
        let gpu = &self.device.gpu;
        // SAFETY: GL owns both images, the queue lock is held, and the context is current.
        unsafe { self.hand_images_to_vulkan() }?;
        self.device_owns_images.store(true, Ordering::Relaxed);
        let compared = self.frames.input_taken.swap(true, Ordering::Relaxed);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if compared {
            compare.record(&mut encoder);
        }
        encoder.copy_texture_to_texture(
            self.input.texture.as_image_copy(),
            input.texture.as_image_copy(),
            self.extent(),
        );
        let submitted = gpu.queue.submit([encoder.finish()]);
        if !compared {
            return Ok(true);
        }
        compare.map();
        // Work another thread submits after this, such as a face detection, isn't waited for.
        let waited = self
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(self.frame_gpu_wait),
            })
            .map(|_| ());
        let changed = compare.changed();
        waited?;
        changed.ok_or_else(|| InteropError::Failed("the input compare wasn't mapped".into()))
    }

    /// Gives the images back to GL without showing a frame, after a [`Self::take_input`] whose
    /// render failed. Does nothing while GL owns them.
    ///
    /// # Safety
    /// The host's context must be current.
    pub unsafe fn return_images(&self) -> Result<(), InteropError> {
        if !self.device_owns_images.load(Ordering::Relaxed) {
            return Ok(());
        }
        let _queue = self.lock_queue();
        // An error the failed render's own GL calls left is not the handover's.
        // SAFETY: the context is current.
        unsafe { gl::clear_errors() };
        // SAFETY: the device owns both images, the queue lock is held, and the context is
        // current.
        unsafe { self.hand_images_to_gl() }?;
        // SAFETY: the context is current.
        Ok(unsafe { gl::check_error("Vulkan to GL handoff") }?)
    }

    /// Shows [`Self::output`], which a CPU effect drew on this device, in the host's framebuffer:
    /// copied into the output image, which GL draws premultiplied and flipped, with no trip
    /// through RAM. The effect's draw is ahead of the copy on the same queue.
    ///
    /// # Safety
    /// The host's context must be current, with its framebuffer bound.
    pub unsafe fn present(&self) -> Result<(), InteropError> {
        let frame = self.output();
        let _queue = self.lock_queue();
        let gpu = &self.device.gpu;
        // SAFETY: the context is current.
        unsafe { gl::clear_errors() };
        let input_was_texture = self.device_owns_images.load(Ordering::Relaxed);
        if !input_was_texture {
            // SAFETY: GL owns both images, the queue lock is held, and the context is current.
            unsafe { self.hand_images_to_vulkan() }?;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(
            frame.texture.as_image_copy(),
            self.output.texture.as_image_copy(),
            self.extent(),
        );
        gpu.queue.submit([encoder.finish()]);
        // SAFETY: the copy is submitted, and the caller has the context current.
        unsafe { self.draw_output_to_host() }?;
        if self
            .first_present_after_reopen
            .swap(false, Ordering::Relaxed)
        {
            LOG.note(match input_was_texture {
                true => {
                    "a CPU effect's frame drawn on a new device reached the host, from a \
                     texture input"
                }
                false => "a CPU effect's frame drawn on a new device reached the host",
            });
        }
        Ok(())
    }

    /// Renders a GPU effect from the host's texture into its bound framebuffer.
    ///
    /// # Safety
    /// The host's context must be current; texture and framebuffer are host-owned.
    pub unsafe fn render(
        &self,
        values: &ParamValues,
        ctx: Context,
        texture: u32,
        hardware: (u32, u32),
        host_fbo: u32,
    ) -> Result<(), InteropError> {
        let _queue = self.lock_queue();
        let gpu = &self.device.gpu;
        let (w, h) = self.size;
        // SAFETY: GL owns both images, the caller supplies valid host objects, and the queue lock
        // is held.
        unsafe {
            self.fill_input(texture, hardware, host_fbo);
            self.hand_images_to_vulkan()?;
        }
        let spec = Spec {
            values,
            ctx,
            width: w,
            height: h,
            has_layer: false,
        };
        let rendered = pipeline::checked(gpu, || {
            let mut lease = Lease::new(gpu, self.device.raw.handle().as_raw() as usize, &spec);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_texture(
                self.input.texture.as_image_copy(),
                lease.input().texture.as_image_copy(),
                self.extent(),
            );
            gpu.queue.submit([encoder.finish()]);
            lease.render(gpu);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_texture(
                lease.output().texture.as_image_copy(),
                self.output.texture.as_image_copy(),
                self.extent(),
            );
            gpu.queue.submit([encoder.finish()]);
            lease
        });
        // Also after an error, because GL needs both images back.
        // SAFETY: the copies are submitted, and the caller has the context current.
        unsafe { self.draw_output_to_host() }?;
        rendered
            .map_err(|e| InteropError::Failed(e.to_string()))?
            .keep();
        Ok(())
    }

    /// GL releases both images and signals `gl_finished`; the queue waits for that and acquires
    /// them. Vulkan work submitted after this may use the images.
    ///
    /// # Safety
    /// The host's context must be current, GL must own both images, and the queue lock must be
    /// held until the wait's submission, which this makes.
    unsafe fn hand_images_to_vulkan(&self) -> Result<(), gl::Error> {
        let gpu = &self.device.gpu;
        // SAFETY: GL owns both images until it signals.
        unsafe {
            let textures = [self.input.gl_texture, self.output.gl_texture];
            gl::glSignalSemaphoreEXT(
                self.gl_finished.gl,
                0,
                std::ptr::null(),
                2,
                textures.as_ptr(),
                GL_TRANSFER_LAYOUTS.as_ptr(),
            );
            gl::finish_shared();
            gl::check_error("GL to Vulkan handoff")?;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        // SAFETY: GL released both images and signalled gl_finished; the caller holds the lock.
        unsafe {
            gpu.queue
                .as_hal::<hal::api::Vulkan>()
                .unwrap()
                .add_wait_semaphore(
                    self.gl_finished.raw,
                    None,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                );
            self.barrier(&mut encoder, OwnershipTransfer::Acquire);
        }
        gpu.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Vulkan releases both images and finishes, and GL takes them.
    ///
    /// # Safety
    /// The host's context must be current, Vulkan must own both images with its work on them
    /// submitted, and the queue lock must be held.
    unsafe fn hand_images_to_gl(&self) -> Result<(), InteropError> {
        let gpu = &self.device.gpu;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        // SAFETY: the caller's copies are ahead of this release, and the caller holds the lock.
        unsafe {
            self.barrier(&mut encoder, OwnershipTransfer::Release);
            self.signal_vulkan_finished();
        }
        gpu.queue.submit([encoder.finish()]);
        self.wait_for_gpu(self.frame_gpu_wait)?;
        // SAFETY: Vulkan finished writing and released the images before GL reads them.
        unsafe { self.gl_wait_for_vulkan() };
        self.device_owns_images.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// Hands the images to GL ([`Self::hand_images_to_gl`]) and draws the output image into the
    /// host's bound framebuffer, premultiplied and flipped.
    ///
    /// # Safety
    /// As for [`Self::hand_images_to_gl`].
    unsafe fn draw_output_to_host(&self) -> Result<(), InteropError> {
        // SAFETY: the caller has the context current, holds the queue lock, and the device
        // owns both images with its work on them submitted.
        unsafe {
            self.hand_images_to_gl()?;
            self.canvas_to_host
                .draw(self.output.gl_texture, gl::TEXTURE_2D, [1.0, 1.0]);
            Ok(gl::check_error("Vulkan to GL handoff")?)
        }
    }

    /// Records the queue family ownership transfer of both images. The layouts stay at the fixed
    /// COPY_SRC and COPY_DST states wgpu tracks for them, after the first transfer sets them.
    ///
    /// # Safety
    /// The queue lock must be held until the encoder has been submitted.
    unsafe fn barrier(&self, encoder: &mut wgpu::CommandEncoder, transfer: OwnershipTransfer) {
        let first = transfer == OwnershipTransfer::FirstRelease;
        let acquire = transfer == OwnershipTransfer::Acquire;
        let (src_family, dst_family) = if acquire {
            (vk::QUEUE_FAMILY_EXTERNAL, self.device.queue_family)
        } else {
            (self.device.queue_family, vk::QUEUE_FAMILY_EXTERNAL)
        };
        let barriers = [
            (
                self.input.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
            ),
            (
                self.output.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
        ]
        .map(|(image, layout, access)| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(if first {
                    vk::ImageLayout::UNDEFINED
                } else {
                    layout
                })
                .new_layout(layout)
                .src_queue_family_index(src_family)
                .dst_queue_family_index(dst_family)
                .src_access_mask(if acquire || first {
                    vk::AccessFlags::empty()
                } else {
                    access
                })
                .dst_access_mask(if acquire {
                    access
                } else {
                    vk::AccessFlags::empty()
                })
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                )
        });
        let src_stage = if acquire || first {
            vk::PipelineStageFlags::TOP_OF_PIPE
        } else {
            vk::PipelineStageFlags::TRANSFER
        };
        let dst_stage = if acquire {
            vk::PipelineStageFlags::TRANSFER
        } else {
            vk::PipelineStageFlags::BOTTOM_OF_PIPE
        };
        // SAFETY: valid images on this device, recorded on this encoder's open command buffer.
        unsafe {
            encoder.as_hal_mut::<hal::api::Vulkan, _, _>(|hal| {
                self.device.raw.cmd_pipeline_barrier(
                    hal.unwrap().raw_handle(),
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            });
        }
    }

    /// Adds the signal of `vulkan_finished` to the next submission.
    ///
    /// # Safety
    /// The queue lock must be held until that submission.
    unsafe fn signal_vulkan_finished(&self) {
        // SAFETY: no other instance submits while this device's queue lock is held.
        unsafe {
            self.device
                .gpu
                .queue
                .as_hal::<hal::api::Vulkan>()
                .unwrap()
                .add_signal_semaphore(self.vulkan_finished.raw, None)
        };
    }

    /// # Safety
    /// The host's GL context must be current, and Vulkan must have released both images
    /// and submitted the signal.
    unsafe fn gl_wait_for_vulkan(&self) {
        let textures = [self.input.gl_texture, self.output.gl_texture];
        // SAFETY: Vulkan released both images and signalled vulkan_finished in these layouts.
        unsafe {
            gl::glWaitSemaphoreEXT(
                self.vulkan_finished.gl,
                0,
                std::ptr::null(),
                2,
                textures.as_ptr(),
                GL_TRANSFER_LAYOUTS.as_ptr(),
            )
        };
    }

    /// # Safety
    /// The host's GL context that created these objects must be current.
    unsafe fn delete_objects(&self) {
        // SAFETY: the owning context is current; finish before destroying imported objects.
        unsafe {
            gl::finish_shared();
            self.input_framebuffer.delete();
            self.host_to_canvas.delete();
            self.canvas_to_host.delete();
            self.input.delete();
            self.output.delete();
            self.gl_finished.delete();
            self.vulkan_finished.delete();
        }
    }

    /// Deletes the interop, or leaks it if the GPU is still using it: a leak ends with the process,
    /// and a wait here would freeze the host. A lost device is using nothing.
    ///
    /// # Safety
    /// The context that made the interop must be current.
    unsafe fn delete(self) {
        let waited = {
            let _queue = self.lock_queue();
            self.wait_for_gpu(SETUP_GPU_WAIT)
        };
        if matches!(waited, Ok(()) | Err(InteropError::Lost(_))) {
            // SAFETY: the caller has the context current and Vulkan has finished or is lost.
            unsafe { self.delete_objects() };
        } else {
            LOG.note("warning: leaking shared images the GPU never finished with");
            std::mem::forget(self);
        }
    }
}

/// One instance's way to the interop: what it has, and whether and when it may try for one.
pub struct InteropSlot {
    /// The format of every interop's input image.
    input_format: ImageFormat,
    current: Option<Interop>,
    /// An interop the GPU hasn't finished with, deleted once it has.
    hung: Option<Interop>,
    /// `VFX_FFGL_PATH=ram`, a machine that can't share frames, or a render that failed.
    disabled: bool,
    no_setup_before: Option<Instant>,
    /// What the device of this slot's latest interop has reported. Instances on another GL device
    /// have a device of their own, whose loss says nothing about this one.
    device_faults: Option<DeviceFaults>,
    /// From a device's first loss on: when to try for a new one.
    backoff: Option<ReopenBackoff>,
    /// From a loss until an interop is set up again. Any failure to set up meanwhile but a hang is
    /// retried on the backoff, since a reset can hide an adapter for seconds, and the work stays off
    /// the render thread.
    reopening: bool,
    /// The setup of a reopen, while it's on its thread.
    setup_on_thread: Option<SetupOnThread>,
    /// When the latest interop was set up.
    set_up_at: Option<Instant>,
    /// See [`Self::inject_loss`].
    calls_until_forced_loss: Option<u32>,
    /// See [`Self::inject_loss_before_present`].
    presents_until_forced_loss: Option<u32>,
    /// See [`Self::hang_due`].
    presents_until_forced_hang: Option<u32>,
}

impl InteropSlot {
    pub fn new(disabled: bool, input_format: ImageFormat) -> Self {
        Self {
            input_format,
            current: None,
            hung: None,
            disabled,
            no_setup_before: None,
            device_faults: None,
            backoff: None,
            reopening: false,
            setup_on_thread: None,
            set_up_at: None,
            calls_until_forced_loss: None,
            presents_until_forced_loss: None,
            presents_until_forced_hang: None,
        }
    }

    pub fn current(&self) -> Option<&Interop> {
        self.current.as_ref()
    }

    /// Has the interop make the frames for a CPU effect again, after a render that failed with a GPU
    /// error. The GPU may have refused one of them, and a refused texture stays unusable.
    pub fn drop_effect_frames(&mut self) {
        if let Some(interop) = &mut self.current {
            interop.frames.drop_all(Instant::now());
        }
    }

    /// The interop at `size`, set up if the instance has none and may try.
    ///
    /// # Safety
    /// The host's GL context must be current.
    pub unsafe fn ready(&mut self, size: (u32, u32)) -> Option<&Interop> {
        self.inject_loss();
        self.check_device();
        if let Some(interop) = &self.current {
            interop.device.memory.free_abandoned();
        }
        if let Some(hung) = self.hung.take() {
            if hung.gpu_is_idle() {
                // SAFETY: the context is current and the GPU has finished.
                unsafe { hung.delete_objects() };
            } else {
                self.hung = Some(hung);
            }
        }
        if self.disabled {
            // SAFETY: the context is current.
            unsafe { self.release() };
        } else if self.current.as_ref().is_some_and(|i| i.size != size) {
            // SAFETY: the context is current.
            unsafe { self.leave_size() };
        }
        let may_try = !self.disabled
            && self.hung.is_none()
            && self
                .no_setup_before
                .is_none_or(|time| Instant::now() >= time);
        if self.current.is_none() && may_try {
            // SAFETY: the context is current.
            unsafe { self.set_up(size) };
        }
        self.current.as_ref()
    }

    /// Sets up in this call where that's short or can't be helped, which is a working device or
    /// the process's first open. A device that was lost is left to a thread, and frames go through
    /// RAM until it answers: a driver coming back from a reset can take seconds, on the host's
    /// render thread and once for each instance otherwise.
    ///
    /// # Safety
    /// The host's GL context must be current.
    unsafe fn set_up(&mut self, size: (u32, u32)) {
        if let Some(setup) = &self.setup_on_thread {
            let answer = match setup.answer.try_recv() {
                Err(TryRecvError::Empty) => return,
                Ok(answer) => answer,
                Err(TryRecvError::Disconnected) => {
                    Err(InteropError::Failed("opening the device panicked".into()))
                }
            };
            let (asked_for, started) = (setup.size, setup.started);
            self.setup_on_thread = None;
            match answer {
                // SAFETY: the caller has the context current.
                Ok(parts) if asked_for == size => unsafe {
                    self.finish_setup(parts, Some(started))
                },
                // The host changed size meanwhile. The device is there now, so this one is quick.
                // SAFETY: the caller has the context current.
                Ok(_) => unsafe { self.start_setup_on_thread(size) },
                Err(e) => self.record_setup_error(e),
            }
            return;
        }
        // SAFETY: the caller has the context current.
        let device = unsafe { gl::shared_memory_luid() }.map(SharedDevice::state);
        if self.reopening || matches!(device, Ok(DeviceState::Lost)) {
            self.reopening = true;
            // SAFETY: the caller has the context current.
            unsafe { self.start_setup_on_thread(size) };
            return;
        }
        let input_format = self.input_format;
        // A setup that panics on a lost device would otherwise fail every frame from here on.
        // SAFETY: the context is current.
        match catch_unwind(|| unsafe { VulkanParts::open_here(size, input_format) }) {
            // SAFETY: the caller has the context current.
            Ok(Ok(parts)) => unsafe { self.finish_setup(parts, None) },
            Ok(Err(e)) => self.record_setup_error(e),
            Err(_) => self.record_setup_error(InteropError::Failed("setup panicked".into())),
        }
    }

    /// # Safety
    /// The host's GL context must be current.
    unsafe fn start_setup_on_thread(&mut self, size: (u32, u32)) {
        // SAFETY: the caller has the context current.
        let started = unsafe { gl::shared_memory_luid() }
            .map_err(|e| InteropError::Unsupported(e.to_string()))
            .and_then(|luid| SetupOnThread::start(luid, size, self.input_format));
        match started {
            Ok(setup) => self.setup_on_thread = Some(setup),
            Err(e) => self.record_setup_error(e),
        }
    }

    /// The part of a setup that needs GL, for a first setup and a reopen alike. It stays on the
    /// render thread, since the imports, the shaders and the first handoff are all on the host's
    /// context. `reopen_asked_at` is when a reopen's thread was started.
    ///
    /// # Safety
    /// The host's GL context must be current.
    unsafe fn finish_setup(&mut self, parts: VulkanParts, reopen_asked_at: Option<Instant>) {
        let on_thread = reopen_asked_at.map(|at| at.elapsed());
        let started = Instant::now();
        let faults = parts.device.gpu.faults();
        // SAFETY: the caller has the context current.
        let finished = catch_unwind(AssertUnwindSafe(|| unsafe { Interop::finish(parts) }))
            .unwrap_or_else(|_| Err(InteropError::Failed("setup panicked".into())));
        if let (Ok(_), Some(on_thread)) = (&finished, on_thread) {
            LOG.note(&format!(
                "shared frames back on a new device: {} ms on a thread, {} ms on the render thread",
                on_thread.as_millis(),
                started.elapsed().as_millis(),
            ));
        }
        self.take_setup(finished, faults);
    }

    /// Where every setup that reached a device ends. A handoff that hung turns the slot off like
    /// any hung setup, and the slot keeps the device's record, since the loss of that device is
    /// what lets it try again.
    fn take_setup(&mut self, finished: Result<Interop, InteropError>, faults: DeviceFaults) {
        match finished {
            Ok(interop) => {
                if self.reopening {
                    interop
                        .first_present_after_reopen
                        .store(true, Ordering::Relaxed);
                }
                self.reopening = false;
                self.use_interop(interop);
            }
            Err(error) => {
                if matches!(error, InteropError::Hung) {
                    self.device_faults = Some(faults);
                }
                self.record_setup_error(error);
            }
        }
    }

    fn use_interop(&mut self, interop: Interop) {
        self.device_faults = Some(interop.gpu().faults());
        self.set_up_at = Some(Instant::now());
        let count = |name| std::env::var(name).ok()?.parse().ok();
        self.calls_until_forced_loss = count("VFX_FFGL_LOSE_DEVICE_AFTER");
        self.presents_until_forced_loss = count("VFX_FFGL_LOSE_DEVICE_IN_PRESENT");
        self.presents_until_forced_hang = count("VFX_FFGL_HANG_IN_PRESENT");
        self.current = Some(interop);
    }

    /// Counts one present down and returns whether it is the one `VFX_FFGL_HANG_IN_PRESENT`,
    /// read at setup, names. Only tests set that variable. The caller then records
    /// [`InteropError::Hung`] in place of presenting, as it would if the GPU hadn't finished in
    /// time, so frames go through RAM while the device stays up.
    pub fn hang_due(&mut self) -> bool {
        let Some(presents) = &mut self.presents_until_forced_hang else {
            return false;
        };
        *presents = presents.saturating_sub(1);
        if *presents == 0 {
            self.presents_until_forced_hang = None;
        }
        self.presents_until_forced_hang.is_none()
    }

    /// Destroys the interop's device when `VFX_FFGL_LOSE_DEVICE_AFTER`, read at setup, has counted
    /// down. A test of the way back; a driver's loss takes another way through wgpu.
    fn inject_loss(&mut self) {
        let Some(calls) = &mut self.calls_until_forced_loss else {
            return;
        };
        *calls = calls.saturating_sub(1);
        if *calls == 0 {
            self.calls_until_forced_loss = None;
            if let Some(interop) = &self.current {
                let device = &interop.device.gpu.device;
                device.destroy();
                let _ = vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely());
            }
        }
    }

    /// Destroys the interop's device when `VFX_FFGL_LOSE_DEVICE_IN_PRESENT`, read at setup, has
    /// counted down, so that [`Interop::present`] is what finds the loss: nothing polls here, and
    /// it fails before Vulkan has reported it.
    pub fn inject_loss_before_present(&mut self) {
        let Some(presents) = &mut self.presents_until_forced_loss else {
            return;
        };
        *presents = presents.saturating_sub(1);
        if *presents == 0 {
            self.presents_until_forced_loss = None;
            if let Some(interop) = &self.current {
                interop.device.gpu.device.destroy();
            }
        }
    }

    /// Goes through RAM while this slot's device is lost, and sets up on a new one on the backoff.
    fn check_device(&mut self) {
        if let Some(reason) = self.device_faults.as_ref().and_then(DeviceFaults::lost) {
            LOG.note(&format!("warning: GPU device lost, using RAM: {reason}"));
            self.leave_lost_device();
        }
    }

    /// Frees the interop for one at another size, which the host's context may have moved to
    /// another device for, so the loss of this one no longer says anything about this slot. A slot
    /// `disabled` keeps its record: the loss of that device is what lets it try again.
    ///
    /// # Safety
    /// The context that made the interop must be current.
    unsafe fn leave_size(&mut self) {
        // SAFETY: the caller has the context current.
        unsafe { self.release() };
        self.device_faults = None;
    }

    /// `ready` deletes the images, which needs the context, and a lost device counts as idle. A slot
    /// disabled by a failure tries again, since the images that failure left are going too.
    fn leave_lost_device(&mut self) {
        self.device_faults = None;
        self.disabled = false;
        // The render that could put a lease back has ended, and the last slot on the device to come
        // through here leaves nothing of it in the pool for a later device at the same address.
        if let Some(interop) = self.current.as_ref().or(self.hung.as_ref()) {
            pipeline::forget_device(interop.device.raw.handle().as_raw() as usize);
        }
        if self.hung.is_none() {
            self.hung = self.current.take();
        }
        self.retry_on_backoff();
    }

    fn retry_on_backoff(&mut self) {
        self.reopening = true;
        let backoff = self.backoff.get_or_insert_default();
        if let Some(set_up_at) = self.set_up_at.take() {
            backoff.lost(set_up_at.elapsed());
        }
        self.no_setup_before = Some(Instant::now() + backoff.next_delay());
    }

    fn record_setup_error(&mut self, error: InteropError) {
        LOG.note(&format!(
            "warning: zero-copy path unavailable, using RAM: {error}"
        ));
        match error {
            // A setup that hung has leaked its images, so another try could leak more.
            InteropError::Hung => self.disabled = true,
            InteropError::Lost(_) => self.retry_on_backoff(),
            _ if self.reopening => self.retry_on_backoff(),
            InteropError::Unsupported(_) => self.disabled = true,
            InteropError::Failed(_) => {
                self.no_setup_before = Some(Instant::now() + RETRY_AFTER);
            }
        }
    }

    /// Takes a failed frame's error: frames go through RAM, for now after a hang or a lost device,
    /// and for good after a failure, whose images may be left in any state.
    pub fn record_render_error(&mut self, error: InteropError) {
        LOG.note(&format!(
            "warning: shared GPU render failed, using RAM: {error}"
        ));
        // A reset can reach GL or panic a render before Vulkan has said so, and only a poll asks.
        if let Some(interop) = &self.current {
            let _ = interop.poll(wgpu::PollType::Poll);
        }
        let device_lost = (self.device_faults.as_ref()).is_some_and(|f| f.lost().is_some());
        match error {
            InteropError::Lost(_) => self.leave_lost_device(),
            _ if device_lost => self.leave_lost_device(),
            InteropError::Hung => {
                self.hung = self.current.take();
                self.no_setup_before = Some(Instant::now() + RETRY_AFTER);
            }
            InteropError::Unsupported(_) | InteropError::Failed(_) => {
                self.disabled = true;
            }
        }
    }

    /// Frees the current interop.
    ///
    /// # Safety
    /// The context that made the interop must be current.
    pub unsafe fn release(&mut self) {
        if let Some(interop) = self.current.take() {
            // SAFETY: the caller has the context current.
            unsafe { interop.delete() };
        }
    }

    /// Frees everything, for an instance's end, without waiting on a GPU already known to hang.
    ///
    /// # Safety
    /// The context that made the interop must be current.
    pub unsafe fn delete(&mut self) {
        self.setup_on_thread = None;
        // SAFETY: the caller has the context current.
        unsafe { self.release() };
        if let Some(hung) = self.hung.take() {
            if hung.gpu_is_idle() {
                // SAFETY: the caller has the context current and the GPU has finished.
                unsafe { hung.delete_objects() };
            } else {
                LOG.note("warning: leaking shared images the GPU never finished with");
                std::mem::forget(hung);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot with an interop on `gpu`. An interop needs a GL context, so this has its record only.
    fn slot_on(gpu: &Gpu) -> InteropSlot {
        let mut slot = InteropSlot::new(false, ImageFormat::Rgba32Float);
        slot.device_faults = Some(gpu.faults());
        slot
    }

    fn lose(gpu: &Gpu) {
        gpu.device.destroy();
        let _ = vfx_core::poll_device(&gpu.device, wgpu::PollType::Poll);
        assert!(gpu.faults().lost().is_some(), "the loss wasn't reported");
    }

    fn two_devices() -> (Gpu, Gpu) {
        let open = || {
            vfx_core::device::open(&vfx_core::device::DeviceRequest::from_env())
                .expect("a GPU adapter")
        };
        (open(), open())
    }

    /// Whether the slot is waiting to set up on a new device.
    fn waiting_for_new_device(slot: &InteropSlot) -> bool {
        slot.no_setup_before.is_some() && slot.backoff.is_some() && !slot.disabled
    }

    /// An error on every render drops the frames once a second, not once a render.
    #[test]
    fn effect_frame_drops_pause() {
        let (gpu, _) = two_devices();
        let mut frames = EffectFrames::default();
        let start = Instant::now();
        let mut dropped_after = |ms| {
            (frames.output).get_or_init(|| Frame::new(&gpu, 8, 8, FRAME_FORMAT));
            frames.drop_all(start + Duration::from_millis(ms));
            frames.output.get().is_none()
        };
        assert_eq!(
            [0, 500, 999, 1000, 1500].map(&mut dropped_after),
            [true, false, false, true, false]
        );
    }

    /// Effects that share a device: one being lost leaves the other's slot alone, whichever was
    /// shared last.
    #[test]
    fn shared_device_loss_spares_other_slots() {
        let _sharing = SHARING.lock().unwrap_or_else(|e| e.into_inner());
        for lose_the_last_shared in [true, false] {
            let (a, b) = two_devices();
            a.share();
            b.share();
            let (lost, healthy) = if lose_the_last_shared { (b, a) } else { (a, b) };
            let (mut on_lost, mut on_healthy) = (slot_on(&lost), slot_on(&healthy));
            lose(&lost);
            on_lost.check_device();
            on_healthy.check_device();
            assert!(
                on_healthy.no_setup_before.is_none(),
                "a healthy device's slot left it"
            );
            assert!(
                waiting_for_new_device(&on_lost),
                "the lost device's slot stayed"
            );
        }
    }

    /// A failure before the loss is known turns the slot off, and the loss turns it on again.
    #[test]
    fn loss_clears_earlier_render_failure() {
        let (a, _b) = two_devices();
        a.watch_faults();
        let mut slot = slot_on(&a);
        slot.record_render_error(InteropError::Failed("GL to Vulkan handoff".into()));
        assert!(slot.disabled);
        lose(&a);
        slot.check_device();
        assert!(waiting_for_new_device(&slot), "stayed off after the loss");
    }

    /// A handoff that hung turns the slot off until its device is lost, in an instance's first
    /// setup as in a reopen.
    #[test]
    fn loss_clears_hung_setup() {
        for reopen in [false, true] {
            let (a, _b) = two_devices();
            a.watch_faults();
            let mut slot = InteropSlot::new(false, ImageFormat::Rgba32Float);
            if reopen {
                slot.retry_on_backoff();
            }
            slot.take_setup(Err(InteropError::Hung), a.faults());
            assert!(slot.disabled, "reopen {reopen}: tried again after a hang");
            slot.check_device();
            assert!(
                slot.disabled,
                "reopen {reopen}: tried again on a device that's still there"
            );
            lose(&a);
            slot.check_device();
            assert!(
                waiting_for_new_device(&slot),
                "reopen {reopen}: stayed off after the loss"
            );
        }
    }

    /// One test at a time shares a device, since [`Gpu::share`] holds one for the whole process.
    static SHARING: Mutex<()> = Mutex::new(());

    /// A shared device on the first adapter that shares memory with OpenGL, shared with CPU
    /// effects and then lost.
    fn lost_shared_device() -> Arc<SharedDevice> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let first = adapters
            .iter()
            .filter_map(vfx_core::device::luid)
            .find_map(|luid| SharedDevice::open(luid).ok())
            .expect("an adapter with shared memory");
        first.gpu.share();
        lose(&first.gpu);
        assert!(matches!(SharedDevice::state(first.luid), DeviceState::Lost));
        first
    }

    #[test]
    #[ignore = "needs a Vulkan adapter that shares memory with OpenGL"]
    fn open_with_failure_keeps_device_lost() {
        let _sharing = SHARING.lock().unwrap_or_else(|e| e.into_inner());
        let first = lost_shared_device();
        let luid = first.luid;
        let failed = SharedDevice::open_with(luid, || {
            Err(SetupError::Unavailable("the adapter is hidden"))
        });
        assert!(failed.is_err());
        assert!(
            matches!(SharedDevice::state(luid), DeviceState::Lost),
            "a failed try forgot the device"
        );
        assert!(Gpu::shared_faults().lost().is_some());
    }

    /// A new open after a loss replaces the device; a CPU effect stays on the lost one.
    #[test]
    #[ignore = "needs a Vulkan adapter that shares memory with OpenGL"]
    fn open_after_loss_leaves_cpu_effect_on_lost_device() {
        let _sharing = SHARING.lock().unwrap_or_else(|e| e.into_inner());
        let first = lost_shared_device();
        let luid = first.luid;
        let second = SharedDevice::open(luid).expect("a new device");
        assert!(
            matches!(SharedDevice::state(luid), DeviceState::Working(d) if Arc::ptr_eq(&d, &second))
        );
        assert!(
            second.gpu.faults().same_device(&Gpu::shared_faults()),
            "the CPU effect stays on the lost device"
        );
    }

    /// A slot that left a device for another size isn't sent looking for a new one by its loss.
    #[test]
    fn leave_size_ignores_later_loss() {
        let (a, _b) = two_devices();
        a.watch_faults();
        let mut slot = slot_on(&a);
        // SAFETY: the slot has no interop, so nothing touches GL.
        unsafe { slot.leave_size() };
        lose(&a);
        slot.check_device();
        assert!(slot.no_setup_before.is_none());
    }

    /// GPU effects share nothing, so only the slot's own record can tell of a loss.
    #[test]
    fn unshared_device_loss_stops_slot() {
        let (a, b) = two_devices();
        a.watch_faults();
        b.watch_faults();
        let (mut on_a, mut on_b) = (slot_on(&a), slot_on(&b));
        lose(&a);
        on_a.check_device();
        on_b.check_device();
        assert!(
            waiting_for_new_device(&on_a),
            "the lost device's slot stayed"
        );
        assert!(
            on_b.no_setup_before.is_none(),
            "a healthy device's slot left it"
        );
    }

    #[test]
    fn texture_input_requires_nvidia() {
        use hal::auxil::db::{amd, intel, nvidia};
        assert!(supports_texture_input(nvidia::VENDOR));
        assert!(!supports_texture_input(amd::VENDOR));
        assert!(!supports_texture_input(intel::VENDOR));
    }

    #[test]
    fn record_setup_error_disables_before_loss() {
        let mut fresh = InteropSlot::new(false, ImageFormat::Rgba32Float);
        fresh.record_setup_error(InteropError::Unsupported("no adapter".into()));
        assert!(fresh.disabled);
    }

    #[test]
    fn record_setup_error_retries_after_loss() {
        let mut after_loss = InteropSlot::new(false, ImageFormat::Rgba32Float);
        after_loss.retry_on_backoff();
        let first = after_loss.no_setup_before.expect("a time to try");
        after_loss.record_setup_error(InteropError::Unsupported("no adapter".into()));
        assert!(!after_loss.disabled);
        assert!(after_loss.no_setup_before.expect("a time to try") > first);
    }
}
