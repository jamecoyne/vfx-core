//! D3D11 devices beside the preview's own, and textures shared with it by NT handle.

use std::time::{Duration, Instant};

use vfx_core::Gpu;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_FLAG, D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
    D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Query, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIAdapter1,
    IDXGIFactory1, IDXGIResource1,
};
use windows::Win32::System::Threading::{
    OpenMutexW, OpenSemaphoreW, SEMAPHORE_MODIFY_STATE, SYNCHRONIZATION_SYNCHRONIZE,
};
use windows::core::{HSTRING, Interface};

/// The PCI vendor and device ids of the preview's adapter, which DXGI reports too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterId {
    pub vendor: u32,
    pub device: u32,
}

impl AdapterId {
    pub fn of(info: &wgpu::AdapterInfo) -> Self {
        Self {
            vendor: info.vendor,
            device: info.device,
        }
    }
}

/// Why a D3D11 device's work, or sharing its textures, failed.
#[derive(Debug, thiserror::Error)]
pub enum D3d11Error {
    #[error("Vulkan didn't take the shared texture: {0}")]
    VulkanImport(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("D3D12 didn't open the shared texture: {0}")]
    Dx12Open(#[source] windows::core::Error),
    #[error("D3D12 opened no texture")]
    Dx12NoTexture,
    #[error("the preview's GPU backend can't import a shared texture")]
    ImportUnsupported,
    #[error("no Direct3D 11 device: {0}")]
    CreateDevice(#[source] windows::core::Error),
    #[error("no Direct3D 11 device")]
    NoDevice,
    #[error("no Direct3D 11 context")]
    NoContext,
    #[error("an adapter with no description")]
    NoAdapterDescription,
    #[error("couldn't make a texture: {0}")]
    CreateTexture(#[source] windows::core::Error),
    #[error("couldn't make a texture")]
    NoTexture,
    #[error("its GPU was reset ({0})")]
    DeviceReset(#[source] windows::core::Error),
    #[error("the GPU didn't finish a copy in time")]
    CopyTimeout,
    #[error("the GPU failed a copy ({0})")]
    CopyFailed(#[source] windows::core::Error),
    #[error("couldn't share a texture: {0}")]
    ShareTexture(#[source] windows::core::Error),
    #[error("couldn't make a query: {0}")]
    CreateQuery(#[source] windows::core::Error),
    #[error("couldn't make a query")]
    NoQuery,
}

/// Opens a shared texture's NT handle on the preview's device, through its backend.
pub fn import_shared(
    gpu: &Gpu,
    handle: HANDLE,
    desc: &wgpu::TextureDescriptor,
) -> Result<wgpu::Texture, D3d11Error> {
    use wgpu::hal::api::{Dx12, Vulkan};
    let hal_desc = wgpu::hal::TextureDescriptor {
        label: None,
        size: desc.size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: desc.dimension,
        format: desc.format,
        usage: wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: Vec::new(),
    };
    // SAFETY: the handle names a live D3D11 texture of `desc`'s size and format, made by this
    // process on the adapter this device is on. Each backend's import holds its own reference to
    // the memory, so the texture outlives the handle and the D3D11 texture. The memory starts in
    // no state wgpu knows, hence UNINITIALIZED.
    unsafe {
        if let Some(device) = gpu.device.as_hal::<Vulkan>() {
            let texture = device
                .texture_from_d3d11_shared_handle(handle, &hal_desc)
                .map_err(|e| D3d11Error::VulkanImport(e.into()))?;
            drop(device);
            return Ok(gpu.device.create_texture_from_hal::<Vulkan>(
                texture,
                desc,
                wgpu::TextureUses::UNINITIALIZED,
            ));
        }
        if let Some(device) = gpu.device.as_hal::<Dx12>() {
            let mut resource = None;
            device
                .raw_device()
                .OpenSharedHandle(handle, &mut resource)
                .map_err(D3d11Error::Dx12Open)?;
            let resource = resource.ok_or(D3d11Error::Dx12NoTexture)?;
            drop(device);
            let texture = wgpu::hal::dx12::Device::texture_from_raw(
                resource,
                desc.format,
                desc.dimension,
                desc.size,
                1,
                1,
            );
            return Ok(gpu.device.create_texture_from_hal::<Dx12>(
                texture,
                desc,
                wgpu::TextureUses::UNINITIALIZED,
            ));
        }
    }
    Err(D3d11Error::ImportUnsupported)
}

pub struct D3d {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
    pub id: AdapterId,
}

/// DXGI's adapters with their indices.
pub fn adapters() -> Vec<(u32, IDXGIAdapter1)> {
    // SAFETY: plain DXGI enumeration; each adapter is a counted reference.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return Vec::new();
        };
        (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok().map(|a| (i, a)))
            .collect()
    }
}

pub fn adapter_id(adapter: &IDXGIAdapter1) -> Option<AdapterId> {
    // SAFETY: GetDesc1 fills a plain struct.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    Some(AdapterId {
        vendor: desc.VendorId,
        device: desc.DeviceId,
    })
}

pub fn adapter_name(adapter: &IDXGIAdapter1) -> String {
    // SAFETY: GetDesc1 fills a plain struct.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return "unknown".into();
    };
    let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(128);
    String::from_utf16_lossy(&desc.Description[..len])
}

impl D3d {
    pub fn new(adapter: &IDXGIAdapter1) -> Result<Self, D3d11Error> {
        Self::with_flags(adapter, D3D11_CREATE_DEVICE_BGRA_SUPPORT)
    }

    /// A device that can decode video.
    pub fn for_video(adapter: &IDXGIAdapter1) -> Result<Self, D3d11Error> {
        let flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT;
        Self::with_flags(adapter, flags)
    }

    fn with_flags(
        adapter: &IDXGIAdapter1,
        flags: D3D11_CREATE_DEVICE_FLAG,
    ) -> Result<Self, D3d11Error> {
        let (mut device, mut context) = (None, None);
        // SAFETY: plain device creation; the out pointers live through the call.
        unsafe {
            D3D11CreateDevice(
                adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                flags,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .map_err(D3d11Error::CreateDevice)?;
        }
        Ok(Self {
            device: device.ok_or(D3d11Error::NoDevice)?,
            context: context.ok_or(D3d11Error::NoContext)?,
            id: adapter_id(adapter).ok_or(D3d11Error::NoAdapterDescription)?,
        })
    }

    /// Opens a sender's legacy share handle. On another adapter than the texture's it fails.
    pub fn open(&self, handle: HANDLE) -> windows::core::Result<ID3D11Texture2D> {
        let mut texture: Option<ID3D11Texture2D> = None;
        // SAFETY: OpenSharedResource validates the handle and fails cleanly on a wrong one.
        unsafe { self.device.OpenSharedResource(handle, &mut texture)? };
        texture
            .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
    }

    pub fn texture(&self, desc: &D3D11_TEXTURE2D_DESC) -> Result<ID3D11Texture2D, D3d11Error> {
        let mut texture = None;
        // SAFETY: plain resource creation from a filled description.
        unsafe { self.device.CreateTexture2D(desc, None, Some(&mut texture)) }
            .map_err(D3d11Error::CreateTexture)?;
        texture.ok_or(D3d11Error::NoTexture)
    }

    /// A texture as `desc` asks, shared by NT handle.
    pub fn shared_texture(
        &self,
        desc: &D3D11_TEXTURE2D_DESC,
    ) -> Result<(ID3D11Texture2D, Handle), D3d11Error> {
        let shared = D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0;
        let texture = self.texture(&D3D11_TEXTURE2D_DESC {
            MiscFlags: shared as u32,
            ..*desc
        })?;
        // SAFETY: the texture was made shareable by NT handle just above.
        let handle = unsafe {
            texture.cast::<IDXGIResource1>().and_then(|r| {
                r.CreateSharedHandle(
                    None,
                    DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0,
                    None,
                )
            })
        }
        .map_err(D3d11Error::ShareTexture)?;
        Ok((texture, Handle(handle)))
    }

    /// A query for [`Self::wait`].
    pub fn event_query(&self) -> Result<ID3D11Query, D3d11Error> {
        let desc = D3D11_QUERY_DESC {
            Query: D3D11_QUERY_EVENT,
            MiscFlags: 0,
        };
        let mut query = None;
        // SAFETY: plain query creation.
        unsafe { self.device.CreateQuery(&desc, Some(&mut query)) }
            .map_err(D3d11Error::CreateQuery)?;
        query.ok_or(D3d11Error::NoQuery)
    }

    /// Blocks until the GPU has done everything submitted before, looking every `pause`. Fails
    /// when the device was removed (a driver reset), or that takes longer than `longest`.
    pub fn wait(
        &self,
        query: &ID3D11Query,
        longest: Duration,
        pause: Duration,
    ) -> Result<(), D3d11Error> {
        // SAFETY: `query` is an event query made on this device, so End and GetData on this
        // context are valid and GetData writes one BOOL.
        unsafe { self.context.End(query) };
        let mut flags = 0;
        let finished = wait_until(Instant::now() + longest, pause, || {
            let mut done = windows::core::BOOL(0);
            // SAFETY: as above; the first call flushes the context, later ones don't.
            let read = unsafe {
                self.context.GetData(
                    query,
                    Some((&raw mut done).cast()),
                    size_of::<windows::core::BOOL>() as u32,
                    flags,
                )
            };
            flags = windows::Win32::Graphics::Direct3D11::D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32;
            read.map(|()| done.as_bool())
        });
        // SAFETY: GetDeviceRemovedReason only reads the device's state.
        match (finished, unsafe { self.device.GetDeviceRemovedReason() }) {
            (_, Err(removed)) => Err(D3d11Error::DeviceReset(removed)),
            (Err(why), Ok(())) => Err(why),
            (Ok(()), Ok(())) => Ok(()),
        }
    }
}

/// Polls `done` until it says so, fails, or `until` passes.
fn wait_until(
    until: Instant,
    pause: Duration,
    mut done: impl FnMut() -> windows::core::Result<bool>,
) -> Result<(), D3d11Error> {
    loop {
        match done() {
            Ok(true) => return Ok(()),
            Ok(false) if Instant::now() < until => match pause.is_zero() {
                true => std::thread::yield_now(),
                false => std::thread::sleep(pause),
            },
            Ok(false) => return Err(D3d11Error::CopyTimeout),
            Err(e) => return Err(D3d11Error::CopyFailed(e)),
        }
    }
}

/// An owned kernel handle.
pub struct Handle(pub HANDLE);

// SAFETY: a kernel handle may be used and closed from any thread.
unsafe impl Send for Handle {}
// SAFETY: as above.
unsafe impl Sync for Handle {}

impl Handle {
    pub fn mutex(name: &str) -> Option<Self> {
        // SAFETY: opens an existing named mutex, closed in Drop.
        unsafe { OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE, false, &HSTRING::from(name)) }
            .ok()
            .map(Self)
    }

    pub fn semaphore(name: &str) -> Option<Self> {
        let access = SYNCHRONIZATION_SYNCHRONIZE | SEMAPHORE_MODIFY_STATE;
        // SAFETY: opens an existing named semaphore, closed in Drop.
        unsafe { OpenSemaphoreW(access, false, &HSTRING::from(name)) }
            .ok()
            .map(Self)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle came from an open or create call and is closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod wait_until {
        use super::*;

        /// GetData fails this way after a driver reset.
        #[test]
        fn fails_on_device_removed() {
            let removed = || {
                Err(windows::core::Error::from_hresult(
                    windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED,
                ))
            };
            let far = Instant::now() + Duration::from_secs(60);
            assert!(matches!(
                wait_until(far, Duration::ZERO, removed),
                Err(D3d11Error::CopyFailed(_))
            ));
        }

        #[test]
        fn times_out_at_deadline() {
            let started = Instant::now();
            let stalled = wait_until(started + Duration::from_millis(20), Duration::ZERO, || {
                Ok(false)
            });
            assert!(matches!(stalled, Err(D3d11Error::CopyTimeout)));
            assert!(started.elapsed() < Duration::from_secs(1));
        }

        #[test]
        fn returns_when_done() {
            let far = Instant::now() + Duration::from_secs(60);
            let mut polls = 0;
            let finished = wait_until(far, Duration::ZERO, || {
                polls += 1;
                Ok(polls == 3)
            });
            assert!(finished.is_ok());
        }
    }
}
