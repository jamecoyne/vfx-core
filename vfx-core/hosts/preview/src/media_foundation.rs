//! Media Foundation's half of [`gpu_video`](crate::gpu_video): it decodes on a D3D11 device on the
//! preview's adapter, and copies each picture into a texture shared with the preview's own.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use vfx_core::Gpu;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    ID3D11Multithread, ID3D11Query, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC,
};
use windows::Win32::Media::MediaFoundation::{
    IMFDXGIBuffer, IMFDXGIDeviceManager, IMFSample, IMFSourceReader, MF_MT_MAJOR_TYPE,
    MF_MT_SUBTYPE, MF_PD_DURATION, MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_D3D_MANAGER,
    MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_SOURCE_READER_MEDIASOURCE,
    MF_SOURCE_READERF_ENDOFSTREAM, MF_VERSION, MFCreateAttributes, MFCreateDXGIDeviceManager,
    MFCreateMediaType, MFCreateSourceReaderFromURL, MFMediaType_Video, MFSTARTUP_LITE, MFShutdown,
    MFStartup, MFVideoFormat_NV12, MFVideoFormat_P010,
};
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
use windows::core::{GUID, HSTRING, Interface};

use crate::d3d11::{self, AdapterId, D3d, D3d11Error, Handle};
use crate::gpu_video::Clip;
use crate::planar::Planes;

/// The longest the GPU may take to decode and copy one frame.
const DECODE_DEADLINE: Duration = Duration::from_secs(2);
/// Media Foundation's units of time in a second.
const TICKS: f64 = 1e7;
/// The format of the decoder's textures and of the shared ones.
fn picture_format(ten_bit: bool) -> DXGI_FORMAT {
    match ten_bit {
        true => DXGI_FORMAT_P010,
        false => DXGI_FORMAT_NV12,
    }
}

const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

pub type Device = AdapterId;

pub fn device(gpu: &Gpu) -> Device {
    AdapterId::of(&gpu.device.adapter_info())
}

/// Why Media Foundation can't play a file on the GPU. The file then plays through ffmpeg.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("Media Foundation didn't open it: {0}")]
    Open(#[source] windows::core::Error),
    #[error("Media Foundation didn't decode it: {0}")]
    Decode(#[source] windows::core::Error),
    #[error("Media Foundation didn't seek in it: {0}")]
    Seek(#[source] windows::core::Error),
    #[error("it isn't decoded on the GPU")]
    NotOnGpu,
    #[error("it has no frames")]
    Empty,
    #[error("the preview's GPU isn't one of DXGI's")]
    NoAdapter,
    #[error(transparent)]
    D3d11(#[from] D3d11Error),
}

impl DecodeError {
    /// Windows can refuse a device for a moment, as while a driver resets.
    pub fn may_pass(&self) -> bool {
        matches!(
            self,
            Self::NoAdapter | Self::D3d11(D3d11Error::CreateDevice(_) | D3d11Error::DeviceReset(_))
        )
    }
}

/// A decoded frame in a texture shared with the preview's device.
pub struct Picture {
    /// Which session's textures this is one of.
    session: u64,
    texture: Arc<SharedTexture>,
}

struct SharedTexture {
    texture: ID3D11Texture2D,
    handle: Handle,
    ten_bit: bool,
    /// A [`Picture`] of it exists.
    used: AtomicBool,
}

impl Drop for Picture {
    fn drop(&mut self) {
        self.texture.used.store(false, Ordering::Release);
    }
}

/// The shared textures of one session as the preview's device has them.
#[derive(Default)]
pub struct Importer {
    session: u64,
    imported: Vec<(Arc<SharedTexture>, Planes)>,
}

impl Importer {
    pub fn planes(
        &mut self,
        gpu: &Gpu,
        picture: &Picture,
        size: (u32, u32),
    ) -> Result<Planes, DecodeError> {
        if self.session != picture.session {
            self.imported.clear();
            self.session = picture.session;
        }
        let known = (self.imported.iter()).position(|(t, _)| Arc::ptr_eq(t, &picture.texture));
        let index = match known {
            Some(index) => index,
            None => {
                let planes = import(gpu, &picture.texture, size)?;
                self.imported.push((Arc::clone(&picture.texture), planes));
                self.imported.len() - 1
            }
        };
        Ok(self.imported[index].1.clone())
    }
}

fn import(
    gpu: &Gpu,
    shared: &SharedTexture,
    (width, height): (u32, u32),
) -> Result<Planes, D3d11Error> {
    use wgpu::TextureFormat::{NV12, P010, R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm};
    let (format, luma, chroma) = match shared.ten_bit {
        true => (P010, R16Unorm, Rg16Unorm),
        false => (NV12, R8Unorm, Rg8Unorm),
    };
    let needed = format.required_features() | luma.required_features();
    // Vulkan forgets what a texture holds when wgpu first uses it; D3D12 doesn't.
    if gpu.device.adapter_info().backend != wgpu::Backend::Dx12
        || !gpu.device.features().contains(needed)
    {
        return Err(D3d11Error::ImportUnsupported);
    }
    let desc = wgpu::TextureDescriptor {
        label: Some("video frame"),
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
    };
    let texture = d3d11::import_shared(gpu, shared.handle.0, &desc)?;
    let plane = |format, aspect| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            aspect,
            ..Default::default()
        })
    };
    Ok(Planes {
        luma: plane(luma, wgpu::TextureAspect::Plane0),
        chroma: plane(chroma, wgpu::TextureAspect::Plane1),
    })
}

/// COM and Media Foundation, started on this thread.
struct Runtime {
    com: bool,
}

impl Runtime {
    fn start() -> Result<Self, DecodeError> {
        // SAFETY: both starts are balanced in Drop, on this thread: a session never leaves the
        // thread that opened it.
        unsafe {
            let com = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
            if let Err(e) = MFStartup(MF_VERSION, MFSTARTUP_LITE) {
                if com {
                    CoUninitialize();
                }
                return Err(DecodeError::Open(e));
            }
            Ok(Self { com })
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: balances `start`, after every object of the session.
        unsafe {
            let _ = MFShutdown();
            if self.com {
                CoUninitialize();
            }
        }
    }
}

/// A file open on one D3D11 device, and the textures its pictures are copied into.
pub struct Session {
    id: u64,
    reader: Reader,
    d3d: D3d,
    /// As many as there were pictures at once.
    textures: Vec<Arc<SharedTexture>>,
    copied: ID3D11Query,
    size: (u32, u32),
    ten_bit: bool,
    /// Last, so it ends after everything it runs.
    _runtime: Runtime,
}

impl Session {
    pub fn open(clip: &Clip, device: Device) -> Result<Self, DecodeError> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let runtime = Runtime::start()?;
        let (_, adapter) = (d3d11::adapters().into_iter())
            .find(|(_, a)| d3d11::adapter_id(a) == Some(device))
            .ok_or(DecodeError::NoAdapter)?;
        let d3d = D3d::for_video(&adapter)?;
        let reader = Reader::open(clip, &d3d)?;
        Ok(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            copied: d3d.event_query()?,
            reader,
            d3d,
            textures: Vec::new(),
            size: clip.size,
            ten_bit: clip.colour.ten_bit,
            _runtime: runtime,
        })
    }

    pub fn seek(&mut self, time: f64) -> Result<(), DecodeError> {
        self.reader.seek(time)
    }

    pub fn read(&mut self) -> Result<Option<Sample>, DecodeError> {
        self.reader.read()
    }

    /// A texture no [`Picture`] has.
    fn free_texture(&mut self) -> Result<Arc<SharedTexture>, D3d11Error> {
        let free = |t: &&Arc<SharedTexture>| !t.used.load(Ordering::Acquire);
        if let Some(texture) = self.textures.iter().find(free) {
            return Ok(Arc::clone(texture));
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: self.size.0,
            Height: self.size.1,
            MipLevels: 1,
            ArraySize: 1,
            Format: picture_format(self.ten_bit),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (texture, handle) = self.d3d.shared_texture(&desc)?;
        let texture = Arc::new(SharedTexture {
            texture,
            handle,
            ten_bit: self.ten_bit,
            used: AtomicBool::new(false),
        });
        self.textures.push(Arc::clone(&texture));
        Ok(texture)
    }

    /// Copies the sample's picture out of the decoder.
    pub fn picture(&mut self, sample: Sample) -> Result<Picture, DecodeError> {
        let shared = self.free_texture()?;
        let (texture, subresource) = sample.texture()?;
        let picture = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: self.size.0,
            bottom: self.size.1,
            back: 1,
        };
        // SAFETY: both textures have one format on this device, the decoder's at least as large, and no
        // one reads the shared one: it has no `Picture`.
        unsafe {
            self.d3d.context.CopySubresourceRegion(
                &shared.texture,
                0,
                0,
                0,
                0,
                &texture,
                subresource,
                Some(&picture),
            );
        }
        let pause = Duration::from_micros(500);
        self.d3d.wait(&self.copied, DECODE_DEADLINE, pause)?;
        shared.used.store(true, Ordering::Release);
        Ok(Picture {
            session: self.id,
            texture: shared,
        })
    }
}

/// Media Foundation's reader of the file's first video stream.
struct Reader {
    reader: IMFSourceReader,
    size: (u32, u32),
    ten_bit: bool,
    /// The first frame's timestamp, which is 0 for the preview.
    first: i64,
    /// The last position a seek may ask for.
    last: i64,
    /// The reader's device, which it doesn't keep alive by contract.
    _manager: IMFDXGIDeviceManager,
}

/// A decoded frame, still the decoder's.
pub struct Sample {
    sample: IMFSample,
    /// In seconds.
    pub time: f64,
    size: (u32, u32),
    ten_bit: bool,
}

impl Reader {
    fn open(clip: &Clip, d3d: &D3d) -> Result<Self, DecodeError> {
        // SAFETY: plain object creation and calls on live objects; the out pointers live through
        // each call. The device is made multithread safe before the decoder's threads use it.
        unsafe {
            let locked: ID3D11Multithread = d3d.context.cast().map_err(DecodeError::Open)?;
            let _ = locked.SetMultithreadProtected(true);
            let (mut token, mut manager) = (0, None);
            MFCreateDXGIDeviceManager(&mut token, &mut manager).map_err(DecodeError::Open)?;
            let manager = manager.ok_or(DecodeError::NotOnGpu)?;
            (manager.ResetDevice(&d3d.device, token)).map_err(DecodeError::Open)?;
            let mut attributes = None;
            MFCreateAttributes(&mut attributes, 1).map_err(DecodeError::Open)?;
            let attributes = attributes.ok_or(DecodeError::NotOnGpu)?;
            attributes
                .SetUnknown(&MF_SOURCE_READER_D3D_MANAGER, &manager)
                .map_err(DecodeError::Open)?;
            let url = HSTRING::from(clip.path.as_os_str());
            let reader =
                MFCreateSourceReaderFromURL(&url, &attributes).map_err(DecodeError::Open)?;
            (reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false))
                .and_then(|()| reader.SetStreamSelection(VIDEO, true))
                .map_err(DecodeError::Open)?;
            let subtype = match clip.colour.ten_bit {
                true => &MFVideoFormat_P010,
                false => &MFVideoFormat_NV12,
            };
            let wanted = MFCreateMediaType().map_err(DecodeError::Open)?;
            (wanted.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video))
                .and_then(|()| wanted.SetGUID(&MF_MT_SUBTYPE, subtype))
                .and_then(|()| reader.SetCurrentMediaType(VIDEO, None, &wanted))
                .map_err(DecodeError::Open)?;
            let duration = reader
                .GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE.0 as u32, &MF_PD_DURATION)
                .and_then(|duration| u64::try_from(&duration))
                .map_err(DecodeError::Open)?;
            let mut reader = Self {
                reader,
                size: clip.size,
                ten_bit: clip.colour.ten_bit,
                first: 0,
                last: duration as i64 - 1,
                _manager: manager,
            };
            let (_, first) = reader.read_timed()?.ok_or(DecodeError::Empty)?;
            reader.first = first;
            Ok(reader)
        }
    }

    /// The next frame in order, or `None` at the end.
    fn read(&self) -> Result<Option<Sample>, DecodeError> {
        let Some((sample, timestamp)) = self.read_timed()? else {
            return Ok(None);
        };
        Ok(Some(Sample {
            sample,
            time: (timestamp - self.first) as f64 / TICKS,
            size: self.size,
            ten_bit: self.ten_bit,
        }))
    }

    fn read_timed(&self) -> Result<Option<(IMFSample, i64)>, DecodeError> {
        loop {
            let (mut flags, mut timestamp, mut sample) = (0, 0, None);
            // SAFETY: a synchronous reader; the out pointers live through the call.
            unsafe {
                self.reader.ReadSample(
                    VIDEO,
                    0,
                    None,
                    Some(&mut flags),
                    Some(&mut timestamp),
                    Some(&mut sample),
                )
            }
            .map_err(DecodeError::Decode)?;
            if let Some(sample) = sample {
                return Ok(Some((sample, timestamp)));
            }
            if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                return Ok(None);
            }
        }
    }

    /// Goes to the keyframe at or before `time`.
    fn seek(&self, time: f64) -> Result<(), DecodeError> {
        let timestamp = self.first + (time * TICKS) as i64;
        let position = PROPVARIANT::from(timestamp.min(self.last));
        // SAFETY: a null time format means `TICKS` in an i64, which `position` holds.
        unsafe { (self.reader).SetCurrentPosition(&GUID::zeroed(), &position) }
            .map_err(DecodeError::Seek)
    }
}

impl Sample {
    /// The decoder's texture and the index of this picture in it.
    fn texture(&self) -> Result<(ID3D11Texture2D, u32), DecodeError> {
        // SAFETY: calls on a live sample; `texture` receives a counted reference of the interface
        // asked for.
        unsafe {
            let buffer = self
                .sample
                .GetBufferByIndex(0)
                .map_err(DecodeError::Decode)?;
            let buffer: IMFDXGIBuffer = buffer.cast().map_err(|_| DecodeError::NotOnGpu)?;
            let mut texture = std::ptr::null_mut();
            (buffer.GetResource(&ID3D11Texture2D::IID, &mut texture))
                .map_err(DecodeError::Decode)?;
            let texture = ID3D11Texture2D::from_raw(texture);
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&mut desc);
            let (width, height) = self.size;
            if desc.Format != picture_format(self.ten_bit)
                || desc.Width < width
                || desc.Height < height
            {
                return Err(DecodeError::NotOnGpu);
            }
            let index = buffer.GetSubresourceIndex().map_err(DecodeError::Decode)?;
            Ok((texture, index))
        }
    }
}
