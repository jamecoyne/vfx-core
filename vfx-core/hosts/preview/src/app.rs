//! The preview window: input, the shown effect, the panel, recording.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use web_time::Instant;

use crate::catalog;
use crate::controls::{self, Controls, PanelStatus};
use crate::effects::Effects;
#[cfg(not(target_arch = "wasm32"))]
use crate::effects::{self, Output};
use crate::modulation::{self, Expressions, VariableValues};
use crate::stats;
#[cfg(target_os = "macos")]
use crate::syphon as sharing;
#[cfg(not(target_arch = "wasm32"))]
use crate::{audio, face, script, video};
#[cfg(windows)]
use crate::{d3d11::AdapterId, spout as sharing};
#[cfg(target_arch = "wasm32")]
use crate::{web_media, web_record};
use vfx_core::Gpu;
#[cfg(not(target_arch = "wasm32"))]
use vfx_core::device::{AdapterChoice, Backend, DeviceRequest};
use winit::application::ApplicationHandler;
use winit::event::ElementState;
use winit::event::WindowEvent;
#[cfg(not(target_arch = "wasm32"))]
use winit::event_loop::ControlFlow;
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::keyboard::Key;
#[cfg(not(target_arch = "wasm32"))]
use winit::keyboard::NamedKey;
use winit::window::{Window, WindowId};

/// A value made on the device, which [`Preview::release_device`] takes away for
/// an outage. Reading it during an outage panics.
struct DeviceBound<T>(Option<T>);

impl<T> DeviceBound<T> {
    fn new(value: T) -> Self {
        Self(Some(value))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn take(&mut self) -> T {
        self.0.take().expect("released once per outage")
    }
}

impl<T> std::ops::Deref for DeviceBound<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().expect("no device during an outage")
    }
}

impl<T> std::ops::DerefMut for DeviceBound<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.0.as_mut().expect("no device during an outage")
    }
}

struct Preview {
    window: Arc<Window>,
    gpu: DeviceBound<Gpu>,
    surface: DeviceBound<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    egui: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: DeviceBound<egui_wgpu::Renderer>,
    effects: DeviceBound<Effects>,
    /// The effects output, registered with egui; re-registered when its size changes.
    display_texture: egui::TextureId,
    display_size: (u32, u32),
    controls: Controls,
    view: View,
    /// `h`: only the picture shows, for a live show.
    panel_hidden: bool,
    /// Where the pointer last moved in the window, in physical pixels.
    #[cfg(windows)]
    cursor_position: Option<winit::dpi::PhysicalPosition<f64>>,
    /// The shared device's loss has been reported, so nothing draws any more.
    #[cfg(target_arch = "wasm32")]
    device_lost_reported: bool,
    /// What opens a new device after a loss, and the outage in progress.
    #[cfg(not(target_arch = "wasm32"))]
    reopening: Reopening,
    /// Why a scripted run has to end with an error.
    #[cfg(not(target_arch = "wasm32"))]
    fatal: Option<String>,
    /// The effect's second input, when it's fed from a video, webcam or image.
    #[cfg(not(target_arch = "wasm32"))]
    layer: Layer,
    /// The output being recorded, while Record is on.
    #[cfg(not(target_arch = "wasm32"))]
    recording: Option<Recording>,
    /// `--lose-gpu`'s losses still to come, the soonest last, and when they count from.
    #[cfg(not(target_arch = "wasm32"))]
    forced_losses: Vec<script::ForcedLoss>,
    #[cfg(not(target_arch = "wasm32"))]
    started: Instant,
    /// How the last recording ended (saved, discarded or failed), shown in the Record section.
    record_result: Option<String>,
    /// The output being recorded, while Record is on, and what a recording needs to open its
    /// canvas.
    #[cfg(target_arch = "wasm32")]
    web_recording: Option<web_record::WebRecorder>,
    #[cfg(target_arch = "wasm32")]
    web_record_finished: web_record::Finished,
    #[cfg(target_arch = "wasm32")]
    instance: wgpu::Instance,
    #[cfg(target_arch = "wasm32")]
    adapter: wgpu::Adapter,
    exprs: Expressions,
    /// The expression variables for the frame on screen.
    variables: VariableValues,
    #[cfg(not(target_arch = "wasm32"))]
    media: Option<Media>,
    #[cfg(not(target_arch = "wasm32"))]
    sound_on: bool,
    /// Runs while face tracking is switched on.
    #[cfg(not(target_arch = "wasm32"))]
    tracker: Option<face::Tracker>,
    /// Held while no face is found.
    #[cfg(not(target_arch = "wasm32"))]
    face_values: modulation::FaceValues,
    effect_report: vfx_core::Report,
    /// Cameras found at startup.
    #[cfg(not(target_arch = "wasm32"))]
    cameras: Vec<String>,
    /// Another app's Spout or Syphon output as the source, in place of `media`.
    #[cfg(gpu_input)]
    receiver: Option<sharing::Receiver>,
    /// The Spout senders or Syphon servers running, listed again every
    /// [`SENDER_LIST_INTERVAL`].
    #[cfg(gpu_input)]
    senders: Vec<String>,
    #[cfg(gpu_input)]
    senders_listed: Instant,
    /// A video file or the webcam, in the browser.
    #[cfg(target_arch = "wasm32")]
    web_video: Option<web_media::WebVideo>,
    /// A file pick, dropped file or camera request the browser hasn't answered yet.
    #[cfg(target_arch = "wasm32")]
    web_pending: web_media::Pending,
    /// When the page first showed the effect's output.
    #[cfg(target_arch = "wasm32")]
    first_picture: Option<Instant>,
    /// Samples the bottom bar's numbers.
    stats: stats::Sampler,
    counts: stats::Counts,
    /// A new picture is waiting for the next present.
    picture_awaiting_present: bool,
    /// Counts frames for `--stats`, `--frames` and `--seconds`.
    #[cfg(not(target_arch = "wasm32"))]
    meter: Option<script::Meter>,
    /// Set once `--frames` or `--seconds` is reached.
    #[cfg(not(target_arch = "wasm32"))]
    run_finished: bool,
    /// `--quiet`: the window stays hidden and only the effect renders.
    #[cfg(not(target_arch = "wasm32"))]
    quiet: bool,
    time: f64,
    last_frame: Instant,
    message: Option<String>,
}

/// How often the panel's list of senders is read again, so a new one shows up
/// without a refresh.
#[cfg(gpu_input)]
const SENDER_LIST_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// Why a GPU device could not be opened.
#[derive(Debug, thiserror::Error)]
pub(crate) enum DeviceError {
    #[error("couldn't create a surface: {0}")]
    Surface(#[source] wgpu::CreateSurfaceError),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("no GPU adapter {choice}; there are {available}")]
    NoMatchingAdapter {
        choice: AdapterChoice,
        available: String,
    },
    #[cfg(target_arch = "wasm32")]
    #[error("no GPU adapter: {0}")]
    NoAdapter(#[source] wgpu::RequestAdapterError),
    #[error("couldn't open the GPU: {0}")]
    Request(#[source] wgpu::RequestDeviceError),
    /// A hardware device was lost and only a software adapter came back; the preview would
    /// stay on it for the rest of the show.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("{0} draws in software")]
    Software(String),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("opening the device panicked")]
    Panicked,
    #[cfg(not(target_arch = "wasm32"))]
    #[error("no thread to open the device on: {0}")]
    NoThread(#[source] std::io::Error),
    /// An open ran past the deadline without an answer. The preview doesn't try to open
    /// anything else after this.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("opening the device took over {0:?}")]
    OpenTimedOut(std::time::Duration),
}

/// How long the preview waits for its first open. An export host waits the same way for the
/// device slot's first open.
#[cfg(not(target_arch = "wasm32"))]
const OPEN_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// The preview's device request. On Windows it tries D3D12 first, then Vulkan, then GL.
/// NVIDIA's Vulkan driver keeps a block that grows for as long as the preview renders (#58),
/// and D3D12's stays level. Elsewhere Vulkan, Metal and GL are ordered the way wgpu orders
/// them. `--gpu` (`high`, `low` or part of an adapter's name) takes priority over the machine's
/// overrides.
#[cfg(not(target_arch = "wasm32"))]
fn device_request(gpu: Option<&str>) -> DeviceRequest {
    let order = if cfg!(windows) {
        vec![Backend::Dx12, Backend::Vulkan, Backend::Gl]
    } else {
        vec![Backend::Vulkan, Backend::Metal, Backend::Gl]
    };
    let request = DeviceRequest {
        order,
        adapter: AdapterChoice::HighPerformance,
    }
    .with_env();
    let adapter = match gpu {
        None => request.adapter,
        Some("high") => AdapterChoice::HighPerformance,
        Some("low") => AdapterChoice::LowPower,
        Some(name) => AdapterChoice::Name(name.to_owned()),
    };
    DeviceRequest { adapter, ..request }
}

/// Splits `request` into the parts the preview opens one after another, each from its own
/// instance. On Windows each backend is a part, so a show process loads the next backend's
/// drivers and layers only if the one before gave no device. D3D12's part uses the core's kept
/// instance. Elsewhere one instance takes the whole order.
#[cfg(not(target_arch = "wasm32"))]
fn request_parts(request: &DeviceRequest) -> Vec<DeviceRequest> {
    let part = |order: &[vfx_core::device::Backend]| DeviceRequest {
        order: order.to_vec(),
        adapter: request.adapter.clone(),
    };
    if !cfg!(windows) {
        return vec![part(&request.order)];
    }
    request.order.chunks(1).map(part).collect()
}

/// Runs [`open_on_surface`] on a separate thread and waits up to [`OPEN_DEADLINE`] for its
/// answer. A driver that never returns leaves that thread running.
#[cfg(not(target_arch = "wasm32"))]
fn open_on_surface_within(
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    request: DeviceRequest,
) -> Result<OpenedDevice, DeviceError> {
    let (answer, opened) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("preview GPU open".into())
        .spawn(move || {
            let _ = answer.send(open_on_surface(&instance, surface, &request));
        })
        .map_err(DeviceError::NoThread)?;
    use std::sync::mpsc::RecvTimeoutError;
    match opened.recv_timeout(OPEN_DEADLINE) {
        Ok(opened) => opened,
        Err(RecvTimeoutError::Timeout) => Err(DeviceError::OpenTimedOut(OPEN_DEADLINE)),
        Err(RecvTimeoutError::Disconnected) => Err(DeviceError::Panicked),
    }
}

/// Whether the next part of the request is worth trying after `opened`. It isn't after a
/// device opened, and it isn't after an open that didn't return, because the process stays on
/// the backend it asked first.
#[cfg(not(target_arch = "wasm32"))]
fn next_part_wanted(opened: &Result<OpenedDevice, DeviceError>) -> bool {
    !matches!(opened, Ok(_) | Err(DeviceError::OpenTimedOut(_)))
}

/// The instance for a part of the request. On Windows D3D12's adapters are the core's kept
/// ones, and only the core's instance can use them.
#[cfg(not(target_arch = "wasm32"))]
fn part_instance(
    display: winit::event_loop::OwnedDisplayHandle,
    backends: wgpu::Backends,
) -> wgpu::Instance {
    #[cfg(windows)]
    if backends == wgpu::Backends::DX12 {
        return vfx_core::device::d3d12_instance().clone();
    }
    new_wgpu_instance(display, backends)
}

/// Opens a device for `request` on `surface` and returns it together with the surface.
#[cfg(not(target_arch = "wasm32"))]
fn open_on_surface(
    instance: &wgpu::Instance,
    surface: wgpu::Surface<'static>,
    request: &DeviceRequest,
) -> Result<OpenedDevice, DeviceError> {
    let (adapter, gpu) = pollster::block_on(open_device(instance, &surface, request))?;
    Ok(OpenedDevice {
        surface,
        adapter,
        gpu,
    })
}

/// The adapters that match `request` and can show the window, best first.
#[cfg(not(target_arch = "wasm32"))]
async fn usable_adapters(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
    request: &DeviceRequest,
) -> Result<Vec<wgpu::Adapter>, DeviceError> {
    let usable = |a: &wgpu::Adapter| a.is_surface_supported(surface);
    let adapters = vfx_core::device::adapters(instance, request, usable).await;
    if !adapters.is_empty() {
        return Ok(adapters);
    }
    // This goes through the core so that D3D12's names come from its kept adapters.
    let all = vfx_core::device::adapters(instance, request, |_| true).await;
    let names: Vec<String> = all.iter().map(|a| a.get_info().name).collect();
    Err(DeviceError::NoMatchingAdapter {
        choice: request.adapter.clone(),
        available: names.join(", "),
    })
}

/// The one adapter the browser offers for the window, returned as a list.
#[cfg(target_arch = "wasm32")]
async fn usable_adapters(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
) -> Result<Vec<wgpu::Adapter>, DeviceError> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(surface),
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    };
    let adapter = instance.request_adapter(&options).await;
    Ok(vec![adapter.map_err(DeviceError::NoAdapter)?])
}

/// Opens a device on the first adapter matching `request` that can make one, with the limits
/// and features effects need.
async fn open_device(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
    #[cfg(not(target_arch = "wasm32"))] request: &DeviceRequest,
) -> Result<(wgpu::Adapter, Gpu), DeviceError> {
    #[cfg(not(target_arch = "wasm32"))]
    let adapters = usable_adapters(instance, surface, request).await?;
    #[cfg(target_arch = "wasm32")]
    let adapters = usable_adapters(instance, surface).await?;
    let mut refused = None;
    for adapter in adapters {
        match device_on(&adapter).await {
            Ok(gpu) => return Ok((adapter, gpu)),
            Err(e) => refused = Some(e),
        }
    }
    Err(DeviceError::Request(refused.expect("at least one adapter")))
}

/// Opens a device on `adapter` with the limits and features effects need.
async fn device_on(adapter: &wgpu::Adapter) -> Result<Gpu, wgpu::RequestDeviceError> {
    // Effects read a whole canvas back in one buffer, as large as the adapter
    // allows; a canvas over it faults and draws on the CPU.
    let supported = adapter.limits();
    // WebGL2 can't meet wgpu's default limits.
    let base = if adapter.get_info().backend == wgpu::Backend::Gl {
        wgpu::Limits::downlevel_webgl2_defaults().using_resolution(supported.clone())
    } else {
        wgpu::Limits::default()
    };
    let required_limits = wgpu::Limits {
        max_buffer_size: supported.max_buffer_size,
        ..base
    };
    // Spout input imports D3D11 textures into a Vulkan device through this extension.
    #[cfg(windows)]
    let interop = adapter.features() & wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32;
    #[cfg(not(windows))]
    let interop = wgpu::Features::empty();
    // Decoded video comes in as planar or 16 bit textures.
    let planar = adapter.features()
        & (wgpu::Features::TEXTURE_FORMAT_NV12
            | wgpu::Features::TEXTURE_FORMAT_P010
            | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
    // Effects blend in 32-bit float targets where the adapter can.
    let float_blend = adapter.features() & wgpu::Features::FLOAT32_BLENDABLE;
    let required_features = interop | planar | float_blend;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features,
            required_limits,
            memory_hints: Gpu::memory_hints(),
            ..wgpu::DeviceDescriptor::default()
        })
        .await?;
    Ok(Gpu::from_parts(device, queue))
}

fn surface_config(
    surface: &wgpu::Surface<'_>,
    adapter: &wgpu::Adapter,
    size: winit::dpi::PhysicalSize<u32>,
) -> wgpu::SurfaceConfiguration {
    let caps = surface.get_capabilities(adapter);
    // Browsers offer only non-sRGB canvas formats; egui handles either.
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .unwrap_or(caps.formats[0]);
    wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: size.width.max(1),
        height: size.height.max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        desired_maximum_frame_latency: 2,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        color_space: Default::default(),
    }
}

fn new_egui_state(egui: &egui::Context, window: &Window, gpu: &Gpu) -> egui_winit::State {
    let mut state = egui_winit::State::new(
        egui.clone(),
        egui::ViewportId::ROOT,
        window,
        Some(window.scale_factor() as f32),
        None,
        Some(gpu.device.limits().max_texture_dimension_2d as usize),
    );
    // The window's first "focused" event arrives while the GPU is still being set up, before
    // there's anything to pass it to. Without this egui thinks the window is unfocused, and hides
    // the text cursor until focus changes again.
    state.egui_input_mut().focused = window.has_focus();
    state
}

/// A video file or webcam and everything that goes with it.
#[cfg(not(target_arch = "wasm32"))]
struct Media {
    video: video::Video,
    /// The file's sound, analysed for expressions; None for webcams.
    audio: Option<audio::AudioAnalysis>,
    sound: Option<video::SoundPlayer>,
    /// While the position slider is being dragged.
    scrub: Option<Scrub>,
}

/// Asks for a video or image file.
#[cfg(not(target_arch = "wasm32"))]
fn pick_media_file(title: &str) -> Option<std::path::PathBuf> {
    let extensions: Vec<&str> = video::VIDEO_EXTENSIONS
        .iter()
        .chain(&["png", "jpg", "jpeg"])
        .copied()
        .collect();
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Video or image", &extensions)
        .pick_file()
}

#[cfg(not(target_arch = "wasm32"))]
struct Scrub {
    /// Whether to play again when the drag ends.
    resume: bool,
    /// Where the slider is, shown instead of the playback position.
    shown: f64,
    /// A seek waiting for the last one to settle; dragging asks for one every frame.
    pending: Option<f64>,
    last_seek: Instant,
}

#[cfg(not(target_arch = "wasm32"))]
impl Media {
    /// Seeks, playing on or paused there, with the sound following along.
    fn seek(&mut self, position: f64, play: bool, sound_on: bool) -> Result<(), video::VideoError> {
        self.sound = None;
        self.video.seek(position, play)?;
        if play && sound_on {
            self.sound = video::SoundPlayer::play(&self.video.info, self.video.position());
        }
        Ok(())
    }

    /// Plays again from the start at the end.
    fn loop_at_end(&mut self, sound_on: bool) -> Result<(), video::VideoError> {
        if self.video.ended() {
            self.seek(0.0, true, sound_on)?;
        }
        Ok(())
    }

    /// The picture jumped without a seek. The sound is restarted with it, not looped by ffplay,
    /// which would drift from the picture over a show.
    fn restart_sound_after_jump(&mut self, sound_on: bool) {
        if self.video.take_jumped() {
            self.sound = None;
            if sound_on {
                self.sound = video::SoundPlayer::play(&self.video.info, self.video.position());
            }
        }
    }
}

impl Preview {
    /// Opens the GPU for `window` and builds everything else. Async because browsers
    /// can't block on the GPU; the native build blocks on it with pollster.
    async fn new(
        window: Arc<Window>,
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))] mut instance: wgpu::Instance,
        #[cfg(not(target_arch = "wasm32"))] gpu_choice: Option<String>,
        #[cfg(not(target_arch = "wasm32"))] display: winit::event_loop::OwnedDisplayHandle,
    ) -> Result<Self, DeviceError> {
        // Before the first wait on the GPU, so a drop while it opens is kept for the first frame.
        #[cfg(target_arch = "wasm32")]
        let web_pending = web_media::Pending::default();
        #[cfg(target_arch = "wasm32")]
        web_media::listen_for_dropped_files(&web_pending);
        // A browser can offer navigator.gpu and still have no WebGPU adapter; WebGL2 draws there.
        #[cfg(target_arch = "wasm32")]
        if !wgpu::util::is_browser_webgpu_supported().await {
            instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::GL,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
        }
        #[cfg(target_arch = "wasm32")]
        let (surface, adapter, gpu) = {
            let surface = instance
                .create_surface(window.clone())
                .map_err(DeviceError::Surface)?;
            let (adapter, gpu) = open_device(&instance, &surface).await?;
            (surface, adapter, gpu)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let OpenedDevice {
            surface,
            adapter,
            gpu,
        } = {
            let mut parts = request_parts(&device_request(gpu_choice.as_deref())).into_iter();
            let first = parts.next().expect("a first part");
            let surface = instance
                .create_surface(window.clone())
                .map_err(DeviceError::Surface)?;
            let mut opened = open_on_surface_within(instance.clone(), surface, first);
            for part in parts {
                if !next_part_wanted(&opened) {
                    break;
                }
                let instance = part_instance(display.clone(), part.backends());
                opened = (instance.create_surface(window.clone()))
                    .map_err(DeviceError::Surface)
                    .and_then(|surface| open_on_surface_within(instance, surface, part));
            }
            opened?
        };
        #[cfg(not(target_arch = "wasm32"))]
        eprintln!(
            "preview: drawing on {} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );
        // Before any effect exists: a CPU effect that opens a device in its first render finds
        // this one, so its frames stay on the device that shows them. Browsers can't open a
        // second device at all.
        gpu.share();

        let config = surface_config(&surface, &adapter, window.inner_size());
        let format = config.format;
        surface.configure(&gpu.device, &config);

        let egui = egui::Context::default();
        let egui_state = new_egui_state(&egui, &window, &gpu);
        let mut egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, format, egui_wgpu::RendererOptions::default());

        let effects = Effects::new(&gpu);
        let display_texture = egui_renderer.register_native_texture(
            &gpu.device,
            effects.display_view(),
            wgpu::FilterMode::Linear,
        );
        let display_size = effects.size();

        Ok(Self {
            window,
            gpu: DeviceBound::new(gpu),
            surface: DeviceBound::new(surface),
            config,
            egui,
            egui_state,
            egui_renderer: DeviceBound::new(egui_renderer),
            effects: DeviceBound::new(effects),
            display_texture,
            display_size,
            controls: Controls::default(),
            view: View::default(),
            panel_hidden: false,
            #[cfg(windows)]
            cursor_position: None,
            #[cfg(target_arch = "wasm32")]
            device_lost_reported: false,
            #[cfg(not(target_arch = "wasm32"))]
            reopening: Reopening::new(display, gpu_choice),
            #[cfg(not(target_arch = "wasm32"))]
            fatal: None,
            #[cfg(not(target_arch = "wasm32"))]
            layer: Layer::Off,
            #[cfg(not(target_arch = "wasm32"))]
            recording: None,
            #[cfg(not(target_arch = "wasm32"))]
            forced_losses: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            started: Instant::now(),
            record_result: None,
            #[cfg(target_arch = "wasm32")]
            web_recording: None,
            #[cfg(target_arch = "wasm32")]
            web_record_finished: Default::default(),
            #[cfg(target_arch = "wasm32")]
            instance,
            #[cfg(target_arch = "wasm32")]
            adapter,
            exprs: Expressions::default(),
            variables: modulation::variable_values(0.0, None, [0.0; 5], modulation::FACE_NONE),
            #[cfg(not(target_arch = "wasm32"))]
            media: None,
            #[cfg(not(target_arch = "wasm32"))]
            sound_on: true,
            #[cfg(not(target_arch = "wasm32"))]
            tracker: None,
            #[cfg(not(target_arch = "wasm32"))]
            face_values: modulation::FACE_NONE,
            effect_report: vfx_core::Report::default(),
            #[cfg(not(target_arch = "wasm32"))]
            cameras: video::cameras(),
            #[cfg(gpu_input)]
            receiver: None,
            #[cfg(gpu_input)]
            senders: sharing::senders(),
            #[cfg(gpu_input)]
            senders_listed: Instant::now(),
            #[cfg(target_arch = "wasm32")]
            web_video: None,
            #[cfg(target_arch = "wasm32")]
            web_pending,
            #[cfg(target_arch = "wasm32")]
            first_picture: None,
            stats: stats::Sampler::new(),
            counts: stats::Counts::default(),
            picture_awaiting_present: false,
            #[cfg(not(target_arch = "wasm32"))]
            meter: None,
            #[cfg(not(target_arch = "wasm32"))]
            run_finished: false,
            #[cfg(not(target_arch = "wasm32"))]
            quiet: false,
            time: 0.0,
            last_frame: Instant::now(),
            message: None,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.gpu.device, &self.config);
    }

    /// Points egui at the effects output again after its size (and texture) changed.
    fn refresh_display_texture(&mut self) {
        if self.effects.size() != self.display_size {
            self.egui_renderer.free_texture(&self.display_texture);
            self.display_texture = self.egui_renderer.register_native_texture(
                &self.gpu.device,
                self.effects.display_view(),
                wgpu::FilterMode::Linear,
            );
            self.display_size = self.effects.size();
        }
    }

    /// Opens an image or video file (dropped or imported), fitted into `size` if given.
    #[cfg(not(target_arch = "wasm32"))]
    fn open(&mut self, path: &std::path::Path, size: Option<(u32, u32)>) {
        if video::is_video(path) {
            self.open_input(video::Input::File(path.to_path_buf()), size);
            return;
        }
        self.media = None;
        #[cfg(gpu_input)]
        {
            self.receiver = None;
        }
        let loaded = match size {
            None => self.effects.load_image(&self.gpu, path),
            Some(size) => image::open(path).map(|img| {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                self.effects
                    .start_stream(&self.gpu, name.into_owned(), size, None);
                self.effects
                    .write_source(&self.gpu, &fit_still(&img.to_rgba8(), size));
            }),
        };
        if loaded.is_ok() {
            self.controls.mirror_for_source(false);
        }
        self.message = loaded
            .err()
            .map(|e| format!("Couldn't open {}: {e}", path.display()));
        self.refresh_display_texture();
    }

    /// Starts a video file or webcam as the source, fitted into `size` if given.
    #[cfg(not(target_arch = "wasm32"))]
    fn open_input(&mut self, input: video::Input, size: Option<(u32, u32)>) {
        // Stops the old video and its sound first.
        self.media = None;
        #[cfg(gpu_input)]
        {
            self.receiver = None;
        }
        let name = input.name();
        let opened = match size {
            None => video::Video::open(input, effects::MAX_IMAGE_SIDE, Some(&self.gpu)),
            Some(size) => video::Video::open_fitted(input, size, Some(&self.gpu)),
        };
        self.message = match opened {
            Ok(video) => {
                self.effects
                    .start_video(&self.gpu, name, video.info.size, video.info.fps);
                let file = video.info.file();
                self.controls.mirror_for_source(file.is_none());
                self.media = Some(Media {
                    sound: self
                        .sound_on
                        .then(|| video::SoundPlayer::play(&video.info, 0.0))
                        .flatten(),
                    audio: file.map(audio::AudioAnalysis::load),
                    video,
                    scrub: None,
                });
                None
            }
            Err(e) => Some(format!("Couldn't open {name}: {e}")),
        };
        self.refresh_display_texture();
    }

    /// Reads the sender `name` as the source; it need not run yet. Black until
    /// its first frame, at the size a Spout sender publishes or else the
    /// pattern's.
    #[cfg(gpu_input)]
    fn open_sender(&mut self, name: String) {
        self.media = None;
        #[cfg(windows)]
        let (size, receiver) = {
            let size = sharing::sender_size(&name, effects::MAX_IMAGE_SIDE);
            let adapter = AdapterId::of(&self.gpu.device.adapter_info());
            let receiver = sharing::Receiver::start(name, adapter, effects::MAX_IMAGE_SIDE);
            (size.unwrap_or(effects::PATTERN_SIZE), receiver)
        };
        #[cfg(target_os = "macos")]
        let (size, receiver) = (
            effects::PATTERN_SIZE,
            sharing::Receiver::start(name, effects::MAX_IMAGE_SIDE),
        );
        self.effects
            .start_stream(&self.gpu, receiver.source_name(), size, None);
        self.receiver = Some(receiver);
        self.controls.mirror_for_source(false);
        self.message = None;
        self.refresh_display_texture();
    }

    /// Draws the sender's newest frame into the source, if a new one came in,
    /// and returns the time that names the frame the effect sees.
    #[cfg(gpu_input)]
    fn feed_sender(&mut self) -> Option<f64> {
        let receiver = self.receiver.as_mut()?;
        if let Some(size) = receiver.next_frame(&self.gpu) {
            let name = receiver.source_name();
            if self.effects.source_name() != Some(name.as_str()) || self.effects.size() != size {
                self.effects.start_stream(&self.gpu, name, size, None);
            }
            if let Some(frame) = self.effects.source_frame() {
                receiver.draw(&self.gpu, frame);
            }
        }
        self.counts.arrived += receiver.take_arrived_count();
        if let Some(status) = receiver.status_change() {
            self.message = status;
        }
        let time = receiver.frame_time();
        self.refresh_display_texture();
        Some(time)
    }

    /// The browser's video file or webcam: takes one the browser has just opened, copies a
    /// new frame onto the GPU, and sets this frame's expression variables. Returns the time
    /// that names the frame the effect sees.
    #[cfg(target_arch = "wasm32")]
    fn feed_web_video(&mut self) -> f64 {
        if let Some(opened) = self.web_pending.borrow_mut().take() {
            match opened {
                Ok(video) => {
                    self.controls.mirror_for_source(video.is_camera());
                    self.web_video = Some(video);
                    self.message = None;
                }
                Err(e) => self.message = Some(format!("Couldn't open it: {e}")),
            }
        }
        let Some(video) = &mut self.web_video else {
            self.variables =
                modulation::variable_values(self.time, None, [0.0; 5], modulation::FACE_NONE);
            return self.time;
        };
        // Until the browser knows its size the previous source stays up.
        if let Some(size) = video.size() {
            let current = self.effects.source_name() == Some(video.name.as_str())
                && self.effects.size() == size;
            if !current {
                self.effects
                    .start_stream(&self.gpu, video.name.clone(), size, None);
                self.refresh_display_texture();
            }
            let video = self.web_video.as_mut().expect("checked above");
            if let Some(frame) = self.effects.source_frame() {
                match video.upload(&self.gpu, frame) {
                    Ok(copied) => self.counts.arrived += u64::from(copied),
                    Err(e) => self.message = Some(format!("Couldn't read the video: {e}")),
                }
            }
        }
        let video = self.web_video.as_ref().expect("checked above");
        self.variables = modulation::variable_values(
            self.time,
            Some((video.position(), video.duration())),
            [0.0; 5],
            modulation::FACE_NONE,
        );
        video.frame_time()
    }

    /// Loads the face models ahead of anyone switching faces on, once segcam has drawn, and not
    /// while a video loads. A browser that saves data loads them when segcam looks for a face
    /// in a video.
    #[cfg(target_arch = "wasm32")]
    fn load_face_models(&self) {
        let video_ready = (self.web_video.as_ref()).map(|video| video.size().is_some());
        if web_media::saves_data() {
            segcam_motion::faces::hold_load(video_ready != Some(true));
            return;
        }
        let second = std::time::Duration::from_secs(1);
        let drawn = (self.first_picture).is_some_and(|shown| shown.elapsed() >= second);
        let held = !drawn || video_ready == Some(false);
        segcam_motion::faces::hold_load(held);
        if !held && self.effects.slug() == "segcam" {
            segcam_motion::faces::start();
        }
    }

    /// Starts recording, or stops and saves when the browser has finished the file.
    #[cfg(target_arch = "wasm32")]
    fn toggle_web_record(&mut self) {
        match self.web_recording.take() {
            None => {
                let size = self.effects.size();
                let finished = self.web_record_finished.clone();
                match web_record::WebRecorder::start(
                    &self.instance,
                    &self.adapter,
                    &self.gpu,
                    size,
                    finished,
                ) {
                    Ok(recorder) => {
                        // A paused source brings no new picture, and this draw is the first of
                        // those the recorder waits for.
                        recorder.draw(&self.gpu, self.effects.output_frame());
                        self.web_recording = Some(recorder);
                        self.record_result = None;
                    }
                    Err(e) => self.message = Some(format!("Couldn't start recording: {e}")),
                }
            }
            Some(recorder) => {
                self.record_result = Some("Finishing the file".into());
                recorder.finish();
            }
        }
    }

    /// Draws a new picture into the recording, or the same one again when it stands still. A
    /// frame of another size stops it, as on the desktop, where the encoder takes one size.
    #[cfg(target_arch = "wasm32")]
    fn record_web_frame(&mut self) {
        if let Some(finished) = self.web_record_finished.borrow_mut().take() {
            self.record_result = Some(finished);
        }
        let Some(recorder) = &self.web_recording else {
            return;
        };
        if recorder.ended() {
            self.web_recording = None;
        } else if recorder.size != self.effects.size() {
            if let Some(recorder) = self.web_recording.take() {
                self.record_result = Some("Finishing the file".into());
                recorder.stop_early("the frame size changed");
            }
        } else if self.effects.last_outcome().new_picture || recorder.still_picture_due() {
            recorder.draw(&self.gpu, self.effects.output_frame());
        }
    }

    /// The panel's source and transport actions, in the browser.
    #[cfg(target_arch = "wasm32")]
    fn handle_web_actions(&mut self, actions: &controls::Actions) {
        if actions.toggle_record {
            self.toggle_web_record();
        }
        if actions.import {
            web_media::pick_file(&self.web_pending);
        }
        if actions.start_camera.is_some() {
            web_media::open_camera(&self.web_pending);
        }
        let Some(video) = &mut self.web_video else {
            return;
        };
        if actions.toggle_play {
            video.toggle_play();
        }
        if let Some(position) = actions.scrub.or(actions.scrub_done) {
            video.seek(position);
        }
    }

    /// Computes this frame's expression variables, then renders the live preview.
    fn render_effects(&mut self, dt: f64) {
        #[cfg(not(target_arch = "wasm32"))]
        self.feed_layer();
        // The effect's time names the frame it sees: the video's position for media (a
        // new frame only when the video moves on), the clock for test patterns.
        #[cfg(not(target_arch = "wasm32"))]
        let mut frame_time = self.time;
        #[cfg(target_arch = "wasm32")]
        let frame_time = self.feed_web_video();
        #[cfg(target_arch = "wasm32")]
        self.load_face_models();
        #[cfg(target_arch = "wasm32")]
        {
            self.effect_report = self.effects.report();
        }
        // The face variables: from the effect's report where it gives them, else the tracker's.
        #[cfg(not(target_arch = "wasm32"))]
        let tracker_needed = {
            let mut face = match (&self.tracker, &self.media) {
                (Some(tracker), Some(_)) => tracker.values(),
                _ => modulation::FACE_NONE,
            };
            self.effect_report = self.effects.report();
            let needed = modulation::apply_face_readings(
                &mut face,
                &self.face_values,
                &self.effect_report.readings,
            );
            self.face_values = face;
            if let Some(tracker) = self.tracker.as_ref().filter(|_| !needed) {
                tracker.hold_positions(face);
            }
            needed
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(media) = &mut self.media {
            // Dragging the slider shows the frame under it, with seeks rate limited.
            if let Some(scrub) = &mut media.scrub
                && let Some(position) = scrub.pending
                && scrub.last_seek.elapsed().as_millis() >= 60
            {
                scrub.pending = None;
                scrub.last_seek = Instant::now();
                media.sound = None;
                if let Err(e) = media.video.seek(position, false) {
                    self.message = Some(e.to_string());
                }
            }
            if let Err(e) = media.loop_at_end(self.sound_on) {
                self.message = Some(e.to_string());
            }

            self.counts.arrived += media.video.take_arrived_count();
            let tracker = self.tracker.as_ref().filter(|_| tracker_needed);
            let pixels =
                (self.effects).take_video_frame(&self.gpu, &mut media.video, tracker.is_some());
            if let (Some(pixels), Some(tracker)) = (pixels, tracker) {
                tracker.submit(pixels, media.video.info.size);
            }
            media.restart_sound_after_jump(self.sound_on);
            let position = media.video.position();
            frame_time = position;
            self.variables = modulation::variable_values(
                self.time,
                Some((position, media.video.info.duration)),
                media
                    .audio
                    .as_ref()
                    .map_or([0.0; 5], |a| a.levels(position)),
                self.face_values,
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            let face = self.face_values;
            #[cfg(target_arch = "wasm32")]
            let face = modulation::FACE_NONE;
            // A sender plays like a camera: no end, and its frames name their
            // own time.
            #[cfg(gpu_input)]
            let position = self.feed_sender().inspect(|&time| frame_time = time);
            #[cfg(not(gpu_input))]
            let position = None;
            self.variables = modulation::variable_values(
                self.time,
                position.map(|p| (p, f64::INFINITY)),
                [0.0; 5],
                face,
            );
        }

        let c = &self.controls;
        let values = self
            .exprs
            .apply(c.effect, c.values(), &self.variables, dt as f32);
        self.effects.render(&self.gpu, c, &values, frame_time);
        #[cfg(not(target_arch = "wasm32"))]
        self.record_frame();
        #[cfg(target_arch = "wasm32")]
        self.record_web_frame();
    }

    /// Whether a video, camera or sender is the source.
    fn has_video(&self) -> bool {
        #[cfg(gpu_input)]
        return self.media.is_some() || self.receiver.is_some();
        #[cfg(not(any(windows, target_os = "macos", target_arch = "wasm32")))]
        return self.media.is_some();
        #[cfg(target_arch = "wasm32")]
        return self.web_video.is_some();
    }

    fn is_quiet(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.quiet;
        #[cfg(target_arch = "wasm32")]
        return false;
    }

    /// Writes one recorded frame. A frame of another size, or a failed write, stops the
    /// recording and keeps what it has.
    #[cfg(not(target_arch = "wasm32"))]
    fn record_frame(&mut self) {
        #[cfg(target_os = "macos")]
        if (self.receiver.as_ref()).is_some_and(|receiver| !receiver.has_frame()) {
            return;
        }
        let Some(recording) = self.recording.as_mut() else {
            return;
        };
        let result = if self.effects.size() != recording.size {
            // A Syphon server's size isn't known before its first frame.
            if !recording.written {
                let Recording {
                    encoder,
                    path,
                    final_path,
                    ..
                } = self.recording.take().expect("matched above");
                drop(encoder);
                self.start_recording(path, final_path);
                return;
            }
            Err(video::VideoError::FrameSizeChanged)
        } else {
            match self.effects.output(&self.gpu) {
                Output::Cpu(pixels) if pixels.is_empty() => return, // no picture yet
                Output::Cpu(pixels) => recording.encoder.write(&pixels),
                Output::Gpu(pixels) => recording.encoder.write_float(&pixels),
            }
        };
        match result {
            Ok(()) => recording.written = true,
            Err(e) => {
                if let Some(recording) = self.recording.take() {
                    self.finish_recording(recording, Some(e));
                }
            }
        }
    }

    /// Starts recording, or stops and asks where to save the file.
    #[cfg(not(target_arch = "wasm32"))]
    fn toggle_record(&mut self) {
        match self.recording.take() {
            // Per process, so two windows don't share a file.
            None => self.start_recording(
                std::env::temp_dir()
                    .join(format!("vfx-preview-recording-{}.mp4", std::process::id())),
                false,
            ),
            Some(recording) => self.finish_recording(recording, None),
        }
    }

    /// Starts recording into `path`, which is the file itself with `final_path`, or a temporary one
    /// until the save prompt.
    #[cfg(not(target_arch = "wasm32"))]
    fn start_recording(&mut self, path: std::path::PathBuf, final_path: bool) {
        let size = self.effects.size();
        match video::Encoder::record(size, &path) {
            Ok(encoder) => {
                self.recording = Some(Recording {
                    encoder,
                    path,
                    size,
                    final_path,
                    written: false,
                    started: Instant::now(),
                });
                self.record_result = None;
            }
            Err(e) => self.message = Some(format!("Couldn't start recording: {e}")),
        }
    }

    /// Finishes the file, then asks where to keep it. Cancelling the save discards it. `stopped`
    /// is why the recording ended, where nobody asked it to.
    #[cfg(not(target_arch = "wasm32"))]
    fn finish_recording(&mut self, recording: Recording, stopped: Option<video::VideoError>) {
        let Recording {
            encoder,
            path,
            final_path,
            written,
            started,
            ..
        } = recording;
        // Measured here, since the save dialog can stay open for any time.
        let length = controls::final_recording_length(started.elapsed());
        let stopped = match encoder.finish_playable(&path, written) {
            Ok(failure) => stopped.or(failure),
            Err(e) => {
                let why = format!("Recording failed: {}", stopped.unwrap_or(e));
                if final_path {
                    eprintln!("preview: {why}");
                }
                self.record_result = Some(why);
                return;
            }
        };
        let stopped = stopped.map(|e| format!("Recording stopped: {e}. "));
        if final_path {
            if let Some(stopped) = stopped {
                let result = format!("{stopped}Kept {}, {length} long", path.display());
                eprintln!("preview: {result}");
                self.record_result = Some(result);
            }
            return;
        }
        let stopped = stopped.unwrap_or_default();
        let Some(out) = rfd::FileDialog::new()
            .set_title(format!("{stopped}Save the recording"))
            .set_file_name("recording.mp4")
            .add_filter("MP4 video", &["mp4"])
            .save_file()
        else {
            let _ = std::fs::remove_file(&path);
            self.record_result = Some(format!("{stopped}Recording discarded"));
            return;
        };
        // Copy, then remove: the temporary folder may be on another drive.
        self.record_result = Some(
            match std::fs::copy(&path, &out).and_then(|_| std::fs::remove_file(&path)) {
                Ok(()) => format!("{stopped}Saved {}, {length} long", out.display()),
                Err(e) => format!("Couldn't save {}: {e}", out.display()),
            },
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn handle_media_actions(&mut self, actions: &controls::Actions) {
        if actions.toggle_record {
            self.toggle_record();
        }
        if actions.import
            && let Some(path) = pick_media_file("Import a video or image")
        {
            self.open(&path, None);
        }
        if let Some(camera) = actions.start_camera
            && let Some(name) = self.cameras.get(camera)
        {
            self.open_input(video::Input::Camera(name.clone(), None), None);
        }
        if actions.refresh_cameras {
            self.cameras = video::cameras();
        }
        #[cfg(gpu_input)]
        if let Some(sender) = actions.start_sender
            && let Some(name) = self.senders.get(sender).cloned()
        {
            self.open_sender(name);
        }
        #[cfg(gpu_input)]
        if actions.refresh_cameras || self.senders_listed.elapsed() >= SENDER_LIST_INTERVAL {
            self.senders = sharing::senders();
            self.senders_listed = Instant::now();
        }
        if actions.import_layer
            && let Some(path) = pick_media_file("Import a layer: video or image")
        {
            self.open_layer(&path);
        }
        if let Some(camera) = actions.start_layer_camera
            && let Some(name) = self.cameras.get(camera).cloned()
        {
            self.open_layer_camera(name);
        }
        if actions.clear_layer {
            self.clear_layer();
        }
        if let Some(on) = actions.face_tracking {
            self.tracker = None;
            if on {
                match face::Tracker::start() {
                    Ok(tracker) => self.tracker = Some(tracker),
                    Err(e) => self.message = Some(e.to_string()),
                }
            }
        }
        if let Some(on) = actions.sound {
            self.sound_on = on;
            if let Some(media) = &mut self.media {
                media.sound = (on && media.video.playing())
                    .then(|| video::SoundPlayer::play(&media.video.info, media.video.position()))
                    .flatten();
            }
        }
        if actions.toggle_play {
            self.toggle_play();
        }
        let Some(media) = &mut self.media else {
            return;
        };
        if let Some(position) = actions.scrub {
            let resume = media.video.playing();
            let scrub = media.scrub.get_or_insert_with(|| Scrub {
                resume,
                shown: position,
                pending: None,
                last_seek: Instant::now(),
            });
            scrub.shown = position;
            scrub.pending = Some(position);
        }
        if let Some(position) = actions.scrub_done {
            let resume = media
                .scrub
                .take()
                .map_or_else(|| media.video.playing(), |s| s.resume);
            if let Err(e) = media.seek(position, resume, self.sound_on) {
                self.message = Some(e.to_string());
            }
        }
    }

    /// A key the panel didn't take, as segcam 1.1's keys where one maps onto a parameter.
    fn handle_key(&mut self, key: &Key) {
        let Key::Character(key) = key else {
            return;
        };
        match key.as_str() {
            "c" => self.effects.clear_history(&self.gpu),
            "h" => self.panel_hidden = !self.panel_hidden,
            "m" => self.controls.flip_toggle("mirror"),
            "l" => self.controls.flip_toggle("labels"),
            "i" => self.controls.flip_toggle("invert"),
            "a" => self.controls.flip_toggle("auto_level"),
            "[" => self.controls.step_primary(-1.0),
            "]" => self.controls.step_primary(1.0),
            _ => {}
        }
    }

    /// Plays or pauses a video file (not a webcam).
    #[cfg(not(target_arch = "wasm32"))]
    fn toggle_play(&mut self) {
        if let Some(media) = &mut self.media
            && media.video.info.file().is_some()
        {
            let (position, play) = (media.video.position(), !media.video.playing());
            if let Err(e) = media.seek(position, play, self.sound_on) {
                self.message = Some(e.to_string());
            }
        }
    }

    /// Whether the shared device is lost. Everything shown came through it, so nothing more can
    /// draw and the picture would freeze with no word why: this says so once, where it can be
    /// seen, and keeps what a recording has so far.
    #[cfg(target_arch = "wasm32")]
    fn device_lost(&mut self) -> bool {
        let Some(why) = self.gpu.faults().lost() else {
            return false;
        };
        if !std::mem::replace(&mut self.device_lost_reported, true) {
            let mut message = format!("The GPU was lost ({why}). Reload the page.");
            if let Some(recorder) = self.web_recording.take() {
                recorder.finish();
                message += " The recording so far goes to your downloads.";
            }
            show_startup_message(&message);
        }
        true
    }

    /// Whether the window has a device that isn't lost.
    fn device_working(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if self.reopening.outage.is_some() {
            return false;
        }
        self.gpu.faults().lost().is_none()
    }

    /// A draw that survives what a lost device can panic on after its loss was recorded, such as
    /// a staging buffer in egui, so the next draw can act on it. Other panics go on as panics.
    fn draw_guarded(&mut self) {
        let drawn = catch_unwind(AssertUnwindSafe(|| self.draw()));
        if let Err(panic) = drawn
            && self.device_working()
        {
            resume_unwind(panic);
        }
    }

    /// Tells the panel where the pointer is when it comes back into the window. egui-winit forgets
    /// the position when the pointer leaves and drops presses until it hears a new one, while
    /// winit on Windows reports no move to the pixel the pointer left at. So a click there without
    /// moving, as after another window has covered the pointer, would do nothing. A real move
    /// follows this straight away when the pointer came back somewhere else.
    #[cfg(windows)]
    fn restore_cursor_position(&mut self, event: &WindowEvent) {
        match *event {
            WindowEvent::CursorMoved { position, .. } => self.cursor_position = Some(position),
            WindowEvent::CursorEntered { device_id } => {
                if let Some(position) = self.cursor_position {
                    let _ = self.egui_state.on_window_event(
                        &self.window,
                        &WindowEvent::CursorMoved {
                            device_id,
                            position,
                        },
                    );
                }
            }
            _ => {}
        }
    }

    fn draw(&mut self) {
        #[cfg(target_arch = "wasm32")]
        if self.device_lost() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.device_out() {
            // Nothing paces the loop now that nothing presents.
            std::thread::sleep(OUTAGE_LOOP_WAIT);
            return;
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        if self.controls.animate {
            self.time += dt;
        }

        self.render_effects(dt);
        #[cfg(not(target_arch = "wasm32"))]
        if self.quiet {
            // Nothing paces a hidden window, so wait for the GPU before the next frame. A device
            // lost now is reported on the next draw.
            let _ = vfx_core::poll_device(&self.gpu.device, wgpu::PollType::wait_indefinitely());
            let rendered = self.effects.last_outcome();
            if !rendered.new_picture || rendered.repeat {
                std::thread::sleep(QUIET_IDLE_WAIT);
            }
        }
        let stats = {
            let rendered = self.effects.last_outcome();
            self.counts.rendered += u64::from(rendered.counts_as_rendered());
            self.counts.render_time += rendered.counted_time().unwrap_or_default();
            self.picture_awaiting_present |= rendered.new_picture;
            let source = if self.has_video() {
                stats::SourceKind::Video
            } else if self.effects.source_name().is_some() {
                stats::SourceKind::Still
            } else {
                stats::SourceKind::Pattern
            };
            let shown = stats::ShownEffect {
                effect: self.effects.name(),
                slug: self.effects.slug(),
                on_cpu: self.effects.on_cpu(),
                source,
                size: self.effects.size(),
            };
            self.stats.sample(
                self.counts,
                rendered.counted_time(),
                shown,
                &self.effect_report,
            )
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.count_frame(&stats);
        #[cfg(not(target_arch = "wasm32"))]
        if self.quiet {
            return;
        }

        let input = self.egui_state.take_egui_input(&self.window);
        let (display_texture, display_size) = (self.display_texture, self.display_size);
        #[cfg(not(target_arch = "wasm32"))]
        let (video, sound_on, cameras) = (
            self.media
                .as_ref()
                .is_some_and(|m| m.video.info.file().is_some()),
            self.sound_on,
            self.cameras.as_slice(),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let playback = self
            .media
            .as_ref()
            .filter(|m| m.video.info.file().is_some())
            .map(|m| controls::Playback {
                position: m
                    .scrub
                    .as_ref()
                    .map_or_else(|| m.video.position(), |s| s.shown),
                duration: m.video.info.duration,
                playing: m
                    .scrub
                    .as_ref()
                    .map_or_else(|| m.video.playing(), |s| s.resume),
            });
        #[cfg(target_arch = "wasm32")]
        let (video, sound_on, cameras) = (false, false, &web_media::CAMERAS[..]);
        #[cfg(target_arch = "wasm32")]
        let playback =
            self.web_video
                .as_ref()
                .filter(|v| !v.is_camera())
                .map(|v| controls::Playback {
                    position: v.position(),
                    duration: v.duration(),
                    playing: v.playing(),
                });
        let status = PanelStatus {
            source_name: self.effects.source_name(),
            message: self.message.as_deref(),
            video,
            sound_on,
            #[cfg(not(target_arch = "wasm32"))]
            recording: self.recording.as_ref().map(|r| r.started.elapsed()),
            #[cfg(target_arch = "wasm32")]
            recording: self.web_recording.as_ref().map(|r| r.elapsed()),
            record_result: self.record_result.as_deref(),
            cameras,
            #[cfg(gpu_input)]
            senders: &self.senders,
            #[cfg(not(target_arch = "wasm32"))]
            face_tracking: self.tracker.is_some(),
            playback,
            layers: self.effects.layers(),
            layer_name: self.effects.layer_name(),
        };
        let controls = &mut self.controls;
        let view = &mut self.view;
        let exprs = &mut self.exprs;
        let variables = &self.variables;
        let mut actions = controls::Actions::default();
        let panel_hidden = self.panel_hidden;
        let mut output = self.egui.run_ui(input, |ui| {
            if !panel_hidden {
                // Added first, so it runs the window's full width under the controls.
                egui::Panel::bottom("status")
                    .resizable(false)
                    .show(ui, |ui| stats::bar(ui, &stats));
                egui::Panel::right("controls")
                    .resizable(false)
                    .exact_size(320.0)
                    .show(ui, |ui| {
                        actions = controls::panel(ui, controls, exprs, variables, &status)
                    });
            }
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(egui::Color32::from_gray(18)))
                .show(ui, |ui| {
                    show_output(ui, display_texture, display_size, controls, view)
                });
        });
        if actions.use_pattern {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.media = None;
            }
            #[cfg(gpu_input)]
            {
                self.receiver = None;
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.web_video = None;
            }
            self.effects.use_pattern_source(&self.gpu);
            self.message = None;
            self.refresh_display_texture();
        }
        if actions.clear_history {
            self.effects.clear_history(&self.gpu);
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.handle_media_actions(&actions);
        #[cfg(target_arch = "wasm32")]
        self.handle_web_actions(&actions);
        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);
        // Apply texture updates before anything can skip the frame: egui sends each
        // update once (the font atlas only on the first frame), so a skipped update is
        // lost and text and fills disappear.
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
            }
        }
        // Freed here too, so the frame can't skip them. Clearing them stops egui's
        // TexturesDelta from panicking on drop (a debug check) when frames are skipped.
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        output.textures_delta.clear();

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => {
                let size = self.window.inner_size();
                self.resize(size.width, size.height);
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let jobs = self.egui.tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        let mut commands = self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &jobs,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.egui_renderer
                .render(&mut pass.forget_lifetime(), &jobs, &screen);
        }
        commands.push(encoder.finish());
        self.gpu.queue.submit(commands);
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
        self.counts.screen += u64::from(self.picture_awaiting_present);
        #[cfg(target_arch = "wasm32")]
        if self.picture_awaiting_present {
            self.first_picture.get_or_insert_with(Instant::now);
        }
        self.picture_awaiting_present = false;
    }
}

/// The preview's zoom and pan. Zoom 1 fits the image to the area; pan moves the image's
/// centre away from the area's, in points.
#[derive(Clone, Copy)]
struct View {
    zoom: f32,
    pan: egui::Vec2,
}

impl Default for View {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
        }
    }
}

const MAX_ZOOM: f32 = 32.0;

/// The effects output, fitted into the central area and zoomed and panned by `view`.
///
/// Dragging pans. Two-finger zoom (a touch gesture, or ctrl-scroll) zooms about the pointer.
/// Right-click resets. A plain click, without a drag, sets the effect's point parameter (the
/// vignette's centre, say), wherever the image is.
fn show_output(
    ui: &mut egui::Ui,
    display_texture: egui::TextureId,
    size: (u32, u32),
    controls: &mut Controls,
    view: &mut View,
) {
    // The image fits inside a margin, but once zoomed it may run to the panel's edges.
    let full = ui.available_rect_before_wrap();
    let area = full.shrink(12.0);
    let aspect = size.0 as f32 / size.1 as f32;
    let fit = if area.width() / area.height() > aspect {
        egui::vec2(area.height() * aspect, area.height())
    } else {
        egui::vec2(area.width(), area.width() / aspect)
    };
    let response = ui.allocate_rect(full, egui::Sense::click_and_drag());
    let touching = ui.input(|i| i.multi_touch().is_some());

    if response.secondary_clicked() {
        *view = View::default();
    } else if response.hovered() || response.dragged() {
        // Zoom about the pointer, keeping the image point under it where it is.
        let anchor = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| full.contains(*p))
            .unwrap_or(area.center());
        let factor = ui.input(|i| i.zoom_delta());
        if factor != 1.0 {
            let zoom = (view.zoom * factor).clamp(1.0, MAX_ZOOM);
            let offset = (anchor - (area.center() + view.pan)) / (fit * view.zoom);
            let centre = anchor - offset * fit * zoom;
            view.zoom = zoom;
            view.pan = centre - area.center();
        }

        if response.dragged_by(egui::PointerButton::Primary) {
            view.pan += response.drag_delta();
        }
    }

    // Keep the image covering the area, so it can't be dragged off into the gutter.
    let half_overhang = ((fit * view.zoom - full.size()) * 0.5).max(egui::Vec2::ZERO);
    view.pan = egui::vec2(
        view.pan.x.clamp(-half_overhang.x, half_overhang.x),
        view.pan.y.clamp(-half_overhang.y, half_overhang.y),
    );

    let rect = egui::Rect::from_center_size(area.center() + view.pan, fit * view.zoom);
    ui.painter_at(full).image(
        display_texture,
        rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        egui::Color32::WHITE,
    );
    if !touching
        && response.clicked()
        && let Some(p) = response.interact_pointer_pos()
    {
        let n = (p - rect.min) / rect.size();
        controls.place_point([n.x.clamp(0.0, 1.0), n.y.clamp(0.0, 1.0)]);
    }
}

/// Sent when the (async, on the web) GPU setup finishes.
enum GpuSetup {
    Preview(Box<Preview>),
    Failed(DeviceError),
}

struct App {
    proxy: EventLoopProxy<GpuSetup>,
    preview: Option<Preview>,
    starting: bool,
    start: StartOptions,
    /// Why a scripted run couldn't start.
    #[cfg(not(target_arch = "wasm32"))]
    failed: Option<String>,
}

impl App {
    fn new(proxy: EventLoopProxy<GpuSetup>, start: StartOptions) -> Self {
        Self {
            proxy,
            preview: None,
            starting: false,
            start,
            #[cfg(not(target_arch = "wasm32"))]
            failed: None,
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
fn window_attributes(start: &StartOptions) -> winit::window::WindowAttributes {
    let attributes = Window::default_attributes().with_title("VFX Preview");
    #[cfg(not(target_arch = "wasm32"))]
    let attributes = attributes
        .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 820.0))
        .with_visible(!start.quiet);
    // On the web, winit makes a canvas; the page's CSS sizes it to the window.
    #[cfg(target_arch = "wasm32")]
    let attributes = {
        use winit::platform::web::WindowAttributesExtWebSys;
        attributes.with_append(true)
    };
    attributes
}

fn new_wgpu_instance(
    display: winit::event_loop::OwnedDisplayHandle,
    #[cfg(not(target_arch = "wasm32"))] backends: wgpu::Backends,
) -> wgpu::Instance {
    #[allow(unused_mut)]
    let mut descriptor = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display));
    // WebGPU where the browser has it, WebGL2 otherwise (the fallback is in `new`).
    #[cfg(target_arch = "wasm32")]
    {
        descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    }
    // The D3D12 validation layer changes what DirectML finds in the same process, so it is on
    // only with WGPU_VALIDATION=1. Face models run beside this device.
    #[cfg(not(target_arch = "wasm32"))]
    {
        descriptor.flags =
            (wgpu::InstanceFlags::from_build_config() - wgpu::InstanceFlags::VALIDATION).with_env();
        descriptor.backends = backends;
        descriptor.backend_options = Gpu::backend_options();
    }
    wgpu::Instance::new(descriptor)
}

/// What to start with: `vfx-preview [--effect segcam] [clip.mp4]` and the
/// other flags of [`script::USAGE`] on the desktop, `?effect=segcam` in the
/// page's address on the web.
#[cfg(not(target_arch = "wasm32"))]
type StartOptions = script::Options;

#[cfg(target_arch = "wasm32")]
#[derive(Default)]
struct StartOptions {
    effect: Option<String>,
}

#[cfg(target_arch = "wasm32")]
fn start_options() -> StartOptions {
    let search = web_sys::window()
        .and_then(|w| w.location().search().ok())
        .unwrap_or_default();
    let effect = search
        .trim_start_matches('?')
        .split('&')
        .find_map(|pair| pair.strip_prefix("effect="))
        .map(str::to_owned);
    StartOptions { effect }
}

/// Shows a message in the page (web) or on stderr (native).
fn show_startup_message(message: &str) {
    #[cfg(target_arch = "wasm32")]
    if let Some(status) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("status"))
    {
        status.set_text_content(Some(message));
        return;
    }
    eprintln!("{message}");
}

impl ApplicationHandler<GpuSetup> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.preview.is_some() || self.starting {
            return;
        }
        self.starting = true;
        let window = match event_loop.create_window(window_attributes(&self.start)) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                show_startup_message(&format!("Couldn't create a window: {e}"));
                event_loop.exit();
                return;
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let instance = part_instance(
            event_loop.owned_display_handle(),
            request_parts(&device_request(self.start.gpu.as_deref()))[0].backends(),
        );
        #[cfg(target_arch = "wasm32")]
        let instance = new_wgpu_instance(event_loop.owned_display_handle());
        let setup = Preview::new(
            window,
            instance,
            #[cfg(not(target_arch = "wasm32"))]
            self.start.gpu.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            event_loop.owned_display_handle(),
        );
        let proxy = self.proxy.clone();
        let finish = move |result: Result<Preview, DeviceError>| {
            let _ = proxy.send_event(match result {
                Ok(preview) => GpuSetup::Preview(Box::new(preview)),
                Err(e) => GpuSetup::Failed(e),
            });
        };
        #[cfg(not(target_arch = "wasm32"))]
        finish(pollster::block_on(setup));
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move { finish(setup.await) });
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: GpuSetup) {
        match event {
            GpuSetup::Preview(mut preview) => {
                show_startup_message("");
                let start = std::mem::take(&mut self.start);
                if let Some(name) = &start.effect {
                    match catalog::find_slug(name) {
                        Some(effect) => preview.controls.effect = effect,
                        None => preview.message = Some(format!("No effect called {name}")),
                    }
                }
                // The other flags; `vfx-preview clip.mp4` (or "Open with") starts with that file.
                #[cfg(not(target_arch = "wasm32"))]
                if let Err(e) = preview.apply_start_options(&start) {
                    self.failed = Some(e.to_string());
                    event_loop.exit();
                    return;
                }
                #[cfg(not(target_arch = "wasm32"))]
                if preview.quiet {
                    // A hidden window gets no redraws; `about_to_wait` draws instead.
                    event_loop.set_control_flow(ControlFlow::Poll);
                }
                preview.window.request_redraw();
                self.preview = Some(*preview);
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuSetup::Failed(e) => {
                self.failed = Some(e.to_string());
                event_loop.exit();
            }
            #[cfg(target_arch = "wasm32")]
            GpuSetup::Failed(e) => {
                show_startup_message(&format!(
                    "VFX Preview couldn't start on WebGPU or WebGL2 ({e}). \
                     Try a current Chrome, Edge or Safari."
                ));
                let _ = event_loop;
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(preview) = self.preview.as_mut() else {
            // The window is up before its device is open.
            if matches!(event, WindowEvent::CloseRequested) {
                event_loop.exit();
            }
            return;
        };
        #[cfg(windows)]
        preview.restore_cursor_position(&event);
        let consumed = preview
            .egui_state
            .on_window_event(&preview.window, &event)
            .consumed;
        // Nothing that makes GPU objects runs during an outage. A new device picks up the window's
        // size, and a key or a dropped file in the gap is dropped.
        #[cfg(not(target_arch = "wasm32"))]
        let device_out = preview.reopening.outage.is_some();
        #[cfg(target_arch = "wasm32")]
        let device_out = false;
        match event {
            WindowEvent::CloseRequested => {
                #[cfg(not(target_arch = "wasm32"))]
                preview.finish_recording_on_quit();
                event_loop.exit();
            }
            WindowEvent::Resized(size) if !device_out => preview.resize(size.width, size.height),
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::DroppedFile(path) if !device_out => preview.open(&path, None),
            // Escape quits the native app; a web page shouldn't close itself.
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::KeyboardInput { event, .. }
                if !consumed
                    && event.state == ElementState::Pressed
                    && event.logical_key == Key::Named(NamedKey::Escape) =>
            {
                preview.finish_recording_on_quit();
                event_loop.exit();
            }
            // Space plays and pauses a video, unless a text box has the keyboard.
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::KeyboardInput { event, .. }
                if !consumed
                    && !preview.egui.egui_wants_keyboard_input()
                    && event.state == ElementState::Pressed
                    && !event.repeat
                    && event.logical_key == Key::Named(NamedKey::Space) =>
            {
                preview.toggle_play();
            }
            WindowEvent::KeyboardInput { event, .. }
                if !consumed
                    && !device_out
                    && !preview.egui.egui_wants_keyboard_input()
                    && event.state == ElementState::Pressed =>
            {
                preview.handle_key(&event.logical_key);
            }
            WindowEvent::RedrawRequested if !preview.is_quiet() => {
                preview.draw_guarded();
                #[cfg(not(target_arch = "wasm32"))]
                if preview.run_finished {
                    preview.finish_scripted_run();
                    if let Some(why) = preview.fatal.take() {
                        self.failed = Some(why);
                    }
                    event_loop.exit();
                    return;
                }
                // Asked for here too, not only in `about_to_wait`: while the window is moved or
                // resized, or its title bar held, Windows runs a loop of its own and
                // `about_to_wait` waits for it to end, but a redraw asked for while drawing
                // still comes.
                preview.window.request_redraw();
            }
            _ => {}
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(preview) = self.preview.as_mut() else {
            return;
        };
        #[cfg(not(target_arch = "wasm32"))]
        if preview.quiet {
            preview.draw_guarded();
            if preview.run_finished {
                preview.finish_scripted_run();
                // The loop can draw once more after asking to exit, with nothing left to take.
                if let Some(why) = preview.fatal.take() {
                    self.failed = Some(why);
                }
                event_loop.exit();
            }
            return;
        }
        preview.window.request_redraw();
    }
}

/// Opens the preview on `entries`: a window on the desktop, the page's canvas on the web. Ends the
/// process when the window closes, and returns only without having opened one.
#[cfg(not(target_arch = "wasm32"))]
pub fn run(entries: Vec<catalog::Entry>) -> Result<(), Box<dyn std::error::Error>> {
    catalog::set(entries);
    let start = match script::parse(std::env::args_os().skip(1)) {
        Ok(start) => start,
        Err(e) => fail(&format!("{e}\n\n{}", script::USAGE)),
    };
    if start.help || start.list {
        print!(
            "{}",
            if start.help {
                script::USAGE.to_owned()
            } else {
                script::effects_listing()
            }
        );
        return Ok(());
    }
    video::kill_children_on_exit();
    let event_loop = EventLoop::with_user_event().build()?;
    let mut app = App::new(event_loop.create_proxy(), start);
    let ran = event_loop.run_app(&mut app);
    let failed = app.failed.take();
    // Dropped first, so its ffmpeg children stop.
    drop(app);
    if let Some(e) = failed {
        fail(&e);
    }
    if let Err(e) = ran {
        fail(&e.to_string());
    }
    vfx_core::background::exit(0)
}

/// Ends a scripted run that can't go on, with its reason and exit code 2.
#[cfg(not(target_arch = "wasm32"))]
fn fail(why: &str) -> ! {
    eprintln!("vfx-preview: {why}");
    vfx_core::background::exit(2)
}

/// Opens the preview on `entries` in the page's canvas; called from the web entry point.
#[cfg(target_arch = "wasm32")]
pub fn run(entries: Vec<catalog::Entry>) {
    use winit::platform::web::EventLoopExtWebSys;
    catalog::set(entries);
    // A panic ends the page's loop, so the page has to say so or the picture just freezes.
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        show_startup_message(&format!("VFX Preview stopped: {info}. Reload the page."));
    }));
    let event_loop = EventLoop::with_user_event().build().expect("event loop");
    let app = App::new(event_loop.create_proxy(), start_options());
    event_loop.spawn_app(app);
}

/// A recording in progress: the output so far, in a temporary file until it's saved.
#[cfg(not(target_arch = "wasm32"))]
struct Recording {
    encoder: video::Encoder,
    path: std::path::PathBuf,
    /// The frame size it was started at; ffmpeg needs every frame to be this size.
    size: (u32, u32),
    /// `--record`: `path` is where it stays, with no save prompt.
    final_path: bool,
    /// A frame went to the encoder, which takes one size.
    written: bool,
    started: Instant,
}

/// A second input for effects that read a layer: a video or webcam fitted to the frame, or
/// a still image. Its frames go into the effect's layer, which the frame size decides.
#[cfg(not(target_arch = "wasm32"))]
enum Layer {
    Off,
    Video(Box<video::Video>),
    Still {
        image: image::RgbaImage,
        /// The size the still was last written at, so it's refitted when the frame changes.
        fed: Option<(u32, u32)>,
    },
}

/// A still image fitted into `size`, with transparent padding, as float RGBA.
#[cfg(not(target_arch = "wasm32"))]
fn fit_still(image: &image::RgbaImage, size: (u32, u32)) -> Vec<f32> {
    let scale = (size.0 as f32 / image.width() as f32).min(size.1 as f32 / image.height() as f32);
    let w = ((image.width() as f32 * scale) as u32).clamp(1, size.0);
    let h = ((image.height() as f32 * scale) as u32).clamp(1, size.1);
    let small = image::imageops::resize(image, w, h, image::imageops::FilterType::Triangle);
    let mut canvas = image::RgbaImage::new(size.0, size.1);
    image::imageops::overlay(
        &mut canvas,
        &small,
        i64::from((size.0 - w) / 2),
        i64::from((size.1 - h) / 2),
    );
    canvas.as_raw().iter().map(|&b| b as f32 / 255.0).collect()
}

/// Why the command line's options could not be applied.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, thiserror::Error)]
enum StartError {
    /// A message the panel would show, returned as an error in a scripted run.
    #[error("{0}")]
    Status(String),
    #[error("--size {}x{}: this GPU's limit is {limit}", size.0, size.1)]
    SizeLimit { size: (u32, u32), limit: u32 },
    #[error("--param {0}: no such parameter; --list shows them")]
    NoParam(String),
    #[error("{name}: {source}")]
    Param {
        name: String,
        source: vfx_core::ParamError,
    },
    #[error("Spout is Windows only, and Syphon macOS only")]
    SharingUnsupported,
    #[error(transparent)]
    Script(#[from] script::ScriptError),
    #[error(transparent)]
    Tracker(#[from] face::TrackerError),
    #[cfg(windows)]
    #[error(transparent)]
    Sender(#[from] sharing::SenderNotFound),
}

/// Why a layer source did not open.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, thiserror::Error)]
enum LayerError {
    #[error(transparent)]
    Image(#[from] image::ImageError),
    #[error(transparent)]
    Video(#[from] video::VideoError),
}

#[cfg(not(target_arch = "wasm32"))]
impl Preview {
    /// Applies the command line's flags beyond `--effect`. Mistakes in a scripted run are
    /// errors; otherwise they show in the panel.
    fn apply_start_options(&mut self, start: &script::Options) -> Result<(), StartError> {
        let scripted = start.scripted();
        if scripted && let Some(message) = self.message.take() {
            return Err(StartError::Status(message));
        }
        if let Some(size) = start.size {
            let limit = self.gpu.device.limits().max_texture_dimension_2d;
            if size.0 > limit || size.1 > limit {
                return Err(StartError::SizeLimit { size, limit });
            }
            self.effects.set_pattern_size(&self.gpu, size);
            self.refresh_display_texture();
        }
        match &start.input {
            // Interactive runs start on the default camera; scripted ones keep the pattern.
            None if !scripted => {
                if let Some(name) = video::default_camera(&self.cameras) {
                    self.open_input(video::Input::Camera(name, None), start.size);
                }
            }
            None => {}
            Some(script::Source::Pattern(name)) => {
                self.controls.pattern = script::pattern_index(name)?
            }
            Some(script::Source::Camera(name)) => {
                let camera = script::camera_name(&self.cameras, name)?;
                self.open_input(video::Input::Camera(camera, None), start.size);
            }
            Some(script::Source::File(path)) => self.open(path, start.size),
            #[cfg(windows)]
            Some(script::Source::Spout(name)) => {
                // A sender named in full may start after the preview.
                let sender = sharing::sender_name(&self.senders, name).or_else(|e| {
                    if name.is_empty() {
                        Err(e)
                    } else {
                        Ok(name.clone())
                    }
                })?;
                self.open_sender(sender);
            }
            // The servers haven't answered yet, so the receiver looks for it.
            #[cfg(target_os = "macos")]
            Some(script::Source::Syphon(name)) => self.open_sender(name.clone()),
            #[cfg(not(windows))]
            Some(script::Source::Spout(_)) => return Err(StartError::SharingUnsupported),
            #[cfg(not(target_os = "macos"))]
            Some(script::Source::Syphon(_)) => return Err(StartError::SharingUnsupported),
        }
        if scripted && let Some(message) = self.message.take() {
            return Err(StartError::Status(message));
        }
        if let Some(mode) = &start.mode {
            let (name, value) = script::mode_param(self.controls.specs(), mode)?;
            self.set_param(name, value)?;
        }
        for (name, text) in &start.params {
            let spec = self
                .controls
                .specs()
                .iter()
                .find(|s| s.name == name)
                .copied()
                .ok_or_else(|| StartError::NoParam(name.clone()))?;
            self.set_param(name, script::parse_value(&spec, text)?)?;
        }
        if start.detect_faces {
            self.tracker = Some(face::Tracker::start()?);
        }
        if start.stats || start.stop.is_some() {
            self.meter = Some(script::Meter::new(start.stats, start.stop));
        }
        if let Some(path) = &start.record {
            self.start_recording(path.clone(), true);
            if let Some(message) = self.message.take() {
                return Err(StartError::Status(message));
            }
        }
        self.quiet = start.quiet;
        self.forced_losses = start.forced_losses.clone();
        self.forced_losses
            .sort_by(|a, b| b.after_seconds.total_cmp(&a.after_seconds));
        self.started = Instant::now();
        Ok(())
    }

    fn set_param(&mut self, name: &str, value: vfx_core::ParamValue) -> Result<(), StartError> {
        let effect = self.controls.effect;
        self.controls.params[effect]
            .set(name, value)
            .map_err(|source| StartError::Param {
                name: name.to_owned(),
                source,
            })
    }

    fn count_frame(&mut self, stats: &stats::Snapshot) {
        if let Some(meter) = &mut self.meter {
            self.run_finished |= meter.frame(stats);
        }
    }

    /// Feeds the layer from a file: an image is held and fitted, a video plays fitted.
    fn open_layer(&mut self, path: &std::path::Path) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let is_image = matches!(
            path.extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("png" | "jpg" | "jpeg")
        );
        let layer = if is_image {
            image::open(path)
                .map(|img| Layer::Still {
                    image: img.to_rgba8(),
                    fed: None,
                })
                .map_err(LayerError::from)
        } else {
            video::Video::open_fitted(
                video::Input::File(path.to_path_buf()),
                self.effects.size(),
                None,
            )
            .map(|video| Layer::Video(Box::new(video)))
            .map_err(LayerError::from)
        };
        self.set_layer(layer, name);
    }

    /// Feeds the layer from a webcam.
    fn open_layer_camera(&mut self, camera: String) {
        let input = video::Input::Camera(camera.clone(), None);
        let layer = video::Video::open_fitted(input, self.effects.size(), None)
            .map(|video| Layer::Video(Box::new(video)))
            .map_err(LayerError::from);
        self.set_layer(layer, format!("Webcam: {camera}"));
    }

    fn set_layer(&mut self, layer: Result<Layer, LayerError>, name: String) {
        match layer {
            Ok(layer) => {
                self.layer = layer;
                self.effects.set_layer_name(name);
            }
            Err(e) => self.message = Some(format!("Couldn't open layer {name}: {e}")),
        }
    }

    fn clear_layer(&mut self) {
        self.layer = Layer::Off;
        self.effects.clear_layer();
    }

    /// Keeps the layer in step with the frame: refits it when the frame changes size, loops
    /// a file, and writes its newest frame.
    fn feed_layer(&mut self) {
        let size = self.effects.size();
        let refit = match &self.layer {
            Layer::Video(video) if video.info.size != size => Some(video.info.clone()),
            _ => None,
        };
        if let Some(info) = refit {
            // Closed first: a camera may not open twice.
            self.layer = Layer::Off;
            match video::Video::start_fitted(info, size) {
                Ok(video) => self.layer = Layer::Video(Box::new(video)),
                Err(e) => {
                    self.message = Some(e.to_string());
                    self.clear_layer();
                }
            }
        }
        match &mut self.layer {
            Layer::Off => {}
            Layer::Video(video) => {
                if video.ended()
                    && let Err(e) = video.seek(0.0, true)
                {
                    self.message = Some(e.to_string());
                }
                self.effects.take_layer_frame(&self.gpu, video);
            }
            Layer::Still { image, fed } => {
                if *fed != Some(size) {
                    *fed = Some(size);
                    self.effects.write_layer(&self.gpu, &fit_still(image, size));
                }
            }
        }
    }
}

/// How long the loop waits between looks at a device that's out, which is how often it answers
/// the window's events meanwhile.
#[cfg(not(target_arch = "wasm32"))]
const OUTAGE_LOOP_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// How long a hidden window's loop waits after a draw with no new picture, such as a video
/// between its frames. Without it the loop would draw and submit the same picture thousands of
/// times a second, a load no host puts on the GPU.
#[cfg(not(target_arch = "wasm32"))]
const QUIET_IDLE_WAIT: std::time::Duration = std::time::Duration::from_millis(1);

/// How long a scripted run waits for a new device: its `--frames` would otherwise never come.
#[cfg(not(target_arch = "wasm32"))]
const SCRIPTED_OUTAGE_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// What opens a new device after a loss, and how many losses there have been.
#[cfg(not(target_arch = "wasm32"))]
struct Reopening {
    display: winit::event_loop::OwnedDisplayHandle,
    gpu_choice: Option<String>,
    backoff: vfx_core::ReopenBackoff,
    device_opened_at: Instant,
    /// Whether the device lost was a software one, which is all a new one has to be then too.
    lost_adapter_info: Option<wgpu::AdapterInfo>,
    outage: Option<Outage>,
    losses: u32,
    forced_losses_fired: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl Reopening {
    fn new(display: winit::event_loop::OwnedDisplayHandle, gpu_choice: Option<String>) -> Self {
        Self {
            display,
            gpu_choice,
            backoff: Default::default(),
            device_opened_at: Instant::now(),
            lost_adapter_info: None,
            outage: None,
            losses: 0,
            forced_losses_fired: 0,
        }
    }
}

/// From a device's loss until the next one opens.
#[cfg(not(target_arch = "wasm32"))]
struct Outage {
    why: String,
    since: Instant,
    tries: u32,
    next_try: Instant,
    /// The try under way, on its own thread: a driver coming back from a reset can take seconds to
    /// answer, and the window's events go on meanwhile.
    opening: Option<std::sync::mpsc::Receiver<Result<OpenedDevice, DeviceError>>>,
    /// The effects' state in RAM, for the next device.
    released: Option<effects::Released>,
    /// Whether the face tracker ran, to start it again on the next device.
    tracking: bool,
    /// Drops everything made on the lost device. The first try waits for it, up to
    /// [`RETIRE_WAIT`]: D3D12 offers the adapter again only once every object on
    /// the removed device is gone.
    retiring: Option<std::thread::JoinHandle<()>>,
}

/// How long the first try waits for the lost device's objects to drop, in case
/// a drop hangs in the driver.
#[cfg(not(target_arch = "wasm32"))]
const RETIRE_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// A new device for the window.
#[cfg(not(target_arch = "wasm32"))]
struct OpenedDevice {
    surface: wgpu::Surface<'static>,
    adapter: wgpu::Adapter,
    gpu: Gpu,
}

/// Reopening the device in place. Native only: a browser's device takes async calls and its canvas
/// has rules of its own, so the web build says to reload.
#[cfg(not(target_arch = "wasm32"))]
impl Preview {
    /// Whether the device is out, moving the outage on if it is: starts one on a loss, tries for a
    /// new device on the backoff, and puts a new device in place.
    fn device_out(&mut self) -> bool {
        self.force_due_loss();
        if self.reopening.outage.is_none() {
            // Some losses only show up in a poll, and the frame's readbacks don't always poll. Not
            // during an outage: on Vulkan a poll of the lost device panics, each with a log line.
            let _ = vfx_core::poll_device(&self.gpu.device, wgpu::PollType::Poll);
            let Some(why) = self.gpu.faults().lost() else {
                return false;
            };
            self.start_outage(why);
        }
        self.keep_sources_moving();
        self.try_to_reopen();
        self.reopening.outage.is_some()
    }

    /// Fires the next `--lose-gpu` loss once it's due.
    fn force_due_loss(&mut self) {
        let due = (self.forced_losses.last())
            .filter(|loss| self.started.elapsed().as_secs_f64() >= loss.after_seconds)
            .filter(|_| self.reopening.outage.is_none())
            .copied();
        let Some(loss) = due else {
            return;
        };
        self.forced_losses.pop();
        self.reopening.forced_losses_fired += 1;
        eprintln!("preview: losing the GPU: {:?}", loss.kind);
        match loss.kind {
            script::LossKind::Destroy => self.gpu.device.destroy(),
            script::LossKind::Removed => {
                if let Err(e) = vfx_host::remove_d3d12_device(&self.gpu.device) {
                    self.reopening.forced_losses_fired -= 1;
                    eprintln!("preview: --lose-gpu removed: {e}");
                }
            }
        }
    }

    /// Drops everything made on the lost device and tries for a new one once that's
    /// done. Says so where it can be seen. Nothing asks anyone anything: a show has
    /// nobody to answer.
    fn start_outage(&mut self, why: String) {
        self.reopening.losses += 1;
        let lost_adapter_info = self.gpu.device.adapter_info();
        let tracking = self.tracker.is_some();
        let (released, retiring) = self.release_device();
        let reopening = &mut self.reopening;
        reopening.backoff.lost(reopening.device_opened_at.elapsed());
        reopening.lost_adapter_info = Some(lost_adapter_info);
        eprintln!("preview: the GPU was lost ({why}); reopening");
        self.window
            .set_title(&format!("VFX Preview: the GPU was lost ({why}), reopening"));
        let now = Instant::now();
        reopening.outage = Some(Outage {
            why,
            since: now,
            tries: 0,
            next_try: now,
            opening: None,
            released: Some(released),
            tracking,
            retiring,
        });
    }

    /// Splits off what's in RAM and drops everything made on the device on a
    /// thread. D3D12 offers a removed device's adapter again only once nothing
    /// holds the device, the shared copy and a CPU effect's objects included.
    fn release_device(&mut self) -> (effects::Released, Option<std::thread::JoinHandle<()>>) {
        // While the lost device is still shared, so an effect can tell which it was.
        self.effects.device_lost();
        Gpu::unshare();
        #[cfg(gpu_input)]
        if let Some(receiver) = &mut self.receiver {
            receiver.release_device();
        }
        #[cfg(gpu_input)]
        if let Some(media) = &mut self.media {
            media.video.release_device();
        }
        let (released, effects_on_device) = self.effects.take().release();
        // On the window's thread, since macOS wants the surface's layer there.
        drop(self.surface.take());
        let window_on_device = (self.gpu.take(), self.egui_renderer.take());
        let tracker = self.tracker.take();
        (
            released,
            retire_device(effects_on_device, tracker, window_on_device),
        )
    }

    /// Nothing can show frames, but a file stays in step with its sound and a camera doesn't back
    /// up. No effect runs on them: the effects' device objects went with the device.
    fn keep_sources_moving(&mut self) {
        if let Some(media) = &mut self.media {
            if let Err(e) = media.loop_at_end(self.sound_on) {
                self.message = Some(e.to_string());
            }
            self.counts.arrived += media.video.take_arrived_count();
            if let Some(released) = self
                .reopening
                .outage
                .as_mut()
                .and_then(|o| o.released.as_mut())
            {
                released.take_video_frame(&media.video);
            }
            media.restart_sound_after_jump(self.sound_on);
        }
        if let Layer::Video(video) = &mut self.layer {
            if video.ended()
                && let Err(e) = video.seek(0.0, true)
            {
                self.message = Some(e.to_string());
            }
            if let Some(released) = self
                .reopening
                .outage
                .as_mut()
                .and_then(|o| o.released.as_mut())
            {
                released.discard_layer_frame(video);
            }
        }
    }

    fn try_to_reopen(&mut self) {
        // A driver that never answers leaves a try in flight for good.
        if (self.meter.is_some() || self.quiet)
            && let Some(outage) = &self.reopening.outage
            && outage.since.elapsed() >= SCRIPTED_OUTAGE_LIMIT
        {
            self.fatal = Some(format!(
                "The GPU was lost ({}) and didn't come back in {SCRIPTED_OUTAGE_LIMIT:?}.",
                outage.why
            ));
            self.run_finished = true;
            return;
        }
        let Some(outage) = &mut self.reopening.outage else {
            return;
        };
        if let Some(opening) = &outage.opening {
            use std::sync::mpsc::TryRecvError;
            let answer = match opening.try_recv() {
                Ok(answer) => answer,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => Err(DeviceError::Panicked),
            };
            outage.opening = None;
            match answer {
                Ok(opened) => self.use_new_device(opened),
                Err(e) => {
                    let delay = self.reopening.backoff.next_delay();
                    outage.next_try = Instant::now() + delay;
                    eprintln!("preview: no new device yet ({e}); next try in {delay:?}");
                    self.window.set_title(&format!(
                        "VFX Preview: the GPU was lost ({}), reopening, tried {} times",
                        outage.why, outage.tries,
                    ));
                }
            }
        } else if Instant::now() >= outage.next_try
            && (outage.retiring.as_ref()).is_none_or(|retiring| {
                retiring.is_finished() || outage.since.elapsed() >= RETIRE_WAIT
            })
        {
            outage.tries += 1;
            self.start_opening_device();
        }
    }

    /// A new instance as well as a new device: after a reset the old instance's adapters may be
    /// stale. The surface is made here, on the window's thread, as macOS requires.
    fn start_opening_device(&mut self) {
        let lost = self.reopening.lost_adapter_info.clone();
        let request = match &lost {
            Some(lost) if self.reopening.backoff.same_adapter_only() => {
                DeviceRequest::same_adapter(lost)
            }
            _ => device_request(self.reopening.gpu_choice.as_deref()),
        };
        let mut parts = request_parts(&request).into_iter();
        let first = parts.next().expect("a first part");
        let display = self.reopening.display.clone();
        let instance = part_instance(display.clone(), first.backends());
        let surface = match instance.create_surface(self.window.clone()) {
            Ok(surface) => surface,
            Err(e) => {
                let delay = self.reopening.backoff.next_delay();
                eprintln!("preview: no surface yet ({e}); next try in {delay:?}");
                if let Some(outage) = &mut self.reopening.outage {
                    outage.next_try = Instant::now() + delay;
                }
                return;
            }
        };
        let lost_on_hardware = lost.is_none_or(|lost| lost.device_type != wgpu::DeviceType::Cpu);
        let window = self.window.clone();
        let (answer, opening) = std::sync::mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("preview GPU".into())
            .spawn(move || {
                let _device_lock = vfx_core::d3d12_device_lock();
                let mut opened = open_on_surface(&instance, surface, &first);
                // Only Windows has a second part, and it can make surfaces on any thread.
                for part in parts {
                    if !next_part_wanted(&opened) {
                        break;
                    }
                    let instance = part_instance(display.clone(), part.backends());
                    opened = (instance.create_surface(window.clone()))
                        .map_err(DeviceError::Surface)
                        .and_then(|surface| open_on_surface(&instance, surface, &part));
                }
                let opened = opened.and_then(|opened| {
                    // A reset can briefly hide every other adapter. A software adapter picked
                    // then would be kept for the rest of the night, so it is refused.
                    let info = opened.adapter.get_info();
                    match lost_on_hardware && info.device_type == wgpu::DeviceType::Cpu {
                        true => Err(DeviceError::Software(info.name)),
                        false => Ok(opened),
                    }
                });
                let _ = answer.send(opened);
            });
        if let (Ok(_), Some(outage)) = (spawned, &mut self.reopening.outage) {
            outage.opening = Some(opening);
        }
    }

    /// Puts a new device under everything drawn, keeping the source, the settings, the view and the
    /// recording. The size stays, so Record goes on: ffmpeg's wall clock timestamps hold the last
    /// picture over the gap.
    fn use_new_device(&mut self, opened: OpenedDevice) {
        let OpenedDevice {
            surface,
            adapter,
            gpu,
        } = opened;
        let info = adapter.get_info();
        let mut outage = self.reopening.outage.take();
        self.gpu = DeviceBound::new(gpu);
        #[cfg(gpu_input)]
        if let Some(receiver) = &mut self.receiver {
            #[cfg(windows)]
            receiver.use_device(AdapterId::of(&info));
            #[cfg(target_os = "macos")]
            receiver.use_device();
        }
        #[cfg(gpu_input)]
        if let Some(media) = &mut self.media {
            media.video.use_device(&self.gpu);
        }
        // Later readers, as a CPU effect that looks for its next device, find this one.
        self.gpu.share();
        self.surface = DeviceBound::new(surface);
        self.config = surface_config(&self.surface, &adapter, self.window.inner_size());
        self.surface.configure(&self.gpu.device, &self.config);
        // A wgpu adapter on D3D12 holds a device of its own on the adapter.
        drop(adapter);
        // egui sends its font atlas once, and the renderer that had it is going. A new context
        // sends it again, and the old one's memory keeps the panel as it was.
        let memory = self.egui.memory(|memory| memory.clone());
        self.egui = egui::Context::default();
        self.egui.memory_mut(|m| *m = memory);
        self.egui_state = new_egui_state(&self.egui, &self.window, &self.gpu);
        self.egui_renderer = DeviceBound::new(egui_wgpu::Renderer::new(
            &self.gpu.device,
            self.config.format,
            egui_wgpu::RendererOptions::default(),
        ));
        let released = outage.as_mut().and_then(|o| o.released.take());
        if outage.as_ref().is_some_and(|o| o.tracking) {
            match face::Tracker::start() {
                Ok(tracker) => self.tracker = Some(tracker),
                Err(e) => self.message = Some(e.to_string()),
            }
        }
        self.effects = DeviceBound::new(match released {
            Some(released) => Effects::restore(&self.gpu, released),
            None => Effects::new(&self.gpu),
        });
        self.display_texture = self.egui_renderer.register_native_texture(
            &self.gpu.device,
            self.effects.display_view(),
            wgpu::FilterMode::Linear,
        );
        self.display_size = self.effects.size();
        if let Layer::Still { fed, .. } = &mut self.layer {
            *fed = None;
        }
        self.window.set_title("VFX Preview");
        self.last_frame = Instant::now();
        self.reopening.device_opened_at = Instant::now();
        if let Some(outage) = outage {
            let gap = outage.since.elapsed();
            let text = format!(
                "The GPU was lost and came back after {:.1} s.",
                gap.as_secs_f64()
            );
            eprintln!(
                "preview: reopened on {} ({:?}) after {} ms, {} tries",
                info.name,
                info.backend,
                gap.as_millis(),
                outage.tries
            );
            self.message = Some(text);
        }
    }

    /// Finishes the file where quitting would otherwise cut it off with no index: a `--record` file,
    /// which records until the run ends, and any recording while the device is out, when the panel
    /// that stops Record is gone. Asks where to keep the latter as Stop does.
    fn finish_recording_on_quit(&mut self) {
        let finish = self.reopening.outage.is_some()
            || self.recording.as_ref().is_some_and(|r| r.final_path);
        if finish && let Some(recording) = self.recording.take() {
            self.finish_recording(recording, None);
        }
    }

    /// Ends a scripted run: finishes its `--record` file, and makes it an error if it lost a device
    /// nobody asked it to.
    fn finish_scripted_run(&mut self) {
        if let Some(recording) = self.recording.take() {
            self.finish_recording(recording, None);
        }
        let unasked = self
            .reopening
            .losses
            .saturating_sub(self.reopening.forced_losses_fired);
        if unasked > 0 && (self.meter.is_some() || self.quiet) && self.fatal.is_none() {
            self.fatal = Some(format!(
                "The GPU was lost {unasked} times in this run, so its numbers aren't clean."
            ));
        }
    }
}

/// Drops a lost device's objects on a thread of their own, since wgpu's queue
/// waits when it drops. The effects and the face tracker go first, outside the
/// D3D12 device lock, which face models take to release.
#[cfg(not(target_arch = "wasm32"))]
fn retire_device(
    effects: effects::OnDevice,
    tracker: Option<face::Tracker>,
    window: impl Send + 'static,
) -> Option<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("preview GPU retire".into())
        .spawn(move || {
            let effects_dropped = catch_unwind(AssertUnwindSafe(move || drop(effects)));
            if let Some(tracker) = tracker {
                tracker.stop();
            }
            let _device_lock = vfx_core::d3d12_device_lock();
            let window_dropped = catch_unwind(AssertUnwindSafe(move || drop(window)));
            if effects_dropped.is_err() || window_dropped.is_err() {
                eprintln!("preview: dropping a lost device panicked; it stays allocated");
            }
        })
        .ok()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod layer_tests {
    use super::fit_still;

    #[test]
    fn still_fits_with_transparent_padding() {
        // A 4x2 opaque white image in a 4x4 frame: a 4x2 band in the middle, padded above
        // and below with transparent pixels.
        let image = image::RgbaImage::from_pixel(4, 2, image::Rgba([255, 255, 255, 255]));
        let pixels = fit_still(&image, (4, 4));
        assert_eq!(pixels.len(), 4 * 4 * 4);
        let alpha = |x: usize, y: usize| pixels[(y * 4 + x) * 4 + 3];
        assert_eq!(alpha(0, 0), 0.0);
        assert_eq!(alpha(0, 1), 1.0);
        assert_eq!(alpha(3, 2), 1.0);
        assert_eq!(alpha(0, 3), 0.0);
    }
}
