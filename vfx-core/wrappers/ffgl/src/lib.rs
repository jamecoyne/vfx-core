//! The FFGL host target: any vfx-core effect as an FFGL 2.1 plugin, for Resolume Avenue and
//! Arena and other FFGL 2 hosts. An effect crate exports one with `vfx_ffgl::export!(PLUGIN)`
//! (or `vfx_plugin::export!`, which does every host).
//!
//! The host calls `plugMain` on its GL thread with its context current.
//!
//! GPU effects: on macOS each frame goes GPU to GPU, the host's texture drawn into an
//! IOSurface that the plugin's Metal device renders from (see `surface`). Windows shares
//! Vulkan images with OpenGL (see `shared`). Elsewhere, or if sharing can't be set up, the
//! texture is read back through RAM, rendered, and uploaded again. If the GPU path fails,
//! the input is drawn unchanged. `VFX_FFGL_PATH=ram` forces the RAM path, for comparing.
//!
//! CPU effects: the texture is read back as ARGB bytes into a history of recent frames
//! (FFGL hands over one frame at a time), rendered on the CPU and uploaded again. Host
//! time running backwards starts the history over. On macOS, and on Windows with an NVIDIA GPU,
//! an effect whose `frames_held` is 0 gets the frame as a texture on the device it draws on,
//! and its pixels are read only when it asks for them (see `live_input`).

mod argb_transfer;
#[cfg(target_os = "windows")]
mod imported_memory;
#[cfg(target_os = "windows")]
mod input_compare;
#[cfg(any(target_os = "windows", target_os = "macos"))]
mod live_input;
mod params;
#[cfg(target_os = "windows")]
mod shared;
mod shown;
#[cfg(target_os = "macos")]
mod surface;
mod timing;

use std::ffi::{CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use vfx_core::cpu::{Argb, History, ImageMut, ViewMut};
use vfx_core::hold::{Call, MAX_INCOMPLETE_TIME, RepeatRule};
use vfx_core::{Context, FrameOut, ParamValues};
use vfx_host::{Kind, diag, pipeline};

#[cfg(target_os = "windows")]
use vfx_ffgl_common::float_transfer;
#[cfg(not(target_os = "windows"))]
use vfx_ffgl_common::frame;
use vfx_ffgl_common::{gl, sys};

use params::Param;
use shown::Shown;
use sys::*;

/// For the export macro.
pub use vfx_host;

static LOG: diag::Log = diag::Log::new("-FFGL.log");

/// Exports the plugin a `vfx_host::Plugin` static describes as this binary's FFGL
/// plugin: `plugMain`, the only FFGL entry point.
#[macro_export]
macro_rules! export {
    ($plugin:path) => {
        /// The FFGL entry point.
        ///
        /// # Safety
        /// Called by the host with the FFGL ABI.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn plugMain(
            code: u32,
            input: $crate::Mixed,
            instance: *mut ::std::ffi::c_void,
        ) -> $crate::Mixed {
            $crate::vfx_host::register(&$plugin);
            // SAFETY: the host's arguments, passed on as they came.
            unsafe { $crate::plug_main(code, input, instance) }
        }
    };
}

/// FFGL's value type, for the export macro.
pub type Mixed = FFMixed;

/// What the host asks about the plugin, made once from the registered plugin.
struct PluginDescriptors {
    info: PluginInfoStruct,
    extended: PluginExtendedInfoStruct,
    short_name: CString,
    _description: CString,
    _about: CString,
    table: Vec<Param>,
}

// SAFETY: the raw pointers point into the CStrings this struct owns, which never change.
unsafe impl Send for PluginDescriptors {}
// SAFETY: as for `Send`: the pointed-to CStrings are never mutated.
unsafe impl Sync for PluginDescriptors {}

/// `text` in a fixed FFGL field, zero-padded and cut to fit.
fn padded<const N: usize>(text: &str) -> [c_char; N] {
    let mut out = [0; N];
    for (slot, byte) in out.iter_mut().zip(text.bytes()) {
        *slot = byte as c_char;
    }
    out
}

fn descriptors() -> &'static PluginDescriptors {
    static DESCRIPTORS: OnceLock<PluginDescriptors> = OnceLock::new();
    DESCRIPTORS.get_or_init(|| {
        let plugin = vfx_host::plugin();
        let info = &plugin.info;
        let description = CString::new(info.description).unwrap_or_default();
        let about = CString::new(format!(
            "{} {}.{}.{}",
            info.name, info.version[0], info.version[1], info.version[2]
        ))
        .unwrap_or_default();
        PluginDescriptors {
            info: PluginInfoStruct {
                APIMajorVersion: 2,
                APIMinorVersion: 1,
                PluginUniqueID: padded(info.ffgl_code),
                PluginName: padded(info.short_name),
                PluginType: FF_EFFECT,
            },
            extended: PluginExtendedInfoStruct {
                PluginMajorVersion: info.version[0],
                PluginMinorVersion: info.version[1],
                Description: description.as_ptr(),
                About: about.as_ptr(),
                FreeFrameExtendedDataSize: 0,
                FreeFrameExtendedDataBlock: std::ptr::null_mut(),
            },
            short_name: CString::new(info.short_name).unwrap_or_default(),
            _description: description,
            _about: about,
            table: params::param_table(plugin.params()),
        }
    })
}

fn param_table() -> &'static [Param] {
    &descriptors().table
}

/// A CPU effect's state: its frames so far and its last render. The effect is kept between
/// renders when it keeps state ([`vfx_host::CpuInstance`]).
struct CpuEffectState {
    effect: vfx_host::CpuInstance,
    argb_transfer: Option<argb_transfer::ArgbTransfer>,
    history: History<u8>,
    output_pixels: Vec<Argb<u8>>,
    /// Per-stage frame times, when `VFX_FFGL_TIMING` is set.
    stage_times: Option<timing::StageTimes>,
    /// Whether the last frame stayed on the GPU, and the frames since the effect's report was
    /// logged. A report clones what the effect found, so it isn't asked for every frame.
    last_on_gpu: Option<bool>,
    frames_since_report: u32,
    /// Whether the effect was told the shared device was lost, so it hears once per
    /// loss.
    told_device_lost: bool,
    /// The source's pace and the last report, for [`RepeatRule::call`].
    repeats: RepeatRule,
    /// The newest frame number the source brought, for its pace.
    newest_frame: Option<i64>,
    /// What the host's output last showed from a render that worked, `None` after a failure.
    shown: Option<Shown>,
    /// How many calls showed the kept output, logged when the instance is deleted.
    kept_repeats: u64,
    /// How many calls rendered their frame again, logged when the instance is deleted.
    repeats_rendered_again: u64,
    /// How many renders left windows out for lack of graphics memory, logged when the instance is
    /// deleted.
    renders_without_windows: u64,
    /// Whether the last frame went in as a texture, so the next texture input can be compared
    /// with it. Frames through RAM, a new size and a restart clear it.
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    last_was_texture: bool,
    /// Whether the history's newest slot was left unfilled, for a frame that went in as a
    /// texture. The next frame through RAM can't be compared with it.
    newest_slot_unfilled: bool,
    /// The last texture input's pixels, which the next one is compared with.
    #[cfg(target_os = "macos")]
    last_input: Vec<Argb<u8>>,
    /// The current frame's pixels, when read on request.
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    input_pixels: Vec<Argb<u8>>,
}

/// Frames between logging an effect's report while its draw path holds.
const FRAMES_PER_REPORT: u32 = 300;

impl CpuEffectState {
    /// Forgets the source's pace, its newest frame number and what the output shows, and on
    /// macOS that the last frame went in as a texture. For a new source or size.
    fn restart_repeats(&mut self) {
        self.repeats.restart();
        self.newest_frame = None;
        self.shown = None;
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            self.last_was_texture = false;
        }
    }
}

struct Instance {
    values: Vec<f32>,
    /// Seconds, from FF_SET_TIME.
    time: Option<f64>,
    /// Backing store for FF_GET_PARAMETER_DISPLAY, which returns a pointer.
    display_text: [u8; 16],
    pass_through_blit: Option<gl::Blit>,
    output_texture: gl::Texture,
    cpu_effect: Option<CpuEffectState>,
    #[cfg(target_os = "windows")]
    float_transfer: Option<float_transfer::FloatTransfer>,
    #[cfg(target_os = "macos")]
    interop: Option<surface::Interop>,
    #[cfg(target_os = "windows")]
    interop: shared::InteropSlot,
    /// Frames go through RAM: `VFX_FFGL_PATH=ram`, or the interop failed for this instance.
    #[cfg(target_os = "macos")]
    interop_disabled: bool,
    /// RAM path renders until the plugin's own device is destroyed, for tests.
    renders_until_own_device_loss: Option<u32>,
    /// Texture input reads until one fails, for tests.
    #[cfg(target_os = "macos")]
    reads_until_input_failure: Option<u32>,
}

/// How long FF_DEINITIALISE waits for the thread [`prepare_cpu_effect`] started. Its device
/// open can take up to the slot's 30 s deadline; a thread still running then is left to finish
/// on its own.
#[cfg(target_os = "macos")]
const PREPARE_JOIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Mach's generic failure code, which `IOSurfaceLock` returns.
#[cfg(target_os = "macos")]
const KERN_FAILURE: i32 = 5;

/// The thread [`prepare_cpu_effect`] starts, with the channel it closes when it's done.
#[cfg(target_os = "macos")]
static PREPARING: std::sync::Mutex<
    Option<(std::thread::JoinHandle<()>, std::sync::mpsc::Receiver<()>)>,
> = std::sync::Mutex::new(None);

/// The instance that prepared, kept until FF_DEINITIALISE. An effect may release what it built
/// on a shared device when its last instance goes: segcam does, through `BuildUser`'s drop and
/// `DeviceBuild::release_host_shared`.
#[cfg(target_os = "macos")]
static PREPARED: std::sync::Mutex<Option<Box<dyn vfx_core::CpuEffect>>> =
    std::sync::Mutex::new(None);

/// Gets a CPU effect's device and pipelines ready by its first frame. Hosts initialise when
/// they scan plugins, well before a switch on. The device the surfaces share opens first, so
/// the effect builds on it once. A second initialise starts nothing.
#[cfg(target_os = "macos")]
fn prepare_cpu_effect() {
    if vfx_host::plugin().kind != Kind::Cpu {
        return;
    }
    let mut preparing = PREPARING.lock().unwrap_or_else(|e| e.into_inner());
    if preparing.is_some() {
        return;
    }
    // The prepare thread and the threads it starts can outlive FF_DEINITIALISE's join, so the
    // binary stays mapped, as it does once any instance is made.
    vfx_host::pin_module();
    let (done, finished) = std::sync::mpsc::channel::<()>();
    let spawned = std::thread::Builder::new()
        .name("vfx ffgl prepare".into())
        .spawn(move || {
            let _done = done;
            if !ram_path_forced()
                && let Err(e) = surface::share_device_with_cpu_effects()
            {
                LOG.note(&format!("warning: no shared device for GPU frames: {e}"));
            }
            if let vfx_core::Processor::Cpu(effect) = (vfx_host::plugin().make)() {
                effect.prepare();
                *PREPARED.lock().unwrap_or_else(|e| e.into_inner()) = Some(effect);
            }
        });
    *preparing = spawned.ok().map(|thread| (thread, finished));
}

/// Joins the thread [`prepare_cpu_effect`] started, waiting at most [`PREPARE_JOIN_TIMEOUT`],
/// and drops the instance it kept. An initialise meanwhile waits, so what it prepares isn't
/// dropped here.
#[cfg(target_os = "macos")]
fn finish_preparing() {
    let mut preparing = PREPARING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((thread, finished)) = preparing.take() {
        match finished.recv_timeout(PREPARE_JOIN_TIMEOUT) {
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                LOG.note("warning: the device is still opening at deinitialise, left to finish");
            }
            _ => {
                let _ = thread.join();
            }
        }
    }
    drop(PREPARED.lock().unwrap_or_else(|e| e.into_inner()).take());
    drop(preparing);
}

/// `VFX_FFGL_PATH=ram`: every frame through RAM, the zero-copy paths off.
fn ram_path_forced() -> bool {
    std::env::var("VFX_FFGL_PATH").as_deref() == Ok("ram")
}

impl Instance {
    fn new() -> Self {
        let cpu_effect = vfx_host::CpuInstance::new(vfx_host::plugin().make, true).map(|effect| {
            CpuEffectState {
                effect,
                argb_transfer: None,
                history: History::default(),
                output_pixels: Vec::new(),
                stage_times: timing::enabled().then(timing::StageTimes::default),
                last_on_gpu: None,
                frames_since_report: 0,
                told_device_lost: false,
                repeats: RepeatRule::default(),
                newest_frame: None,
                shown: None,
                kept_repeats: 0,
                repeats_rendered_again: 0,
                renders_without_windows: 0,
                #[cfg(any(target_os = "windows", target_os = "macos"))]
                last_was_texture: false,
                newest_slot_unfilled: false,
                #[cfg(target_os = "macos")]
                last_input: Vec::new(),
                #[cfg(any(target_os = "windows", target_os = "macos"))]
                input_pixels: Vec::new(),
            }
        });
        Self {
            values: param_table().iter().map(|p| p.default).collect(),
            time: None,
            display_text: [0; 16],
            pass_through_blit: None,
            output_texture: gl::Texture::new(),
            cpu_effect,
            #[cfg(target_os = "windows")]
            float_transfer: None,
            #[cfg(target_os = "macos")]
            interop: None,
            #[cfg(target_os = "windows")]
            interop: shared::InteropSlot::new(
                ram_path_forced(),
                match vfx_host::plugin().kind {
                    Kind::Cpu => shared::ImageFormat::Rgba8,
                    Kind::Gpu => shared::ImageFormat::Rgba32Float,
                },
            ),
            #[cfg(target_os = "macos")]
            interop_disabled: ram_path_forced(),
            renders_until_own_device_loss: std::env::var("VFX_FFGL_LOSE_OWN_DEVICE_AFTER")
                .ok()
                .and_then(|count| count.parse().ok()),
            #[cfg(target_os = "macos")]
            reads_until_input_failure: std::env::var("VFX_FFGL_FAIL_INPUT_READ_AFTER")
                .ok()
                .and_then(|count| count.parse().ok()),
        }
    }

    /// Counts down one texture input read and says whether it is the one that fails. The count
    /// is `VFX_FFGL_FAIL_INPUT_READ_AFTER`, read when the instance is made. For tests.
    #[cfg(target_os = "macos")]
    fn input_read_fails(reads_until_input_failure: &mut Option<u32>) -> bool {
        let Some(reads) = reads_until_input_failure else {
            return false;
        };
        *reads = reads.saturating_sub(1);
        let fails = *reads == 0;
        if fails {
            *reads_until_input_failure = None;
        }
        fails
    }

    /// Destroys the plugin's own device once `VFX_FFGL_LOSE_OWN_DEVICE_AFTER`, read when the
    /// instance is made, has counted down its RAM path renders. A test of the way back from a
    /// loss: the device's loss callback runs, and this render fails and passes its frame through.
    fn inject_own_device_loss(
        renders_until_loss: &mut Option<u32>,
        device: &vfx_core::device::Device,
    ) {
        let Some(renders) = renders_until_loss else {
            return;
        };
        *renders = renders.saturating_sub(1);
        if *renders == 0 {
            *renders_until_loss = None;
            let device = &device.gpu().device;
            device.destroy();
            let _ = vfx_core::poll_device(device, vfx_core::wgpu::PollType::wait_indefinitely());
        }
    }

    fn effect_values(&self) -> ParamValues {
        params::effect_values(param_table(), &self.values, vfx_host::plugin().params())
    }
}

/// The FFGL dispatcher, behind the plugin's `plugMain`.
///
/// # Safety
/// Called with the FFGL ABI: `input` is valid for `code`, and `instance` is null or a value
/// this function returned from FF_INSTANTIATE_GL.
pub unsafe fn plug_main(code: u32, input: FFMixed, instance: *mut c_void) -> FFMixed {
    // A panic must not unwind into the host.
    // SAFETY: the caller upholds the FFGL contract in this function's `# Safety`.
    catch_unwind(AssertUnwindSafe(|| unsafe {
        dispatch(code, input, instance.cast())
    }))
    .unwrap_or_else(|_| {
        LOG.note(&format!("warning: plugMain({code}) panicked"));
        FFMixed::fail()
    })
}

fn param_index(index: u32) -> Option<usize> {
    let i = index as usize;
    (i < param_table().len()).then_some(i)
}

/// Copies `text` into a host string buffer, as the FFGL SDK does (no terminator).
unsafe fn write_string(buffer: &StringBufferStruct, text: &str) {
    let n = text.len().min(buffer.maxToWrite as usize);
    // SAFETY: the host owns `maxToWrite` bytes at `address`.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), buffer.address.cast(), n) };
}

unsafe fn dispatch(code: u32, input: FFMixed, instance_ptr: *mut Instance) -> FFMixed {
    // SAFETY: the host passes an instance from FF_INSTANTIATE_GL or null.
    let instance = unsafe { instance_ptr.as_mut() };
    // SAFETY (all reads of `input`): the host puts the value type `code` defines there.
    let index = unsafe { input.UIntValue };
    let table = param_table();
    match code {
        FF_GET_INFO => FFMixed::ptr(&descriptors().info),
        // Windows shares its device at instantiate, as it needs a GL context, so preparing at
        // the scan would build a second time there.
        FF_INITIALISE_V2 => {
            #[cfg(target_os = "macos")]
            prepare_cpu_effect();
            FFMixed::success()
        }
        FF_DEINITIALISE => {
            #[cfg(target_os = "macos")]
            finish_preparing();
            vfx_host::unload(&LOG);
            FFMixed::success()
        }
        FF_GET_EXTENDED_INFO => FFMixed::ptr(&descriptors().extended),
        FF_GET_PLUGIN_SHORT_NAME => FFMixed::ptr(descriptors().short_name.as_ptr()),
        FF_GET_PLUGIN_CAPS => FFMixed::uint(match index {
            FF_CAP_SET_TIME => FF_TRUE,
            FF_CAP_MINIMUM_INPUT_FRAMES | FF_CAP_MAXIMUM_INPUT_FRAMES => 1,
            _ => FF_FALSE,
        }),
        FF_ENABLE_PLUGIN_CAP => FFMixed::fail(),
        FF_GET_NUM_PARAMETERS => FFMixed::uint(table.len() as u32),
        FF_GET_PARAMETER_NAME => match param_index(index) {
            Some(i) => FFMixed::ptr(table[i].name.as_ptr()),
            None => FFMixed::ptr(std::ptr::null::<c_char>()),
        },
        FF_GET_PARAMETER_TYPE => match param_index(index) {
            Some(i) => FFMixed::uint(table[i].kind),
            None => FFMixed::fail(),
        },
        FF_GET_PARAMETER_DEFAULT => match param_index(index) {
            Some(i) => FFMixed::float(table[i].default),
            None => FFMixed::fail(),
        },
        FF_GET_PARAMETER_USAGE => FFMixed::uint(FF_USAGE_STANDARD),
        FF_GET_PRAMETER_VISIBILITY => FFMixed::uint(FF_TRUE),
        FF_GET_RANGE => {
            // SAFETY: a host-owned GetRangeStruct.
            let range_query = unsafe { &mut *input.PointerValue.cast::<GetRangeStruct>() };
            match param_index(range_query.parameterNumber) {
                Some(i) => {
                    range_query.range = RangeStruct {
                        min: table[i].min,
                        max: table[i].max,
                    };
                    FFMixed::success()
                }
                None => FFMixed::fail(),
            }
        }
        FF_GET_PARAM_GROUP | FF_GET_PARAM_DISPLAY_NAME => {
            // SAFETY: a host-owned GetStringStruct.
            let string_query = unsafe { &*input.PointerValue.cast::<GetStringStruct>() };
            match param_index(string_query.parameterNumber) {
                Some(i) if string_query.stringBuffer.maxToWrite > 0 => {
                    let text = if code == FF_GET_PARAM_GROUP {
                        table[i].group.clone()
                    } else {
                        table[i].name.to_string_lossy().into_owned()
                    };
                    // SAFETY: the host owns `maxToWrite` bytes at the buffer's address.
                    unsafe { write_string(&string_query.stringBuffer, &text) };
                    FFMixed::success()
                }
                _ => FFMixed::fail(),
            }
        }
        FF_GET_NUM_PARAMETER_ELEMENTS => match param_index(index) {
            Some(i) => FFMixed::uint(table[i].options.len() as u32),
            None => FFMixed::fail(),
        },
        FF_GET_PARAMETER_ELEMENT_NAME | FF_GET_PARAMETER_ELEMENT_VALUE => {
            // SAFETY: a host-owned GetParameterElement*Struct (same layout).
            let element_query =
                unsafe { &*input.PointerValue.cast::<GetParameterElementNameStruct>() };
            let option = param_index(element_query.ParameterNumber)
                .and_then(|i| table[i].options.get(element_query.ElementNumber as usize));
            match (code, option) {
                (FF_GET_PARAMETER_ELEMENT_NAME, Some(name)) => FFMixed::ptr(name.as_ptr()),
                (_, Some(_)) => FFMixed::float(element_query.ElementNumber as f32),
                (FF_GET_PARAMETER_ELEMENT_NAME, None) => FFMixed::ptr(std::ptr::null::<c_char>()),
                (_, None) => FFMixed::fail(),
            }
        }
        FF_GET_NUM_ELEMENT_SEPARATORS => FFMixed::uint(0),
        FF_GET_PARAMETER_EVENTS => {
            // SAFETY: a host-owned GetParamEventsStruct; the plugin never raises events.
            let events = unsafe { &mut *input.PointerValue.cast::<GetParamEventsStruct>() };
            events.numEvents = 0;
            FFMixed::ok(instance.is_some())
        }

        FF_INSTANTIATE_GL => {
            // SAFETY: the host passes a viewport and has its context current.
            let viewport = unsafe { input.PointerValue.cast::<FFGLViewportStruct>().as_ref() };
            if viewport.is_none() {
                return FFMixed::fail();
            }
            if let Err(e) = gl::load() {
                LOG.note(&format!("warning: {e}"));
                return FFMixed::fail();
            }
            // A CPU effect that draws on the GPU picks its device on its first render; share
            // the one that shares frames with this context first, so its output can stay there.
            #[cfg(target_os = "windows")]
            if vfx_host::plugin().kind == Kind::Cpu && !ram_path_forced() {
                // SAFETY: the context is current and the GL functions are loaded.
                if let Err(e) = unsafe { shared::share_device_with_cpu_effects() } {
                    LOG.note(&format!("warning: no shared device for GPU output: {e}"));
                }
            }
            // A GPU effect that renders through RAM opens the plugin's own device; start that now
            // so it's ready by the first frames. On Windows those normally go through the device
            // shared with OpenGL, and the plugin's own is opened only when they can't.
            if vfx_host::plugin().kind == Kind::Gpu
                && (!cfg!(target_os = "windows") || ram_path_forced())
            {
                let _ = vfx_host::try_device(&LOG);
            }
            let mut instance = Instance::new();
            match unsafe { gl::Blit::new(gl::PASS) } {
                Ok(blit) => instance.pass_through_blit = Some(blit),
                Err(e) => {
                    LOG.note(&format!("warning: {e}"));
                    return FFMixed::fail();
                }
            }
            FFMixed::ptr(Box::into_raw(Box::new(instance)))
        }
        FF_DEINSTANTIATE_GL => match instance {
            Some(_) => {
                // SAFETY: the pointer came from Box::into_raw and is released once.
                let mut instance = unsafe { Box::from_raw(instance_ptr) };
                if let Some(cpu) = &instance.cpu_effect {
                    let kept = cpu.kept_repeats;
                    let again = cpu.repeats_rendered_again;
                    // The log drops a line it has. For tests that need one from each instance.
                    static DELETED: AtomicU32 = AtomicU32::new(0);
                    let number = match std::env::var_os("VFX_FFGL_NUMBER_REPEAT_COUNTS") {
                        Some(_) => {
                            format!(", deletion {}", DELETED.fetch_add(1, Ordering::Relaxed))
                        }
                        None => String::new(),
                    };
                    LOG.note(&format!(
                        "repeats shown from the kept output: {kept}, rendered again: {again}{number}"
                    ));
                    let without = cpu.renders_without_windows;
                    LOG.note(&format!("renders that left windows out: {without}{number}"));
                }
                unsafe {
                    instance.output_texture.delete();
                    if let Some(canvas) = instance
                        .cpu_effect
                        .as_mut()
                        .and_then(|c| c.argb_transfer.take())
                    {
                        canvas.delete();
                    }
                    #[cfg(target_os = "windows")]
                    if let Some(canvas) = instance.float_transfer.take() {
                        canvas.delete();
                    }
                    if let Some(blit) = instance.pass_through_blit.take() {
                        blit.delete();
                    }
                    #[cfg(target_os = "macos")]
                    if let Some(interop) = instance.interop.take() {
                        interop.delete();
                    }
                    #[cfg(target_os = "windows")]
                    instance.interop.delete();
                }
                FFMixed::success()
            }
            None => FFMixed::fail(),
        },
        FF_CONNECT | FF_DISCONNECT | FF_RESIZE | FF_SET_BEATINFO | FF_SET_HOSTINFO
        | FF_SET_SAMPLERATE => FFMixed::ok(instance.is_some()),
        FF_GET_INPUT_STATUS => match instance {
            Some(_) if index == 0 => FFMixed::uint(FF_INPUT_INUSE),
            _ => FFMixed::fail(),
        },
        FF_SET_TIME => match instance {
            Some(instance) if !unsafe { input.PointerValue }.is_null() => {
                // SAFETY: the host passes a pointer to a double, in seconds.
                let time = unsafe { *input.PointerValue.cast::<f64>() };
                if time.is_finite() {
                    // A CPU effect's earlier frames are the ones before this time, so going
                    // back starts over.
                    if instance.time.is_some_and(|previous| time < previous)
                        && let Some(cpu) = &mut instance.cpu_effect
                    {
                        cpu.history.clear();
                        cpu.effect.clear_history();
                        cpu.restart_repeats();
                    }
                    instance.time = Some(time);
                }
                FFMixed::success()
            }
            _ => FFMixed::fail(),
        },
        FF_SET_PARAMETER => {
            // SAFETY: a host-owned SetParameterStruct.
            let set_parameter = unsafe { &*input.PointerValue.cast::<SetParameterStruct>() };
            match (instance, param_index(set_parameter.ParameterNumber)) {
                (Some(instance), Some(i)) => {
                    // SAFETY: FFGL passes a parameter value as float bits in the integer.
                    let value =
                        f32::from_bits(unsafe { set_parameter.NewParameterValue.UIntValue });
                    instance.values[i] = params::clamp_to_range(&table[i], value);
                    if let Some(cpu) = &instance.cpu_effect {
                        cpu.effect.values_known(&instance.effect_values());
                    }
                    FFMixed::success()
                }
                _ => FFMixed::fail(),
            }
        }
        FF_SET_PARAMETER_ELEMENT_VALUE => FFMixed::fail(),
        FF_GET_PARAMETER => match (instance, param_index(index)) {
            (Some(instance), Some(i)) => FFMixed::float(instance.values[i]),
            _ => FFMixed::fail(),
        },
        FF_GET_PARAMETER_DISPLAY => match (instance, param_index(index)) {
            (Some(instance), Some(i)) => {
                let text = params::display_text(&table[i], instance.values[i]);
                let n = text.len().min(instance.display_text.len() - 1);
                instance.display_text = [0; 16];
                instance.display_text[..n].copy_from_slice(&text.as_bytes()[..n]);
                FFMixed::ptr(instance.display_text.as_ptr())
            }
            _ => FFMixed::fail(),
        },
        FF_PROCESS_OPENGL => match instance {
            // SAFETY: the host passes a ProcessOpenGLStruct with its context current.
            Some(instance) => {
                FFMixed::ok(unsafe { process_frame(instance, input.PointerValue.cast()) })
            }
            None => FFMixed::fail(),
        },
        _ => FFMixed::fail(),
    }
}

/// Renders one frame into the host's bound framebuffer.
unsafe fn process_frame(instance: &mut Instance, args: *const ProcessOpenGLStruct) -> bool {
    // SAFETY: the host's struct, valid for this call.
    let Some(args) = (unsafe { args.as_ref() }) else {
        return false;
    };
    if args.numInputTextures < 1 || args.inputTextures.is_null() {
        return false;
    }
    // SAFETY: the host passes `numInputTextures` texture pointers.
    let Some(input_texture) = (unsafe { (*args.inputTextures).as_ref() }) else {
        return false;
    };
    let (w, h) = (input_texture.Width, input_texture.Height);
    if w == 0 || h == 0 {
        return true;
    }
    if w > i32::MAX as u32
        || h > i32::MAX as u32
        || input_texture.HardwareWidth < w
        || input_texture.HardwareHeight < h
    {
        return false;
    }
    if vfx_host::plugin().kind == Kind::Cpu {
        // SAFETY: the caller's context and texture, passed on.
        unsafe { process_cpu(instance, args, input_texture) }
    } else {
        // SAFETY: as above.
        unsafe { process_gpu(instance, args, input_texture) }
    }
}

/// Renders one frame of a CPU effect into the host's bound framebuffer and returns whether a
/// frame was drawn. If the effect can't draw, the host's input is drawn in its place.
///
/// The effect gets the frame as a texture when its `frames_held` is 0 and the shared frames
/// are set up (macOS, and Windows on an NVIDIA GPU). Its pixels are then read only if it asks
/// for them. In every other case the frame is read back and goes into the history as ARGB bytes.
unsafe fn process_cpu(
    instance: &mut Instance,
    args: &ProcessOpenGLStruct,
    input_texture: &FFGLTextureStruct,
) -> bool {
    let values = instance.effect_values();
    let time = instance.time.unwrap_or(0.0);
    let (w, h) = (input_texture.Width, input_texture.Height);
    let hardware = (input_texture.HardwareWidth, input_texture.HardwareHeight);
    // SAFETY: the host's context is current.
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let gpu_frames_ready = unsafe { prepare_gpu_frames(instance, (w, h)) };
    let Some(cpu) = instance.cpu_effect.as_mut() else {
        return false;
    };
    let device_lost = vfx_core::Gpu::shared_faults().lost().is_some();
    if device_lost && !cpu.told_device_lost {
        cpu.effect.device_lost();
    }
    cpu.told_device_lost = device_lost;
    if cpu
        .argb_transfer
        .as_ref()
        .is_none_or(|canvas| canvas.size != (w, h))
    {
        // SAFETY: all objects belong to the current host context.
        unsafe {
            if let Some(old) = cpu.argb_transfer.take() {
                old.delete();
            }
            match argb_transfer::ArgbTransfer::new((w, h)) {
                Ok(canvas) => cpu.argb_transfer = Some(canvas),
                Err(e) => {
                    LOG.note(&format!("warning: {e}"));
                    return false;
                }
            }
        }
        cpu.history.resize(w as i32, h as i32);
        cpu.effect.clear_history();
        cpu.restart_repeats();
        cpu.output_pixels
            .resize(w as usize * h as usize, Argb::default());
    }
    // FFGL has no frame rate call, and a live host hands over frames as they come, so the effect
    // gets no rate: it takes every frame it is handed.
    let frames_before = cpu.effect.frames_before(&values, None);
    let frames_held = cpu.effect.frames_held(&values, None);
    let canvas = cpu.argb_transfer.as_ref().expect("made above");
    if cpu.stage_times.is_some() {
        // SAFETY: the host's context is current.
        unsafe { timing::finish_queued_gl() };
    }
    let started = std::time::Instant::now();
    #[cfg(target_os = "macos")]
    let interop = instance.interop.as_ref().filter(|_| gpu_frames_ready);
    #[cfg(target_os = "windows")]
    let interop = instance.interop.current().filter(|_| gpu_frames_ready);
    // The frame goes in as a texture to an effect whose `frames_held` is 0.
    #[cfg(target_os = "macos")]
    let texture_input = interop.filter(|_| frames_held == 0);
    #[cfg(target_os = "windows")]
    let texture_input =
        interop.filter(|interop| frames_held == 0 && interop.supports_texture_input());
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let texture_input: Option<()> = None;
    // A texture input is compared whole with the last one, so a repeat is known exactly.
    #[cfg(target_os = "macos")]
    if let Some(interop) = texture_input {
        // SAFETY: the context is current and the host supplies its texture and FBO.
        unsafe { interop.fill_input(input_texture.Handle, hardware, args.HostFBO) };
        let mut pixels = std::mem::take(&mut cpu.input_pixels);
        pixels.resize(w as usize * h as usize, Argb::default());
        let read = if Instance::input_read_fails(&mut instance.reads_until_input_failure) {
            Err(surface::InteropError::Lock(KERN_FAILURE))
        } else {
            interop.read_input(&mut pixels)
        };
        if let Err(e) = read {
            LOG.note(&format!("warning: passing the frame through: {e}"));
            cpu.shown = None;
            cpu.last_was_texture = false;
            // SAFETY: the context is current with the host's framebuffer bound.
            unsafe { draw_input(instance, input_texture) };
            return true;
        }
        let changed = !cpu.last_was_texture || pixels != cpu.last_input;
        cpu.input_pixels = std::mem::replace(&mut cpu.last_input, pixels);
        // An empty history needs the frame, repeat or not.
        if changed || cpu.history.is_empty() {
            cpu.history.push_slot(frames_before, frames_held);
            cpu.newest_slot_unfilled = true;
        }
        cpu.last_was_texture = true;
    }
    // The device takes the shared images for the render, and the present gives them back.
    #[cfg(target_os = "windows")]
    if let Some(interop) = texture_input {
        let taken = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the context is current, GL owns both images between frames, and the
            // host's texture has the image size and allocated size `hardware`.
            unsafe { interop.fill_input(input_texture.Handle, hardware, args.HostFBO) };
            // SAFETY: the context is current and GL still owns both images.
            unsafe { interop.take_input() }
        }))
        .unwrap_or_else(|_| Err(shared::InteropError::Failed("the handover panicked".into())));
        let changed = match taken {
            Ok(changed) => changed,
            Err(e) => {
                cpu.shown = None;
                cpu.last_was_texture = false;
                instance.interop.record_render_error(e);
                // SAFETY: the context is current with the host's framebuffer bound.
                unsafe { draw_input(instance, input_texture) };
                return true;
            }
        };
        // An empty history needs the frame, repeat or not.
        if changed || !cpu.last_was_texture || cpu.history.is_empty() {
            cpu.history.push_slot(frames_before, frames_held);
            cpu.newest_slot_unfilled = true;
        }
        cpu.last_was_texture = true;
    }
    if texture_input.is_none() {
        // SAFETY: the context is current and the canvas has the declared image size.
        unsafe {
            canvas.read(
                input_texture.Handle,
                hardware,
                args.HostFBO,
                cpu.history.push_slot(frames_before, frames_held),
            )
        };
        if !std::mem::take(&mut cpu.newest_slot_unfilled) {
            cpu.history.drop_repeat();
        }
        // The next texture input is new, whatever it holds.
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            cpu.last_was_texture = false;
        }
    }
    #[cfg(not(target_os = "macos"))]
    let input_on_gpu = texture_input.is_some();
    let read_time = started.elapsed();
    let ctx = Context {
        frame: cpu.history.frame_number(),
        ..Context::at(time)
    };
    let frame_count = cpu.history.len();
    let out = ImageMut::U8(ViewMut::from_pixels(
        &mut cpu.output_pixels,
        w as i32,
        h as i32,
    ));
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let texture = interop.map(|interop| vfx_core::GpuFrame {
        gpu: interop.gpu(),
        frame: interop.output(),
    });
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let texture: Option<vfx_core::GpuFrame<'_>> = None;
    let on_gpu = texture.is_some();
    // A repeat of the frame and values last shown renders again only while the picture holds
    // and the last report was incomplete. Otherwise the output from then is shown again.
    let this_call = Shown {
        frame: ctx.frame,
        values: values.clone(),
        size: (w, h),
        output: (texture.as_ref())
            .map(|texture| (texture.frame.texture.clone(), texture.gpu.faults())),
    };
    let now = std::time::Instant::now();
    if cpu.newest_frame != Some(ctx.frame) {
        cpu.newest_frame = Some(ctx.frame);
        cpu.repeats.frame_came(now, None);
    }
    let unchanged = (cpu.shown.as_ref()).is_some_and(|shown| shown.matches(&this_call));
    let holds = cpu.repeats.source_holds(now, None);
    let call = cpu.repeats.call(now, unchanged, holds, MAX_INCOMPLETE_TIME);
    let show_kept = call == Call::ShowKept;
    match call {
        Call::ShowKept => {
            LOG.note("repeat: the last render's output shown again");
            cpu.kept_repeats += 1;
        }
        Call::RenderAgain => cpu.repeats_rendered_again += 1,
        Call::Render => {}
    }
    let out = match texture {
        Some(texture) => FrameOut::Texture(texture),
        None => FrameOut::Pixels(out),
    };
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let rendered = match texture_input {
        _ if show_kept => Ok(()),
        Some(interop) => {
            let input = vfx_core::FrameIn::Texture(vfx_core::GpuFrame {
                gpu: interop.gpu(),
                frame: interop.input(),
            });
            #[cfg(target_os = "macos")]
            let mut read = |pixels: &mut [Argb<u8>]| interop.read_input(pixels);
            // The shared input image is the device's during the render, so the pixels come
            // from the host's texture.
            #[cfg(target_os = "windows")]
            let mut read = |pixels: &mut [Argb<u8>]| -> Result<(), !> {
                // SAFETY: the context is current, and `pixels` holds a frame of the canvas's
                // size.
                unsafe { canvas.read(input_texture.Handle, hardware, args.HostFBO, pixels) };
                Ok(())
            };
            let mut frames =
                live_input::LiveFrames::new(&mut cpu.history, &mut read, &mut cpu.input_pixels);
            let rendered = (cpu.effect).render(&mut frames, frame_count, input, out, &values, &ctx);
            #[cfg(target_os = "macos")]
            if let Some(e) = frames.failed {
                LOG.note(&format!("warning: passing the frame through: {e}"));
                cpu.shown = None;
                // SAFETY: the context is current with the host's framebuffer bound.
                unsafe { draw_input(instance, input_texture) };
                return true;
            }
            rendered
        }
        None => {
            let input = vfx_core::FrameIn::Pixels;
            (cpu.effect).render(&mut cpu.history, frame_count, input, out, &values, &ctx)
        }
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let rendered = match show_kept {
        true => Ok(()),
        false => {
            let input = vfx_core::FrameIn::Pixels;
            (cpu.effect).render(&mut cpu.history, frame_count, input, out, &values, &ctx)
        }
    };
    if let Err(e) = rendered {
        cpu.shown = None;
        // The host's input is shown in place of the frame the effect couldn't draw, so a live
        // show never waits on the GPU. A failure inside the effect leaves the texture path in
        // use. A lost device or a panic ends the texture path, and the next frames go through
        // RAM: on macOS through `leave_texture_path`.
        LOG.note(&match &e {
            vfx_host::CpuRenderError::Panicked => {
                "warning: CPU render panicked, passing the frame through".to_owned()
            }
            e => format!("warning: CPU render failed, passing the frame through: {e}"),
        });
        #[cfg(target_os = "windows")]
        if on_gpu {
            let interop_error = match &e {
                vfx_host::CpuRenderError::Render(vfx_core::RenderError::DeviceLost) => {
                    Some(shared::InteropError::Lost(e.to_string()))
                }
                vfx_host::CpuRenderError::Panicked => {
                    Some(shared::InteropError::Failed(e.to_string()))
                }
                // The texture path stays in use, so GL gets a texture input's images back.
                vfx_host::CpuRenderError::Render(_) => instance.interop.current().and_then(
                    // SAFETY: the context is current.
                    |interop| unsafe { interop.return_images() }.err(),
                ),
            };
            if let Some(error) = interop_error {
                instance.interop.record_render_error(error);
            }
            use vfx_core::RenderError::{Gpu, Internal, OutOfMemory};
            if let vfx_host::CpuRenderError::Render(OutOfMemory | Gpu(_) | Internal(_)) = &e {
                instance.interop.drop_effect_frames();
            }
        }
        #[cfg(target_os = "macos")]
        if on_gpu {
            // SAFETY: the context is current.
            unsafe { leave_texture_path(instance, &e) };
        }
        // SAFETY: the context is current with the host's framebuffer bound.
        unsafe { draw_input(instance, input_texture) };
        return true;
    }
    let render_time = started.elapsed() - read_time;
    #[cfg(target_os = "macos")]
    if on_gpu && let Some(interop) = interop {
        // SAFETY: the context is current with the host's framebuffer bound, and the effect
        // drew into the output surface.
        if let Err(e) = unsafe { interop.present() } {
            LOG.note(&format!("warning: passing the frame through: {e}"));
            cpu.shown = None;
            // SAFETY: as above.
            unsafe {
                if vfx_core::Gpu::shared_faults().lost().is_some() {
                    end_sharing(instance);
                }
                draw_input(instance, input_texture);
            }
            return true;
        }
    }
    #[cfg(target_os = "windows")]
    if on_gpu {
        instance.interop.inject_loss_before_present();
        let hang_due = instance.interop.hang_due();
        let presented = instance.interop.current().map(|interop| {
            if hang_due {
                return Err(shared::InteropError::Hung);
            }
            // SAFETY: the context is current with the host's framebuffer bound, and the effect
            // drew into the interop's output frame.
            catch_unwind(AssertUnwindSafe(|| unsafe { interop.present() }))
                .unwrap_or_else(|_| Err(shared::InteropError::Failed("the render panicked".into())))
        });
        if let Some(Err(e)) = presented {
            // This frame exists only in the texture, so the input is shown instead. The next
            // frames go through RAM.
            cpu.shown = None;
            instance.interop.record_render_error(e);
            // SAFETY: the context is current with the host's framebuffer bound.
            unsafe { draw_input(instance, input_texture) };
            return true;
        }
    }
    if !on_gpu {
        // SAFETY: the output storage holds the full straight, top-down image, uploaded now or
        // by the render shown again.
        unsafe {
            if !show_kept {
                instance
                    .output_texture
                    .upload_bytes((w, h), argb_transfer::pixel_bytes(&cpu.output_pixels));
            }
            canvas.draw(instance.output_texture.handle);
        }
    }
    if !show_kept {
        let report = cpu.effect.report();
        cpu.repeats.rendered(now, report.incomplete, call);
        if report.atlas_full {
            cpu.renders_without_windows += 1;
            let name = vfx_host::plugin().info.name;
            LOG.note(&format!(
                "warning: {name} ran out of graphics memory and left out the oldest windows."
            ));
        }
        cpu.shown = Some(this_call);
    }
    if let Some(stage_times) = cpu.stage_times.as_mut() {
        // SAFETY: the host's context is current.
        unsafe { timing::finish_queued_gl() };
        let upload_time = started.elapsed() - read_time - render_time;
        stage_times.record(
            [read_time, render_time, upload_time],
            (w, h),
            &instance.values,
        );
    }
    cpu.frames_since_report += 1;
    if cpu.last_on_gpu != Some(on_gpu) || cpu.frames_since_report >= FRAMES_PER_REPORT {
        cpu.last_on_gpu = Some(on_gpu);
        cpu.frames_since_report = 0;
        let report = cpu.effect.report();
        if let Some(draw) = report.draw {
            LOG.note(&format!("drawing on: {draw}"));
        }
        if let Some(faces) = report.faces {
            LOG.note(&format!("face models on: {faces}"));
        }
        if let Some(fault) = report.gpu_fault {
            LOG.note(&format!("warning: the GPU didn't draw: {fault}"));
        }
    }
    #[cfg(target_os = "macos")]
    let on_gpu_path =
        "render path: CPU effect, frames kept on the GPU (IOSurface shared with OpenGL)";
    #[cfg(not(target_os = "macos"))]
    let on_gpu_path = match input_on_gpu {
        true => "render path: CPU effect, frames kept on the GPU (Vulkan shared with OpenGL)",
        false => "render path: CPU effect, output kept on the GPU (Vulkan shared with OpenGL)",
    };
    LOG.note(match on_gpu {
        true => on_gpu_path,
        false => "render path: CPU effect through RAM (texture readback)",
    });
    true
}

/// Draws the host's input into its framebuffer, in place of a frame the effect couldn't show.
///
/// # Safety
/// The host's context must be current with its framebuffer bound.
unsafe fn draw_input(instance: &Instance, input_texture: &FFGLTextureStruct) {
    if let Some(blit) = &instance.pass_through_blit {
        let max_uv = [
            input_texture.Width as f32 / input_texture.HardwareWidth.max(1) as f32,
            input_texture.Height as f32 / input_texture.HardwareHeight.max(1) as f32,
        ];
        // SAFETY: the caller has the context current with the framebuffer bound.
        unsafe { blit.draw(input_texture.Handle, gl::TEXTURE_2D, max_uv) };
    }
}

/// Sets up a CPU effect's shared images at `size` and returns whether this render can use them.
/// They are kept as long as the size stays the same, so the render thread allocates them only
/// when the size changes.
///
/// # Safety
/// The host's context must be current.
#[cfg(target_os = "windows")]
unsafe fn prepare_gpu_frames(instance: &mut Instance, size: (u32, u32)) -> bool {
    if vfx_core::Gpu::shared().is_none() {
        LOG.note("GPU frames not set up: no device is shared with OpenGL");
        return false;
    }
    // SAFETY: the context is current.
    unsafe { instance.interop.ready(size) }.is_some()
}

/// Ends the texture path after a render on it failed with `e`: a lost device ends sharing, and
/// a panic deletes this instance's surfaces, so its next frames go through RAM. Other failures
/// leave the path in use.
///
/// # Safety
/// The host's context must be current.
#[cfg(target_os = "macos")]
unsafe fn leave_texture_path(instance: &mut Instance, e: &vfx_host::CpuRenderError) {
    match e {
        vfx_host::CpuRenderError::Render(vfx_core::RenderError::DeviceLost) => {
            // SAFETY: the caller has the context current.
            unsafe { end_sharing(instance) };
        }
        vfx_host::CpuRenderError::Panicked => {
            instance.interop_disabled = true;
            if let Some(interop) = instance.interop.take() {
                // SAFETY: the caller has the context current; the interop belongs to it.
                unsafe { interop.delete() };
            }
        }
        vfx_host::CpuRenderError::Render(_) => {}
    }
}

/// Ends sharing a lost device: the effect hears of the loss, the surfaces go, and the next
/// frames go through RAM on the plugin's own device until an FF_INITIALISE_V2 after the next
/// FF_DEINITIALISE shares a device again.
///
/// # Safety
/// The host's context must be current.
#[cfg(target_os = "macos")]
unsafe fn end_sharing(instance: &mut Instance) {
    if let Some(cpu) = instance.cpu_effect.as_mut() {
        cpu.effect.device_lost();
        cpu.told_device_lost = false;
    }
    vfx_core::Gpu::unshare();
    if let Some(interop) = instance.interop.take() {
        // SAFETY: the caller has the context current; the interop belongs to it.
        unsafe { interop.delete() };
    }
    LOG.note("warning: the shared GPU device was lost, frames go through RAM");
}

/// Keeps the instance's surfaces on the device shared with CPU effects, at `size`, so the
/// effect can take its frame from one and draw into the other. False when there is no shared
/// device yet, or after it was lost.
///
/// # Safety
/// The host's context must be current.
#[cfg(target_os = "macos")]
unsafe fn prepare_gpu_frames(instance: &mut Instance, size: (u32, u32)) -> bool {
    // A poll without waiting lets a loss recorded since the last frame show.
    let lost = vfx_core::Gpu::shared().is_some_and(|gpu| {
        let _ = vfx_core::poll_device(&gpu.device, vfx_core::wgpu::PollType::Poll);
        gpu.faults().lost().is_some()
    });
    if lost {
        // SAFETY: the caller has the context current.
        unsafe { end_sharing(instance) };
        return false;
    }
    if instance.interop_disabled || vfx_core::Gpu::shared().is_none() {
        return false;
    }
    let Some(device) = vfx_host::try_device(&LOG).filter(|d| d.host_shared()) else {
        return false;
    };
    // SAFETY: the context is current.
    match unsafe {
        surface::Interop::keep_or_make(
            &mut instance.interop,
            &device,
            size,
            surface::SurfaceFormat::Bgra8,
        )
    } {
        Ok(()) => true,
        Err(e) => {
            instance.interop_disabled = device.lost().is_none();
            LOG.note(&format!("warning: GPU frames unavailable, using RAM: {e}"));
            false
        }
    }
}

/// A GPU effect: GPU-native where the platform allows, else through RAM.
unsafe fn process_gpu(
    instance: &mut Instance,
    args: &ProcessOpenGLStruct,
    input_texture: &FFGLTextureStruct,
) -> bool {
    let Some(blit) = instance.pass_through_blit.as_ref() else {
        return false;
    };
    let (w, h) = (input_texture.Width, input_texture.Height);
    // SAFETY: the closure is only called inside this function, with the host's
    // context current.
    let pass_through = |blit: &gl::Blit| unsafe {
        let max_uv = [
            w as f32 / input_texture.HardwareWidth.max(1) as f32,
            h as f32 / input_texture.HardwareHeight.max(1) as f32,
        ];
        blit.draw(input_texture.Handle, gl::TEXTURE_2D, max_uv);
        true
    };
    let values = instance.effect_values();
    let ctx = Context::at(instance.time.unwrap_or(0.0));

    // SAFETY: the caller has the host's context current.
    #[cfg(target_os = "windows")]
    if let Some(interop) = unsafe { instance.interop.ready((w, h)) } {
        // SAFETY: the context is current and the host supplies its texture and FBO.
        let rendered = catch_unwind(AssertUnwindSafe(|| unsafe {
            interop.render(
                &values,
                ctx,
                input_texture.Handle,
                (input_texture.HardwareWidth, input_texture.HardwareHeight),
                args.HostFBO,
            )
        }));
        match rendered {
            Ok(Ok(())) => {
                LOG.note("render path: GPU-native (Vulkan shared with OpenGL, no CPU copies)");
                return true;
            }
            Ok(Err(e)) => instance.interop.record_render_error(e),
            Err(_) => instance
                .interop
                .record_render_error(shared::InteropError::Failed("the render panicked".into())),
        }
    }

    // Never waits for a device: until one is open, and while a lost one is replaced, frames pass
    // through.
    let Some(device) = vfx_host::try_device(&LOG) else {
        LOG.note("render path: passing frames through: no device for the RAM path");
        return pass_through(blit);
    };

    #[cfg(target_os = "macos")]
    if !instance.interop_disabled {
        // SAFETY: the context is current.
        if let Err(e) = unsafe {
            surface::Interop::keep_or_make(
                &mut instance.interop,
                &device,
                (w, h),
                surface::SurfaceFormat::Rgba32Float,
            )
        } {
            instance.interop_disabled = device.lost().is_none();
            if device.lost().is_some() {
                LOG.note(&format!(
                    "warning: zero-copy path not set up on a lost device, passing frames through: {e}"
                ));
                return pass_through(blit);
            }
            LOG.note(&format!(
                "warning: zero-copy path unavailable, using RAM: {e}"
            ));
        }
        if let Some(interop) = &instance.interop {
            LOG.note("render path: GPU-native (IOSurface shared with OpenGL, no CPU copies)");
            let hardware = (input_texture.HardwareWidth, input_texture.HardwareHeight);
            // SAFETY: the context is current; the texture is the host's input.
            let rendered = catch_unwind(AssertUnwindSafe(|| unsafe {
                interop.render(&values, ctx, input_texture.Handle, hardware, args.HostFBO)
            }));
            if !matches!(rendered, Ok(Ok(()))) {
                LOG.note("warning: GPU render failed, passing frames through");
                return pass_through(blit);
            }
            return true;
        }
    }

    #[cfg(target_os = "windows")]
    let canvas = {
        if instance
            .float_transfer
            .as_ref()
            .is_none_or(|canvas| canvas.size != (w, h))
        {
            if let Some(old) = instance.float_transfer.take() {
                // SAFETY: the context is current; the old canvas belongs to it.
                unsafe { old.delete() };
            }
            // SAFETY: as above, the context is current.
            match unsafe { float_transfer::FloatTransfer::new((w, h)) } {
                Ok(canvas) => instance.float_transfer = Some(canvas),
                Err(e) => {
                    LOG.note(&format!(
                        "warning: RAM canvas unavailable, passing frames through: {e}"
                    ));
                    return pass_through(blit);
                }
            }
        }
        // SAFETY: the host's texture has its declared hardware size; the context is current.
        unsafe {
            instance.float_transfer.as_ref().unwrap().read(
                input_texture.Handle,
                (input_texture.HardwareWidth, input_texture.HardwareHeight),
                args.HostFBO,
            )
        }
    };
    #[cfg(not(target_os = "windows"))]
    let canvas = {
        // SAFETY: the host's texture is a 2D texture of its hardware size.
        let texels = unsafe {
            gl::read_texture(
                input_texture.Handle,
                (input_texture.HardwareWidth, input_texture.HardwareHeight),
            )
        };
        frame::texture_to_canvas(&texels, input_texture.HardwareWidth, w, h)
    };
    let job = pipeline::Job {
        spec: pipeline::Spec {
            values: &values,
            ctx,
            width: w,
            height: h,
            has_layer: false,
        },
        input: &canvas,
        layer: None,
    };
    LOG.note("render path: GPU through RAM (texture readback)");
    Instance::inject_own_device_loss(&mut instance.renders_until_own_device_loss, &device);
    let key = vfx_host::pool_key(&device);
    let result = match pipeline::run(device.gpu(), key, &job, pipeline::LIVE_LOCK_TIMEOUT) {
        Ok(result) => result,
        Err(error) => {
            LOG.note(&format!(
                "warning: GPU render failed, passing frames through: {error}"
            ));
            return pass_through(blit);
        }
    };
    #[cfg(not(target_os = "windows"))]
    let result = frame::canvas_to_texture(&result, w, h);
    // SAFETY: the context is current; the texture is the plugin's own.
    unsafe {
        instance.output_texture.upload((w, h), &result);
        #[cfg(target_os = "windows")]
        instance
            .float_transfer
            .as_ref()
            .unwrap()
            .draw(instance.output_texture.handle);
        #[cfg(not(target_os = "windows"))]
        blit.draw(instance.output_texture.handle, gl::TEXTURE_2D, [1.0, 1.0]);
    }
    true
}

// The wrapper prepares CPU effects at initialise on macOS only.
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vfx_core::{CpuEffect, FrameIn, ParamSpec, Processor, RenderError};
    use vfx_host::{Info, Plugin};

    use super::*;

    static PREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DEVICE_LOST_CALLS: AtomicUsize = AtomicUsize::new(0);
    /// While true, `prepare` waits.
    static PREPARE_HELD: (Mutex<bool>, std::sync::Condvar) =
        (Mutex::new(false), std::sync::Condvar::new());

    fn hold_prepare(held: bool) {
        *PREPARE_HELD.0.lock().unwrap_or_else(|e| e.into_inner()) = held;
        PREPARE_HELD.1.notify_all();
    }

    struct CountsPrepare;

    impl CpuEffect for CountsPrepare {
        fn params(&self) -> &[ParamSpec] {
            &[]
        }

        fn prepare(&self) {
            PREPARE_CALLS.fetch_add(1, Ordering::Relaxed);
            let held = PREPARE_HELD.0.lock().unwrap_or_else(|e| e.into_inner());
            drop(PREPARE_HELD.1.wait_while(held, |held| *held));
        }

        fn device_lost(&mut self) {
            DEVICE_LOST_CALLS.fetch_add(1, Ordering::Relaxed);
        }

        /// Kept between renders, so the wrapper passes on a device loss.
        fn keeps_state(&self) -> bool {
            true
        }

        fn frames_before(&self, _: &ParamValues, _: Option<f64>) -> usize {
            1
        }

        /// None, so frames go in as textures.
        fn frames_held(&self, _: &ParamValues, _: Option<f64>) -> usize {
            0
        }

        fn render(
            &mut self,
            _: &mut dyn vfx_core::cpu::FrameSource,
            _: usize,
            _: FrameIn<'_>,
            _: FrameOut<'_>,
            _: &ParamValues,
            _: &Context,
        ) -> Result<(), RenderError> {
            Ok(())
        }
    }

    static TEST_PLUGIN: Plugin = Plugin::new(
        Info {
            name: "Test",
            short_name: "Test",
            category: "Test",
            description: "",
            file: "VfxFfglTest",
            id: "com.vfx-core.test",
            ae_match_name: "VfxFfglTest",
            ffgl_code: "TEST",
            version: [0, 0, 0],
        },
        Kind::Cpu,
        || Processor::Cpu(Box::new(CountsPrepare)),
    );

    /// Initialise and deinitialise in one test at a time, since they share the preparing
    /// thread.
    static INITIALISE: Mutex<()> = Mutex::new(());

    /// Initialises the test plugin twice, then deinitialises it.
    fn initialise_twice() {
        vfx_host::register(&TEST_PLUGIN);
        // SAFETY: the dispatcher reads neither the input nor an instance for these codes.
        unsafe {
            plug_main(FF_INITIALISE_V2, FFMixed::uint(0), std::ptr::null_mut());
            plug_main(FF_INITIALISE_V2, FFMixed::uint(0), std::ptr::null_mut());
            plug_main(FF_DEINITIALISE, FFMixed::uint(0), std::ptr::null_mut());
        }
    }

    #[test]
    fn initialise_twice_prepares_once() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        let before = PREPARE_CALLS.load(Ordering::Relaxed);
        initialise_twice();
        assert_eq!(PREPARE_CALLS.load(Ordering::Relaxed), before + 1);
    }

    /// After initialise, the slot hands CPU effects the device initialise shared.
    #[test]
    fn initialise_shares_device_with_slot() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        initialise_twice();
        let shared = vfx_core::Gpu::shared().expect("an adapter: CI has Metal on macOS");
        let device = vfx_host::try_device(&LOG).expect("the shared device");
        assert!(device.host_shared());
        assert!(shared.faults().same_device(&device.gpu().faults()));
    }

    /// While a device is shared, the slot hands out that one each time and opens none of
    /// its own.
    #[test]
    fn slot_reuses_shared_device() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        initialise_twice();
        let device = vfx_host::try_device(&LOG).expect("the shared device");
        let again = vfx_host::try_device(&LOG).expect("the shared device");
        assert!(
            std::sync::Arc::ptr_eq(&device, &again),
            "the slot opened another device"
        );
    }

    /// A shared device lost between frames ends sharing before the next frame, which then goes
    /// through RAM on the plugin's own device, and the effect hears of the loss.
    #[test]
    fn lost_shared_device_ends_sharing() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        initialise_twice();
        let shared = vfx_core::Gpu::shared().expect("an adapter: CI has Metal on macOS");
        let mut instance = Instance::new();
        shared.device.destroy();
        let told = DEVICE_LOST_CALLS.load(Ordering::Relaxed);
        // SAFETY: with the device lost, no GL object is made or deleted.
        assert!(!unsafe { prepare_gpu_frames(&mut instance, (16, 16)) });
        assert!(
            vfx_core::Gpu::shared().is_none(),
            "the lost device is still shared"
        );
        assert_eq!(DEVICE_LOST_CALLS.load(Ordering::Relaxed), told + 1);
    }

    /// A current offscreen OpenGL 4.1 context, as a host has during a frame.
    #[expect(
        deprecated,
        reason = "FFGL hosts share frames through OpenGL, which Apple deprecated"
    )]
    fn current_context() -> objc2_open_gl::CGLContextObj {
        use objc2_open_gl::{
            CGLChoosePixelFormat, CGLCreateContext, CGLError, CGLOpenGLProfile,
            CGLPixelFormatAttribute as A, CGLSetCurrentContext,
        };
        let attributes = [
            A::CGLPFAOpenGLProfile,
            A(CGLOpenGLProfile::CGLOGLPVersion_GL4_Core.0),
            A::CGLPFAAccelerated,
            A(0),
        ];
        let mut format = std::ptr::null_mut();
        let mut formats = 0;
        let mut context = std::ptr::null_mut();
        // SAFETY: the attribute list ends with 0 and every pointer is to a local.
        unsafe {
            let chose = CGLChoosePixelFormat(
                std::ptr::NonNull::from(&attributes[0]),
                std::ptr::NonNull::from(&mut format),
                std::ptr::NonNull::from(&mut formats),
            );
            assert!(
                chose == CGLError::NoError && !format.is_null(),
                "a GL pixel format"
            );
            let made = CGLCreateContext(
                format,
                std::ptr::null_mut(),
                std::ptr::NonNull::from(&mut context),
            );
            assert!(made == CGLError::NoError, "a GL context");
            assert!(CGLSetCurrentContext(context) == CGLError::NoError);
        }
        gl::load().expect("the GL functions");
        context
    }

    /// An effect that only uploads pixels into the output it's offered, as
    /// [`FrameOut::with_pixels`] does, shows them once the frame is presented.
    #[test]
    #[ignore = "needs an accelerated OpenGL context"]
    fn uploaded_output_is_presented() {
        const SIZE: (u32, u32) = (16, 16);
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        let _context = current_context();
        initialise_twice();
        let device = vfx_host::try_device(&LOG).expect("the shared device");
        // SAFETY: the context is current for the rest of the test.
        unsafe {
            let interop = surface::Interop::new(device, SIZE, surface::SurfaceFormat::Bgra8)
                .expect("the surfaces");
            let out = FrameOut::Texture(vfx_core::GpuFrame {
                gpu: interop.gpu(),
                frame: interop.output(),
            });
            let red = Argb {
                alpha: 255,
                red: 255,
                green: 0,
                blue: 0,
            };
            out.with_pixels(|pixels| {
                if let ImageMut::U8(mut pixels) = pixels {
                    for y in pixels.rows() {
                        pixels.row_mut(y).fill(red);
                    }
                }
            })
            .expect("the upload");
            let mut target = gl::Texture::new();
            target.allocate(SIZE);
            let framebuffer = gl::TextureFramebuffer::new(target.handle, gl::TEXTURE_2D, SIZE)
                .expect("a framebuffer");
            let mut presented = Ok(());
            framebuffer.draw_into(0, || presented = interop.present());
            presented.expect("the present");
            let shown = gl::read_texture(target.handle, SIZE);
            assert_eq!(
                &shown[..4],
                &[1.0, 0.0, 0.0, 1.0],
                "the upload never reached the surface"
            );
            framebuffer.delete();
            interop.delete();
        }
    }

    /// A render that panics on the texture input deletes the instance's surfaces, and its next
    /// frame goes through RAM.
    #[test]
    #[ignore = "needs an accelerated OpenGL context"]
    fn panic_ends_texture_path() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        let _context = current_context();
        initialise_twice();
        let mut instance = Instance::new();
        // SAFETY: the context is current.
        unsafe {
            assert!(
                prepare_gpu_frames(&mut instance, (16, 16)),
                "the texture path"
            );
            leave_texture_path(&mut instance, &vfx_host::CpuRenderError::Panicked);
            assert!(instance.interop.is_none(), "the surfaces are still kept");
            assert!(
                !prepare_gpu_frames(&mut instance, (16, 16)),
                "the next frame took the texture path again"
            );
        }
    }

    /// A texture frame's history slot isn't filled, so the first frame through RAM after
    /// a device loss is a new frame even if it equals what the slot holds.
    #[test]
    #[ignore = "needs an accelerated OpenGL context"]
    fn ram_frame_after_texture_is_new() {
        const SIZE: (u32, u32) = (16, 16);
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        let _context = current_context();
        initialise_twice();
        let shared = vfx_core::Gpu::shared().expect("an adapter: CI has Metal on macOS");
        let mut instance = Instance::new();
        let mut host_input = gl::Texture::new();
        let mut host_output = gl::Texture::new();
        // SAFETY: the context is current for the rest of the test.
        unsafe {
            host_output.allocate(SIZE);
            let framebuffer = gl::TextureFramebuffer::new(host_output.handle, gl::TEXTURE_2D, SIZE)
                .expect("a framebuffer");
            let mut show = |instance: &mut Instance, level: u8| {
                host_input.upload_bytes(SIZE, &[level; 16 * 16 * 4]);
                let mut input = FFGLTextureStruct {
                    Width: SIZE.0,
                    Height: SIZE.1,
                    HardwareWidth: SIZE.0,
                    HardwareHeight: SIZE.1,
                    Handle: host_input.handle,
                };
                let mut inputs = [&raw mut input];
                let args = ProcessOpenGLStruct {
                    numInputTextures: 1,
                    inputTextures: inputs.as_mut_ptr(),
                    HostFBO: 0,
                };
                framebuffer.draw_into(0, || assert!(process_frame(instance, &args)));
                let cpu = instance.cpu_effect.as_ref().expect("a CPU effect");
                (cpu.last_was_texture, cpu.history.frame_number())
            };
            assert_eq!(show(&mut instance, 255), (true, 0));
            assert_eq!(show(&mut instance, 128), (true, 1));
            shared.device.destroy();
            // The slots were never written, so they hold zeros.
            assert_eq!(show(&mut instance, 0), (false, 2));
            // The same frame again is a repeat.
            assert_eq!(show(&mut instance, 0), (false, 2));
            framebuffer.delete();
        }
    }

    /// An initialise while a deinitialise waits for the prepare thread waits too, and prepares
    /// afterwards, so the old teardown can't drop what it prepares.
    #[test]
    fn overlapping_initialise_waits() {
        let _turn = INITIALISE.lock().unwrap_or_else(|e| e.into_inner());
        vfx_host::register(&TEST_PLUGIN);
        let initialise = || {
            // SAFETY: the dispatcher reads neither the input nor an instance for this code.
            unsafe { plug_main(FF_INITIALISE_V2, FFMixed::uint(0), std::ptr::null_mut()) };
        };
        hold_prepare(true);
        initialise();
        let deinitialised = std::thread::spawn(|| {
            // SAFETY: as above.
            unsafe { plug_main(FF_DEINITIALISE, FFMixed::uint(0), std::ptr::null_mut()) };
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        let returned = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let second = std::thread::spawn({
            let returned = returned.clone();
            move || {
                initialise();
                returned.store(true, Ordering::Release);
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        let overlapped = returned.load(Ordering::Acquire);
        hold_prepare(false);
        deinitialised.join().expect("the deinitialise");
        second.join().expect("the second initialise");
        finish_preparing();
        assert!(
            !overlapped,
            "an initialise ran during the deinitialise's join"
        );
    }
}
