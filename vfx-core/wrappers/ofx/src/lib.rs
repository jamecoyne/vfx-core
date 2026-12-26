//! The OpenFX host target: any vfx-core effect as an OpenFX plugin, for DaVinci Resolve,
//! Nuke, Natron and other OpenFX hosts. An effect crate exports one with
//! `vfx_ofx::export!(PLUGIN)` (or `vfx_plugin::export!`, which does every host).
//!
//! GPU effects: the source image is read into a straight-alpha f32 canvas, rendered on the
//! plugin's own GPU device, and written back; the general context adds the effect's layer
//! as an optional "Layer" clip. CPU effects get the host's frames at its depth, with the
//! earlier frames they ask for fetched through temporal clip access.

pub mod host;
pub mod image;
/// The OpenFX C API, generated from a release's headers by `bindings.sh`.
#[allow(non_upper_case_globals, non_camel_case_types, non_snake_case)]
pub mod sys;

mod cpu_pixels;
mod params;
mod timing;

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use vfx_core::cpu::{Argb, Depth as CpuDepth, FrameSource, View, ViewMut};
use vfx_core::{Context, FrameOut, ParamSpec, ParamValues, Processor, Region};
use vfx_host::{Kind, diag, pipeline};

use host::{Props, check_status, required, suites};
use image::{Depth, Image, Rect};
use sys::*;

/// For the export macro.
pub use vfx_host;

// The second clip this plugin defines in the general context.
const CLIP_LAYER: &CStr = c"Layer";
// The headers describe these only in prose, as a prefix plus the clip name.
const CLIP_ROI_SOURCE: &CStr = c"OfxImageClipPropRoI_Source";
const CLIP_ROI_LAYER: &CStr = c"OfxImageClipPropRoI_Layer";
const CLIP_FRAME_RANGE_SOURCE: &CStr = c"OfxImageClipPropFrameRange_Source";

// SAFETY: an `OfxPlugin` holds pointers to static strings and functions only.
unsafe impl Sync for OfxPlugin {}

static LOG: diag::Log = diag::Log::new("-OpenFX.log");

/// Exports the plugin a `vfx_host::Plugin` static describes as this binary's OpenFX plugin:
/// `OfxGetNumberOfPlugins` and `OfxGetPlugin`.
#[macro_export]
macro_rules! export {
    ($plugin:path) => {
        static __VFX_OFX_PLUGIN: $crate::sys::OfxPlugin = $crate::sys::OfxPlugin {
            pluginApi: $crate::sys::kOfxImageEffectPluginApi.as_ptr(),
            apiVersion: 1,
            pluginIdentifier: $crate::vfx_host::cstr!(env!("VFX_ID")).as_ptr(),
            pluginVersionMajor: $crate::vfx_host::parse_u32(env!("CARGO_PKG_VERSION_MAJOR")),
            pluginVersionMinor: $crate::vfx_host::parse_u32(env!("CARGO_PKG_VERSION_MINOR")),
            setHost: Some($crate::host::set_host),
            mainEntry: Some($crate::main_entry),
        };

        #[unsafe(no_mangle)]
        pub extern "C" fn OfxGetNumberOfPlugins() -> ::std::ffi::c_int {
            $crate::vfx_host::register(&$plugin);
            1
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn OfxGetPlugin(nth: ::std::ffi::c_int) -> *const $crate::sys::OfxPlugin {
            $crate::vfx_host::register(&$plugin);
            if nth == 0 {
                &__VFX_OFX_PLUGIN
            } else {
                ::std::ptr::null()
            }
        }
    };
}

/// The plugin's one entry point, which the host calls for every action.
///
/// # Safety
/// Called by the host with the OpenFX ABI.
pub unsafe extern "C" fn main_entry(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if action.is_null() {
        return kOfxStatFailed;
    }
    // SAFETY: the host passes a NUL-terminated action name.
    let action = unsafe { CStr::from_ptr(action) };
    let effect = handle as OfxImageEffectHandle;
    // A panic must not unwind into the host.
    let result = catch_unwind(AssertUnwindSafe(|| {
        dispatch(action, effect, Props(in_args), Props(out_args))
    }));
    match result {
        Ok(Ok(status)) => status,
        Ok(Err(status)) => status,
        Err(_) => {
            LOG.note(&format!("warning: {action:?} panicked"));
            kOfxStatFailed
        }
    }
}

fn dispatch(
    action: &CStr,
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> Result<OfxStatus, OfxStatus> {
    let cpu = vfx_host::plugin().kind == Kind::Cpu;
    Ok(if action == kOfxActionLoad {
        timing::open_log();
        if host::fetch_suites() {
            kOfxStatOK
        } else {
            kOfxStatErrMissingHostFeature
        }
    } else if action == kOfxActionUnload {
        vfx_host::unload(&LOG);
        kOfxStatOK
    } else if action == kOfxActionCreateInstance {
        if cpu {
            create_instance(effect)?;
        }
        kOfxStatOK
    } else if action == kOfxActionDestroyInstance {
        if cpu {
            destroy_instance(effect)?;
        }
        kOfxStatOK
    } else if action == kOfxActionDescribe {
        describe(effect)?;
        kOfxStatOK
    } else if action == kOfxImageEffectActionDescribeInContext {
        describe_in_context(effect, in_args)?;
        kOfxStatOK
    } else if action == kOfxImageEffectActionGetFramesNeeded && cpu {
        frames_needed(effect, in_args, out_args)?;
        kOfxStatOK
    } else if action == kOfxImageEffectActionGetRegionOfDefinition {
        region_of_definition(effect, in_args, out_args)?
    } else if action == kOfxImageEffectActionGetRegionsOfInterest {
        regions_of_interest(effect, in_args, out_args)?;
        kOfxStatOK
    } else if action == kOfxImageEffectActionRender {
        if cpu {
            render_cpu(effect, in_args)?;
        } else {
            render_gpu(effect, in_args)?;
        }
        kOfxStatOK
    } else if action == kOfxImageEffectActionBeginSequenceRender && cpu {
        begin_sequence(effect, in_args)?;
        kOfxStatOK
    } else {
        kOfxStatReplyDefault
    })
}

fn effect_props(effect: OfxImageEffectHandle) -> Result<Props, OfxStatus> {
    let mut props = ptr::null_mut();
    // SAFETY: a descriptor or instance handle from the host.
    check_status(unsafe { (required(suites().effect.getPropertySet)?)(effect, &mut props) })?;
    Ok(Props(props))
}

/// For properties a host may not know (OpenFX grew over versions, and hosts return
/// kOfxStatErrUnknown for names they don't recognise). Failing describe over one of
/// these would hide the plugin, so note it and carry on.
pub(crate) fn note_if_rejected(name: &CStr, result: Result<(), OfxStatus>) {
    if let Err(status) = result {
        LOG.note(&format!(
            "host rejected optional property {name:?} (status {status})"
        ));
    }
}

fn describe(effect: OfxImageEffectHandle) -> Result<(), OfxStatus> {
    let plugin = vfx_host::plugin();
    let cpu = plugin.kind == Kind::Cpu;
    let p = effect_props(effect)?;
    p.set_string(kOfxPropLabel, plugin.info.name)?;
    p.set_strs(
        kOfxImageEffectPropSupportedContexts,
        &[kOfxImageEffectContextFilter, kOfxImageEffectContextGeneral],
    )?;
    p.set_strs(
        kOfxImageEffectPropSupportedPixelDepths,
        &[kOfxBitDepthByte, kOfxBitDepthShort, kOfxBitDepthFloat],
    )?;
    note_if_rejected(
        kOfxImageEffectPluginPropGrouping,
        p.set_string(kOfxImageEffectPluginPropGrouping, plugin.info.category),
    );
    // DaVinci Resolve 21 rejects this one with kOfxStatErrUnknown.
    note_if_rejected(
        kOfxPropPluginDescription,
        p.set_string(kOfxPropPluginDescription, plugin.info.description),
    );
    // GPU effects scale pixel distances themselves; CPU effects see whole frames.
    note_if_rejected(
        kOfxImageEffectPropSupportsMultiResolution,
        p.set_int(
            kOfxImageEffectPropSupportsMultiResolution,
            0,
            i32::from(!cpu),
        ),
    );
    note_if_rejected(
        kOfxImageEffectPropSupportsTiles,
        p.set_int(kOfxImageEffectPropSupportsTiles, 0, 0),
    );
    note_if_rejected(
        kOfxImageEffectPropTemporalClipAccess,
        p.set_int(
            kOfxImageEffectPropTemporalClipAccess,
            0,
            i32::from(declares_temporal_access(cpu)),
        ),
    );
    note_if_rejected(
        kOfxImageEffectPropSupportsMultipleClipDepths,
        p.set_int(kOfxImageEffectPropSupportsMultipleClipDepths, 0, 0),
    );
    // Each render makes or leases its own instance, so concurrent renders are safe. An effect
    // that keeps state has one per instance, so its renders take turns.
    let safety = if effect_keeps_state() {
        kOfxImageEffectRenderInstanceSafe
    } else {
        kOfxImageEffectRenderFullySafe
    };
    note_if_rejected(
        kOfxImageEffectPluginRenderThreadSafety,
        p.set_str(kOfxImageEffectPluginRenderThreadSafety, 0, safety),
    );
    note_if_rejected(
        kOfxImageEffectPluginPropHostFrameThreading,
        p.set_int(kOfxImageEffectPluginPropHostFrameThreading, 0, 0),
    );
    Ok(())
}

fn define_clip(
    effect: OfxImageEffectHandle,
    name: &CStr,
    is_optional: bool,
    is_temporal: bool,
) -> Result<(), OfxStatus> {
    let mut props = ptr::null_mut();
    // SAFETY: a descriptor handle in the describe-in-context action.
    check_status(unsafe {
        (required(suites().effect.clipDefine)?)(effect, name.as_ptr(), &mut props)
    })?;
    let p = Props(props);
    p.set_str(
        kOfxImageEffectPropSupportedComponents,
        0,
        kOfxImageComponentRGBA,
    )?;
    note_if_rejected(
        kOfxImageEffectPropSupportsTiles,
        p.set_int(kOfxImageEffectPropSupportsTiles, 0, 0),
    );
    if is_optional {
        p.set_int(kOfxImageClipPropOptional, 0, 1)?;
    }
    if is_temporal {
        note_if_rejected(
            kOfxImageEffectPropTemporalClipAccess,
            p.set_int(kOfxImageEffectPropTemporalClipAccess, 0, 1),
        );
    }
    Ok(())
}

/// Whether this context has the effect's layer: the general context does, for effects
/// with one.
fn has_layer_clip(general: bool) -> bool {
    general && vfx_host::plugin().outline().layers > 0
}

fn describe_in_context(effect: OfxImageEffectHandle, in_args: Props) -> Result<(), OfxStatus> {
    let plugin = vfx_host::plugin();
    let general = in_args.str_is(kOfxImageEffectPropContext, kOfxImageEffectContextGeneral)?;
    let layer = has_layer_clip(general);
    define_clip(
        effect,
        kOfxImageEffectSimpleSourceClipName,
        false,
        declares_temporal_access(plugin.kind == Kind::Cpu),
    )?;
    if layer {
        define_clip(effect, CLIP_LAYER, true, false)?;
    }
    define_clip(effect, kOfxImageEffectOutputClipName, false, false)?;
    let mut set = ptr::null_mut();
    // SAFETY: a descriptor handle.
    check_status(unsafe { (required(suites().effect.getParamSet)?)(effect, &mut set) })?;
    params::define(set, plugin.params(), layer)
}

fn clip_handle(effect: OfxImageEffectHandle, name: &CStr) -> Option<OfxImageClipHandle> {
    let mut clip = ptr::null_mut();
    // SAFETY: an instance handle; fails for clips this context doesn't define.
    let status = unsafe {
        (suites().effect.clipGetHandle?)(effect, name.as_ptr(), &mut clip, ptr::null_mut())
    };
    (status == kOfxStatOK && !clip.is_null()).then_some(clip)
}

fn clip_props(clip: OfxImageClipHandle) -> Result<Props, OfxStatus> {
    let mut props = ptr::null_mut();
    // SAFETY: a clip handle from clipGetHandle.
    check_status(unsafe { (required(suites().effect.clipGetPropertySet)?)(clip, &mut props) })?;
    Ok(Props(props))
}

fn clip_connected(clip: OfxImageClipHandle) -> bool {
    clip_props(clip)
        .and_then(|p| p.get_int(kOfxImageClipPropConnected, 0))
        .unwrap_or(0)
        != 0
}

fn param_values(effect: OfxImageEffectHandle, time: OfxTime) -> Result<ParamValues, OfxStatus> {
    params::Reader::new(effect, time)?.values(vfx_host::plugin().params())
}

/// The GPU effect's region at `scale` (1 in canonical coordinates). CPU effects use the
/// whole frame.
fn gpu_effect_region(values: &ParamValues, scale: [f64; 2]) -> Region {
    match (vfx_host::plugin().make)() {
        Processor::Gpu(e) => e.region(values, [scale[0] as f32, scale[1] as f32]),
        Processor::Cpu(_) => Region::default(),
    }
}

fn source_rod(effect: OfxImageEffectHandle, time: OfxTime) -> Result<[f64; 4], OfxStatus> {
    let source = clip_handle(effect, kOfxImageEffectSimpleSourceClipName).ok_or(kOfxStatFailed)?;
    let mut rod = OfxRectD {
        x1: 0.0,
        y1: 0.0,
        x2: 0.0,
        y2: 0.0,
    };
    // SAFETY: a clip handle and a rectangle the host writes.
    check_status(unsafe {
        (required(suites().effect.clipGetRegionOfDefinition)?)(source, time, &mut rod)
    })?;
    Ok([rod.x1, rod.y1, rod.x2, rod.y2])
}

/// The earlier frames a CPU effect reads.
fn frames_needed(
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> Result<(), OfxStatus> {
    let time = in_args.get_double(kOfxPropTime, 0)?;
    let before = match (vfx_host::plugin().make)() {
        Processor::Cpu(e) => e.frames_before(&param_values(effect, time)?, frame_rate(effect)?),
        Processor::Gpu(_) => 0,
    };
    out_args.set_doubles(CLIP_FRAME_RANGE_SOURCE, &[time - before as f64, time])
}

/// Where the output reaches past the source, it grows by the effect's reach.
fn region_of_definition(
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> Result<OfxStatus, OfxStatus> {
    // A CPU effect never grows, so a host's frequent asks needn't read parameters or make
    // an effect.
    if vfx_host::plugin().kind == Kind::Cpu {
        return Ok(kOfxStatReplyDefault);
    }
    let time = in_args.get_double(kOfxPropTime, 0)?;
    let r = gpu_effect_region(&param_values(effect, time)?, [1.0, 1.0]);
    if !r.grows {
        return Ok(kOfxStatReplyDefault);
    }
    let rod = source_rod(effect, time)?;
    let [rx, ry] = r.reach.map(f64::from);
    out_args.set_doubles(
        kOfxImageEffectPropRegionOfDefinition,
        &[rod[0] - rx, rod[1] - ry, rod[2] + rx, rod[3] + ry],
    )?;
    Ok(kOfxStatOK)
}

/// GPU effects read their reach past the area they render; CPU effects read whole frames.
fn regions_of_interest(
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> Result<(), OfxStatus> {
    let time = in_args.get_double(kOfxPropTime, 0)?;
    if vfx_host::plugin().kind == Kind::Cpu {
        return out_args.set_doubles(CLIP_ROI_SOURCE, &source_rod(effect, time)?);
    }
    let [rx, ry] = gpu_effect_region(&param_values(effect, time)?, [1.0, 1.0])
        .reach
        .map(f64::from);
    let r = in_args.get_rect_d(kOfxImageEffectPropRegionOfInterest)?;
    let roi = [r[0] - rx, r[1] - ry, r[2] + rx, r[3] + ry];
    out_args.set_doubles(CLIP_ROI_SOURCE, &roi)?;
    if clip_handle(effect, CLIP_LAYER).is_some() {
        out_args.set_doubles(CLIP_ROI_LAYER, &roi)?;
    }
    Ok(())
}

/// A fetched image, released when dropped.
struct FetchedImage {
    props: Props,
    image: Image,
}

impl Drop for FetchedImage {
    fn drop(&mut self) {
        if let Some(release) = suites().effect.clipReleaseImage {
            // SAFETY: an image handle from clipGetImage, released once.
            unsafe { release(self.props.0) };
        }
    }
}

fn fetch_image(clip: OfxImageClipHandle, time: OfxTime) -> Result<Option<FetchedImage>, OfxStatus> {
    let mut props = ptr::null_mut();
    // SAFETY: a clip handle; a null region asks for the whole image.
    let status =
        unsafe { (required(suites().effect.clipGetImage)?)(clip, time, ptr::null(), &mut props) };
    if status == kOfxStatErrMemory || status == kOfxStatErrBadHandle {
        return Err(status);
    }
    if status != kOfxStatOK && status != kOfxStatFailed {
        LOG.note(&format!("warning: no image from the host: status {status}"));
    }
    if status != kOfxStatOK || props.is_null() {
        return Ok(None);
    }
    let p = Props(props);
    // Release the image even if describing it fails.
    let mut fetched = FetchedImage {
        props: p,
        image: Image {
            data: ptr::null_mut(),
            bounds: Rect {
                x1: 0,
                y1: 0,
                x2: 0,
                y2: 0,
            },
            row_bytes: 0,
            depth: Depth::Float,
            premultiplied: false,
        },
    };
    if !p.str_is(kOfxImageEffectPropComponents, kOfxImageComponentRGBA)? {
        return Err(kOfxStatErrImageFormat);
    }
    let depth = if p.str_is(kOfxImageEffectPropPixelDepth, kOfxBitDepthFloat)? {
        Depth::Float
    } else if p.str_is(kOfxImageEffectPropPixelDepth, kOfxBitDepthShort)? {
        Depth::Short
    } else if p.str_is(kOfxImageEffectPropPixelDepth, kOfxBitDepthByte)? {
        Depth::Byte
    } else {
        return Err(kOfxStatErrImageFormat);
    };
    fetched.image = Image {
        data: p.get_pointer(kOfxImagePropData)?.cast(),
        bounds: p.get_rect_i(kOfxImagePropBounds)?,
        row_bytes: p.get_int(kOfxImagePropRowBytes, 0)? as isize,
        depth,
        premultiplied: p.str_is(kOfxImageEffectPropPreMultiplication, kOfxImagePreMultiplied)?,
    };
    if fetched.image.data.is_null() {
        return Err(kOfxStatFailed);
    }
    Ok(Some(fetched))
}

/// The project's frames a second, if the host gives a usable rate.
fn frame_rate(effect: OfxImageEffectHandle) -> Result<Option<f64>, OfxStatus> {
    let rate = effect_props(effect)?
        .get_double(kOfxImageEffectPropFrameRate, 0)
        .ok();
    Ok(rate.filter(|r| *r > 0.0))
}

/// The host's time, in frames, in seconds. Seconds need some rate, so a host that gives none
/// counts at 24 frames a second; [`Context::frame_rate`] stays `None` for it, so an effect can tell
/// the rate is unknown.
fn seconds(time: OfxTime, frame_rate: Option<f64>) -> f64 {
    time / frame_rate.unwrap_or(24.0)
}

/// Canonical point values (full-resolution pixels, y up) to normalised canvas coordinates.
fn map_points(values: &mut ParamValues, specs: &[ParamSpec], scale: [f64; 2], canvas: Rect) {
    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
    vfx_host::map_points(values, specs, |[x, y]| {
        [
            ((f64::from(x) * scale[0] - f64::from(canvas.x1)) / w) as f32,
            ((f64::from(canvas.y2) - f64::from(y) * scale[1]) / h) as f32,
        ]
    });
}

fn render_gpu(effect: OfxImageEffectHandle, in_args: Props) -> Result<(), OfxStatus> {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    /// Whether the last failure of a GPU effect showed a message. GPU effects keep nothing per
    /// instance, so their instances share it.
    static ERROR_SHOWN: AtomicBool = AtomicBool::new(false);
    let plugin = vfx_host::plugin();
    let time = in_args.get_double(kOfxPropTime, 0)?;
    let window = in_args.get_rect_i(kOfxImageEffectPropRenderWindow)?;
    let scale = [
        in_args.get_double(kOfxImageEffectPropRenderScale, 0)?,
        in_args.get_double(kOfxImageEffectPropRenderScale, 1)?,
    ];
    let output = fetch_image(
        clip_handle(effect, kOfxImageEffectOutputClipName).ok_or(kOfxStatFailed)?,
        time,
    )?
    .ok_or(kOfxStatFailed)?;
    let source = fetch_image(
        clip_handle(effect, kOfxImageEffectSimpleSourceClipName).ok_or(kOfxStatFailed)?,
        time,
    )?;
    let layer = match clip_handle(effect, CLIP_LAYER) {
        Some(c) if clip_connected(c) => fetch_image(c, time)?,
        _ => None,
    };
    let mut values = param_values(effect, time)?;

    let window = window.intersect(&output.image.bounds);
    if window.is_empty() {
        return Ok(());
    }
    // Render a canvas that also covers the pixels the effect reads around the window.
    let r = gpu_effect_region(&values, scale);
    let read_area = window.outset(r.reach[0], r.reach[1]);
    let canvas = match &source {
        Some(s) if !r.grows => read_area.intersect(&s.image.bounds).union(&window),
        _ => read_area,
    };
    map_points(&mut values, plugin.params(), scale, canvas);
    let input = match &source {
        // SAFETY: images come from the host and are described by their own properties.
        Some(s) => unsafe { image::decode(&s.image, canvas) },
        None => vec![0.0; canvas.width() * canvas.height() * 4],
    };
    // SAFETY: as for `input`.
    let layer_pixels = layer
        .as_ref()
        .map(|l| unsafe { image::decode(&l.image, canvas) });

    let rate = frame_rate(effect)?;
    let job = pipeline::Job {
        spec: pipeline::Spec {
            values: &values,
            ctx: Context {
                time: seconds(time, rate),
                frame: time.round() as i64,
                scale: scale.map(|s| s as f32),
                premultiplied: false,
                hidden_color: false,
                frame_rate: rate,
            },
            width: canvas.width() as u32,
            height: canvas.height() as u32,
            has_layer: layer_pixels.is_some(),
        },
        input: &input,
        layer: layer_pixels.as_deref(),
    };
    let depth = output.image.depth;
    LOG.note(&format!(
        "render path: GPU effect, frames through RAM, {depth:?}"
    ));
    remove_device_when_due();
    let pixels = pipeline::render_for_editor(&LOG, &job).map_err(|error| {
        let failure = match error {
            pipeline::EditorError::Render(e) => RenderFailure::Effect(e.into()),
            pipeline::EditorError::StillNoDevice(e) => RenderFailure::StillNoDevice(e.into()),
        };
        // Show a message once per run of failures, not for every failed frame.
        if !ERROR_SHOWN.load(Relaxed) && fail_render(effect, time, &failure) {
            ERROR_SHOWN.store(true, Relaxed);
        }
        failure.status()
    })?;
    ERROR_SHOWN.store(false, Relaxed);
    // SAFETY: the window lies inside the output image's bounds and the canvas.
    unsafe { image::encode(&pixels, canvas, &output.image, window) };
    Ok(())
}

/// Hands a CPU effect the source frames it reads, oldest first, each fetched when asked for,
/// converted only if its pixels are, and released when the next is fetched or the render ends.
struct ClipFrames<'a, C> {
    clip: OfxImageClipHandle,
    /// The clip's first frame; earlier ones don't exist.
    clip_start_time: f64,
    /// The time of frame 0.
    first_frame_time: f64,
    canvas: Rect,
    error: Option<OfxStatus>,
    /// The image fetched last and its frame, kept so that hashing a frame and then converting it
    /// fetches it once. Only one is held: a host may give out few.
    fetched: Option<(usize, FetchedImage)>,
    /// Where each frame is decoded.
    decoded_pixels: &'a mut Vec<Argb<C>>,
    /// The frame `decoded_pixels` holds, which isn't fetched again if asked for again.
    decoded_index: Option<usize>,
    /// Resolve is streaming renders, so earlier frames are taken as unchanged until it pauses.
    earlier_frames_unchanged: bool,
    /// Resolve has dropped frames from this stream, which makes it playback, not an export.
    frames_dropped: bool,
    /// The index of the frame being rendered, which [`timing`] times apart from earlier ones.
    current_index: usize,
    fetch_budget: Option<usize>,
    may_be_exported: bool,
    /// Whether to fetch nothing more once another instance has rendered inside a fetch.
    stops_above_effect: bool,
    stopped: bool,
    /// `Some` only when timing is enabled.
    times: Option<timing::RenderTimes>,
}

impl<C> ClipFrames<'_, C> {
    /// Leaves frame `index`'s image in `fetched`, or nothing there if the frame can't be had.
    fn fetch(&mut self, index: usize) {
        if self.fetched.as_ref().is_some_and(|(i, _)| *i == index) {
            return;
        }
        self.release();
        let time = self.first_frame_time + index as f64;
        if time < self.clip_start_time || self.stopped {
            return;
        }
        let started = timing::start(&self.times);
        let fetched = fetch_image(self.clip, time);
        if let Some(t) = &mut self.times {
            t.fetches += 1;
            timing::add(&mut t.fetch, started);
        }
        if self.stops_above_effect && THREAD_RENDER.get() == ThreadRender::AroundAnother {
            self.stopped = true;
            return;
        }
        match fetched {
            Ok(Some(image)) => {
                if let Some(t) = &mut self.times {
                    t.fetched_image
                        .get_or_insert(timing::ImageShape::of(&image.image));
                }
                self.fetched = Some((index, image));
            }
            Ok(None) => {
                self.error.get_or_insert(kOfxStatFailed);
            }
            Err(e) => {
                self.error.get_or_insert(e);
            }
        }
    }

    /// Gives the held image back to the host, which may keep every image it gave out until then.
    fn release(&mut self) {
        let Some(held) = self.fetched.take() else {
            return;
        };
        let started = timing::start(&self.times);
        drop(held);
        if let Some(t) = &mut self.times {
            t.releases += 1;
            timing::add(&mut t.release, started);
        }
    }
}

impl<C: CpuDepth> FrameSource for ClipFrames<'_, C> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<vfx_core::cpu::Image<'_>>)) {
        let (w, h) = (self.canvas.width() as i32, self.canvas.height() as i32);
        if self.decoded_index != Some(index) {
            self.decoded_index = None;
            self.fetch(index);
            let Some((_, frame)) = &self.fetched else {
                f(None);
                return;
            };
            let started = timing::start(&self.times);
            // SAFETY: `fetched` holds the image alive.
            unsafe { cpu_pixels::decode_into(&frame.image, self.canvas, self.decoded_pixels) };
            self.decoded_index = Some(index);
            if let Some(t) = &mut self.times {
                t.conversions += 1;
                timing::add(&mut t.conversion, started);
            }
        }
        let started = timing::start(&self.times);
        f(Some(C::image(View::from_pixels(self.decoded_pixels, w, h))));
        if let Some(t) = &mut self.times {
            let stage = match index == self.current_index {
                true => &mut t.current_frame,
                false => &mut t.earlier_frames,
            };
            timing::add(stage, started);
        }
    }

    /// `wanted` sees the host's own rows: a check that finds a frame unchanged never converts it.
    fn with_frame_if_wanted(
        &mut self,
        index: usize,
        wanted: &mut dyn FnMut(&[&[u8]]) -> bool,
        f: &mut dyn FnMut(Option<vfx_core::cpu::Image<'_>>),
    ) {
        self.fetch(index);
        let Some((_, frame)) = &self.fetched else {
            f(None);
            return;
        };
        let started = timing::start(&self.times);
        // SAFETY: `fetched` holds the image alive through the call.
        let convert = unsafe { cpu_pixels::with_image_bytes(&frame.image, self.canvas, wanted) };
        if let Some(t) = &mut self.times {
            t.row_reads += 1;
            timing::add(&mut t.row_read, started);
        }
        if convert {
            self.with_frame(index, f);
        }
    }

    fn fixed(&self) -> bool {
        self.earlier_frames_unchanged
    }

    /// Playback that has fallen behind must not fall further behind to stay exact.
    fn live(&self) -> bool {
        self.frames_dropped
    }

    /// A frame Resolve dropped costs far more to fetch than one it decoded for playback, so
    /// playback goes without it, as segcam 1.1 does when it can't keep up.
    fn held(&self) -> usize {
        if self.frames_dropped { 1 } else { usize::MAX }
    }

    fn fetch_budget(&self) -> Option<usize> {
        self.fetch_budget
    }

    fn may_be_exported(&self) -> bool {
        self.may_be_exported
    }
}

/// Removes the core slot's device when the render after `VFX_OFX_REMOVE_DEVICE_AFTER` CPU
/// or GPU renders starts, the way a driver reset would. It's for the mini hosts' device loss tests.
/// The variable is read at the first render.
fn remove_device_when_due() {
    static AFTER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static RENDERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let after = AFTER.get_or_init(|| {
        let after = std::env::var("VFX_OFX_REMOVE_DEVICE_AFTER").ok()?;
        after.trim().parse().ok()
    });
    let Some(after) = *after else {
        return;
    };
    if RENDERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) != after {
        return;
    }
    let note = match vfx_core::device::slot().try_wait() {
        Err(e) => format!("warning: VFX_OFX_REMOVE_DEVICE_AFTER: no device: {e}"),
        #[cfg(not(windows))]
        Ok(device) => {
            let device = &device.gpu().device;
            device.destroy();
            let _ = vfx_core::poll_device(device, vfx_core::wgpu::PollType::wait_indefinitely());
            format!("removed the GPU device after {after} renders")
        }
        #[cfg(windows)]
        Ok(device) => match vfx_host::remove_d3d12_device(&device.gpu().device) {
            Ok(()) => format!("removed the GPU device after {after} renders"),
            Err(e) => format!("warning: VFX_OFX_REMOVE_DEVICE_AFTER: {e}"),
        },
    };
    LOG.note(&note);
}

/// The bytes of earlier frames one render in Resolve fetches, counted as unpadded
/// RGBA at the output depth, up to twice this for the analysis of its own frame.
/// Resolve holds every image a render fetches until the render returns.
const FETCH_BUDGET_BYTES: usize = 1 << 30;

/// [`FETCH_BUDGET_BYTES`], or `VFX_OFX_FETCH_BUDGET_MB`.
fn fetch_budget_bytes() -> usize {
    budget_from_env("VFX_OFX_FETCH_BUDGET_MB").unwrap_or(FETCH_BUDGET_BYTES)
}

/// The variable `name` in MiB where that is a whole number, read for each render so the mini
/// host can change it between renders. Any other value is logged and ignored.
fn budget_from_env(name: &str) -> Option<usize> {
    let mb = std::env::var(name).ok()?;
    match mb.trim().parse::<usize>() {
        Ok(mb) => Some(mb.saturating_mul(1 << 20)),
        Err(e) => {
            LOG.note(&format!("warning: {name} {mb:?} ignored ({e})"));
            None
        }
    }
}

/// The most bytes of earlier frames a render that may be exported fetches, of the `needed` it
/// would take to be exact, counted as [`FETCH_BUDGET_BYTES`] is. Resolve keeps every image until
/// the render returns. Past the limit the first frames of an export that starts mid clip have a
/// shorter trail.
///
/// On macOS a fetched frame takes 75 MB at 1080p in float, 2.3 times its pixels. Frames may take
/// 60% of the machine's memory if that is enough for all of them: 192 at 1080p in float on
/// 24 GB, 128 on 16 GB and 64 on 8 GB. The defaults, which look for faces only, read 61; with
/// motion they read 125. If it isn't enough they take half of that. At 4K, 48 frames had a 24 GB
/// Mac swap for 3 to 10 seconds a seek, and 24 took 1.2.
///
/// On Windows the limit follows the card, see [`card_limit`], and is lower for one of several
/// `stacked` effects, see [`stacked_limit`].
///
/// `VFX_OFX_START_BUDGET_MB` replaces the limit for the mini host's tests.
fn start_budget_bytes(needed: usize, stacked: bool) -> usize {
    if let Some(bytes) = budget_from_env("VFX_OFX_START_BUDGET_MB") {
        return bytes;
    }
    #[cfg(target_os = "macos")]
    if let Some(memory) = physical_memory() {
        return start_limit((memory as f64 * 0.6 / 2.3) as usize, needed);
    }
    #[cfg(windows)]
    let card = {
        static CARD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let found = || vfx_core::device::busiest_card_memory().inspect(|&card| _ = CARD.set(card));
        CARD.get().copied().or_else(found)
    };
    #[cfg(not(windows))]
    let card = None;
    match stacked && cfg!(windows) {
        true => stacked_limit(card, needed),
        false => start_limit(card.map_or(2 << 30, card_limit), needed),
    }
}

/// The bytes of pixels a render may fetch on a card with `memory` bytes. Resolve itself takes about
/// 4 GiB of the card at 1080p, 1 GiB stays free, and a fetched frame takes up to 1.5 times its
/// pixels. Playback's limit is the least.
fn card_limit(memory: u64) -> usize {
    card_room(memory).clamp(FETCH_BUDGET_BYTES, 4 << 30)
}

fn card_room(memory: u64) -> usize {
    memory.saturating_sub(5 << 30) as usize / 3 * 2
}

/// The limit of each of several effects on one clip. Resolve holds the images of all of them at the
/// same time, and ends when the card is full. The room is shared by three.
fn stacked_limit(card: Option<u64>, needed: usize) -> usize {
    let share = card.map_or(0, card_room) / 3;
    start_limit(share.min(4 << 30), needed).max(FETCH_BUDGET_BYTES)
}

/// `most` where `needed` fits in it, or half.
fn start_limit(most: usize, needed: usize) -> usize {
    if needed <= most { most } else { most / 2 }
}

/// The machine's memory in bytes.
#[cfg(target_os = "macos")]
fn physical_memory() -> Option<u64> {
    let mut bytes = 0_u64;
    let mut size = size_of::<u64>();
    // SAFETY: hw.memsize is a 64 bit integer, and `size` says how much room there is.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    (status == 0 && bytes > 0).then_some(bytes)
}

/// The frames of `canvas` at `depth` that fit in `bytes`, at least 2: a stream
/// under a budget reads `budget - 1` new frames a render, so 1 would never
/// catch up. Above 8K in float 2 frames are more than 1 GiB.
fn frames_within(bytes: usize, canvas: Rect, depth: Depth) -> usize {
    (bytes / frame_bytes(canvas, depth).max(1)).max(2)
}

/// The bytes of a frame of `canvas` at `depth`, unpadded.
fn frame_bytes(canvas: Rect, depth: Depth) -> usize {
    canvas.width() * canvas.height() * 4 * depth.bytes_per_channel()
}

/// Whether to declare temporal clip access. Resolve hands over earlier frames without it and
/// plays back far slower with it.
fn declares_temporal_access(cpu: bool) -> bool {
    cpu && !host::is_resolve()
}

fn effect_keeps_state() -> bool {
    vfx_host::CpuInstance::new(vfx_host::plugin().make, true).is_some_and(|i| i.is_kept())
}

/// An instance's CPU effect, kept between renders under the shared policy
/// ([`vfx_host::CpuInstance`]) when the effect keeps state, and its last render.
struct KeptEffect {
    effect: vfx_host::CpuInstance,
    last_render: std::sync::Mutex<Option<LastRender>>,
    /// Whether the error for this run of failed renders has been shown ([`host::show_error`]).
    error_shown: std::sync::atomic::AtomicBool,
    /// Whether [`retry`] ran out of tries since the last render that succeeded.
    retries_spent: std::sync::atomic::AtomicBool,
    /// Whether it has rendered inside another instance's render, see [`enter_render`].
    feeds_effect: std::sync::atomic::AtomicBool,
    /// Whether it has rendered inside another instance's render, or around one.
    stacked: std::sync::atomic::AtomicBool,
}

/// The innermost render on a thread.
#[derive(Clone, Copy, PartialEq)]
enum ThreadRender {
    None,
    Alone,
    /// Another instance has rendered inside it.
    AroundAnother,
}

thread_local! {
    static THREAD_RENDER: std::cell::Cell<ThreadRender> =
        const { std::cell::Cell::new(ThreadRender::None) };
}

/// Marks this thread as rendering until the guard drops. The guard holds whether it was already:
/// where one segcam sits under another, Resolve renders the lower one's earlier frames inside the
/// upper one's fetches.
fn enter_render() -> std::mem::DropGuard<bool, impl FnOnce(bool)> {
    let inside = THREAD_RENDER.replace(ThreadRender::Alone) != ThreadRender::None;
    std::mem::DropGuard::new(inside, |inside| {
        THREAD_RENDER.set(match inside {
            true => ThreadRender::AroundAnother,
            false => ThreadRender::None,
        });
    })
}

/// Calls `render` with `stream` and whether the instance is `stacked`. The first render around
/// another instance's may stop, as [`RenderFailure::AboveEffect`]. It then starts over with the
/// stacked limit, which can't stop. An instance stays stacked.
fn render_in_stack(
    stream: &mut StreamPosition,
    inside: bool,
    stacked: &std::sync::atomic::AtomicBool,
    mut render: impl FnMut(StreamPosition, bool) -> Result<(), RenderFailure>,
) -> Result<(), RenderFailure> {
    use std::sync::atomic::Ordering::AcqRel;
    let known = stacked.fetch_or(inside, AcqRel) || inside;
    let mut rendered = render(*stream, known);
    if let Err(RenderFailure::AboveEffect) = rendered {
        LOG.note("another effect renders inside this one: reading fewer frames at once");
        *stream = StreamPosition::default();
        rendered = render(*stream, true);
    }
    stacked.fetch_or(THREAD_RENDER.get() == ThreadRender::AroundAnother, AcqRel);
    rendered
}

/// The position of an instance's render, `inside` another instance's or not. `feeds_effect` stays
/// set after the first one inside: Resolve renders the lower segcam's frame for the one being
/// exported before it calls the upper one.
fn position_beside_effects(
    stream: StreamPosition,
    inside: bool,
    feeds_effect: &std::sync::atomic::AtomicBool,
) -> StreamPosition {
    use std::sync::atomic::Ordering::AcqRel;
    match (inside, feeds_effect.fetch_or(inside, AcqRel)) {
        // It may have played alone until now and lack frames, so it checks everything.
        (true, false) => StreamPosition::default(),
        (_, true) => stream.feeding_effect(),
        (false, false) => stream,
    }
}

/// Why a render action failed.
enum RenderFailure {
    /// A host call failed with this status.
    Host(OfxStatus),
    /// The effect's render failed.
    Effect(vfx_host::CpuRenderError),
    /// The effect's render failed, and it lacked a frame that the host didn't hand over.
    EffectAndRead(vfx_host::CpuRenderError),
    /// The render found no device, and an earlier render in this outage already waited and
    /// timed out. It fails right away without showing a message, because the outage already
    /// showed one.
    StillNoDevice(vfx_host::CpuRenderError),
    /// Another instance rendered inside a fetch, and this render would have held too much.
    AboveEffect,
}

impl From<OfxStatus> for RenderFailure {
    fn from(status: OfxStatus) -> Self {
        Self::Host(status)
    }
}

impl RenderFailure {
    fn status(&self) -> OfxStatus {
        match self {
            Self::Host(status) => *status,
            Self::Effect(_)
            | Self::EffectAndRead(_)
            | Self::StillNoDevice(_)
            | Self::AboveEffect => kOfxStatFailed,
        }
    }

    /// Whether the same render may succeed a little later, on the same device. A full card counts
    /// under any GPU error, because a refused allocation makes the calls that use it fail too, and
    /// the device keeps only the last error.
    fn may_pass(&self) -> bool {
        use vfx_core::RenderError::{Gpu, OutOfMemory, Timeout};
        use vfx_host::CpuRenderError::Render;
        match self {
            Self::Host(status) => *status == kOfxStatErrMemory,
            Self::Effect(Render(error)) | Self::EffectAndRead(Render(error)) => {
                matches!(error, OutOfMemory | Timeout | Gpu(_))
            }
            Self::Effect(_)
            | Self::EffectAndRead(_)
            | Self::StillNoDevice(_)
            | Self::AboveEffect => false,
        }
    }

    /// Whether the effect still has what it kept from earlier frames. Only its draw failed, on a
    /// device it still has.
    fn keeps_frames(&self) -> bool {
        match self {
            Self::Effect(vfx_host::CpuRenderError::Render(error)) => !error.needs_device(),
            _ => false,
        }
    }

    /// This failure as one of a render that lacked a frame.
    fn after_failed_read(self) -> Self {
        match self {
            Self::Effect(error) => Self::EffectAndRead(error),
            failure => failure,
        }
    }
}

/// How many milliseconds to wait before each new try of a failed render. A host may write the plain
/// clip for a render that fails, and doesn't ask for the frame again.
const RETRY_DELAYS_MS: [u64; 5] = [250, 500, 1000, 2000, 4000];

/// No new try starts this long after the first failure. A try that times out takes that long itself.
const RETRY_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Calls `render` again while its failure [may pass](RenderFailure::may_pass), after each of
/// [`RETRY_DELAYS_MS`]. `wait` sleeps and returns the time since the first failure.
///
/// Resolve holds every frame it hands over until this action returns, so a new try goes on at
/// `stream` and reads little. Once a read has failed, each try reads the whole trail again, and so
/// does the render after a last failure.
fn retry(
    mut failure: RenderFailure,
    mut stream: StreamPosition,
    mut render: impl FnMut(StreamPosition) -> Result<(), RenderFailure>,
    mut wait: impl FnMut(std::time::Duration) -> std::time::Duration,
) -> Result<(), RenderFailure> {
    for delay in RETRY_DELAYS_MS.map(std::time::Duration::from_millis) {
        if !failure.may_pass() || wait(delay) >= RETRY_LIMIT {
            break;
        }
        let keeps_frames = failure.keeps_frames();
        if !keeps_frames {
            stream = StreamPosition::default();
        }
        match render(stream) {
            Ok(()) => return Ok(()),
            Err(next) if keeps_frames => failure = next,
            Err(next) => failure = next.after_failed_read(),
        }
    }
    Err(failure)
}

/// Fails the render action and shows an effect's failure on the instance. A host that gets
/// `kOfxStatFailed` may show the plain clip for the frame without any message. Returns whether
/// a message was shown.
fn fail_render(effect: OfxImageEffectHandle, frame: f64, failure: &RenderFailure) -> bool {
    let name = vfx_host::plugin().info.name;
    let error = match failure {
        RenderFailure::Host(_) | RenderFailure::AboveEffect => return false,
        RenderFailure::StillNoDevice(error) => {
            LOG.note(&format!(
                "warning: {name} couldn't render frame {frame}: {error}, shown once per outage"
            ));
            return false;
        }
        RenderFailure::Effect(error) | RenderFailure::EffectAndRead(error) => error,
    };
    let text = format!("{name} couldn't render frame {frame}: {error}");
    LOG.note(&format!("warning: {text}"));
    let shown = host::show_error(effect, &text);
    if !shown {
        LOG.note("warning: the host showed no message for the failed render");
    }
    shown
}

/// Logs that windows are missing from a frame the host may write to a file. The render still
/// succeeds: DaVinci Resolve writes the plain clip for a failed one. This doesn't call
/// [`host::show_error`], because Resolve's dialog holds playback until it is closed and doesn't
/// show the text.
fn note_missing_windows(hint: Option<&str>) {
    let name = vfx_host::plugin().info.name;
    let mut text = format!("{name} ran out of graphics memory and left out the oldest windows.");
    if let Some(hint) = hint {
        text += " ";
        text += hint;
    }
    LOG.note(&format!("warning: {text}"));
}

/// A frame rendered, when it finished, and where it stood in its stream.
#[derive(Clone, Copy)]
struct LastRender {
    frame: i64,
    finished: std::time::Instant,
    stream: StreamPosition,
}

impl LastRender {
    /// What the next render goes by. Nothing after one with a `failure` that may have checked no
    /// earlier frame, so that the next one checks them all.
    fn ended(frame: i64, stream: StreamPosition, failure: Option<&RenderFailure>) -> Option<Self> {
        let checked = |f: &RenderFailure| f.keeps_frames() && stream.earlier_unchanged();
        failure.is_none_or(checked).then(|| Self {
            frame,
            finished: std::time::Instant::now(),
            stream,
        })
    }
}

/// Where a render stands among the renders before it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StreamPosition {
    /// The frame before the last step back.
    jumped_from: Option<i64>,
    /// It follows the last render: a short step forward, soon after that one finished. How long a
    /// render itself takes says nothing about this.
    follows: bool,
    /// It follows, and so did the last, so earlier frames are taken as unchanged. The render that
    /// breaks a stream and the next check them: an export can still step back after it. The step
    /// back to a frame [`Self::skipped_after_run`] went over breaks none.
    continues: bool,
    /// How many renders in a row have stepped one frame. Any other step starts the count over, so
    /// a retimed clip's steps can't add up to look like playback dropping frames. From the first
    /// frame skipped after a run it keeps its count, which a possible stop needs.
    single_steps: u32,
    /// It skipped one frame after running in order. An export that swaps two frames does so too and
    /// steps back next, so this one still reads what it skipped.
    skipped_after_run: bool,
    /// The stream went on forward after such a skip, which an export doesn't do past its first few
    /// frames. It stays so until the stream breaks, since later frames build on what went missing,
    /// and the renders that break it check everything again.
    frames_dropped: bool,
    /// A big step out of a run, forward to where playback stopped or back to
    /// the start of a loop, so this render checks everything, unless renders
    /// carry on straight after it.
    possible_stop: bool,
    /// Another frame straight after a render that checked the earlier ones, or that did so itself.
    /// Nobody edits a clip in that time, so earlier frames are taken as unchanged. An export's
    /// first renders come this way, out of order, and so does the play from a pause.
    after_check: bool,
}

impl StreamPosition {
    /// Whether the kept earlier frames are taken as unchanged. Any other render checks them.
    fn earlier_unchanged(self) -> bool {
        self.continues || self.after_check
    }

    /// Whether an export may write this render. An export looks like a play from a pause, so only
    /// playback that dropped frames, or that just jumped, surely isn't one.
    fn may_be_exported(self) -> bool {
        !(self.frames_dropped || self.possible_stop)
    }

    /// This position for an effect that feeds another one. That one asks for the frames it lacks,
    /// in any order, so a gap between them is no sign of playback.
    fn feeding_effect(self) -> Self {
        Self {
            frames_dropped: false,
            possible_stop: false,
            ..self
        }
    }
}

/// Steps of one frame before a skipped frame counts as dropped.
const RUN_BEFORE_DROPS: u32 = 8;

/// The longest step forward that continues a stream. Playback falling behind steps a few frames. A
/// stop steps further, to the frame the playhead reached, and that frame stays on screen, so it has
/// to be exact.
const MAX_STREAM_STEP: i64 = 16;

/// How soon after a possible stop's render the next has to start to resume playback. It tells
/// Resolve carrying on, which asks for the next frame at once, from a person seeking, who can't be
/// this quick. A step of any size then is playback, since the check made it long.
const MAX_RESUME_GAP: std::time::Duration = std::time::Duration::from_millis(100);

/// Where a render of `frame` starting at `now` stands.
fn stream_position(
    last: Option<LastRender>,
    frame: i64,
    now: std::time::Instant,
) -> StreamPosition {
    const MAX_STREAM_GAP: std::time::Duration = std::time::Duration::from_secs(1);
    let Some(last) = last else {
        return StreamPosition::default();
    };
    // Resolve still has the frame it rendered before a trail was read, and doesn't ask for it again.
    let jumped_from = last.stream.jumped_from;
    let step = match frame - last.frame {
        2 if jumped_from == Some(frame - 1) => 1,
        step => step,
    };
    // Back from an effect above this one reading its trail, to a frame a little past the one before
    // that. The frames between aren't dropped, and this isn't where playback stopped.
    let after_trail_read = jumped_from
        .is_some_and(|from| last.frame < from && (1..=MAX_STREAM_STEP).contains(&(frame - from)));
    // Playback that drops frames also passes the place it was sought back from.
    if after_trail_read && step != 1 && last.stream.may_be_exported() {
        return StreamPosition::default();
    }
    let gap = now.duration_since(last.finished);
    let soon = gap < MAX_STREAM_GAP;
    // Renders carrying on straight after what looked like a stop: playback had
    // a hitch or wrapped to the start of its loop. The check that stop made
    // leaves it where it was, so it goes on without another.
    let resumes = last.stream.possible_stop && gap < MAX_RESUME_GAP && step >= 1;
    // The second frame of a swapped pair in an export. The run before it vouches for the earlier
    // frames, and nobody edits a clip between the two.
    let fills_skip = soon && step == -1 && last.stream.skipped_after_run;
    let follows = resumes || fills_skip || soon && (1..=MAX_STREAM_STEP).contains(&step);
    let continues = follows && (resumes || last.stream.follows);
    let skips = step > 1 && last.stream.single_steps >= RUN_BEFORE_DROPS;
    let frames_dropped = continues
        && !fills_skip
        && (resumes
            || last.stream.frames_dropped
            || last.stream.skipped_after_run
            || skips && step > 2);
    let skipped_after_run = continues && !frames_dropped && skips;
    // The render that made a possible stop broke the stream, so resuming restores the count.
    let single_steps = if resumes {
        last.stream.single_steps.max(RUN_BEFORE_DROPS)
    } else if !continues {
        0
    } else if step == 1 {
        last.stream.single_steps + 1
    } else if frames_dropped || skipped_after_run {
        last.stream.single_steps
    } else {
        0
    };
    StreamPosition {
        jumped_from: if step < 0 {
            Some(last.frame)
        } else {
            jumped_from
        },
        follows,
        continues,
        single_steps,
        skipped_after_run,
        frames_dropped,
        possible_stop: soon
            // A jump back after steps of one frame each may also be an effect above this one that
            // reads its trail again. Only playback that already fell behind is sure to loop.
            && (step > MAX_STREAM_STEP || step < -MAX_STREAM_STEP && last.stream.frames_dropped)
            && last.stream.single_steps >= RUN_BEFORE_DROPS,
        after_check: !last.stream.continues
            && last.stream.may_be_exported()
            && gap < MAX_RESUME_GAP
            && step != 0,
    }
}

fn create_instance(effect: OfxImageEffectHandle) -> Result<(), OfxStatus> {
    let Some(instance) = vfx_host::CpuInstance::new(vfx_host::plugin().make, true) else {
        return Ok(());
    };
    if !instance.is_kept() {
        return Ok(());
    }
    if let Ok(values) = param_values(effect, 0.0) {
        instance.values_known(&values);
    }
    let kept: *mut KeptEffect = Box::into_raw(Box::new(KeptEffect {
        effect: instance,
        last_render: std::sync::Mutex::new(None),
        error_shown: std::sync::atomic::AtomicBool::new(false),
        retries_spent: std::sync::atomic::AtomicBool::new(false),
        feeds_effect: std::sync::atomic::AtomicBool::new(false),
        stacked: std::sync::atomic::AtomicBool::new(false),
    }));
    // SAFETY: an instance handle; the pointer is freed in destroy-instance.
    check_status(unsafe {
        (required(suites().prop.propSetPointer)?)(
            effect_props(effect)?.0,
            kOfxPropInstanceData.as_ptr(),
            0,
            kept.cast(),
        )
    })
}

fn destroy_instance(effect: OfxImageEffectHandle) -> Result<(), OfxStatus> {
    let props = effect_props(effect)?;
    let kept = props
        .get_pointer(kOfxPropInstanceData)
        .unwrap_or(ptr::null_mut());
    if !kept.is_null() {
        // SAFETY: an instance handle; the pointer is cleared before what it points at is freed.
        check_status(unsafe {
            (required(suites().prop.propSetPointer)?)(
                props.0,
                kOfxPropInstanceData.as_ptr(),
                0,
                ptr::null_mut(),
            )
        })?;
        // SAFETY: the Box from create-instance, freed once.
        drop(unsafe { Box::from_raw(kept.cast::<KeptEffect>()) });
    }
    Ok(())
}

fn kept_for_instance<'a>(
    effect: OfxImageEffectHandle,
) -> Result<Option<&'a KeptEffect>, OfxStatus> {
    let kept = effect_props(effect)?
        .get_pointer(kOfxPropInstanceData)
        .unwrap_or(ptr::null_mut());
    // SAFETY: set from a Box in create-instance and freed only in destroy-instance.
    Ok(unsafe { kept.cast::<KeptEffect>().as_ref() })
}

/// Ends the stream, so the next render checks earlier frames. Hosts send this for single frames
/// too, Resolve around every render, so a range of one frame leaves the stream alone.
fn begin_sequence(effect: OfxImageEffectHandle, in_args: Props) -> Result<(), OfxStatus> {
    LOG.note("begin sequence render");
    let range = [0, 1].map(|i| in_args.get_double(kOfxImageEffectPropFrameRange, i));
    if let [Ok(first), Ok(last)] = range
        && last > first
        && let Some(kept) = kept_for_instance(effect)?
    {
        *kept.last_render.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    Ok(())
}

/// Frames between logging a kept effect's report.
const FRAMES_PER_REPORT: i64 = 300;

fn render_cpu(effect: OfxImageEffectHandle, in_args: Props) -> Result<(), OfxStatus> {
    if let Some(kept) = kept_for_instance(effect)? {
        let frame = in_args.get_double(kOfxPropTime, 0)?.round() as i64;
        let last = *kept.last_render.lock().unwrap_or_else(|p| p.into_inner());
        let in_render = enter_render();
        let stream = position_beside_effects(
            stream_position(last, frame, std::time::Instant::now()),
            *in_render,
            &kept.feeds_effect,
        );
        let mut host_stream = if host::is_resolve() {
            stream
        } else {
            StreamPosition::default()
        };
        let render =
            |stream, stacked| render_cpu_effect(&kept.effect, effect, in_args, stream, stacked);
        let mut rendered = render_in_stack(&mut host_stream, *in_render, &kept.stacked, render);
        let stacked = kept.stacked.load(std::sync::atomic::Ordering::Acquire);
        let spent = &kept.retries_spent;
        if let Err(failure) = rendered {
            rendered = if !failure.may_pass()
                || !host_stream.may_be_exported()
                || spent.load(std::sync::atomic::Ordering::Acquire)
            {
                Err(failure)
            } else {
                LOG.note("a render failed: trying the frame again");
                let failed = std::time::Instant::now();
                let retried = retry(
                    failure,
                    host_stream,
                    |stream| render(stream, stacked),
                    |delay| {
                        std::thread::sleep(delay);
                        failed.elapsed()
                    },
                );
                spent.store(retried.is_err(), std::sync::atomic::Ordering::Release);
                retried
            };
        }
        let shown = &kept.error_shown;
        let ended = LastRender::ended(frame, stream, rendered.as_ref().err());
        let rendered = match rendered {
            Ok(()) => {
                shown.store(false, std::sync::atomic::Ordering::Release);
                spent.store(false, std::sync::atomic::Ordering::Release);
                Ok(())
            }
            Err(failure) => {
                // Show a message once per run of failures, not for every failed frame.
                if !shown.load(std::sync::atomic::Ordering::Acquire)
                    && fail_render(effect, frame as f64, &failure)
                {
                    shown.store(true, std::sync::atomic::Ordering::Release);
                }
                Err(failure.status())
            }
        };
        if rendered.is_ok() && host_stream.may_be_exported() {
            let report = kept.effect.report();
            if report.atlas_full {
                note_missing_windows(report.atlas_hint);
            }
        }
        // A report clones what the effect found, so it isn't asked for every frame.
        if last.is_none() || frame.rem_euclid(FRAMES_PER_REPORT) == 0 {
            let report = kept.effect.report();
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
        *kept.last_render.lock().unwrap_or_else(|p| p.into_inner()) = ended;
        return rendered;
    }
    let fresh = vfx_host::CpuInstance::new(vfx_host::plugin().make, false).ok_or(kOfxStatFailed)?;
    let rendered = render_cpu_effect(&fresh, effect, in_args, StreamPosition::default(), false);
    // A fresh instance can't remember whether this run of failures already showed a message.
    // Showing one for every failed frame would stop the host each time, so it only logs the
    // failure.
    rendered.map_err(|failure| {
        if let RenderFailure::Effect(error) = &failure {
            let name = vfx_host::plugin().info.name;
            LOG.note(&format!("warning: {name} couldn't render a frame: {error}"));
        }
        failure.status()
    })
}

fn render_cpu_effect(
    cpu_effect: &vfx_host::CpuInstance,
    effect: OfxImageEffectHandle,
    in_args: Props,
    stream: StreamPosition,
    stacked: bool,
) -> Result<(), RenderFailure> {
    let time = in_args.get_double(kOfxPropTime, 0)?;
    let output = fetch_image(
        clip_handle(effect, kOfxImageEffectOutputClipName).ok_or(kOfxStatFailed)?,
        time,
    )?
    .ok_or(kOfxStatFailed)?;
    let source = clip_handle(effect, kOfxImageEffectSimpleSourceClipName).ok_or(kOfxStatFailed)?;
    let source_props = clip_props(source)?;
    let clip_start_time = source_props.get_double(kOfxImageEffectPropFrameRange, 0)?;
    let values = param_values(effect, time)?;
    // Frames go back to the clip's first: earlier ones aren't missing, there are none.
    let rate = frame_rate(effect)?;
    let frame_count = (cpu_effect.frames_before(&values, rate) + 1)
        .min((time - clip_start_time).max(0.0) as usize + 1);
    let ctx = Context {
        time: seconds(time, rate),
        frame: time.round() as i64,
        // CPU effects see whole frames; a host may leave the scale out.
        scale: [0, 1].map(|i| {
            in_args
                .get_double(kOfxImageEffectPropRenderScale, i)
                .unwrap_or(1.0) as f32
        }),
        premultiplied: source_props
            .str_is(kOfxImageEffectPropPreMultiplication, kOfxImagePreMultiplied)?,
        // The alpha of a clip marked opaque means nothing.
        hidden_color: source_props.str_is(
            kOfxImageEffectPropPreMultiplication,
            kOfxImageUnPreMultiplied,
        )?,
        frame_rate: rate,
    };
    let window = in_args
        .get_rect_i(kOfxImageEffectPropRenderWindow)?
        .intersect(&output.image.bounds);
    LOG.note(&format!(
        "render path: CPU effect, {:?} frames, {frame_count} read",
        output.image.depth
    ));
    remove_device_when_due();
    let render = CpuRender {
        effect: cpu_effect,
        source,
        clip_start_time,
        first_frame_time: time - (frame_count - 1) as f64,
        frame_count,
        canvas: output.image.bounds,
        values: &values,
        ctx: &ctx,
        output: &output.image,
        window,
        stream,
        stacked,
    };
    if output.image.depth == Depth::Byte {
        render.at_depth::<u8>()
    } else {
        render.at_depth::<f32>()
    }
}

/// Buffers kept on each rendering thread, so a render allocates no frame-sized memory. A render
/// takes them out while it runs, so one nested inside it on the same thread starts empty.
trait ScratchBuffers: CpuDepth {
    fn with_scratch<R>(f: impl FnOnce(&mut Vec<Argb<Self>>, &mut Vec<Argb<Self>>) -> R) -> R;
}

thread_local! {
    static SCRATCH_U8: std::cell::RefCell<[Vec<Argb<u8>>; 2]> = const {
        std::cell::RefCell::new([Vec::new(), Vec::new()])
    };
    static SCRATCH_F32: std::cell::RefCell<[Vec<Argb<f32>>; 2]> = const {
        std::cell::RefCell::new([Vec::new(), Vec::new()])
    };
}

impl ScratchBuffers for u8 {
    fn with_scratch<R>(f: impl FnOnce(&mut Vec<Argb<u8>>, &mut Vec<Argb<u8>>) -> R) -> R {
        let [mut a, mut b] = SCRATCH_U8.take();
        let result = f(&mut a, &mut b);
        SCRATCH_U8.set([a, b]);
        result
    }
}

impl ScratchBuffers for f32 {
    fn with_scratch<R>(f: impl FnOnce(&mut Vec<Argb<f32>>, &mut Vec<Argb<f32>>) -> R) -> R {
        let [mut a, mut b] = SCRATCH_F32.take();
        let result = f(&mut a, &mut b);
        SCRATCH_F32.set([a, b]);
        result
    }
}

/// One render of a CPU effect, whichever depth it runs at.
struct CpuRender<'a> {
    effect: &'a vfx_host::CpuInstance,
    source: OfxImageClipHandle,
    clip_start_time: f64,
    first_frame_time: f64,
    frame_count: usize,
    canvas: Rect,
    values: &'a ParamValues,
    ctx: &'a Context,
    output: &'a Image,
    window: Rect,
    stream: StreamPosition,
    /// Several effects on the clip read through each other.
    stacked: bool,
}

impl CpuRender<'_> {
    /// Renders at `C` and writes the window to the host's output. The error is the render's or
    /// the first failed frame fetch's. If a render failed because there was no device, it waits
    /// for the slot's next device ([`vfx_host::wait_for_next_device`]), whether or not the
    /// render is live, and runs once more as a render that isn't live. That way the effect also
    /// waits for whatever it builds on the device.
    fn at_depth<C: ScratchBuffers>(&self) -> Result<(), RenderFailure> {
        let canvas = self.canvas;
        C::with_scratch(|decoded_pixels, output_pixels| {
            let needed = (self.frame_count - 1) * frame_bytes(canvas, self.output.depth);
            // A fresh effect has nothing kept to draw while it catches up.
            // Holding fetched images is measured in Resolve only.
            let budget_bytes = (self.effect.is_kept() && host::is_resolve()).then(|| {
                match self.stream.may_be_exported() {
                    true => start_budget_bytes(needed, self.stacked),
                    false => fetch_budget_bytes(),
                }
            });
            let over_stacked_limit =
                |bytes: usize| bytes.min(needed) > start_budget_bytes(needed, true);
            let mut frames = ClipFrames::<C> {
                clip: self.source,
                clip_start_time: self.clip_start_time,
                first_frame_time: self.first_frame_time,
                canvas,
                error: None,
                fetched: None,
                decoded_pixels,
                decoded_index: None,
                earlier_frames_unchanged: self.stream.earlier_unchanged(),
                frames_dropped: self.stream.frames_dropped,
                current_index: self.frame_count - 1,
                fetch_budget: budget_bytes
                    .map(|bytes| frames_within(bytes, canvas, self.output.depth)),
                may_be_exported: self.stream.may_be_exported(),
                stops_above_effect: !self.stacked && budget_bytes.is_some_and(over_stacked_limit),
                stopped: false,
                times: timing::enabled().then(timing::RenderTimes::default),
            };
            let started = timing::start(&frames.times);
            let (w, h) = (canvas.width() as i32, canvas.height() as i32);
            let mut render = |frames: &mut ClipFrames<'_, C>| {
                output_pixels.clear();
                output_pixels.resize(canvas.width() * canvas.height(), Argb::default());
                let view = C::image_mut(ViewMut::from_pixels(output_pixels, w, h));
                let out = FrameOut::Pixels(view);
                let input = vfx_core::FrameIn::Pixels;
                let count = self.frame_count;
                (self.effect).render(frames, count, input, out, self.values, self.ctx)
            };
            let mut rendered = render(&mut frames);
            if frames.stopped {
                return Err(RenderFailure::AboveEffect);
            }
            let mut next_device = None;
            if let Err(vfx_host::CpuRenderError::Render(error)) = &rendered
                && error.needs_device()
            {
                let found = vfx_host::wait_for_next_device();
                if found == vfx_host::NextDevice::Ready {
                    LOG.note(&format!(
                        "{error}: rendering frame {} again",
                        self.ctx.frame
                    ));
                    frames.frames_dropped = false;
                    rendered = render(&mut frames);
                }
                next_device = Some(found);
            }
            // The host can free what it holds for this render before the output is written.
            frames.release();
            rendered.map_err(|error| match next_device {
                Some(vfx_host::NextDevice::StillOut) => RenderFailure::StillNoDevice(error),
                _ if frames.error.is_some() => RenderFailure::EffectAndRead(error),
                _ => RenderFailure::Effect(error),
            })?;
            let render = started.map(|s| s.elapsed());
            let started = timing::start(&frames.times);
            // SAFETY: the render window is clipped to the output and canvas bounds.
            unsafe { cpu_pixels::encode(output_pixels, canvas, self.output, self.window) };
            if let (Some(times), Some(render), Some(started)) = (&frames.times, render, started) {
                let line = timing::RenderLine {
                    frame: self.ctx.frame,
                    frames_asked: self.frame_count,
                    earlier_unchanged: self.stream.earlier_unchanged(),
                    frames_dropped: self.stream.frames_dropped,
                    render,
                    output: started.elapsed(),
                };
                timing::log(&line, times);
            }
            frames
                .error
                .map_or(Ok(()), |status| Err(RenderFailure::Host(status)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_limit_leaves_room() {
        // As cards report themselves, a little under their nominal size.
        let frames = |mib: u64| card_limit(mib << 20) / (1920 * 1080 * 16);
        assert_eq!(
            [4095, 6143, 8191, 12281, 24563].map(frames),
            [32, 32, 64, 129, 129]
        );
    }

    #[test]
    fn enter_render_reports_outer_render() {
        let outer = enter_render();
        assert!(!*outer);
        assert!(*enter_render());
        assert!(!std::thread::spawn(|| *enter_render()).join().unwrap());
        drop(outer);
        assert!(!*enter_render());
    }

    #[test]
    fn stacked_limit_shares_card() {
        // 124 and 40 earlier frames at 1080p in float, on cards of 8, 12, 16 and 24 GB.
        let cards = [8191, 12281, 16376, 24563].map(|mib| Some(mib << 20));
        let limits = |frames: usize| {
            cards.map(|card| stacked_limit(card, frames * 1920 * 1080 * 16) / (1920 * 1080 * 16))
        };
        assert_eq!(limits(124), [32, 32, 39, 129]);
        assert_eq!(limits(40), [32, 50, 79, 129]);
        assert_eq!(stacked_limit(None, usize::MAX), FETCH_BUDGET_BYTES);
    }

    #[cfg(not(windows))]
    #[test]
    fn stacked_limit_is_for_windows_only() {
        let needed = 124 * 1920 * 1080 * 16;
        assert_eq!(
            start_budget_bytes(needed, true),
            start_budget_bytes(needed, false)
        );
    }

    mod render_in_stack {
        use super::*;
        use std::sync::atomic::AtomicBool;

        /// Renders an instance, with another one inside its render or not, that stops as
        /// [`CpuRender::at_depth`] does. Returns whether each try was stacked and trusted what the
        /// instance keeps.
        fn tries(stacked: &AtomicBool, another: bool) -> Vec<(bool, bool)> {
            let outer = enter_render();
            let mut stream = StreamPosition {
                continues: true,
                ..StreamPosition::default()
            };
            let mut tries = Vec::new();
            let rendered =
                super::super::render_in_stack(&mut stream, *outer, stacked, |stream, stacked| {
                    tries.push((stacked, stream.earlier_unchanged()));
                    if another {
                        drop(enter_render());
                    }
                    let around = THREAD_RENDER.get() == ThreadRender::AroundAnother;
                    match around && !stacked {
                        true => Err(RenderFailure::AboveEffect),
                        false => Ok(()),
                    }
                });
            assert!(rendered.is_ok());
            tries
        }

        #[test]
        fn lone_effect_renders_once() {
            let stacked = AtomicBool::new(false);
            assert_eq!(tries(&stacked, false), [(false, true)]);
            assert!(!stacked.into_inner());
        }

        #[test]
        fn upper_effect_restarts_once() {
            let stacked = AtomicBool::new(false);
            assert_eq!(tries(&stacked, true), [(false, true), (true, false)]);
            assert_eq!(tries(&stacked, true), [(true, true)]);
        }

        #[test]
        fn lower_effect_starts_stacked() {
            let _upper = enter_render();
            assert_eq!(tries(&AtomicBool::new(false), false), [(true, true)]);
        }

        /// The middle one of three.
        #[test]
        fn middle_effect_renders_once() {
            let _upper = enter_render();
            assert_eq!(tries(&AtomicBool::new(false), true), [(true, true)]);
        }
    }

    mod position_beside_effects {
        use super::*;
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        /// The positions of renders 30 ms apart, each of a frame, `inside` another's render or not.
        fn positions(renders: impl IntoIterator<Item = (i64, bool)>) -> Vec<StreamPosition> {
            positions_with_pause(renders, None)
        }

        /// As [`positions`], with 1.2 s before the first render of frame `paused`.
        fn positions_with_pause(
            renders: impl IntoIterator<Item = (i64, bool)>,
            mut paused: Option<i64>,
        ) -> Vec<StreamPosition> {
            let feeds_effect = AtomicBool::new(false);
            let mut now = Instant::now();
            let mut last = None;
            let render = |(frame, inside)| {
                let pause = paused.take_if(|paused| *paused == frame).is_some();
                now += Duration::from_millis(if pause { 1200 } else { 30 });
                let stream = stream_position(last, frame, now);
                let stream = super::super::position_beside_effects(stream, inside, &feeds_effect);
                last = Some(LastRender {
                    frame,
                    finished: now,
                    stream,
                });
                stream
            };
            renders.into_iter().map(render).collect()
        }

        /// The upper of two segcams leaves out the frames it kept, or Resolve the one it still has.
        #[test]
        fn gaps_are_no_playback() {
            let kept_frames = (1..=17)
                .map(|f| (f, true))
                .chain([(21, false), (22, false)]);
            let still_held = (636..=759)
                .map(|f| (f, true))
                .chain([761, 762, 761, 763].map(|f| (f, false)));
            let renders = [Vec::from_iter(kept_frames), Vec::from_iter(still_held)];
            for positions in renders.map(positions) {
                assert!(positions.iter().all(|p| p.may_be_exported()));
            }
        }

        /// Nothing renders inside the upper segcam's renders until it pauses at frame 60 and reads
        /// its trail.
        #[test]
        fn export_from_clip_start_is_no_playback() {
            for opening in [&[0, 1, 2][..], &[0, 0, 2, 1], &[0, 2, 1]] {
                let in_order = opening.iter().copied().chain(3..=60).map(|f| (f, false));
                let trail = (0..=59).map(|f| (f, true));
                let after = (61..=90).map(|f| (f, false));
                let renders = in_order.chain(trail).chain(after);
                let positions = positions_with_pause(renders, Some(60));
                assert!(positions.iter().all(|p| p.may_be_exported()), "{opening:?}");
            }
        }

        /// The lower segcam drops frames in playback before the upper one is switched on.
        #[test]
        fn first_render_inside_checks_all() {
            let alone = (0..=20).chain([23, 26, 29]).map(|f| (f, false));
            let positions = positions(alone.chain([(30, true), (33, true)]));
            let [.., alone, first, second] = positions[..] else {
                unreachable!()
            };
            assert!(alone.frames_dropped);
            assert_eq!(first, StreamPosition::default());
            assert!(second.may_be_exported());
        }
    }

    #[test]
    fn start_limit_halves_when_short() {
        assert_eq!(start_limit(100, 100), 100);
        assert_eq!(start_limit(100, 101), 50);
    }

    #[test]
    fn frames_within_budget_per_canvas() {
        let rect = |x2, y2| Rect {
            x1: 0,
            y1: 0,
            x2,
            y2,
        };
        let gib = FETCH_BUDGET_BYTES;
        assert_eq!(frames_within(gib, rect(1920, 1080), Depth::Float), 32);
        assert_eq!(frames_within(gib, rect(3840, 2160), Depth::Float), 8);
        assert_eq!(frames_within(gib, rect(1920, 1080), Depth::Byte), 129);
        let huge = rect(16384, 16384);
        assert_eq!(frames_within(gib, huge, Depth::Float), 2, "at least 2");
    }

    /// Where renders of `frames`, in this order, stand, each taking `render_time`.
    fn positions(frames: &[i64], render_time: std::time::Duration) -> Vec<StreamPosition> {
        positions_with_gaps(frames, render_time, |_| std::time::Duration::ZERO)
    }

    /// As [`positions`], with `gap_before(i)` passing between render `i - 1` and render `i`.
    fn positions_with_gaps(
        frames: &[i64],
        render_time: std::time::Duration,
        gap_before: impl Fn(usize) -> std::time::Duration,
    ) -> Vec<StreamPosition> {
        let mut last = None;
        let mut now = std::time::Instant::now();
        frames
            .iter()
            .enumerate()
            .map(|(i, &frame)| {
                now += gap_before(i);
                let stream = stream_position(last, frame, now);
                now += render_time;
                last = Some(LastRender {
                    frame,
                    finished: now,
                    stream,
                });
                stream
            })
            .collect()
    }

    /// Which renders of `frames`, in this order, continue a stream.
    fn streamed(frames: &[i64]) -> Vec<bool> {
        positions(frames, std::time::Duration::ZERO)
            .iter()
            .map(|p| p.continues)
            .collect()
    }

    #[test]
    fn seconds_uses_frame_rate() {
        assert_eq!(seconds(48.0, Some(60.0)), 0.8);
        assert_eq!(seconds(48.0, None), 2.0);
    }

    /// The last frame of [`run_followed_by`]'s playback.
    const RUN_END: i64 = 15;

    /// `more` after playback of frames 0 to 13 that then drops a frame.
    fn run_followed_by(more: &[i64]) -> Vec<i64> {
        let run: Vec<i64> = (0..=13).collect();
        [&run[..], &[RUN_END], more].concat()
    }

    /// The render after a possible stop, starting `gap` after it.
    fn after_possible_stop(gap: std::time::Duration) -> StreamPosition {
        let jump = RUN_END + MAX_STREAM_STEP + 1;
        let frames = run_followed_by(&[jump, jump + 3]);
        let last_index = frames.len() - 1;
        let streams = positions_with_gaps(&frames, std::time::Duration::ZERO, |i| {
            if i == last_index {
                gap
            } else {
                std::time::Duration::ZERO
            }
        });
        *streams.last().unwrap()
    }

    /// A render from a `testdata/resolve-loop-wrap-*.txt` log and what the
    /// wrapper logged for it.
    struct LoggedRender {
        frame: i64,
        start: std::time::Duration,
        end: std::time::Duration,
        continues: bool,
        frames_dropped: bool,
    }

    /// `VFX_OFX_TIMING` logs of Resolve 21 playing a clip on loop, through the
    /// wrap back to frame 0.
    const LOOP_WRAP_LOGS: [(&str, &str); 2] = [
        (
            "macOS",
            include_str!("../testdata/resolve-loop-wrap-macos.txt"),
        ),
        (
            "Windows",
            include_str!("../testdata/resolve-loop-wrap-windows.txt"),
        ),
    ];

    fn parse_log(log: &str) -> Vec<LoggedRender> {
        log.lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let fields: Vec<&str> = line.split(' ').collect();
                let [frame, end_ms, render_ms, continues, frames_dropped] = fields[..] else {
                    panic!("malformed line {line:?}");
                };
                let end = std::time::Duration::from_millis(end_ms.parse().unwrap());
                let render =
                    std::time::Duration::from_secs_f64(render_ms.parse::<f64>().unwrap() / 1000.0);
                LoggedRender {
                    frame: frame.parse().unwrap(),
                    start: end - render,
                    end,
                    continues: continues == "1",
                    frames_dropped: frames_dropped == "1",
                }
            })
            .collect()
    }

    /// Where `renders` stand, each starting and finishing when it did.
    fn replay(renders: &[LoggedRender]) -> Vec<StreamPosition> {
        let origin = std::time::Instant::now();
        let mut last = None;
        renders
            .iter()
            .map(|render| {
                let stream = stream_position(last, render.frame, origin + render.start);
                last = Some(LastRender {
                    frame: render.frame,
                    finished: origin + render.end,
                    stream,
                });
                stream
            })
            .collect()
    }

    fn wrap_index(renders: &[LoggedRender]) -> usize {
        renders
            .windows(2)
            .position(|pair| pair[1].frame < pair[0].frame)
            .expect("the log loops back")
            + 1
    }

    mod retry {
        use super::*;
        use std::time::Duration;
        use vfx_core::RenderError;

        fn failed(error: RenderError) -> RenderFailure {
            RenderFailure::Effect(error.into())
        }

        /// Retries a render whose tries take `render_time` and fail but for the one numbered
        /// `succeeds`. Returns whether it succeeded, how many tries it took and the time.
        fn run(
            first: RenderFailure,
            succeeds: usize,
            render_time: Duration,
        ) -> (bool, usize, Duration) {
            let clock = std::cell::Cell::new(Duration::ZERO);
            let mut tries = 0;
            let render = |_| {
                tries += 1;
                clock.set(clock.get() + render_time);
                match tries == succeeds {
                    true => Ok(()),
                    false => Err(failed(RenderError::OutOfMemory)),
                }
            };
            let wait = |delay| {
                clock.set(clock.get() + delay);
                clock.get()
            };
            let succeeded =
                super::super::retry(first, StreamPosition::default(), render, wait).is_ok();
            (succeeded, tries, clock.get())
        }

        #[test]
        fn stops_at_success() {
            let (succeeded, tries, _) = run(failed(RenderError::OutOfMemory), 3, Duration::ZERO);
            assert_eq!((succeeded, tries), (true, 3));
        }

        /// The second try lacks a frame, so no later one trusts what is kept.
        #[test]
        fn failed_read_ends_stream() {
            let run: Vec<i64> = (0..12).collect();
            let stream = *positions(&run, Duration::ZERO).last().unwrap();
            let mut trusted = Vec::new();
            let render = |start: StreamPosition| {
                trusted.push(start.earlier_unchanged());
                let failure = failed(RenderError::OutOfMemory);
                Err(match trusted.len() {
                    2 => failure.after_failed_read(),
                    _ => failure,
                })
            };
            let first = failed(RenderError::OutOfMemory);
            let last = super::super::retry(first, stream, render, |_| Duration::ZERO);
            assert_eq!(trusted, [true, true, false, false, false]);
            assert!(LastRender::ended(11, stream, last.err().as_ref()).is_none());
        }

        #[test]
        fn starts_no_try_after_limit() {
            let quick = run(failed(RenderError::OutOfMemory), usize::MAX, Duration::ZERO);
            assert_eq!(quick, (false, 5, Duration::from_millis(7750)));
            let (_, tries, _) = run(failed(RenderError::Timeout), usize::MAX, RETRY_LIMIT);
            assert_eq!(tries, 1);
        }

        #[test]
        fn skips_lasting_failures() {
            let lasting = [
                RenderFailure::Host(kOfxStatFailed),
                RenderFailure::Effect(vfx_host::CpuRenderError::Panicked),
                RenderFailure::StillNoDevice(RenderError::DeviceLost.into()),
            ];
            for failure in lasting {
                assert_eq!(run(failure, 1, Duration::ZERO), (false, 0, Duration::ZERO));
            }
            assert!(run(RenderFailure::Host(kOfxStatErrMemory), 1, Duration::ZERO).0);
        }
    }

    mod stream_position {
        use super::*;

        fn out_of_memory() -> RenderFailure {
            RenderFailure::Effect(vfx_core::RenderError::OutOfMemory.into())
        }

        /// The position of a render straight after one that checked everything, or failed.
        fn straight_after(failure: Option<&RenderFailure>) -> StreamPosition {
            let last = LastRender::ended(100, StreamPosition::default(), failure);
            stream_position(last, 101, std::time::Instant::now())
        }

        /// Frames edited before a failed render are still unchecked after it.
        #[test]
        fn failure_checks_all() {
            assert!(straight_after(None).after_check);
            assert!(!straight_after(Some(&out_of_memory())).earlier_unchanged());
        }

        /// In a stream the frames were unchanged before the draw failed.
        #[test]
        fn draw_failure_keeps_stream() {
            let run: Vec<i64> = (0..12).collect();
            let stream = *positions(&run, std::time::Duration::ZERO).last().unwrap();
            let after = |failure: RenderFailure| {
                let last = LastRender::ended(11, stream, Some(&failure));
                stream_position(last, 12, std::time::Instant::now())
            };
            assert!(after(out_of_memory()).continues);
            let lasting = [
                RenderFailure::Host(kOfxStatErrMemory),
                RenderFailure::Effect(vfx_host::CpuRenderError::Panicked),
                RenderFailure::Effect(vfx_core::RenderError::DeviceLost.into()),
            ];
            for failure in lasting {
                assert_eq!(after(failure), StreamPosition::default());
            }
        }

        #[test]
        fn only_forward_steps_continue() {
            // How Resolve 21 starts an export, then playback skipping, a seek back and a jump.
            let frames = [0, 0, 0, 2, 1, 3, 4, 7, 5, 200, 201, 202];
            let expected = [
                false, false, false, false, false, false, true, true, false, false, false, true,
            ];
            assert_eq!(streamed(&frames), expected);
        }

        /// A render that takes long doesn't end its own stream, which would make the next read every
        /// frame and take long too, for the rest of the playback.
        #[test]
        fn slow_render_continues() {
            let streams = positions(&[0, 1, 2, 3, 4], std::time::Duration::from_secs(8));
            assert_eq!(
                streams.iter().map(|p| p.continues).collect::<Vec<_>>(),
                [false, false, true, true, true]
            );
        }

        /// An export's skips at its start aren't dropped frames; playback's later on are, until the
        /// stream breaks.
        #[test]
        fn frames_dropped_only_after_run() {
            let dropped = |frames: &[i64]| {
                positions(frames, std::time::Duration::ZERO)
                    .iter()
                    .map(|p| p.frames_dropped)
                    .collect::<Vec<_>>()
            };
            let export_start = [0, 0, 0, 2, 1, 3, 4, 5, 6];
            assert!(!dropped(&export_start).contains(&true));
            let run: Vec<i64> = (0..12).collect();
            let playback = [&run[..], &[13, 14, 15, 2, 3, 4]].concat();
            let want = (0..playback.len()).map(|i| (13..=14).contains(&i));
            assert_eq!(dropped(&playback), want.collect::<Vec<_>>());
        }

        /// A swapped pair skips one frame, so more are playback's at once.
        #[test]
        fn longer_skip_drops_frames_at_once() {
            let run: Vec<i64> = (0..12).collect();
            let frames = [&run[..], &[14]].concat();
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams[12].frames_dropped);
        }

        /// Resolve renders some frames of a TIFF export in swapped pairs.
        #[test]
        fn swapped_pair_drops_no_frames() {
            let run: Vec<i64> = (0..12).collect();
            let frames = [&run[..], &[13, 12, 14, 15, 16]].concat();
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams.iter().all(|p| p.may_be_exported()), "{streams:?}");
        }

        /// The run before a swapped pair checked its frames, so the step back and the frame after
        /// it don't, which past the memory limit would cost them their trail.
        #[test]
        fn swapped_pair_trusts_run() {
            let run: Vec<i64> = (0..12).collect();
            let frames = [&run[..], &[13, 12, 14, 15]].concat();
            let gap = std::time::Duration::from_millis(500);
            let streams = positions_with_gaps(&frames, std::time::Duration::ZERO, |_| gap);
            let after = &streams[13..];
            let unchecked = |p: &StreamPosition| p.earlier_unchanged() && p.may_be_exported();
            assert!(after.iter().all(unchecked), "{after:?}");
        }

        /// An export from mid clip with a segcam above this one, which reads its trail twice as
        /// Resolve asks for the first frame twice.
        #[test]
        fn trail_reads_drop_no_frames() {
            let frames: Vec<i64> = (540..=600).chain(540..=620).collect();
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams.iter().all(|p| p.may_be_exported()), "{streams:?}");
            assert!(!streams[61].earlier_unchanged(), "the jump back checks");
        }

        /// What the lower of two segcams rendered in an export from frame 688 in Resolve 21. Before each
        /// of its first frames the upper one reads its trail, and Resolve has the last frame it asked
        /// for already.
        #[test]
        fn frames_resolve_has_are_not_dropped() {
            let frames: Vec<i64> = [688]
                .into_iter()
                .chain(564..=687)
                .chain([689])
                .chain(566..=688)
                .chain(690..=707)
                .collect();
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams.iter().all(|p| p.may_be_exported()), "{streams:?}");
        }

        /// What the lower of two segcams renders where the upper one reads its trail in parts, or
        /// Resolve opens an export with a swapped pair.
        #[test]
        fn trail_read_end_checks_all() {
            let swapped_pair = [760]
                .into_iter()
                .chain(636..=759)
                .chain([762])
                .chain(638..=761)
                .chain(763..=800);
            let both_read = [760]
                .into_iter()
                .chain(636..=759)
                .chain([762, 761])
                .chain(637..=760)
                .chain([763, 762])
                .chain(764..=800);
            let in_parts = [1000]
                .into_iter()
                .chain(984..=999)
                .chain([1001])
                .chain(941..=956)
                .chain([1002])
                .chain(957..=972)
                .chain([1003])
                .chain(973..=983)
                .chain(1004..=1040);
            let orders: [Vec<i64>; 3] = [
                swapped_pair.collect(),
                both_read.collect(),
                in_parts.collect(),
            ];
            for frames in orders {
                let gap = std::time::Duration::from_millis(30);
                let streams = positions_with_gaps(&frames, std::time::Duration::ZERO, |_| gap);
                let live = frames
                    .iter()
                    .zip(&streams)
                    .filter(|(_, p)| !p.may_be_exported());
                assert_eq!(live.map(|(f, _)| f).collect::<Vec<_>>(), Vec::<&i64>::new());
            }
        }

        /// Playback drops frames where it passes the frame it was sought back from.
        #[test]
        fn seek_back_keeps_frames_dropped() {
            let frames: Vec<i64> = (0..=40).chain(5..=20).chain((23..=50).step_by(3)).collect();
            let streams = positions(&frames, std::time::Duration::ZERO);
            let dropping = streams.iter().zip(&frames).filter(|(_, f)| **f > 40);
            assert!(
                dropping
                    .map(|(p, _)| p)
                    .all(|p| p.continues && p.frames_dropped)
            );
        }

        /// The jump to where the playhead stopped is checked, since that frame stays on screen.
        #[test]
        fn stop_jump_breaks() {
            let frames = run_followed_by(&[RUN_END + MAX_STREAM_STEP + 1]);
            let stop = *positions(&frames, std::time::Duration::ZERO)
                .last()
                .unwrap();
            assert!(stop.possible_stop);
            assert!(!stop.continues && !stop.frames_dropped);
        }

        /// Renders carrying on after a big step were a hitch: one check, then playback goes on dropping
        /// frames, where checking again would take long enough to step past the limit again.
        #[test]
        fn hitch_resumes_after_one_check() {
            let jump = RUN_END + MAX_STREAM_STEP + 1;
            let frames = run_followed_by(&[jump, jump + 3, jump + 6]);
            let streams = positions(&frames, std::time::Duration::ZERO);
            let [hitch, resumed, next] = streams[streams.len() - 3..] else {
                unreachable!()
            };
            assert!(hitch.possible_stop && !hitch.continues);
            assert!(resumed.continues && resumed.frames_dropped);
            assert!(next.continues && next.frames_dropped);
        }

        /// However long the check took, a render straight after it is playback.
        #[test]
        fn hitch_resumes_at_any_step() {
            let jump = RUN_END + MAX_STREAM_STEP + 1;
            let frames = run_followed_by(&[jump, jump + 300]);
            let resumed = *positions(&frames, std::time::Duration::ZERO)
                .last()
                .unwrap();
            assert!(resumed.continues && resumed.frames_dropped);
        }

        /// A one frame step straight after a possible stop resumes playback, and the
        /// run after it drops frames until the next big step.
        #[test]
        fn resume_accepts_single_step() {
            let jump = RUN_END + MAX_STREAM_STEP + 1;
            let run: Vec<i64> = (jump + 1..jump + 40).collect();
            let stop = jump + 40 + MAX_STREAM_STEP;
            let frames = run_followed_by(&[&[jump], &run[..], &[stop]].concat());
            let streams = positions(&frames, std::time::Duration::ZERO);
            let [hitch, resumed @ .., last] = &streams[streams.len() - run.len() - 2..] else {
                unreachable!()
            };
            assert!(hitch.possible_stop && !hitch.continues);
            assert!(
                resumed
                    .iter()
                    .all(|p| p.continues && p.frames_dropped && !p.possible_stop)
            );
            assert!(last.possible_stop && !last.continues && !last.frames_dropped);
        }

        /// A person can step one frame 200 ms after a possible stop; that isn't playback.
        #[test]
        fn resume_rejects_paused_step() {
            let jump = RUN_END + MAX_STREAM_STEP + 1;
            let frames = run_followed_by(&[jump, jump + 1]);
            let last_index = frames.len() - 1;
            let streams = positions_with_gaps(&frames, std::time::Duration::ZERO, |i| {
                if i == last_index {
                    std::time::Duration::from_millis(200)
                } else {
                    std::time::Duration::ZERO
                }
            });
            let after = streams.last().unwrap();
            assert!(after.follows && !after.continues && !after.frames_dropped);
        }

        /// A render 200 ms after a possible stop follows it but doesn't resume: a person can
        /// step that fast.
        #[test]
        fn paused_follow_does_not_resume() {
            let after = after_possible_stop(std::time::Duration::from_millis(200));
            assert!(after.follows && !after.continues && !after.frames_dropped);
        }

        /// Past the stream's gap, what follows a big step is new: an ordinary break.
        #[test]
        fn gap_after_big_step_breaks() {
            let after = after_possible_stop(std::time::Duration::from_secs(2));
            assert!(!after.follows && !after.continues && !after.frames_dropped);
        }

        /// A clip retimed to a constant step has no dropped frames to tell from an export's.
        #[test]
        fn constant_step_never_drops_frames() {
            let frames: Vec<i64> = (0..40).map(|n| n * 2).collect();
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams.iter().all(|p| !p.frames_dropped));
        }

        /// A 1.5x retime has many steps of one frame, none of them in a row.
        #[test]
        fn retime_pattern_never_drops_frames() {
            let frames: Vec<i64> = (0..60).map(|n| (n * 3 + 1) / 2).collect();
            assert_eq!(frames[..6], [0, 2, 3, 5, 6, 8]);
            let streams = positions(&frames, std::time::Duration::ZERO);
            assert!(streams.iter().all(|p| !p.frames_dropped));
        }

        /// A big step before any run, as at an export's start, is no stop of playback.
        #[test]
        fn early_big_step_is_no_stop() {
            let streams = positions(&[0, 1, 2, 50, 53], std::time::Duration::ZERO);
            assert!(
                streams
                    .iter()
                    .all(|p| !p.possible_stop && !p.frames_dropped)
            );
        }

        #[test]
        fn matches_logs_before_wrap() {
            for (system, log) in LOOP_WRAP_LOGS {
                let renders = parse_log(log);
                let wrap = wrap_index(&renders);
                let streams = replay(&renders);
                // The logs are from when the first skip already counted as dropped.
                let first_skip = renders.iter().position(|r| r.frames_dropped);
                for (i, (render, stream)) in renders[..wrap].iter().zip(streams).enumerate() {
                    assert_eq!(
                        (stream.continues, stream.frames_dropped),
                        (
                            render.continues,
                            render.frames_dropped && Some(i) != first_skip
                        ),
                        "{system}: render {i} of frame {}",
                        render.frame
                    );
                }
            }
        }

        /// Resolve is behind after a loop wrap and mixes steps of 1 and 2, which
        /// never make a run of one frame steps again.
        #[test]
        fn loop_wrap_keeps_frames_dropped() {
            for (system, log) in LOOP_WRAP_LOGS {
                let renders = parse_log(log);
                let wrap = wrap_index(&renders);
                let streams = replay(&renders);
                assert!(
                    streams[wrap].possible_stop && !streams[wrap].frames_dropped,
                    "{system}: the wrap"
                );
                for (render, stream) in renders[wrap + 1..].iter().zip(&streams[wrap + 1..]) {
                    assert!(
                        stream.continues && stream.frames_dropped,
                        "{system}: frame {} after the wrap",
                        render.frame
                    );
                }
            }
        }

        #[test]
        fn wrap_past_start_keeps_frames_dropped() {
            let run: Vec<i64> = (0..=40).collect();
            let frames = [&run[..], &[42, 44, 6, 15, 24]].concat();
            let streams = positions(&frames, std::time::Duration::ZERO);
            let [wrapped, resumed, next] = streams[streams.len() - 3..] else {
                unreachable!()
            };
            assert!(wrapped.possible_stop && !wrapped.frames_dropped);
            assert!(resumed.frames_dropped && next.frames_dropped);
        }

        #[test]
        fn export_after_playback_reads_every_frame() {
            let run: Vec<i64> = (0..=40).collect();
            let playback = [&run[..], &[42]].concat();
            let export_start = [0, 0, 0, 2, 1, 3, 4, 5, 6];
            let frames = [&playback[..], &export_start].concat();
            for pause in [std::time::Duration::ZERO, std::time::Duration::from_secs(2)] {
                let streams = positions_with_gaps(&frames, std::time::Duration::ZERO, |i| {
                    if i == playback.len() {
                        pause
                    } else {
                        std::time::Duration::ZERO
                    }
                });
                assert!(
                    streams[playback.len()..].iter().all(|p| !p.frames_dropped),
                    "export {pause:?} after playback"
                );
            }
        }
    }
}
