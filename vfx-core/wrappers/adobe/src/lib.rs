//! The After Effects host target: any vfx-core effect as an After Effects SmartFX plugin.
//! An effect crate exports one with `vfx_ae::export!(crate::VFX_PLUGIN)` (or
//! `vfx_plugin::export!`, which does every host); its build script writes the PiPL.
//!
//! GPU effects render at 8, 16 and 32 bpc (32 keeps values above 1.0): frames are copied
//! to the GPU and back, or on Metal, After Effects' own GPU buffers are rendered in place.
//! An effect whose output reaches past its input (a blur, say) asks for that much more
//! input and, if it grows, returns a bigger output. CPU effects get After Effects' buffers
//! at their own depth, with the earlier frames they ask for checked out through wide time
//! input.

mod kept;
#[cfg(target_os = "macos")]
mod metal;
mod params;
mod pixel;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Once, OnceLock};
use std::time::Instant;

use after_effects as ae;
use kept::{CurrentReads, InputKey, KeptEffects, Stream};
use pixel::{Depth, Placement};
use vfx_core::cpu::{Depth as CpuDepth, FrameSource, Image, View, ViewMut};
use vfx_core::{Context, CpuEffect, FrameOut, ParamSpec, ParamValues, Processor, Region};
use vfx_host::{Kind, diag, pipeline};

pub use params::Key;

/// For the export macro.
pub use after_effects;
pub use vfx_host;

/// Render-path notes, in `~/Library/Logs/<file>-AfterEffects.log`.
static LOG: diag::Log = diag::Log::new("-AfterEffects.log");

/// Lets only the first fallback reach After Effects' error log; `LOG` notes every one.
static WARNED: Once = Once::new();

fn warn_once(message: &str) {
    LOG.note(&format!("warning: {message}"));
    WARNED.call_once(|| ae::log::error!("{}: {message}", vfx_host::plugin().info.name));
}

/// Exports the plugin a `vfx_host::Plugin` static describes (give its full path, such as
/// `crate::VFX_PLUGIN`) as this binary's After Effects effect.
#[macro_export]
macro_rules! export {
    ($plugin:path) => {
        // The after-effects crate's macro writes code these lints are about.
        #[doc(hidden)]
        #[allow(
            unexpected_cfgs,
            clippy::drop_non_drop,
            clippy::question_mark,
            unused_imports
        )]
        pub mod __vfx_ae {
            use $crate::after_effects as ae;

            ae::define_effect!(Global, Instance, $crate::Key);

            #[derive(Default)]
            struct Global;

            impl AdobePluginGlobal for Global {
                fn params_setup(
                    &self,
                    params: &mut ae::Parameters<$crate::Key>,
                    _in_data: ae::InData,
                    _out_data: ae::OutData,
                ) -> Result<(), ae::Error> {
                    $crate::vfx_host::register(&$plugin);
                    $crate::params_setup(params)
                }

                fn handle_command(
                    &mut self,
                    command: ae::Command,
                    in_data: ae::InData,
                    out_data: ae::OutData,
                    params: &mut ae::Parameters<$crate::Key>,
                ) -> Result<(), ae::Error> {
                    $crate::vfx_host::register(&$plugin);
                    $crate::handle_command(command, in_data, out_data, params)
                }
            }

            /// The macro rejects zero-sized instance types, so keep a field. It is saved
            /// with the project.
            #[derive(Default)]
            struct Instance {
                revision: u16,
            }

            impl AdobePluginInstance for Instance {
                fn flatten(&self) -> Result<(u16, Vec<u8>), ae::Error> {
                    Ok((1, self.revision.to_le_bytes().to_vec()))
                }

                fn unflatten(_version: u16, serialized: &[u8]) -> Result<Self, ae::Error> {
                    let revision = serialized
                        .get(..2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .unwrap_or(0);
                    Ok(Instance { revision })
                }

                fn render(
                    &self,
                    plugin: &mut PluginState,
                    in_layer: &ae::Layer,
                    out_layer: &mut ae::Layer,
                ) -> Result<(), ae::Error> {
                    $crate::vfx_host::register(&$plugin);
                    $crate::render_legacy(plugin.params, &plugin.in_data, in_layer, out_layer)
                }

                fn handle_command(
                    &mut self,
                    _plugin: &mut PluginState,
                    _command: ae::Command,
                ) -> Result<(), ae::Error> {
                    Ok(())
                }
            }

            /// Version 3 of the plug-in entry point. The after-effects crate only emits
            /// version 2, and current After Effects builds may look for version 3 first.
            ///
            /// # Safety
            /// Only the host should call this, with a valid `PF_PluginDataCB3`.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn PluginDataEntryFunction3(
                in_ptr: *mut ::std::ffi::c_void,
                callback: Option<$crate::PluginDataCb3>,
                _sp_basic_suite: *const ::std::ffi::c_void,
                host_name: *const ::std::ffi::c_char,
                host_version: *const ::std::ffi::c_char,
            ) -> i32 {
                $crate::vfx_host::register(&$plugin);
                // SAFETY: the host's arguments, passed on as they came.
                unsafe {
                    $crate::entry_v3(
                        in_ptr,
                        callback,
                        host_name,
                        host_version,
                        $crate::vfx_host::cstr!(env!("VFX_NAME")),
                        $crate::vfx_host::cstr!(env!("VFX_AE_MATCH_NAME")),
                        $crate::vfx_host::cstr!(env!("VFX_CATEGORY")),
                        $crate::vfx_host::cstr!(env!("CARGO_PKG_DESCRIPTION")),
                    )
                }
            }
        }
    };
}

/// Callback the host passes to `PluginDataEntryFunction3` (SDK `PF_PluginDataCB3`).
pub type PluginDataCb3 = unsafe extern "C" fn(
    *mut std::ffi::c_void,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    *const u8,
    *const u8,
) -> i32;

/// Registers the effect with the host through `PluginDataEntryFunction3`. Kind `eFKT` and
/// API version 13.0 match `PF_PLUG_IN_VERSION` in the SDK headers; the names must match
/// the PiPL, which the effect crate's build script writes from the same metadata.
///
/// # Safety
/// `callback` must be a valid `PF_PluginDataCB3`, and `in_ptr` the host's opaque pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe fn entry_v3(
    in_ptr: *mut std::ffi::c_void,
    callback: Option<PluginDataCb3>,
    host_name: *const std::ffi::c_char,
    host_version: *const std::ffi::c_char,
    name: &std::ffi::CStr,
    match_name: &std::ffi::CStr,
    category: &std::ffi::CStr,
    description: &std::ffi::CStr,
) -> i32 {
    const EFKT: i32 = 0x6546_4B54; // 'eFKT'
    let Some(callback) = callback else {
        return 1;
    };
    if host_name.is_null() || host_version.is_null() {
        return 1;
    }
    // SAFETY: the caller passes a valid `callback` and the host's `in_ptr`; every string is
    // NUL terminated, and `host_name` and `host_version` are non-null.
    unsafe {
        callback(
            in_ptr,
            name.as_ptr().cast(),
            match_name.as_ptr().cast(),
            category.as_ptr().cast(),
            c"EffectMain".as_ptr().cast(),
            EFKT,
            13,
            0,
            0,
            c"".as_ptr().cast(),
            name.as_ptr().cast(),
            description.as_ptr().cast(),
        )
    }
}

/// Checkout IDs for SmartFX. They pair `checkout_layer` in pre-render with
/// `checkout_layer_pixels` in render. A CPU effect's earlier frames take IDs from 1: ID
/// `k` is the frame `k` before the current one.
const CURRENT_FRAME_CHECKOUT_ID: i32 = 0;
const SECOND_LAYER_CHECKOUT_ID: i32 = 1;
/// Added to the ID of a CPU effect's earlier frame for each time a render has
/// read it. After Effects hands out the pixels of each checkout once.
const READ_AGAIN: i32 = 1 << 16;
/// How often a render can read one earlier frame: to render, again after it was
/// refused GPU memory, and once more, as after a lost device. Past that it fails.
/// After Effects pre-renders the effects below this one for each of them, so
/// with two segcams on a layer the count weighs twice.
const READS: i32 = 3;
/// The same for a render with a kept effect, which also compares frames.
const KEYED_READS: i32 = READS + 1;
const EFFECT_LAYER_PARAM_INDEX: i32 = 0;

fn specs() -> &'static [ParamSpec] {
    vfx_host::plugin().params()
}

fn has_layer_param() -> bool {
    vfx_host::plugin().outline().layers > 0
}

#[doc(hidden)]
pub fn params_setup(params: &mut ae::Parameters<Key>) -> Result<(), ae::Error> {
    let outline = vfx_host::plugin().outline();
    let layer = (outline.layers > 0).then_some(outline.layer_name.as_str());
    params::setup(params, specs(), layer)
}

#[doc(hidden)]
pub fn handle_command(
    command: ae::Command,
    in_data: ae::InData,
    // Only the macOS GPU device setup writes to it.
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables, unused_mut))]
    mut out_data: ae::OutData,
    params: &mut ae::Parameters<Key>,
) -> Result<(), ae::Error> {
    let cpu = vfx_host::plugin().kind == Kind::Cpu;
    match command {
        // SmartFX: After Effects asks which input area the effect needs, then renders
        // with buffers it checks out. This is the only path that receives 32 bpc.
        ae::Command::SmartPreRender { mut extra } if cpu => {
            cpu_pre_render(&mut extra, &in_data, params)
        }
        ae::Command::SmartRender { extra } if cpu => cpu_render(&extra),
        ae::Command::GlobalSetdown => {
            KEPT_EFFECTS.shut_down();
            vfx_host::unload(&LOG);
            Ok(())
        }
        ae::Command::SmartPreRender { mut extra } => gpu_pre_render(&mut extra, &in_data, params),
        ae::Command::SmartRender { extra } => gpu_render(&extra, &in_data, params),
        #[cfg(target_os = "macos")]
        ae::Command::GpuDeviceSetup { mut extra } if !cpu => {
            gpu_device_setup(&mut extra, &in_data, &mut out_data);
            Ok(())
        }
        #[cfg(target_os = "macos")]
        ae::Command::GpuDeviceSetdown { mut extra } if !cpu => {
            if extra.what_gpu() == ae::GpuFramework::Metal {
                extra.destroy_gpu_data::<metal::AeDevice>();
            }
            Ok(())
        }
        #[cfg(target_os = "macos")]
        ae::Command::SmartRenderGpu { extra } if !cpu => {
            gpu_render_native(&extra, &in_data, params)
        }
        _ => Ok(()),
    }
}

/// The render scale: buffer pixels per full-resolution pixel.
fn scale(in_data: &ae::InData) -> [f32; 2] {
    let f = |r: ae::RationalScale| {
        if r.den == 0 {
            1.0
        } else {
            r.num as f32 / r.den as f32
        }
    };
    [f(in_data.downsample_x()), f(in_data.downsample_y())]
}

fn context(in_data: &ae::InData) -> Context {
    let (now, step, time_scale) = (
        in_data.current_time(),
        in_data.time_step(),
        in_data.time_scale(),
    );
    Context {
        time: if time_scale == 0 {
            0.0
        } else {
            f64::from(now) / f64::from(time_scale)
        },
        frame: if step > 0 { i64::from(now / step) } else { 0 },
        scale: scale(in_data),
        premultiplied: false,
        hidden_color: true,
        frame_rate: (step > 0).then(|| f64::from(time_scale) / f64::from(step)),
    }
}

/// Point values from layer pixels to the canvas's normalised coordinates: a canvas of
/// `size` whose top left is at `origin` in layer pixels.
fn map_points(values: &mut ParamValues, origin: [i32; 2], size: (usize, usize)) {
    let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
    vfx_host::map_points(values, specs(), |[x, y]| {
        [(x - origin[0] as f32) / w, (y - origin[1] as f32) / h]
    });
}

fn region(values: &ParamValues, scale: [f32; 2]) -> Region {
    match (vfx_host::plugin().make)() {
        Processor::Gpu(e) => e.region(values, scale),
        Processor::Cpu(_) => Region::default(),
    }
}

// ---------------------------------------------------------------------------------------
// GPU effects

/// A device opened on After Effects' Metal device was lost. Renders go through RAM, on the core
/// slot's device, until After Effects sets a device up again.
static METAL_DEVICE_LOST: AtomicBool = AtomicBool::new(false);

/// Called once per GPU After Effects might render on. Only Metal devices are taken. If
/// opening one fails, GPU support isn't advertised for it, so After Effects stays on
/// the CPU path for that device.
#[cfg(target_os = "macos")]
fn gpu_device_setup(
    extra: &mut ae::GpuDeviceSetupExtra,
    in_data: &ae::InData,
    out_data: &mut ae::OutData,
) {
    if extra.what_gpu() != ae::GpuFramework::Metal {
        return;
    }
    let index = extra.device_index();
    let opened = ae::pf::suites::GPUDevice::new()
        .and_then(|suite| suite.device_info(in_data.effect_ref(), index))
        .map_err(|e| format!("{e:?}"))
        .and_then(|info| {
            // SAFETY: with Metal as the framework, `devicePV` is the device's `id<MTLDevice>`.
            unsafe { metal::AeDevice::open(info.devicePV, index) }.map_err(|e| e.to_string())
        });
    match opened {
        Ok(device) => {
            LOG.note(&format!(
                "Metal device {index} opened for GPU-native rendering"
            ));
            METAL_DEVICE_LOST.store(false, Ordering::Release);
            extra.set_gpu_data(device);
            out_data.set_out_flag2(ae::OutFlags2::SupportsGpuRenderF32, true);
        }
        Err(e) => warn_once(&format!(
            "Metal device {index} unavailable, using CPU path: {e}"
        )),
    }
}

/// A world pointer in the form `GPUDevice::gpu_world_size` asks for. The crate
/// doesn't implement that conversion for `Layer` itself.
#[cfg(target_os = "macos")]
struct RawWorld(*mut ae::sys::PF_EffectWorld);

#[cfg(target_os = "macos")]
impl ae::AsPtr<*mut ae::sys::PF_EffectWorld> for RawWorld {
    fn as_ptr(&self) -> *mut ae::sys::PF_EffectWorld {
        self.0
    }
}

/// GPU-native render: frames stay in After Effects' Metal buffers throughout.
#[cfg(target_os = "macos")]
fn gpu_render_native(
    extra: &ae::SmartRenderExtra,
    in_data: &ae::InData,
    params: &ae::Parameters<Key>,
) -> Result<(), ae::Error> {
    let device = extra
        .gpu_data::<metal::AeDevice>()
        .ok_or(ae::Error::BadCallbackParameter)?;
    let suite = ae::pf::suites::GPUDevice::new()?;
    let callbacks = extra.callbacks();
    let has_layer = has_layer_param() && params.index(params::LAYER).is_some();
    let mut input = callbacks
        .checkout_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?
        .ok_or(ae::Error::BadCallbackParameter)?;
    let mut layer = if has_layer {
        callbacks.checkout_layer_pixels(SECOND_LAYER_CHECKOUT_ID as u32)?
    } else {
        None
    };
    let mut output = callbacks
        .checkout_output()?
        .ok_or(ae::Error::BadCallbackParameter)?;

    let wrap = |l: &mut ae::Layer| -> Result<metal::World, ae::Error> {
        use ae::AsMutPtr;
        let world = RawWorld(l.as_mut_ptr());
        let data = suite.gpu_world_data(in_data.effect_ref(), &mut *l)?;
        let size = suite.gpu_world_size(in_data.effect_ref(), world)?;
        // SAFETY: After Effects returned `data` as this world's `id<MTLBuffer>` on
        // this device, and `size` as its length.
        let buffer = unsafe { device.wrap_buffer(data, size as u64) }.map_err(|e| {
            warn_once(&e.to_string());
            ae::Error::BadCallbackParameter
        })?;
        Ok(metal::World {
            buffer,
            width: l.width() as u32,
            height: l.height() as u32,
            pitch: (stride(l)? / metal::BYTES_PER_PIXEL) as u32,
            origin: [l.origin().h, l.origin().v],
        })
    };
    let result = (|| {
        let mut values = params::read(params, specs())?;
        let input = wrap(&mut input)?;
        let output = wrap(&mut output)?;
        let layer = layer.as_mut().map(wrap).transpose()?;
        if output.width == 0 || output.height == 0 {
            return Ok(());
        }
        map_points(
            &mut values,
            output.origin,
            (output.width as usize, output.height as usize),
        );
        LOG.note("render path: GPU-native (After Effects' Metal buffers, 32 bpc float)");
        metal::render(
            device,
            &values,
            context(in_data),
            &input,
            layer.as_ref(),
            &output,
        )
        .map_err(|e| {
            warn_once(&format!("GPU-native render failed: {e}"));
            if matches!(e, vfx_core::RenderError::DeviceLost) {
                METAL_DEVICE_LOST.store(true, Ordering::Release);
            }
            render_failure(&e)
        })
    })();

    callbacks.checkin_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?;
    if has_layer {
        callbacks.checkin_layer_pixels(SECOND_LAYER_CHECKOUT_ID as u32)?;
    }
    result
}

fn gpu_pre_render(
    extra: &mut ae::PreRenderExtra,
    in_data: &ae::InData,
    params: &ae::Parameters<Key>,
) -> Result<(), ae::Error> {
    let values = params::read(params, specs())?;
    let effect_region = region(&values, scale(in_data));
    let [reach_x, reach_y] = effect_region.reach;
    let request = extra.output_request();

    // An effect that reads past each pixel needs that much more input.
    let mut input_request = request;
    input_request.rect = outset(request.rect.into(), reach_x, reach_y).into();

    let callbacks = extra.callbacks();
    let checkout = |index: i32, id: i32| {
        callbacks.checkout_layer(
            index,
            id,
            &input_request,
            in_data.current_time(),
            in_data.time_step(),
            in_data.time_scale(),
        )
    };
    let input = checkout(EFFECT_LAYER_PARAM_INDEX, CURRENT_FRAME_CHECKOUT_ID)?;
    if has_layer_param()
        && let Some(index) = params.index(params::LAYER)
    {
        checkout(index as i32, SECOND_LAYER_CHECKOUT_ID)?;
    }

    // After Effects trims the input to a mask's bounds, so an output that doesn't grow is
    // clipped to the layer (or to the input, when an earlier effect already grew it past
    // the layer), not to what the input covers.
    let input_max: ae::Rect = input.max_result_rect.into();
    let mut result = outset(input.result_rect.into(), reach_x, reach_y);
    let mut max = outset(input_max, reach_x, reach_y);
    if !effect_region.grows {
        let bounds = union(layer_bounds(in_data), input_max);
        result = intersect(result, bounds);
        max = intersect(max, bounds);
    }
    // Never return more than was asked for, so no RETURNS_EXTRA_PIXELS handling is needed.
    extra.set_result_rect(intersect(result, request.rect.into()));
    extra.set_max_result_rect(max);
    // GPU-native render is possible on any Metal device opened in GPU device setup.
    // After Effects only offers Metal here if that setup advertised support.
    if cfg!(target_os = "macos")
        && extra.what_gpu() == ae::GpuFramework::Metal
        && !METAL_DEVICE_LOST.load(Ordering::Acquire)
    {
        extra.set_gpu_render_possible(true);
    }
    Ok(())
}

fn gpu_render(
    extra: &ae::SmartRenderExtra,
    in_data: &ae::InData,
    params: &ae::Parameters<Key>,
) -> Result<(), ae::Error> {
    let callbacks = extra.callbacks();
    let has_layer = has_layer_param() && params.index(params::LAYER).is_some();
    let input = callbacks
        .checkout_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?
        .ok_or(ae::Error::BadCallbackParameter)?;
    // No pixels when the layer menu is set to None.
    let layer = if has_layer {
        callbacks.checkout_layer_pixels(SECOND_LAYER_CHECKOUT_ID as u32)?
    } else {
        None
    };
    let mut output = callbacks
        .checkout_output()?
        .ok_or(ae::Error::BadCallbackParameter)?;

    let result = params::read(params, specs()).and_then(|values| {
        render_frame(
            values,
            &input,
            layer.as_ref(),
            &mut output,
            context(in_data),
        )
    });

    callbacks.checkin_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?;
    if has_layer {
        callbacks.checkin_layer_pixels(SECOND_LAYER_CHECKOUT_ID as u32)?;
    }
    result
}

/// Renders one frame of a GPU effect through RAM. All buffers are placed on a canvas the
/// size of `output`, using each buffer's origin, because the output can be larger than
/// the input (a growing blur) and the layer can be any size.
fn render_frame(
    mut values: ParamValues,
    input: &ae::Layer,
    layer: Option<&ae::Layer>,
    output: &mut ae::Layer,
    ctx: Context,
) -> Result<(), ae::Error> {
    let depth = Depth::from_bits(input.bit_depth()).ok_or(ae::Error::BadCallbackParameter)?;
    LOG.note(&format!(
        "render path: GPU effect, frames through RAM, {depth:?}"
    ));
    if Depth::from_bits(output.bit_depth()) != Some(depth) {
        return Err(ae::Error::BadCallbackParameter);
    }
    let (width, height) = (output.width(), output.height());
    if width == 0 || height == 0 {
        return Ok(());
    }
    let origin = output.origin();
    map_points(&mut values, [origin.h, origin.v], (width, height));
    let placement = |l: &ae::Layer| Placement {
        canvas_width: width,
        canvas_height: height,
        dx: (l.origin().h - origin.h) as isize,
        dy: (l.origin().v - origin.v) as isize,
    };
    let decode = |l: &ae::Layer| -> Result<Vec<f32>, ae::Error> {
        let d = Depth::from_bits(l.bit_depth()).ok_or(ae::Error::BadCallbackParameter)?;
        Ok(pixel::decode_onto(
            l.buffer(),
            stride(l)?,
            l.width(),
            l.height(),
            d,
            placement(l),
        ))
    };
    let canvas = decode(input)?;
    let layer_canvas = layer.map(decode).transpose()?;

    let job = pipeline::Job {
        spec: pipeline::Spec {
            values: &values,
            ctx,
            width: width as u32,
            height: height as u32,
            has_layer: layer_canvas.is_some(),
        },
        input: &canvas,
        layer: layer_canvas.as_deref(),
    };
    let pixels = pipeline::render_for_editor(&LOG, &job).map_err(|error| {
        warn_once(&format!("GPU render failed: {error}"));
        let (pipeline::EditorError::Render(error) | pipeline::EditorError::StillNoDevice(error)) =
            error;
        render_failure(&error)
    })?;
    let out_stride = stride(output)?;
    pixel::encode(
        &pixels,
        output.buffer_mut(),
        out_stride,
        width,
        height,
        depth,
    );
    Ok(())
}

fn stride(layer: &ae::Layer) -> Result<usize, ae::Error> {
    usize::try_from(layer.row_bytes()).map_err(|_| ae::Error::BadCallbackParameter)
}

fn outset(r: ae::Rect, x: i32, y: i32) -> ae::Rect {
    if r.is_empty() {
        return r;
    }
    ae::Rect {
        left: r.left - x,
        top: r.top - y,
        right: r.right + x,
        bottom: r.bottom + y,
    }
}

fn union(a: ae::Rect, b: ae::Rect) -> ae::Rect {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    ae::Rect {
        left: a.left.min(b.left),
        top: a.top.min(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
    }
}

fn scaled_rounding_up(size: i32, r: ae::RationalScale) -> i32 {
    if r.den == 0 {
        size
    } else {
        let (n, d) = (i64::from(size) * i64::from(r.num), i64::from(r.den));
        ((n + d - 1) / d) as i32
    }
}

/// The layer's own rect in the current (downsampled) render, origin at its top-left.
fn layer_bounds(in_data: &ae::InData) -> ae::Rect {
    ae::Rect {
        left: 0,
        top: 0,
        right: scaled_rounding_up(in_data.width(), in_data.downsample_x()),
        bottom: scaled_rounding_up(in_data.height(), in_data.downsample_y()),
    }
}

fn intersect(a: ae::Rect, b: ae::Rect) -> ae::Rect {
    let r = ae::Rect {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    };
    if r.is_empty() { ae::Rect::empty() } else { r }
}

// ---------------------------------------------------------------------------------------
// CPU effects

/// What a CPU effect's pre-render works out and its render needs.
struct CpuPreRenderPlan {
    values: ParamValues,
    /// How many frames were checked out, the current one included.
    frame_count: usize,
    ctx: Context,
    /// `None` when the render needs a new effect.
    key: Option<InputKey>,
}

/// The effects kept for later renders.
static KEPT_EFFECTS: KeptEffects<InputKey, KeptEffect> = KeptEffects::new();

fn cpu_pre_render(
    extra: &mut ae::PreRenderExtra,
    in_data: &ae::InData,
    params: &ae::Parameters<Key>,
) -> Result<(), ae::Error> {
    let values = params::read(params, specs())?;
    let ctx = context(in_data);
    // Slow setup starts here, so a render and Multi-Frame Rendering's other threads don't
    // wait in it.
    let instance = cpu_instance(false)?;
    let state_key_of = |values: &ParamValues| instance.with(|effect| effect.state_key(values));
    let (wanted, keeps_state) = instance.with(|effect| {
        effect.values_known(&values);
        let wanted = effect.frames_before(&values, ctx.frame_rate);
        (wanted, effect.keeps_state())
    });

    // CPU effects see the whole frame, so ask for the whole layer whatever region After
    // Effects wants back.
    let mut request = extra.output_request();
    request.rect = layer_bounds(in_data).into();
    request.preserve_rgb_of_zero_alpha = 1;

    let (now, step, time_scale) = (
        in_data.current_time(),
        in_data.time_step(),
        in_data.time_scale(),
    );
    let callbacks = extra.callbacks();
    let current = callbacks.checkout_layer(
        EFFECT_LAYER_PARAM_INDEX,
        CURRENT_FRAME_CHECKOUT_ID,
        &request,
        now,
        step,
        time_scale,
    )?;

    let key = (keeps_state && keeps_effects(in_data))
        .then(|| {
            InputKey::new(in_data, &request, &state_key_of(&values), |time| {
                let values = params::read_at(params, specs(), Some(time)).ok()?;
                Some(state_key_of(&values))
            })
        })
        .flatten();

    // The frames before it, nearest first, up to the start of the layer.
    let mut frame_count = 1;
    for k in 1..=wanted as i32 {
        let time = now - k * step;
        if time < 0 {
            break;
        }
        let checkout = |id| {
            callbacks.checkout_layer(
                EFFECT_LAYER_PARAM_INDEX,
                id,
                &request,
                time,
                step,
                time_scale,
            )
        };
        let previous = checkout(k)?;
        for read in 1..if key.is_some() { KEYED_READS } else { READS } {
            checkout(k + read * READ_AGAIN)?;
        }
        if ae::Rect::from(previous.result_rect).is_empty() {
            break;
        }
        frame_count += 1;
    }

    extra.set_result_rect(current.result_rect.into());
    extra.set_max_result_rect(current.max_result_rect.into());
    extra.set_returns_extra_pixels(true);
    extra.set_pre_render_data(CpuPreRenderPlan {
        values,
        frame_count,
        ctx,
        key,
    });
    Ok(())
}

/// The frames before the current one.
enum EarlierFrames {
    /// As pre-render checked them out.
    CheckedOut {
        callbacks: ae::SmartRenderCallbacks,
        /// How often each frame has been read, by how far back it is.
        reads: Vec<i32>,
    },
    /// Checked out as they are read, as Premiere Pro has it.
    OnRequest(ae::InData),
}

impl EarlierFrames {
    /// Calls `f` with the frame `back` before the current one, which is checked
    /// back in as soon as `f` returns.
    fn with_layer(
        &mut self,
        back: usize,
        f: &mut dyn FnMut(Option<&ae::Layer>),
    ) -> Result<(), ae::Error> {
        match self {
            Self::CheckedOut { callbacks, reads } => {
                let id = (back as i32 + reads[back] * READ_AGAIN) as u32;
                reads[back] += 1;
                let layer = callbacks.checkout_layer_pixels(id)?;
                f(layer.as_ref());
                callbacks.checkin_layer_pixels(id)
            }
            Self::OnRequest(in_data) => {
                let step = in_data.time_step();
                let time = in_data.current_time() - back as i32 * step;
                let scale = in_data.time_scale();
                let param = ae::ParamDef::checkout(
                    *in_data,
                    EFFECT_LAYER_PARAM_INDEX,
                    time,
                    step,
                    scale,
                    None,
                )?;
                let ae::Param::Layer(layer) = param.as_param()? else {
                    return Err(ae::Error::BadCallbackParameter);
                };
                f(layer.value().as_ref());
                Ok(())
            }
        }
    }
}

/// Hands a CPU effect one checked-out frame at a time, oldest first. The current frame arrives
/// already checked out: After Effects refuses the output until at least one input is.
struct LayerFrames<'a, C> {
    earlier: &'a mut EarlierFrames,
    current: Option<&'a ae::Layer>,
    frame_count: usize,
    /// Whether an [`InputKey`] stands for the frames.
    keyed: bool,
    error: Option<ae::Error>,
    _depth: std::marker::PhantomData<C>,
}

impl<C: CpuDepth> FrameSource for LayerFrames<'_, C> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let mut hand_over = |layer: Option<&ae::Layer>| f(layer.and_then(view::<C>).map(C::image));
        let back = self.frame_count - 1 - index;
        if back == 0 {
            hand_over(self.current);
        } else if self.error.is_some() {
            hand_over(None);
        } else if let Err(e) = self.earlier.with_layer(back, &mut hand_over) {
            self.error = Some(e);
            hand_over(None);
        }
    }

    fn fixed(&self) -> bool {
        self.keyed
    }

    fn many_at_once(&self) -> bool {
        true
    }
}

fn channel_bits<C: CpuDepth>() -> i16 {
    (size_of::<C>() * 8) as i16
}

/// A layer's pixels in place, if it is at the depth being rendered.
fn view<C: CpuDepth>(layer: &ae::Layer) -> Option<View<'_, C>> {
    let stride = usize::try_from(layer.row_bytes()).ok()?;
    (layer.bit_depth() == channel_bits::<C>()).then(|| {
        View::new(
            layer.buffer(),
            layer.width() as i32,
            layer.height() as i32,
            stride,
        )
    })
}

/// Whether renders keep their effects. Off in Premiere Pro, where it has had little testing.
/// `VFX_AE_KEEP=1` turns it on and `VFX_AE_KEEP=0` off.
fn keeps_effects(in_data: &ae::InData) -> bool {
    static KEEPS: OnceLock<bool> = OnceLock::new();
    *KEEPS.get_or_init(|| match std::env::var("VFX_AE_KEEP").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => !in_data.is_premiere(),
    })
}

/// A new CPU effect, `kept` if later renders may take it ([`vfx_host::CpuInstance`]).
fn cpu_instance(kept: bool) -> Result<vfx_host::CpuInstance, ae::Error> {
    vfx_host::CpuInstance::new(vfx_host::plugin().make, kept).ok_or(ae::Error::BadCallbackParameter)
}

/// An effect kept for later renders.
struct KeptEffect {
    instance: vfx_host::CpuInstance,
    current_reads: CurrentReads,
    /// Only used in Premiere Pro.
    stream: Stream,
}

impl KeptEffect {
    fn new() -> Result<Self, ae::Error> {
        Ok(Self {
            instance: cpu_instance(true)?,
            current_reads: CurrentReads::default(),
            stream: Stream::default(),
        })
    }
}

/// A hash of a layer's pixels, without the padding of its rows.
fn pixel_hash(layer: Option<&ae::Layer>) -> u64 {
    let mut hasher = DefaultHasher::new();
    if let Some(layer) = layer.filter(|layer| layer.row_bytes() > 0) {
        let row_bytes = layer.width() * 4 * layer.bit_depth() as usize / 8;
        let (pixels, stride) = (layer.buffer(), layer.row_bytes().unsigned_abs());
        let mut rows = vec![0u64; layer.height()];
        vfx_host::by_rows(&mut rows, 1, |y, hash| {
            let mut hasher = DefaultHasher::new();
            hasher.write(&pixels[y * stride..][..row_bytes]);
            hash[0] = hasher.finish();
        });
        rows.hash(&mut hasher);
    }
    hasher.finish()
}

fn cpu_render(extra: &ae::SmartRenderExtra) -> Result<(), ae::Error> {
    let plan = extra
        .pre_render_data::<CpuPreRenderPlan>()
        .ok_or(ae::Error::BadCallbackParameter)?;
    let callbacks = extra.callbacks();
    let current = callbacks.checkout_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?;
    let result = (|| {
        let mut output = callbacks
            .checkout_output()?
            .ok_or(ae::Error::BadCallbackParameter)?;
        LOG.note(&format!(
            "render path: CPU effect, {} bpc, {} frames read",
            output.bit_depth(),
            plan.frame_count
        ));
        let mut earlier = EarlierFrames::CheckedOut {
            callbacks,
            reads: vec![0; plan.frame_count],
        };
        match plan.key {
            Some(key) => render_kept(key, plan, current.as_ref(), &mut earlier, &mut output),
            None => {
                let effect = cpu_instance(false)?;
                render_with(&effect, plan, current.as_ref(), &mut earlier, &mut output)
            }
        }
    })();
    // Every way out checks the current frame back in.
    callbacks.checkin_layer_pixels(CURRENT_FRAME_CHECKOUT_ID as u32)?;
    result
}

/// Renders with the effect kept for `key`, or keeps the one it makes.
fn render_kept(
    key: InputKey,
    plan: &CpuPreRenderPlan,
    current: Option<&ae::Layer>,
    earlier: &mut EarlierFrames,
    output: &mut ae::Layer,
) -> Result<(), ae::Error> {
    let frame = plan.ctx.frame;
    // Before the wait for the effect, which other renders wait for too.
    let current_hash = pixel_hash(current);
    let mut effect = KEPT_EFFECTS.take(key, frame, KeptEffect::new)?;
    let streams = matches!(earlier, EarlierFrames::OnRequest(_));
    if streams && !effect.stream.continues(frame, Instant::now()) {
        *effect = KeptEffect::new()?;
    }
    let consistent = effect
        .current_reads
        .confirm(frame, plan.frame_count, |back| {
            let mut hash = 0;
            earlier.with_layer(back, &mut |layer| hash = pixel_hash(layer))?;
            Ok(hash)
        });
    match consistent {
        Ok(true) => {}
        // An edit upstream, which Premiere Pro doesn't tell.
        Ok(false) if streams => *effect = KeptEffect::new()?,
        Ok(false) => {
            effect.refuse_key();
            effect = KEPT_EFFECTS.take(key, frame, KeptEffect::new)?;
        }
        Err(e) => {
            if e == ae::Error::InterruptCancel {
                effect.keep();
            }
            return Err(e);
        }
    }
    let rendered = render_with(&effect.instance, plan, current, earlier, output);
    // After Effects interrupts a render when the user moves on. The frames it
    // didn't hand over count as missing, so the work on the others is good.
    let usable = matches!(rendered, Ok(()) | Err(ae::Error::InterruptCancel));
    if usable {
        effect.current_reads.note(frame, current_hash);
        effect.stream.note(frame, Instant::now());
        effect.keep();
    }
    rendered
}

fn render_with(
    instance: &vfx_host::CpuInstance,
    plan: &CpuPreRenderPlan,
    current: Option<&ae::Layer>,
    earlier: &mut EarlierFrames,
    output: &mut ae::Layer,
) -> Result<(), ae::Error> {
    let rendered = instance.with(|effect| {
        catch_unwind(AssertUnwindSafe(|| match output.bit_depth() {
            8 => render_at_depth::<u8>(effect, plan, current, earlier, output),
            16 => render_at_depth::<u16>(effect, plan, current, earlier, output),
            32 => render_at_depth::<f32>(effect, plan, current, earlier, output),
            _ => Err(ae::Error::BadCallbackParameter),
        }))
        .unwrap_or(Err(ae::Error::BadCallbackParameter))
    });
    // An export must not leave windows out.
    if rendered.is_ok() && instance.report().atlas_full {
        LOG.note("error: the GPU has too little memory for this frame's windows");
        return Err(ae::Error::OutOfMemory);
    }
    rendered
}

fn render_at_depth<C: CpuDepth>(
    effect: &mut dyn CpuEffect,
    plan: &CpuPreRenderPlan,
    current: Option<&ae::Layer>,
    earlier: &mut EarlierFrames,
    output: &mut ae::Layer,
) -> Result<(), ae::Error> {
    let mut frames = LayerFrames::<C> {
        earlier,
        current,
        frame_count: plan.frame_count,
        keyed: plan.key.is_some(),
        error: None,
        _depth: std::marker::PhantomData,
    };
    let stride = stride(output)?;
    let (width, height) = (output.width() as i32, output.height() as i32);
    let mut render = |frames: &mut LayerFrames<'_, C>| {
        let out = ViewMut::<C>::new(output.buffer_mut(), width, height, stride);
        let out = FrameOut::Pixels(C::image_mut(out));
        let input = vfx_core::FrameIn::Pixels;
        effect.render(
            frames,
            plan.frame_count,
            input,
            out,
            &plan.values,
            &plan.ctx,
        )
    };
    let mut rendered = render(&mut frames);
    // If a render failed because there was no device, it waits for the slot's next device
    // and runs once more. After Effects' frames aren't live, so the effect also waits for
    // whatever it builds on that device.
    if frames.error.is_none()
        && rendered
            .as_ref()
            .is_err_and(vfx_core::RenderError::needs_device)
        && vfx_host::wait_for_next_device() == vfx_host::NextDevice::Ready
    {
        rendered = render(&mut frames);
    }
    if let Some(error) = frames.error {
        return Err(error);
    }
    rendered.map_err(|e| render_failure(&e))
}

/// The error After Effects gets for a frame an effect couldn't render. A failed allocation
/// gives out of memory, and any other failure gives the generic error.
fn render_failure(error: &vfx_core::RenderError) -> ae::Error {
    match error {
        vfx_core::RenderError::OutOfMemory => ae::Error::OutOfMemory,
        _ => ae::Error::Generic,
    }
}

/// Like [`render_failure`], but for a kept instance's render, which can also have panicked.
fn cpu_render_failure(error: vfx_host::CpuRenderError) -> ae::Error {
    match error {
        vfx_host::CpuRenderError::Render(e) => render_failure(&e),
        vfx_host::CpuRenderError::Panicked => ae::Error::BadCallbackParameter,
    }
}

// ---------------------------------------------------------------------------------------

/// Renders a CPU effect in Premiere Pro with the earlier frames it asks for.
/// Returns `None` where that isn't on or Premiere Pro doesn't name the clip.
fn premiere_render(
    in_data: &ae::InData,
    values: &ParamValues,
    in_layer: &ae::Layer,
    out_layer: &mut ae::Layer,
) -> Option<Result<(), ae::Error>> {
    if !in_data.is_premiere() || !keeps_effects(in_data) {
        return None;
    }
    let ctx = context(in_data);
    let (wanted, keeps_state) = cpu_instance(false).ok()?.with(|effect| {
        effect.values_known(values);
        let wanted = effect.frames_before(values, ctx.frame_rate);
        (wanted, effect.keeps_state())
    });
    if !keeps_state || ctx.frame < 0 {
        return None;
    }
    let Some(key) = InputKey::premiere(in_data, values) else {
        LOG.note("warning: Premiere Pro doesn't name the clip, rendering the current frame alone");
        return None;
    };
    LOG.note("render path: Premiere Pro, earlier frames on request");
    let plan = CpuPreRenderPlan {
        values: values.clone(),
        frame_count: wanted.min(ctx.frame as usize) + 1,
        ctx,
        key: Some(key),
    };
    // Premiere Pro rounds `in_layer` differently than the same frame in a later render, by one
    // level in a few pixels, which would look like an edit. So the current frame is read as the
    // earlier ones are.
    let mut rendered = Err(ae::Error::BadCallbackParameter);
    let read = EarlierFrames::OnRequest(*in_data).with_layer(0, &mut |current| {
        let mut earlier = EarlierFrames::OnRequest(*in_data);
        rendered = render_kept(
            key,
            &plan,
            current.or(Some(in_layer)),
            &mut earlier,
            out_layer,
        );
    });
    Some(read.and(rendered))
}

/// After Effects renders through SmartFX; this path is for hosts that don't. The output
/// is the input's size, so nothing grows. CPU effects render the current frame alone, as
/// the first frame of a layer, unless [`premiere_render`] gets them earlier ones.
#[doc(hidden)]
pub fn render_legacy(
    params: &ae::Parameters<Key>,
    in_data: &ae::InData,
    in_layer: &ae::Layer,
    out_layer: &mut ae::Layer,
) -> Result<(), ae::Error> {
    let values = params::read(params, specs())?;
    let ctx = context(in_data);
    match (vfx_host::plugin().make)() {
        Processor::Gpu(_) => {
            let param = params.get(params::LAYER).ok();
            let layer = match param.as_ref().map(|p| p.as_param()) {
                Some(Ok(ae::Param::Layer(l))) => l.value(),
                _ => None,
            };
            render_frame(values, in_layer, layer.as_ref(), out_layer, ctx)
        }
        Processor::Cpu(_) => {
            if let Some(rendered) = premiere_render(in_data, &values, in_layer, out_layer) {
                return rendered;
            }
            let instance = cpu_instance(false)?;
            struct SingleFrame<'a, C>(&'a ae::Layer, std::marker::PhantomData<C>);
            impl<C: CpuDepth> FrameSource for SingleFrame<'_, C> {
                fn with_frame(&mut self, _index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                    f(view::<C>(self.0).map(C::image));
                }
            }
            let stride = stride(out_layer)?;
            let (w, h) = (out_layer.width() as i32, out_layer.height() as i32);
            match out_layer.bit_depth() {
                8 => {
                    let out = ViewMut::<u8>::new(out_layer.buffer_mut(), w, h, stride);
                    let mut one = SingleFrame::<u8>(in_layer, std::marker::PhantomData);
                    instance
                        .render(
                            &mut one,
                            1,
                            vfx_core::FrameIn::Pixels,
                            FrameOut::Pixels(u8::image_mut(out)),
                            &values,
                            &ctx,
                        )
                        .map_err(cpu_render_failure)?;
                }
                16 => {
                    let out = ViewMut::<u16>::new(out_layer.buffer_mut(), w, h, stride);
                    let mut one = SingleFrame::<u16>(in_layer, std::marker::PhantomData);
                    instance
                        .render(
                            &mut one,
                            1,
                            vfx_core::FrameIn::Pixels,
                            FrameOut::Pixels(u16::image_mut(out)),
                            &values,
                            &ctx,
                        )
                        .map_err(cpu_render_failure)?;
                }
                _ => return Err(ae::Error::BadCallbackParameter),
            }
            Ok(())
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use vfx_core::effects::PixelConvert;
    use vfx_host::{Info, Plugin};

    use super::*;

    /// A pass-through plugin for tests that need one registered: premultiplying leaves
    /// opaque pixels exactly as they are.
    static TEST_PLUGIN: Plugin = Plugin::new(
        Info {
            name: "Test",
            short_name: "Test",
            category: "Test",
            description: "",
            file: "VfxAeTest",
            id: "com.vfx-core.test",
            ae_match_name: "VfxAeTest",
            ffgl_code: "TEST",
            version: [0, 0, 0],
        },
        vfx_host::Kind::Gpu,
        || vfx_core::Processor::Gpu(Box::new(PixelConvert::premultiply())),
    );

    pub fn register_test_plugin() {
        vfx_host::register(&TEST_PLUGIN);
    }

    /// A one row float world over `pixels`.
    fn float_world(pixels: &mut [f32]) -> ae::sys::PF_LayerDef {
        // SAFETY: a world is plain data, and zero is a value of all its fields.
        let mut world: ae::sys::PF_LayerDef = unsafe { std::mem::zeroed() };
        world.world_flags = ae::WorldFlags::RESERVED1.bits() as _;
        world.data = pixels.as_mut_ptr().cast();
        world.rowbytes = size_of_val(pixels) as _;
        world.width = (pixels.len() / 4) as _;
        world.height = 1;
        world
    }

    #[test]
    fn failed_gpu_render_returns_error() {
        register_test_plugin();
        // Wider than any GPU's textures.
        let mut input = vec![0.5f32; 4 << 17];
        let mut output = vec![0.0f32; 4 << 17];
        let (mut input, mut output_world) = (float_world(&mut input), float_world(&mut output));
        // SAFETY: as for the world, and a float world's depth doesn't come from it.
        let in_data: ae::sys::PF_InData = unsafe { std::mem::zeroed() };
        let layer = |world| ae::Layer::from_raw(world, ae::InData::from_raw(&in_data), None);
        let rendered = render_frame(
            vfx_host::plugin().defaults(),
            &layer(&mut input),
            None,
            &mut layer(&mut output_world),
            Context::at(0.0),
        );
        assert_eq!(rendered, Err(ae::Error::Generic));
        assert!(output.iter().all(|v| *v == 0.0), "wrote to the output");
    }
}
