//! Prepared instances of the plugin's GPU effect, kept for reuse. Creating pipelines and
//! textures is the expensive part of a render, so an instance is prepared once per
//! (device, size) and then reused.
//!
//! Each render leases an instance from the pool and returns it with [`Lease::keep`]. With
//! Multi-Frame Rendering several renders run at once, and each one gets its own. The CPU
//! path fills the lease's frames from RAM; the GPU-native paths fill them on the GPU.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::time::Duration;

use vfx_core::wgpu;
use vfx_core::{
    Context, DeviceFaults, Effect, Frame, Gpu, ParamValues, PollFailure, Processor, Readback,
    ReadbackError, RenderError,
};

/// Render format. Float keeps HDR values intact; hosts convert 8- and 16-bit pixels.
pub const FRAME_FORMAT: vfx_core::wgpu::TextureFormat = vfx_core::wgpu::TextureFormat::Rgba32Float;

/// Prepared instances kept for reuse. Enough for a few sizes × concurrent renders.
const POOL_LIMIT: usize = 8;

static POOL: Mutex<Vec<Prepared>> = Mutex::new(Vec::new());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    /// Which wgpu device the instance was prepared on. Instances can't move between devices.
    device: usize,
    width: u32,
    height: u32,
}

struct Prepared {
    key: Key,
    effect: Box<dyn Effect>,
    input: Frame,
    layer: Frame,
    output: Frame,
    readback: Option<Readback>,
    /// The fault record of its device, so an instance on a lost device can be evicted.
    faults: DeviceFaults,
}

/// One frame of work, independent of where its pixels live. All frames are `width` ×
/// `height` RGBA f32, straight alpha. Point values are in normalised canvas coordinates.
pub struct Spec<'a> {
    pub values: &'a ParamValues,
    pub ctx: Context,
    pub width: u32,
    pub height: u32,
    /// Whether the host supplied the effect's extra layer.
    pub has_layer: bool,
}

/// A prepared instance borrowed from the pool, for one frame. Fill `input` (and
/// `layer`), call [`Lease::render`], then read `output`. Once the render is known to have caused
/// no error, [`Lease::keep`] returns the instance to the pool. Dropping the lease drops the
/// instance, because one whose textures failed to allocate fails every later render.
pub struct Lease<'a> {
    prepared: Option<Prepared>,
    spec: &'a Spec<'a>,
}

impl<'a> Lease<'a> {
    pub fn new(gpu: &Gpu, device: usize, spec: &'a Spec<'a>) -> Self {
        let key = Key {
            device,
            width: spec.width,
            height: spec.height,
        };
        Self {
            prepared: Some(take(gpu, key)),
            spec,
        }
    }

    fn get(&self) -> &Prepared {
        self.prepared
            .as_ref()
            .expect("lease holds an instance until dropped")
    }

    pub fn input(&self) -> &Frame {
        &self.get().input
    }

    pub fn layer(&self) -> &Frame {
        &self.get().layer
    }

    pub fn output(&self) -> &Frame {
        &self.get().output
    }

    pub fn render(&mut self, gpu: &Gpu) {
        let spec = self.spec;
        let p = self
            .prepared
            .as_mut()
            .expect("lease holds an instance until dropped");
        let layers: &[&Frame] = if spec.has_layer { &[&p.layer] } else { &[] };
        p.effect
            .render_layers(gpu, &p.input, layers, &p.output, spec.values, &spec.ctx);
    }

    pub fn keep(mut self) {
        if let Some(prepared) = self.prepared.take() {
            put_back(prepared);
        }
    }
}

/// One frame of CPU-path work: pixels come from and go back to RAM.
pub struct Job<'a> {
    pub spec: Spec<'a>,
    pub input: &'a [f32],
    pub layer: Option<&'a [f32]>,
}

/// How long a live host's render waits for the software draw lock, as long as segcam waits for
/// a render on a software adapter, which can hold it.
pub const LIVE_LOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// The same for an editor, where a dozen renders can queue for the lock.
#[cfg(not(target_arch = "wasm32"))]
const EDITOR_LOCK_TIMEOUT: Duration = Duration::from_secs(120);

/// The effect's render panicked.
#[derive(Debug, thiserror::Error)]
#[error("the render panicked")]
struct RenderPanicked;

/// Renders `job` on `gpu`, with what was prepared under the pool key `device`. On a
/// software adapter it holds the process's software draw lock until the readback is done, and
/// waits up to `lock_timeout` for it.
pub fn run(
    gpu: &Gpu,
    device: usize,
    job: &Job,
    #[cfg_attr(target_arch = "wasm32", expect(unused_variables))] lock_timeout: Duration,
) -> Result<Vec<f32>, RenderError> {
    #[cfg(not(target_arch = "wasm32"))]
    let _software = vfx_core::device::software_draw_lock(&gpu.device, lock_timeout)
        .map_err(|e| RenderError::Internal(Box::new(e)))?;
    let rendered = catch_unwind(AssertUnwindSafe(|| {
        checked(gpu, || render_pixels(gpu, device, job))
    }));
    let error = match rendered {
        Ok(Ok(Ok((lease, pixels)))) => {
            lease.keep();
            return Ok(pixels);
        }
        Ok(Ok(Err(error))) => error.into(),
        Ok(Err(error)) => error.into(),
        Err(_) => RenderError::Internal(Box::new(RenderPanicked)),
    };
    // Work on a lost device can panic before wgpu reports the loss.
    let polled = vfx_core::poll_device(&gpu.device, wgpu::PollType::Poll);
    if matches!(polled, Err(PollFailure::DeviceLost)) || gpu.faults().lost().is_some() {
        return Err(RenderError::DeviceLost);
    }
    Err(error)
}

/// Why [`render_for_editor`] has no pixels.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, thiserror::Error)]
pub enum EditorError {
    #[error(transparent)]
    Render(RenderError),
    /// There is no device, and an earlier render in this outage already waited and timed out.
    /// The host reports an outage once.
    #[error(transparent)]
    StillNoDevice(RenderError),
}

/// Renders `job` on the core slot's device. If that fails because there is no device, it waits for
/// the slot's next one ([`crate::wait_for_next_device`]) and renders once more. If the GPU ran out
/// of memory, it frees the pool's idle instances and renders once more. On an error the host has to
/// fail its render, because the frame may be part of an export.
#[cfg(not(target_arch = "wasm32"))]
pub fn render_for_editor(log: &crate::diag::Log, job: &Job) -> Result<Vec<f32>, EditorError> {
    let error = match run_on_slot(log, job) {
        Err(error) if error.needs_device() => error,
        rendered => return rendered.map_err(EditorError::Render),
    };
    match crate::wait_for_next_device() {
        crate::NextDevice::Ready => {
            log.note(&format!("{error}: rendering the frame again"));
            run_on_slot(log, job).map_err(EditorError::Render)
        }
        crate::NextDevice::RanOut => Err(EditorError::Render(error)),
        crate::NextDevice::StillOut => Err(EditorError::StillNoDevice(error)),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_on_slot(log: &crate::diag::Log, job: &Job) -> Result<Vec<f32>, RenderError> {
    use vfx_core::device::{NoDevice, slot};
    evict_lost();
    let device = slot().try_wait().map_err(|why| match why {
        NoDevice::Lost(_) => RenderError::DeviceLost,
        NoDevice::Opening => RenderError::DeviceOpening,
        why => {
            log.note(&format!("warning: no GPU available: {why}"));
            RenderError::DeviceOpening
        }
    })?;
    let (gpu, key) = (device.gpu(), crate::pool_key(&device));
    let rendered = run(gpu, key, job, EDITOR_LOCK_TIMEOUT);
    if !matches!(rendered, Err(RenderError::OutOfMemory)) {
        return rendered;
    }
    log.note("warning: the GPU ran out of memory, rendering again without idle instances");
    forget_device(key);
    // wgpu frees their memory as it's polled, once the GPU is done with them.
    let _ = vfx_core::poll_device(
        &gpu.device,
        wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(5)),
        },
    );
    run(gpu, key, job, EDITOR_LOCK_TIMEOUT)
}

/// Runs `render` in error scopes and fails if one of its calls caused an error. The scopes belong
/// to this thread, so another render's error doesn't fail this one.
pub fn checked<T>(gpu: &Gpu, render: impl FnOnce() -> T) -> Result<T, wgpu::Error> {
    use wgpu::ErrorFilter::{Internal, OutOfMemory, Validation};
    let scopes =
        [Validation, OutOfMemory, Internal].map(|filter| gpu.device.push_error_scope(filter));
    let rendered = render();
    let [validation, out_of_memory, internal] = scopes;
    // Scopes pop in reverse order. Running out of memory causes validation errors too, so it is
    // the one to report.
    let errors = [internal, out_of_memory, validation].map(|s| pollster::block_on(s.pop()));
    match errors.into_iter().flatten().next() {
        Some(error) => Err(error),
        None => Ok(rendered),
    }
}

fn render_pixels<'a>(
    gpu: &Gpu,
    device: usize,
    job: &'a Job,
) -> Result<(Lease<'a>, Vec<f32>), ReadbackError> {
    let mut lease = Lease::new(gpu, device, &job.spec);
    lease.input().write(gpu, bytemuck::cast_slice(job.input));
    if let Some(layer) = job.layer {
        lease.layer().write(gpu, bytemuck::cast_slice(layer));
    }
    lease.render(gpu);
    let p = lease
        .prepared
        .as_mut()
        .expect("lease holds an instance until dropped");
    let pixels = p
        .readback
        .get_or_insert_with(|| Readback::new(gpu, &p.output))
        .read_f32(gpu, &p.output)?;
    Ok((lease, pixels))
}

/// Drops what was prepared on the device `device` keys: it's lost, and a new device may be given
/// the same key. The instances are dropped after the pool is unlocked, since dropping a lost
/// device's objects can wait and every render takes the lock.
pub fn forget_device(device: usize) {
    forget_devices(|key| key == device);
}

/// Drops what was prepared on every device whose key `forgotten` accepts. The drop happens
/// after the pool is unlocked.
pub(crate) fn forget_devices(forgotten: impl Fn(usize) -> bool) {
    let dropped: Vec<Prepared> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.extract_if(.., |p| forgotten(p.key.device)).collect()
    };
    drop(dropped);
}

/// Drops every instance prepared on a device that is lost. The drop happens after the pool is
/// unlocked and under the D3D12 device lock, because the instances hold the device and D3D12
/// won't open a new one while the removed device is still alive.
pub fn evict_lost() {
    let lost: Vec<Prepared> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.extract_if(.., |p| p.faults.lost().is_some()).collect()
    };
    if !lost.is_empty() {
        #[cfg(not(target_arch = "wasm32"))]
        let _device_lock = vfx_core::d3d12_device_lock();
        drop(lost);
    }
}

fn take(gpu: &Gpu, key: Key) -> Prepared {
    evict_lost();
    let found = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.iter()
            .position(|p| p.key == key)
            .map(|i| pool.swap_remove(i))
    };
    found.unwrap_or_else(|| build(gpu, key))
}

/// Keeps `prepared` unless its device is lost. The check happens under the pool's lock, so an
/// instance can't come back after [`forget_device`] or [`evict_lost`] took the device's
/// instances.
fn put_back(prepared: Prepared) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if prepared.faults.lost().is_some() {
        drop(pool);
        return;
    }
    if pool.len() >= POOL_LIMIT {
        pool.remove(0);
    }
    pool.push(prepared);
}

fn build(gpu: &Gpu, key: Key) -> Prepared {
    let Processor::Gpu(mut effect) = (crate::plugin().make)() else {
        panic!("the pipeline renders GPU effects; CPU effects render in RAM");
    };
    let size = (key.width, key.height);
    effect.prepare(gpu, FRAME_FORMAT, size);
    Prepared {
        key,
        effect,
        input: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
        layer: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
        output: Frame::new(gpu, size.0, size.1, FRAME_FORMAT),
        readback: None,
        faults: gpu.faults(),
    }
}

/// Pools an instance of a core effect prepared on `gpu` under the key `device`. Tests use it
/// to check what the pool keeps.
#[cfg(test)]
pub(crate) fn keep_for_test(gpu: &Gpu, device: usize) {
    let mut effect: Box<dyn Effect> = Box::new(vfx_core::effects::ColorAdjust::default());
    effect.prepare(gpu, FRAME_FORMAT, (4, 4));
    put_back(Prepared {
        key: Key {
            device,
            width: 4,
            height: 4,
        },
        effect,
        input: Frame::new(gpu, 4, 4, FRAME_FORMAT),
        layer: Frame::new(gpu, 4, 4, FRAME_FORMAT),
        output: Frame::new(gpu, 4, 4, FRAME_FORMAT),
        readback: None,
        faults: gpu.faults(),
    });
}

/// The device keys of the pool's instances.
#[cfg(test)]
pub(crate) fn kept_keys() -> Vec<usize> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.iter().map(|p| p.key.device).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_returns_validation_error() {
        use vfx_core::device::{DeviceRequest, open};
        let gpu = open(&DeviceRequest::from_env()).expect("a GPU adapter, WARP on Windows");
        let result = checked(&gpu, || {
            // Mapping a buffer for reading and writing at once is invalid.
            let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE;
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        });
        assert!(matches!(result, Err(wgpu::Error::Validation { .. })));
    }

    #[test]
    fn checked_returns_value() {
        use vfx_core::device::{DeviceRequest, open};
        let gpu = open(&DeviceRequest::from_env()).expect("a GPU adapter, WARP on Windows");
        assert!(matches!(checked(&gpu, || 7), Ok(7)));
    }

    mod run {
        use super::*;
        use crate::{Info, Kind, Plugin};

        static TEST_PLUGIN: Plugin = Plugin::new(
            Info {
                name: "Test",
                short_name: "Test",
                category: "Test",
                description: "",
                file: "VfxHostTest",
                id: "com.vfx-core.test",
                ae_match_name: "VfxHostTest",
                ffgl_code: "TEST",
                version: [0, 0, 0],
            },
            Kind::Gpu,
            || Processor::Gpu(Box::new(vfx_core::effects::ColorAdjust::default())),
        );

        /// Renders one row of `width` pixels under the pool key `device`.
        fn run_row(device: usize, width: u32) -> Result<Vec<f32>, RenderError> {
            use vfx_core::device::{DeviceRequest, open};
            crate::register(&TEST_PLUGIN);
            let gpu = open(&DeviceRequest::from_env()).expect("a GPU adapter, WARP on Windows");
            let spec = Spec {
                values: &crate::plugin().defaults(),
                ctx: Context::at(0.0),
                width,
                height: 1,
                has_layer: false,
            };
            let input = &vec![0.5; width as usize * 4];
            let layer = None;
            run(&gpu, device, &Job { spec, input, layer }, LIVE_LOCK_TIMEOUT)
        }

        #[test]
        fn failure_drops_instance() {
            // Wider than any GPU's textures, so they fail to allocate.
            assert!(run_row(101, 1 << 17).is_err());
            assert!(!kept_keys().contains(&101));
        }

        #[test]
        fn success_keeps_instance() {
            run_row(102, 4).expect("a render");
            assert!(kept_keys().contains(&102));
        }
    }
}
