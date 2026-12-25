//! The models on ONNX Runtime: its CPU kernels everywhere, and DirectML on a GPU on Windows.

use std::fmt;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::LoadCanceler;
use ort::value::TensorRef;
use vfx_core::background::StopToken;

use crate::{
    Body, BodyDetector, Detector, FACE_MESH_MODEL, Face, FaceSegmenter, Image, Landmarker,
    ModelInputs, PICODET_MODEL, Pixels, Rect, YUNET_MODEL, d3d12_device_lock, mesh, picodet, yunet,
};

/// Where the models run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// DirectML on the DXGI adapter with this index; 0 is the display adapter.
    #[cfg(windows)]
    DirectMl(u32),
}

impl Device {
    /// Whether a session on this device holds a D3D12 device.
    fn has_d3d12_device(self) -> bool {
        self != Self::Cpu
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "CPU"),
            #[cfg(windows)]
            Self::DirectMl(adapter) => match adapter_name(*adapter) {
                Some(name) => write!(f, "DirectML {adapter} ({name})"),
                None => write!(f, "DirectML {adapter}"),
            },
        }
    }
}

#[cfg(windows)]
fn adapter_name(adapter: u32) -> Option<String> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    // SAFETY: creating a factory takes no pointers.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    // SAFETY: `factory` is a live COM object, and the description is returned by value.
    let desc = unsafe { factory.EnumAdapters1(adapter).and_then(|a| a.GetDesc1()) }.ok()?;
    Some(
        String::from_utf16_lossy(&desc.Description)
            .trim_end_matches('\0')
            .to_owned(),
    )
}

/// The bundled models on ONNX Runtime.
pub type OrtSegmenter = FaceSegmenter<OrtYuNet, OrtFaceMesh, OrtPicoDet>;

/// The device [`fastest`] chose, and whether [`forget_cpu_pick`] lets the next call time
/// again.
#[derive(Clone, Copy)]
struct Pick {
    device: Device,
    forgettable: bool,
}

static CHOSEN: Mutex<Option<Pick>> = Mutex::new(None);

fn lock_chosen() -> MutexGuard<'static, Option<Pick>> {
    CHOSEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The device [`fastest`] chose, once it has.
pub fn chosen_device() -> Option<Device> {
    lock_chosen().map(|pick| pick.device)
}

/// Forgets a CPU pick made while a DirectML adapter was timed, so the next
/// [`fastest`] times the devices again: a card busy at the first trial may be free
/// by then. A GPU pick, or one `SEGCAM_FACE_DEVICE` named, is kept. Returns
/// whether it forgot one.
pub fn forget_cpu_pick() -> bool {
    lock_chosen().take_if(|pick| pick.forgettable).is_some()
}

/// Whether `device` is the CPU and the trial that timed `times` also timed a DirectML
/// adapter.
fn cpu_beside_directml(device: Device, times: &[(Device, Duration)]) -> bool {
    device == Device::Cpu && times.iter().any(|(timed, _)| timed.has_d3d12_device())
}

/// The canceler of the last model load, which may have ended.
static LAST_LOAD: Mutex<Option<LoadCanceler>> = Mutex::new(None);

fn last_load() -> MutexGuard<'static, Option<LoadCanceler>> {
    LAST_LOAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Cancels the model load under way, which then fails. For a
/// [`vfx_core::background::on_stop`] hook: loads that start during the stop fail by themselves.
pub fn cancel_load() {
    if let Some(load) = &*last_load() {
        let _ = load.cancel();
    }
}

/// The bundled models on the fastest device, or on DirectML when it comes within
/// `DIRECTML_MARGIN` of the CPU, with the mesh if `mesh` and bodies if `bodies`, or `None` if
/// no device loads the detector. The first call times each device. Later calls reuse
/// its choice until [`forget_cpu_pick`]. A [`vfx_core::background::stop`] ends it early, with
/// `None` and no choice made. `SEGCAM_FACE_DEVICE` skips the trial: `cpu`,
/// or a DXGI adapter's index for DirectML.
pub fn fastest(mesh: bool, bodies: bool) -> Option<(OrtSegmenter, Device)> {
    let stop = StopToken::new();
    let settled = chosen_device().or_else(|| {
        let device = device_named(&std::env::var("SEGCAM_FACE_DEVICE").ok()?)?;
        let pick = Pick {
            device,
            forgettable: false,
        };
        Some(lock_chosen().get_or_insert(pick).device)
    });
    let (mut detector, face_mesh, device) = match settled {
        Some(device) => {
            let detector = OrtYuNet::new(YUNET_MODEL, device).ok()?;
            let face_mesh = mesh.then(|| OrtFaceMesh::new(FACE_MESH_MODEL, device).ok());
            (detector, face_mesh.flatten(), device)
        }
        None => {
            let grey = vec![128; 640 * 360 * 4];
            let image = Image {
                pixels: Pixels::Rgba8(&grey),
                width: 640,
                height: 360,
                stride: 640,
            };
            let trials = trials(&image, mesh);
            // A cut short trial would settle on the devices it got to.
            if stop.stopped() {
                return None;
            }
            let times: Vec<_> = trials
                .iter()
                .map(|trial| (trial.device, trial.time))
                .collect();
            let best = trials.into_iter().nth(preferred_trial_index(&times)?)?;
            let pick = Pick {
                device: best.device,
                forgettable: cpu_beside_directml(best.device, &times),
            };
            let device = lock_chosen().get_or_insert(pick).device;
            (best.detector, best.mesh, device)
        }
    };
    detector.score_threshold = yunet::SEGMENTER_SCORE;
    let bodies = bodies
        .then(|| OrtPicoDet::new(PICODET_MODEL, device).ok())
        .flatten();
    (!stop.stopped()).then(|| (FaceSegmenter::new(detector, face_mesh, bodies), device))
}

fn device_named(name: &str) -> Option<Device> {
    if name.eq_ignore_ascii_case("cpu") {
        return Some(Device::Cpu);
    }
    #[cfg(windows)]
    return name.parse().ok().map(Device::DirectMl);
    #[cfg(not(windows))]
    None
}

/// The face models loaded on one device, and how long they took there.
pub struct Trial {
    pub device: Device,
    pub detector: OrtYuNet,
    pub mesh: Option<OrtFaceMesh>,
    /// Median time of a detection, plus a mesh run when the mesh is loaded.
    pub time: Duration,
}

const TIMED_RUNS: usize = 9;
#[cfg(windows)]
const MAX_ADAPTERS: u32 = 8;

/// How much longer than the fastest device DirectML may take in the trial and still be picked.
/// The trial has every core free, but in a render the CPU kernels share them with the analysis
/// and the host, so the CPU's trial time flatters it.
#[cfg(windows)]
pub const DIRECTML_MARGIN: f64 = 1.5;

/// Which of `times` (each trial's device and time, fastest first) to keep: the fastest, unless a
/// DirectML adapter came within `DIRECTML_MARGIN` of it, then the lowest numbered such adapter.
/// How close two GPUs time depends on what else is running on them, so taking the fastest would
/// make the choice differ from one launch to the next.
fn preferred_trial_index(times: &[(Device, Duration)]) -> Option<usize> {
    let &(_, fastest) = times.first()?;
    #[cfg(windows)]
    {
        let close = |time: &Duration| time.as_secs_f64() <= fastest.as_secs_f64() * DIRECTML_MARGIN;
        let adapters =
            times
                .iter()
                .enumerate()
                .filter_map(|(index, (device, time))| match device {
                    Device::DirectMl(adapter) if close(time) => Some((*adapter, index)),
                    _ => None,
                });
        if let Some((_, index)) = adapters.min() {
            return Some(index);
        }
    }
    #[cfg(not(windows))]
    let _ = fastest;
    Some(0)
}

/// Loads the face models, with the mesh if `mesh`, on the CPU and each DirectML adapter, times a
/// few runs on `image`, and returns the devices that worked, fastest first.
pub fn trials(image: &Image, mesh: bool) -> Vec<Trial> {
    let devices = std::iter::once(Device::Cpu);
    #[cfg(windows)]
    let devices = devices.chain(adapters_to_try().into_iter().map(Device::DirectMl));
    let mut trials = Vec::new();
    for device in devices {
        let loaded = OrtYuNet::new(YUNET_MODEL, device).and_then(|detector| {
            let mesh = mesh
                .then(|| OrtFaceMesh::new(FACE_MESH_MODEL, device))
                .transpose()?;
            Ok((detector, mesh))
        });
        if let Ok((mut detector, mut mesh)) = loaded {
            let time = time_runs(&mut detector, mesh.as_mut(), image);
            trials.push(Trial {
                device,
                detector,
                mesh,
                time,
            });
        }
    }
    trials.sort_by_key(|trial| trial.time);
    trials
}

/// The DXGI adapters worth a trial on this machine.
#[cfg(windows)]
fn adapters_to_try() -> Vec<u32> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };
    // SAFETY: creating a factory takes no pointers.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };
    let adapters: Vec<AdapterMemory> = (0..MAX_ADAPTERS)
        .map_while(|index| {
            // SAFETY: `factory` is a live COM object, and the description is returned by value.
            let desc = unsafe { factory.EnumAdapters1(index).and_then(|a| a.GetDesc1()) }.ok()?;
            Some(AdapterMemory {
                index,
                dedicated: desc.DedicatedVideoMemory,
                software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
            })
        })
        .collect();
    trial_adapters(&adapters)
}

/// What decides whether a DXGI adapter gets a trial.
#[cfg(windows)]
struct AdapterMemory {
    index: u32,
    dedicated: usize,
    software: bool,
}

/// Leaves out software adapters, and an integrated GPU beside a discrete one: such a GPU can't
/// win the trial, and compiling the models for it is the slowest part of a first load.
/// Integrated GPUs are told apart by their little dedicated memory, since asking D3D12 about
/// unified memory opens a device.
#[cfg(windows)]
fn trial_adapters(adapters: &[AdapterMemory]) -> Vec<u32> {
    let hardware = || adapters.iter().filter(|adapter| !adapter.software);
    let most = hardware().map(|a| a.dedicated).max().unwrap_or(0);
    hardware()
        .filter(|adapter| adapter.dedicated >= most / 4)
        .map(|adapter| adapter.index)
        .collect()
}

fn time_runs(
    detector: &mut OrtYuNet,
    mut mesh: Option<&mut OrtFaceMesh>,
    image: &Image,
) -> Duration {
    let face = Face {
        rect: Rect {
            x: 0.4,
            y: 0.3,
            w: 0.2,
            h: 0.4,
        },
        landmarks: [
            (0.45, 0.4),
            (0.55, 0.4),
            (0.5, 0.5),
            (0.46, 0.6),
            (0.54, 0.6),
        ],
        score: 1.0,
    };
    let mut run = || {
        detector.detect(image);
        if let Some(mesh) = mesh.as_deref_mut() {
            mesh.landmarks(image, &face);
        }
    };
    run();
    run();
    // The median, since a GPU's first runs can stall.
    let mut times: Vec<Duration> = (0..TIMED_RUNS)
        .map(|_| {
            let started = Instant::now();
            run();
            started.elapsed()
        })
        .collect();
    times.sort();
    times[TIMED_RUNS / 2]
}

/// Threads for the models on the CPU, where ONNX Runtime would otherwise size to the whole machine
/// and compete with the render for its cores. Detection runs no less often with these.
const CPU_THREADS: usize = 2;

/// Consecutive failed runs after which a session counts as stopped, not as one bad frame.
const FAILING_AFTER_RUNS: u32 = 3;

fn session(model: &[u8], device: Device) -> ort::Result<Session> {
    // ONNX Runtime allows one environment per process, and threads load models side by side.
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    let stop = StopToken::new();
    let environment = ENVIRONMENT
        .get_or_init(|| {
            let built = ort::init().with_name("segcam").build();
            built.map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| ort::Error::new(e.clone()))?;
    let builder = Session::builder(environment)?;
    let mut builder = match device {
        Device::Cpu => builder.with_intra_threads(CPU_THREADS)?,
        // DirectML can't use memory patterns or run nodes in parallel.
        #[cfg(windows)]
        Device::DirectMl(adapter) => builder
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([ort::ep::DirectML::default()
                .with_device_id(adapter as i32)
                .build()
                .error_on_failure()])?,
    };
    *last_load() = Some(builder.canceler());
    // A stop from here on finds the canceler.
    if stop.stopped() {
        return Err(ort::Error::new("the plugin is being unloaded"));
    }
    builder.commit_from_memory(model)
}

/// A model's session. On DirectML, making and dropping it make and drop a D3D12
/// device, so both hold [`d3d12_device_lock`].
struct ModelSession {
    session: ManuallyDrop<Session>,
    device: Device,
}

impl ModelSession {
    fn new(model: &[u8], device: Device) -> ort::Result<Self> {
        let _device_lock = device.has_d3d12_device().then(d3d12_device_lock);
        Ok(Self {
            session: ManuallyDrop::new(session(model, device)?),
            device,
        })
    }
}

impl Deref for ModelSession {
    type Target = Session;

    fn deref(&self) -> &Session {
        &self.session
    }
}

impl DerefMut for ModelSession {
    fn deref_mut(&mut self) -> &mut Session {
        &mut self.session
    }
}

impl Drop for ModelSession {
    fn drop(&mut self) {
        let _device_lock = self.device.has_d3d12_device().then(d3d12_device_lock);
        // SAFETY: `drop` runs once, and nothing reads the session after it.
        unsafe { ManuallyDrop::drop(&mut self.session) };
    }
}

/// YuNet: faces and their five points, at most four, best first.
pub struct OrtYuNet {
    session: ModelSession,
    input: Vec<f32>,
    /// Output indices of the class, objectness, box and landmark maps for each stride.
    maps: [usize; 12],
    pub score_threshold: f32,
    pub nms_threshold: f32,
    pub max_faces: usize,
    failed_runs: u32,
    failed: bool,
}

impl OrtYuNet {
    /// Loads `model` and runs it once to warm up the device.
    pub fn new(model: &[u8], device: Device) -> ort::Result<Self> {
        let session = ModelSession::new(model, device)?;
        let mut maps = [0; 12];
        for (index, name) in maps.iter_mut().zip(yunet::OUTPUTS) {
            *index = session
                .outputs()
                .iter()
                .position(|o| o.name() == name)
                .ok_or_else(|| ort::Error::new(format!("YuNet has no output {name}")))?;
        }
        let mut detector = Self {
            session,
            input: vec![0.0; 3 * yunet::INPUT * yunet::INPUT],
            maps,
            score_threshold: 0.6,
            nms_threshold: yunet::NMS_THRESHOLD,
            max_faces: yunet::MAX_FACES,
            failed_runs: 0,
            failed: false,
        };
        detector.run()?;
        Ok(detector)
    }

    fn run(&mut self) -> ort::Result<Vec<Vec<f32>>> {
        let shape = [1, 3, yunet::INPUT, yunet::INPUT];
        let outputs = self.session.run(ort::inputs![TensorRef::from_array_view((
            shape,
            self.input.as_slice()
        ))?])?;
        let map = |&i: &usize| Ok(outputs[i].try_extract_tensor::<f32>()?.1.to_vec());
        self.maps.iter().map(map).collect()
    }
}

impl Detector for OrtYuNet {
    /// Faces in `frame`, best first. An unusable frame or a failed run gives none.
    fn detect(&mut self, frame: &dyn ModelInputs) -> Vec<Face> {
        self.failed = false;
        let Some(scale) = frame.fill_yunet(&mut self.input) else {
            return Vec::new();
        };
        let Ok(outputs) = self.run() else {
            self.failed_runs += 1;
            self.failed = true;
            return Vec::new();
        };
        self.failed_runs = 0;
        let maps: [&[f32]; 12] = std::array::from_fn(|i| outputs[i].as_slice());
        let (score, nms, max) = (self.score_threshold, self.nms_threshold, self.max_faces);
        yunet::faces(&maps, frame.frame_size(), scale, score, nms, max)
    }

    fn failed(&self) -> bool {
        self.failed
    }

    fn failing(&self) -> bool {
        self.failed_runs >= FAILING_AFTER_RUNS
    }
}

/// PicoDet-S: people, best first.
pub struct OrtPicoDet {
    session: ModelSession,
    input: Vec<f32>,
    pub score_threshold: f32,
    pub nms_threshold: f32,
    /// People covering more of the frame than this are left out as close-ups.
    pub max_area: f64,
    failed_runs: u32,
    failed: bool,
}

impl OrtPicoDet {
    /// Loads `model` and runs it once to warm up the device.
    pub fn new(model: &[u8], device: Device) -> ort::Result<Self> {
        let mut detector = Self {
            session: ModelSession::new(model, device)?,
            input: vec![0.0; 3 * picodet::INPUT * picodet::INPUT],
            score_threshold: picodet::SCORE_THRESHOLD,
            nms_threshold: picodet::NMS_THRESHOLD,
            max_area: picodet::MAX_AREA,
            failed_runs: 0,
            failed: false,
        };
        detector.run()?;
        Ok(detector)
    }

    fn run(&mut self) -> ort::Result<Vec<Vec<f32>>> {
        let shape = [1, 3, picodet::INPUT, picodet::INPUT];
        let outputs = self.session.run(ort::inputs![TensorRef::from_array_view((
            shape,
            self.input.as_slice()
        ))?])?;
        (0..8)
            .map(|i| Ok(outputs[i].try_extract_tensor::<f32>()?.1.to_vec()))
            .collect()
    }
}

impl BodyDetector for OrtPicoDet {
    /// People in `frame`, best first. An unusable frame or a failed run gives none.
    fn detect(&mut self, frame: &dyn ModelInputs) -> Vec<Body> {
        self.failed = false;
        if frame.fill_picodet(&mut self.input).is_none() {
            return Vec::new();
        }
        let Ok(outputs) = self.run() else {
            self.failed_runs += 1;
            self.failed = true;
            return Vec::new();
        };
        self.failed_runs = 0;
        let maps: [&[f32]; 8] = std::array::from_fn(|i| outputs[i].as_slice());
        picodet::bodies(
            &maps,
            self.score_threshold,
            self.nms_threshold,
            self.max_area,
        )
    }

    fn failed(&self) -> bool {
        self.failed
    }

    fn failing(&self) -> bool {
        self.failed_runs >= FAILING_AFTER_RUNS
    }
}

/// MediaPipe Face Mesh V2: 478 landmarks of a face.
pub struct OrtFaceMesh {
    session: ModelSession,
    input: Vec<f32>,
    failed: bool,
}

impl OrtFaceMesh {
    /// Loads `model` and runs it once to warm up the device.
    pub fn new(model: &[u8], device: Device) -> ort::Result<Self> {
        let input = vec![0.0; mesh::INPUT * mesh::INPUT * 3];
        let mut mesh = Self {
            session: ModelSession::new(model, device)?,
            input,
            failed: false,
        };
        mesh.run()?;
        Ok(mesh)
    }

    /// The landmarks (x, y, z in crop pixels) and the face presence score.
    fn run(&mut self) -> ort::Result<(Vec<f32>, f32)> {
        let shape = [1, mesh::INPUT, mesh::INPUT, 3];
        let outputs = self.session.run(ort::inputs![TensorRef::from_array_view((
            shape,
            self.input.as_slice()
        ))?])?;
        let points = outputs[0].try_extract_tensor::<f32>()?.1.to_vec();
        let presence = outputs[1].try_extract_tensor::<f32>()?.1.first().copied();
        Ok((points, presence.unwrap_or(f32::MIN)))
    }
}

impl Landmarker for OrtFaceMesh {
    fn landmarks(&mut self, frame: &dyn ModelInputs, face: &Face) -> Option<Vec<(f64, f64)>> {
        self.failed = false;
        let crop = mesh::crop(frame.frame_size(), face);
        frame.fill_mesh(&crop, &mut self.input)?;
        let run = self.run();
        self.failed = run.is_err();
        let (points, presence) = run.ok()?;
        mesh::landmarks_from(&points, presence, &crop, frame.frame_size())
    }

    fn failed(&self) -> bool {
        self.failed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn device_names_parse() {
        assert_eq!(device_named("CPU"), Some(Device::Cpu));
        assert_eq!(device_named("fast"), None);
        #[cfg(windows)]
        assert_eq!(device_named("1"), Some(Device::DirectMl(1)));
    }

    #[cfg(windows)]
    fn adapter(index: u32, dedicated_gb: usize, software: bool) -> AdapterMemory {
        AdapterMemory {
            index,
            dedicated: dedicated_gb << 30,
            software,
        }
    }

    #[cfg(windows)]
    #[test]
    fn trial_adapters_skip_software_and_integrated_beside_discrete() {
        let adapters = [
            adapter(0, 12, false),
            AdapterMemory {
                index: 1,
                dedicated: 128 << 20,
                software: false,
            },
            adapter(2, 8, false),
            adapter(3, 0, true),
        ];
        assert_eq!(trial_adapters(&adapters), [0, 2]);
    }

    #[cfg(windows)]
    #[test]
    fn trial_adapters_keep_lone_integrated() {
        let adapters = [
            AdapterMemory {
                index: 0,
                dedicated: 512 << 20,
                software: false,
            },
            adapter(1, 0, true),
        ];
        assert_eq!(trial_adapters(&adapters), [0]);
    }

    mod cpu_beside_directml {
        use super::*;

        #[cfg(windows)]
        #[test]
        fn holds_with_directml_timed() {
            let times = [(Device::Cpu, ms(10)), (Device::DirectMl(0), ms(40))];
            assert!(cpu_beside_directml(Device::Cpu, &times));
        }

        #[cfg(windows)]
        #[test]
        fn fails_for_directml_pick() {
            let times = [(Device::DirectMl(0), ms(5)), (Device::Cpu, ms(10))];
            assert!(!cpu_beside_directml(Device::DirectMl(0), &times));
        }

        #[test]
        fn fails_for_cpu_alone() {
            assert!(!cpu_beside_directml(Device::Cpu, &[(Device::Cpu, ms(10))]));
        }
    }

    mod preferred_trial_index {
        use super::*;

        #[test]
        fn empty_picks_nothing() {
            assert_eq!(preferred_trial_index(&[]), None);
        }

        #[test]
        fn keeps_fastest() {
            assert_eq!(preferred_trial_index(&[(Device::Cpu, ms(10))]), Some(0));
            #[cfg(windows)]
            assert_eq!(
                preferred_trial_index(&[(Device::DirectMl(0), ms(8)), (Device::Cpu, ms(10))]),
                Some(0)
            );
        }

        #[cfg(windows)]
        #[test]
        fn takes_close_directml() {
            let times = [
                (Device::Cpu, ms(10)),
                (Device::DirectMl(1), ms(14)),
                (Device::DirectMl(0), ms(15)),
            ];
            assert_eq!(preferred_trial_index(&times), Some(2));
            assert_eq!(
                preferred_trial_index(&[(Device::Cpu, ms(10)), (Device::DirectMl(0), ms(15))]),
                Some(1)
            );
        }

        #[cfg(windows)]
        #[test]
        fn takes_lowest_close_adapter() {
            let times = [(Device::DirectMl(2), ms(10)), (Device::DirectMl(0), ms(12))];
            assert_eq!(preferred_trial_index(&times), Some(1));
        }

        #[cfg(windows)]
        #[test]
        fn keeps_fastest_adapter_beyond_margin() {
            let far = [(Device::DirectMl(2), ms(10)), (Device::DirectMl(0), ms(40))];
            assert_eq!(preferred_trial_index(&far), Some(0));
        }

        #[cfg(windows)]
        #[test]
        fn keeps_cpu_beyond_margin() {
            let times = [(Device::Cpu, ms(10)), (Device::DirectMl(0), ms(16))];
            assert_eq!(preferred_trial_index(&times), Some(0));
        }
    }
}
