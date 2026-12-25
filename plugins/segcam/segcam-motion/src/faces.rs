//! Faces, eyes, mouths and bodies from segcam-face: Vision on macOS, ONNX Runtime models on
//! Windows and Linux, ONNX Runtime Web in browsers (`web_faces`).

use vfx_core::Reading;

use crate::motion::{Blob, SegmentKind};
#[cfg(not(target_arch = "wasm32"))]
use crate::pixel::{Argb, weigh_color};
use crate::pixel::{Channel, View};
use crate::render::FaceParts;

#[cfg(not(target_arch = "wasm32"))]
mod models {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use segcam_face::{Image, Parts, Pixels, Segmenter};
    use vfx_core::ReopenBackoff;
    use vfx_core::background::{self, StopToken};

    use super::Found;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        Unloaded,
        Loading,
        /// Loaded, or failed to.
        Loaded,
    }

    static PHASE: Mutex<Phase> = Mutex::new(Phase::Unloaded);
    static LOAD_DONE: Condvar = Condvar::new();
    pub(super) static MODELS: Mutex<Option<Segmenter>> = Mutex::new(None);
    static RUNS_ON: Mutex<Option<&'static str>> = Mutex::new(None);

    /// The models, once they have loaded or failed to. A panic while they ran leaves them usable:
    /// each detection starts over, so only that detection's faces are lost; a poisoned lock would
    /// drop faces from every later render without a word.
    pub(super) fn lock() -> Option<MutexGuard<'static, Option<Segmenter>>> {
        if *phase() != Phase::Loaded {
            return None;
        }
        Some(MODELS.lock().unwrap_or_else(|poisoned| {
            eprintln!("segcam Motion: the face models panicked; carrying on with them");
            MODELS.clear_poison();
            poisoned.into_inner()
        }))
    }

    fn phase() -> MutexGuard<'static, Phase> {
        PHASE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The phase once no load is under way.
    fn settled_phase() -> MutexGuard<'static, Phase> {
        LOAD_DONE
            .wait_while(phase(), |phase| *phase == Phase::Loading)
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Loads the models every instance shares, on first use, in the background: timing each device
    /// and loading on the best takes seconds, which would stall a live render. A
    /// [`background::stop`] cancels the load, and the next start loads them again.
    pub fn start() {
        {
            let mut phase = phase();
            if *phase != Phase::Unloaded {
                return;
            }
            *phase = Phase::Loading;
        }
        background::on_stop(segcam_face::cancel_load);
        if background::spawn("segcam faces", load).is_err() {
            load();
        }
    }

    /// Whether the models have loaded, or failed to: [`super::find`] won't wait.
    pub fn ready() -> bool {
        start();
        *phase() == Phase::Loaded
    }

    /// Waits for the models to load, or fail to. If a [`background::stop`] cancels the load, it
    /// loads them again once the stop is over.
    pub fn wait() {
        loop {
            // A load started now would be cancelled too.
            if StopToken::new().stopped() {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            start();
            if *settled_phase() == Phase::Loaded {
                return;
            }
        }
    }

    /// A panic in a broken runtime counts as no models, so [`wait`] and [`ready`] still get an answer.
    fn load() {
        let stop = StopToken::new();
        let loaded = new_segmenter();
        // A load a stop cut short may lack some of the models.
        let next = if stop.stopped() {
            loaded.into_iter().for_each(release);
            Phase::Unloaded
        } else {
            *MODELS.lock().unwrap_or_else(|e| e.into_inner()) = loaded;
            Phase::Loaded
        };
        *phase() = next;
        LOAD_DONE.notify_all();
    }

    fn new_segmenter() -> Option<Segmenter> {
        let started = Instant::now();
        let stop = StopToken::new();
        let segmenter = catch_unwind(AssertUnwindSafe(load_warmed_segmenter)).unwrap_or(None);
        match &segmenter {
            Some(segmenter) => {
                let device = segmenter.runs_on();
                eprintln!(
                    "segcam Motion: face models on {device}, ready in {} ms",
                    started.elapsed().as_millis()
                );
                let device_name = device.split(" (").next().unwrap_or_default();
                // Once per load, and models load again only after a driver reset.
                *RUNS_ON.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Box::leak(device_name.to_owned().into_boxed_str()));
            }
            None if stop.stopped() => eprintln!("segcam Motion: stopped loading the face models"),
            None => eprintln!("segcam Motion: no face models"),
        }
        segmenter
    }

    /// "DirectML 0", "CPU" or "Vision", once the models have loaded.
    pub fn runs_on() -> Option<&'static str> {
        *RUNS_ON.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// When models that stopped working are next to load again: none while they work.
    #[derive(Default)]
    pub(super) struct Reload {
        backoff: ReopenBackoff,
        next_try: Option<Instant>,
        loaded_at: Option<Instant>,
        /// Which optional models the ones that stopped working had, which a new load has to have.
        had: Option<(bool, bool)>,
        /// Loads in a row that came up short of `had`.
        short_loads: u32,
        /// A [`find_through_loss`] ran out of time, and the later ones don't wait. It ends when
        /// models that lasted [`ReopenBackoff::STABLE_AFTER`] stop working, as a new loss.
        gave_up: bool,
    }

    /// How many short loads to try before keeping what loads: a model that doesn't come back after
    /// a reset is better missing than reloading the others every 30 s.
    const SHORT_LOADS_TO_TRY: u32 = 5;

    impl Reload {
        /// Drops models whose runs keep failing and loads new ones on the backoff, since a session
        /// can't outlive its device. The old ones go first: a process has one D3D12 device per
        /// adapter, and a new session would be handed the removed one while they hold it. A load
        /// missing an optional model the old ones had is used and tried again a few times, since
        /// that's probably the reset and not the machine.
        pub(super) fn keep_working<T>(
            &mut self,
            models: &mut Option<T>,
            failing: impl Fn(&T) -> bool,
            optional: impl Fn(&T) -> (bool, bool),
            release: impl Fn(T),
            load: impl FnOnce() -> Option<T>,
        ) {
            if let Some(old) = models.take_if(|m| failing(m)) {
                eprintln!("segcam Motion: the face models stopped working");
                self.release_lost(old, &optional, &release);
            }
            if self.next_try.is_some_and(|at| Instant::now() >= at) {
                if let Some(partial) = models.take() {
                    release(partial);
                }
                *models = load();
                let short = models.as_ref().is_some_and(|m| {
                    let (mesh, bodies) = optional(m);
                    self.had
                        .is_some_and(|had| (had.0 && !mesh) || (had.1 && !bodies))
                });
                self.short_loads += u32::from(short);
                let keep = models.is_some() && (!short || self.short_loads >= SHORT_LOADS_TO_TRY);
                if models.is_some() {
                    self.loaded_at = Some(Instant::now());
                }
                self.next_try = (!keep).then(|| Instant::now() + self.backoff.next_delay());
                if keep {
                    self.had = None;
                    self.short_loads = 0;
                }
            }
        }

        /// Releases `old`, which can't work any more, and plans the next load on the
        /// backoff.
        fn release_lost<T>(
            &mut self,
            old: T,
            optional: impl Fn(&T) -> (bool, bool),
            release: impl Fn(T),
        ) {
            let lived = self.loaded_at.take().map(|at| at.elapsed());
            if let Some(lived) = lived {
                self.backoff.lost(lived);
            }
            self.gave_up &= lived.is_some_and(|lived| lived < ReopenBackoff::STABLE_AFTER);
            self.had.get_or_insert(optional(&old));
            release(old);
            self.next_try = Some(Instant::now() + self.backoff.next_delay());
        }

        /// Releases `old`, which works, so the next find loads again at once, with
        /// no backoff.
        fn set_aside<T>(&mut self, old: T, release: impl Fn(T)) {
            release(old);
            self.next_try = Some(Instant::now());
        }
    }

    /// Whether models that run on `runs_on`, as "DirectML 0 (NVIDIA GeForce RTX
    /// 4070)", share the D3D12 device of `adapter`.
    pub(super) fn on_d3d12_adapter(runs_on: &str, adapter: &vfx_core::wgpu::AdapterInfo) -> bool {
        adapter.backend == vfx_core::wgpu::Backend::Dx12
            && runs_on.starts_with("DirectML")
            && runs_on.ends_with(&format!("({})", adapter.name))
    }

    pub(super) static RELOAD: LazyLock<Mutex<Reload>> = LazyLock::new(Default::default);

    fn reload() -> MutexGuard<'static, Reload> {
        RELOAD.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn release(old: Segmenter) {
        let _ = catch_unwind(AssertUnwindSafe(move || drop(old)));
    }

    /// See [`Reload::keep_working`]. The caller holds the models' lock. Returns whether
    /// another load is planned.
    pub(super) fn keep_working(models: &mut Option<Segmenter>) -> bool {
        let mut reload = reload();
        reload.keep_working(
            models,
            Segmenter::failing,
            Segmenter::optional_models,
            release,
            new_segmenter,
        );
        reload.next_try.is_some()
    }

    /// The wait between two finds while the models don't work.
    const FIND_AGAIN_AFTER: Duration = Duration::from_millis(10);

    /// Repeats `find` until no model fails in it, for up to `wait`. That gives the models time to
    /// load again after a driver reset. If the time runs out, it returns what `find` still
    /// found, and until the next loss a failed find is returned at once. So models that never
    /// work again cost one wait.
    ///
    /// Returns `None` if `device_lost` says the render's own device is gone. The models can't
    /// load on that GPU while the render holds it.
    pub(super) fn find_through_loss(
        reload: &Mutex<Reload>,
        wait: Duration,
        mut find: impl FnMut() -> Found,
        device_lost: impl Fn() -> bool,
    ) -> Option<Found> {
        let deadline = Instant::now() + wait;
        loop {
            let found = find();
            if !found.failed {
                return Some(found);
            }
            if device_lost() {
                return None;
            }
            {
                let mut reload = reload.lock().unwrap_or_else(|e| e.into_inner());
                reload.gave_up |= Instant::now() >= deadline;
                if reload.gave_up {
                    return Some(found);
                }
            }
            std::thread::sleep(FIND_AGAIN_AFTER);
        }
    }

    #[cfg(test)]
    thread_local! {
        /// How many of this thread's next finds fail as a lost device makes them fail.
        pub(crate) static FAILED_FINDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Releases the models on a thread of its own if they run with DirectML on `adapter`'s
    /// D3D12 device, or on a CPU pick [`segcam_face::forget_cpu_pick`] forgets. They load
    /// again on the reload backoff.
    pub(crate) fn release_on_d3d12_adapter(adapter: &vfx_core::wgpu::AdapterInfo) {
        release_on(adapter, true);
    }

    /// Like [`release_on_d3d12_adapter`] for models that still work: the next find
    /// loads them again at once, on the device the first load chose.
    pub(crate) fn set_aside_on_d3d12_adapter(adapter: &vfx_core::wgpu::AdapterInfo) {
        release_on(adapter, false);
    }

    fn release_on(adapter: &vfx_core::wgpu::AdapterInfo, lost: bool) {
        if adapter.backend != vfx_core::wgpu::Backend::Dx12 {
            return;
        }
        let adapter = adapter.clone();
        let release_models = move || {
            // A first load in flight may land on the lost device.
            drop(settled_phase());
            let Some(mut models) = lock() else {
                return;
            };
            // A CPU pick made while the card was busy goes too, so the reload times the
            // devices again.
            let retime = lost && segcam_face::forget_cpu_pick();
            let Some(old) = models.take_if(|m| retime || on_d3d12_adapter(&m.runs_on(), &adapter))
            else {
                return;
            };
            if lost {
                eprintln!(
                    "segcam Motion: {}",
                    if retime {
                        "the GPU was lost; timing the face models again"
                    } else {
                        "the face models' device was lost; releasing them"
                    }
                );
                reload().release_lost(old, Segmenter::optional_models, release);
            } else {
                eprintln!("segcam Motion: no instance left; releasing the face models");
                reload().set_aside(old, release);
            }
        };
        let spawned = background::spawn("segcam faces release", release_models.clone());
        if spawned.is_err() {
            release_models();
        }
    }

    /// The best segmenter after a first run, since Vision loads its own models on its first
    /// request.
    fn load_warmed_segmenter() -> Option<Segmenter> {
        let mut segmenter = Segmenter::best()?;
        let grey = vec![128; 64 * 36 * 4];
        let image = Image {
            pixels: Pixels::Rgba8(&grey),
            width: 64,
            height: 36,
            stride: 64,
        };
        let all = Parts {
            face: true,
            eyes: true,
            mouth: true,
            body: true,
        };
        // A GPU's first runs can stall.
        for _ in 0..3 {
            segmenter.find(&image, all);
        }
        Some(segmenter)
    }

    #[cfg(test)]
    mod tests {
        use super::{Found, Reload, SHORT_LOADS_TO_TRY, find_through_loss};
        use std::cell::Cell;
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        /// Finds that fail, as those of models on a lost device.
        mod failed_find {
            use super::*;
            use crate::motion::Blob;

            const FAILED: Found = Found {
                blobs: Vec::new(),
                body_time: None,
                failed: true,
                load_time: Duration::ZERO,
            };

            #[test]
            fn repeats_until_models_work() {
                let mut finds = 0;
                let find = || {
                    finds += 1;
                    match finds {
                        1..=3 => FAILED,
                        _ => Found {
                            blobs: vec![Blob::default()],
                            ..Found::default()
                        },
                    }
                };
                let wait = Duration::from_secs(60);
                let found = find_through_loss(&Mutex::default(), wait, find, || false);
                assert_eq!(found.expect("the device is there").blobs.len(), 1);
            }

            #[test]
            fn ends_on_lost_device() {
                let wait = Duration::from_secs(60);
                let found = find_through_loss(&Mutex::default(), wait, || FAILED, || true);
                assert!(found.is_none());
            }

            /// Models that don't come back cost one wait, and the renders after it go on without
            /// faces.
            #[test]
            fn waits_once() {
                let reload = Mutex::default();
                let found = find_through_loss(&reload, Duration::ZERO, || FAILED, || false);
                assert!(found.is_some_and(|found| found.blobs.is_empty()));
                let mut finds = 0;
                let find = || {
                    finds += 1;
                    FAILED
                };
                let wait = Duration::from_secs(60);
                assert!(find_through_loss(&reload, wait, find, || false).is_some());
                assert_eq!(finds, 1, "waited again");
            }
        }

        /// On a PC where no models load, a find has nothing to wait for.
        #[test]
        fn models_never_loaded_plan_no_load() {
            let mut reload = Reload::default();
            let mut models = None::<i32>;
            let optional = |_: &i32| (true, true);
            reload.keep_working(&mut models, |_| false, optional, drop, || panic!("loaded"));
            assert!(reload.next_try.is_none());
        }

        /// Whether finds go on skipping the wait once models that loaded `lived` ago are lost.
        fn gave_up_after(lived: Duration) -> bool {
            let mut reload = Reload {
                gave_up: true,
                loaded_at: Instant::now().checked_sub(lived),
                ..Reload::default()
            };
            reload.release_lost(1, |_| (true, true), drop);
            reload.gave_up
        }

        #[test]
        fn lasting_models_get_new_wait() {
            assert!(!gave_up_after(Duration::from_secs(120)));
        }

        #[test]
        fn short_lived_models_skip_wait() {
            assert!(gave_up_after(Duration::from_secs(1)));
        }

        /// Models that keep failing go at once, and new ones load, retrying until they do.
        #[test]
        fn failing_models_are_replaced() {
            let optional = |_: &i32| (true, true);
            let mut reload = Reload::default();
            let mut models = Some(1);
            reload.keep_working(
                &mut models,
                |_| false,
                optional,
                drop,
                || panic!("models work"),
            );
            assert_eq!(models, Some(1));

            let released = Cell::new(None);
            let release = |old| released.set(Some(old));
            reload.keep_working(&mut models, |_| true, optional, release, || None);
            assert_eq!(released.get(), Some(1));
            assert_eq!(models, None, "loaded before the backoff");

            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| true, optional, drop, || None);
            assert_eq!(models, None);
            assert!(reload.next_try.is_some(), "a failed load gave up");

            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| false, optional, drop, || Some(2));
            assert_eq!(models, Some(2));
            assert!(reload.next_try.is_none());
        }

        /// A load missing what the old models had is used, and replaced by a later full one.
        #[test]
        fn partial_load_is_retried() {
            let optional = |m: &i32| (*m >= 10, true);
            let mut reload = Reload::default();
            let mut models = Some(10);
            reload.keep_working(&mut models, |_| true, optional, drop, || None);

            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| false, optional, drop, || Some(1));
            assert_eq!(models, Some(1), "a partial load is better than none");
            assert!(reload.next_try.is_some(), "a partial load stayed");

            let released = Cell::new(None);
            let release = |old| released.set(Some(old));
            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| false, optional, release, || Some(11));
            assert_eq!(released.get(), Some(1), "the partial models were held");
            assert_eq!(models, Some(11));
            assert!(reload.next_try.is_none());
        }

        /// A machine that never had the optional models isn't asked for them after a reset.
        #[test]
        fn load_matching_old_models_is_complete() {
            let optional = |_: &i32| (false, false);
            let mut reload = Reload::default();
            let mut models = Some(1);
            reload.keep_working(&mut models, |_| true, optional, drop, || None);
            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| false, optional, drop, || Some(2));
            assert!(reload.next_try.is_none());
        }

        /// A load with more than the old models had is complete, and isn't loaded again.
        #[test]
        fn fuller_load_is_complete() {
            let optional = |m: &i32| (*m >= 10, true);
            let mut reload = Reload::default();
            let mut models = Some(1);
            reload.keep_working(&mut models, |_| true, optional, drop, || None);
            reload.next_try = Some(Instant::now());
            reload.keep_working(&mut models, |_| false, optional, drop, || Some(11));
            assert_eq!(models, Some(11));
            assert!(reload.next_try.is_none(), "full models load again");
        }

        /// A model that never comes back stops the reloads after a few tries.
        #[test]
        fn short_loads_stop_at_limit() {
            let optional = |m: &i32| (*m >= 10, true);
            let mut reload = Reload::default();
            let mut models = Some(10);
            reload.keep_working(&mut models, |_| true, optional, drop, || None);
            for tries in 1..=SHORT_LOADS_TO_TRY {
                assert!(reload.next_try.is_some(), "stopped before try {tries}");
                reload.next_try = Some(Instant::now());
                reload.keep_working(&mut models, |_| false, optional, drop, || Some(1));
            }
            assert_eq!(models, Some(1));
            assert!(reload.next_try.is_none(), "goes on reloading");
        }

        #[test]
        fn on_d3d12_adapter_requires_same_name_on_dx12() {
            use vfx_core::wgpu::{AdapterInfo, Backend, DeviceType};
            let adapter = |name: &str, backend| AdapterInfo {
                name: name.to_owned(),
                ..AdapterInfo::new(DeviceType::DiscreteGpu, backend)
            };
            let on = super::on_d3d12_adapter;
            let dml = "DirectML 0 (NVIDIA GeForce RTX 4070)";
            assert!(on(dml, &adapter("NVIDIA GeForce RTX 4070", Backend::Dx12)));
            assert!(!on(
                dml,
                &adapter("NVIDIA GeForce RTX 4070", Backend::Vulkan)
            ));
            assert!(!on(
                dml,
                &adapter("Intel(R) UHD Graphics 770", Backend::Dx12)
            ));
            assert!(!on(
                "CPU",
                &adapter("NVIDIA GeForce RTX 4070", Backend::Dx12)
            ));
        }

        #[test]
        fn set_aside_reloads_without_backoff() {
            let optional = |_: &i32| (true, true);
            let mut reload = Reload::default();
            let mut models = Some(1);
            for next in [2, 3] {
                let old = models.take().expect("models");
                reload.set_aside(old, drop);
                reload.keep_working(&mut models, |_| false, optional, drop, || Some(next));
                assert_eq!(models, Some(next), "waited on a backoff");
                assert!(reload.next_try.is_none(), "goes on reloading");
            }
        }

        /// Models that lasted start the backoff over, so a reset hours later waits 1 s again.
        #[test]
        fn lasting_models_reset_backoff() {
            let optional = |_: &i32| (true, true);
            let mut reload = Reload::default();
            for _ in 0..5 {
                reload.backoff.next_delay();
            }
            let mut models = Some(1);
            reload.loaded_at = Instant::now().checked_sub(Duration::from_secs(120));
            reload.keep_working(&mut models, |_| true, optional, drop, || None);
            let wait = reload.next_try.expect("a time to try") - Instant::now();
            assert!(wait <= Duration::from_secs(1), "waits {wait:?}");
        }
    }
}

/// Detection for one instance's live renders, on the one worker instances share, so a render
/// never waits for the models or for another instance's detection. A slow device lowers the rate
/// of face detections instead of the rate of renders.
mod live {
    use std::any::Any;
    #[cfg(not(target_arch = "wasm32"))]
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::{
        OnceLock,
        mpsc::{Sender, channel},
    };
    use std::time::Duration;
    #[cfg(not(target_arch = "wasm32"))]
    use std::time::Instant;
    #[cfg(target_arch = "wasm32")]
    use web_time::Instant;

    use vfx_core::wgpu;

    use super::AnalysedImage;
    use crate::analysed_frame::FrameCopy;
    use crate::motion::{Blob, SegmentKind};
    use crate::pixel::{Argb, Channel, View};
    use crate::render::FaceParts;

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) type Job = Box<dyn FnOnce() + Send>;

    /// The queue of the worker thread, started by the first request. Each instance has at most one
    /// request queued, so instances take turns and the queue stays short.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn worker() -> Option<&'static Sender<Job>> {
        static WORKER: OnceLock<Option<Sender<Job>>> = OnceLock::new();
        WORKER
            .get_or_init(|| {
                let (sender, jobs) = channel::<Job>();
                std::thread::Builder::new()
                    .name("segcam face detection".into())
                    .spawn(move || jobs.into_iter().for_each(|job| job()))
                    .ok()?;
                Some(sender)
            })
            .as_ref()
    }

    /// The worker runs the models at most one part in this many of the time: a detection that took
    /// `d` is followed by the next no sooner than `d` times this after it started. Back to back
    /// detections on a GPU that also draws the renders leave the renders waiting behind them.
    /// On macOS, where a Vision detection answers within a frame, the next follows the last at
    /// once. So it does in a browser, whose worker keeps off the GPU.
    #[cfg(any(target_os = "macos", target_arch = "wasm32"))]
    const DETECTION_PACE: u32 = 1;
    #[cfg(not(any(target_os = "macos", target_arch = "wasm32")))]
    const DETECTION_PACE: u32 = 2;

    /// The least time after a request whose read failed before the next one goes, so reads that
    /// fail at once, as on a lost device, don't ask on every render.
    const FAILED_READ_PACE: Duration = Duration::from_millis(100);

    /// Whether a live Swarm makes face windows only from every second answer, each instance on
    /// its own answers. On macOS faces are found on every analysis, and this keeps the rhythm
    /// every second analysis gave. An answer on the held faces' frame makes windows, and so does
    /// the first after held faces are dropped. A stopped picture is not asked again: if its own
    /// answer is one that waits, a face first seen there has no window until the picture moves.
    #[cfg(target_os = "macos")]
    const WINDOWS_FROM_EVERY_SECOND_ANSWER: bool = true;
    #[cfg(not(target_os = "macos"))]
    const WINDOWS_FROM_EVERY_SECOND_ANSWER: bool = false;

    /// [`DETECTION_PACE`] for bodies: on an integrated GPU body detection costs more than faces.
    /// The detections between keep the last bodies, which move less than faces.
    const BODY_PACE: u32 = 4;

    /// The frame a detection's faces were found in, which their windows are cut from.
    enum DetectionFrame {
        #[cfg_attr(
            target_arch = "wasm32",
            expect(dead_code, reason = "a page has only textures")
        )]
        Pixels {
            pixels: Arc<dyn Any + Send + Sync>,
            width: i32,
            height: i32,
        },
        /// An analysed frame's copy, kept on the GPU while the detection runs and while its
        /// faces are held.
        Texture(Arc<FrameCopy>),
    }

    /// An empty frame, for tests' faces.
    #[cfg(test)]
    fn no_pixels() -> DetectionFrame {
        DetectionFrame::Pixels {
            pixels: Arc::new(()),
            width: 0,
            height: 0,
        }
    }

    impl DetectionFrame {
        fn size(&self) -> (i32, i32) {
            match self {
                Self::Pixels { width, height, .. } => (*width, *height),
                Self::Texture(copy) => {
                    let (width, height) = copy.size();
                    (width as i32, height as i32)
                }
            }
        }
    }

    /// A request on its way: where its answer goes, and what the answer is marked with.
    /// Dropping it lets the instance send the next one.
    struct Request {
        answer: Arc<Mutex<Option<Detection>>>,
        requested: Arc<AtomicBool>,
        failed_read: Arc<Mutex<Option<Instant>>>,
        generation: u64,
        looked_for_bodies: bool,
    }

    impl Request {
        /// Whether the instance still waits for the answer.
        fn wanted(&self) -> bool {
            Arc::strong_count(&self.answer) > 1
        }

        /// Leaves the answer of a detection that started at `started`, or paces the next
        /// request after a failed read, which is `None`.
        fn answer(&self, started: Instant, found: Option<(super::Found, DetectionFrame)>) {
            let Some((found, found_in)) = found else {
                if let Ok(mut retry_at) = self.failed_read.lock() {
                    let wait = (started.elapsed() * DETECTION_PACE).max(FAILED_READ_PACE);
                    *retry_at = Some(started + wait);
                }
                return;
            };
            if let Ok(mut answer) = self.answer.lock() {
                *answer = Some(Detection {
                    blobs: found.blobs,
                    generation: self.generation,
                    looked_for_bodies: self.looked_for_bodies,
                    started,
                    took: started.elapsed().saturating_sub(found.load_time),
                    body_time: found.body_time,
                    found_in,
                });
            }
        }
    }

    impl Drop for Request {
        fn drop(&mut self) {
            self.requested.store(false, Ordering::Release);
        }
    }

    /// The faces found in one frame, and that frame.
    struct Detection {
        blobs: Vec<Blob>,
        /// The [`LiveFaces::generation`] its request was sent under.
        generation: u64,
        /// Whether this detection looked for bodies, or keeps the ones held.
        looked_for_bodies: bool,
        /// When the detection started on the worker, how long it took and how long its bodies
        /// took, which pace the next ones.
        started: Instant,
        took: Duration,
        body_time: Option<Duration>,
        found_in: DetectionFrame,
    }

    /// The newest faces, which every analysis shows until newer ones arrive. They are kept here and
    /// not looked up in the frame cache, since a slow device can take longer than the cache keeps
    /// a frame.
    struct HeldFaces {
        /// The frame they were attached to, and the index of the first of them in its blobs.
        frame: i64,
        first_index: usize,
        blobs: Vec<Blob>,
        /// The frame they were found in, which their windows are cut from: a box found a few frames
        /// ago doesn't fit the current frame's picture of a moving face.
        found_in: DetectionFrame,
        /// The newest frame with windows cut for them.
        windows_on: i64,
        /// Whether their windows wait for the next answer, by
        /// [`WINDOWS_FROM_EVERY_SECOND_ANSWER`].
        window_waits: bool,
    }

    #[derive(Default)]
    pub struct LiveFaces {
        /// Where the worker leaves the answer to this instance's request. [`LiveFaces::forget`]
        /// gives the instance a new one, so a request it forgot, or one of an instance that was
        /// dropped, is the last to hold the old one: the worker skips it if it hasn't started,
        /// and its answer and frame go with the job.
        answer: Arc<Mutex<Option<Detection>>>,
        /// Counts the parts changes. A request carries the generation it was sent under, and
        /// [`LiveFaces::exchange`] takes only an answer of the current one, whatever order the
        /// renders and the worker run in.
        generation: u64,
        /// Whether a request of this instance is queued or running, forgotten or not, which keeps
        /// it to one queued whatever the renders do.
        requested: Arc<AtomicBool>,
        /// When a request whose read failed lets the next one go, until the next
        /// [`LiveFaces::exchange`] takes it. Its frame counts as unasked, since the failed read
        /// returned nothing to take.
        failed_read: Arc<Mutex<Option<Instant>>>,
        /// A frame no longer held or asked about, whose allocation the next copy reuses.
        spare_frame: Option<Arc<dyn Any + Send + Sync>>,
        /// An analysed frame's copy no longer held, for the renderer to put back in its pool.
        released_copies: Vec<Arc<FrameCopy>>,
        held: Option<HeldFaces>,
        /// The parts last asked for.
        parts: FaceParts,
        /// The newest frame asked about, which a picture that holds still isn't asked about again:
        /// it would never stop, and its windows would move with each answer's small differences.
        asked_about: Option<i64>,
        /// The soonest the next request goes out, by [`DETECTION_PACE`].
        next_request: Option<Instant>,
        /// The soonest a request looks for bodies again, by [`BODY_PACE`].
        next_bodies: Option<Instant>,
        #[cfg(test)]
        pub requests_sent: u32,
    }

    impl LiveFaces {
        /// Takes the detection finished since the last call, if any, for these `parts`, whose faces
        /// it holds for [`LiveFaces::faces_on`] as attached to `frame` from blob `first_index` on.
        /// Unless a request is still out, also asks for a detection in `image`, frame `frame`.
        /// `cells` is as in [`super::find`].
        pub(crate) fn exchange<C: Channel>(
            &mut self,
            image: AnalysedImage<'_, C>,
            parts: FaceParts,
            cells: usize,
            frame: i64,
            first_index: usize,
        ) {
            if self.parts != parts {
                // Faces found for other parts stop showing.
                self.parts = parts;
                self.generation += 1;
                self.held = None;
                self.asked_about = None;
                self.next_bodies = None;
            }
            let finished = self.answer.lock().ok().and_then(|mut a| a.take());
            // An older generation's answer is dropped with its frame, which may be on a device
            // lost since.
            if let Some(mut found) = finished.filter(|found| found.generation == self.generation) {
                self.next_request = Some(found.started + found.took * DETECTION_PACE);
                if let Some(body_time) = found.body_time {
                    self.next_bodies = Some(found.started + body_time * BODY_PACE);
                }
                let replaced = self.held.take();
                // With nothing held, or on the frame the held faces are on, which a picture that
                // holds still renders again, the answer makes windows.
                let window_waits = WINDOWS_FROM_EVERY_SECOND_ANSWER
                    && (replaced.as_ref())
                        .is_some_and(|held| held.frame != frame && !held.window_waits);
                // Waiting faces keep the held faces' last cut, so a trail too short to hold those
                // windows cuts them new ones.
                let windows_on = match &replaced {
                    Some(held) if window_waits => held.windows_on,
                    _ => frame,
                };
                if let Some(replaced) = replaced {
                    // A detection that left bodies out carries the held bodies over. Their
                    // windows are cut from this answer's frame at the boxes they were found
                    // with, so a box can trail a moving body until bodies are looked for again.
                    if !found.looked_for_bodies {
                        let bodies = replaced
                            .blobs
                            .iter()
                            .filter(|b| b.kind == SegmentKind::Body);
                        found.blobs.extend(bodies);
                    }
                    self.release(replaced.found_in);
                }
                self.held = Some(HeldFaces {
                    frame,
                    first_index,
                    blobs: found.blobs,
                    found_in: found.found_in,
                    windows_on,
                    window_waits,
                });
            }
            if let Some(retry_at) = self.failed_read.lock().ok().and_then(|mut at| at.take()) {
                self.asked_about = None;
                self.next_request = Some(retry_at);
            }
            if self.unasked(frame) && self.may_request() && self.request(image, parts, cells) {
                self.asked_about = Some(frame);
            }
        }

        /// Whether no request was sent for `frame`'s picture, or the one sent failed to read: one
        /// out for an earlier frame, or the pace, held it back.
        pub fn unasked(&self, frame: i64) -> bool {
            let failed = self.failed_read.lock().is_ok_and(|at| at.is_some());
            failed || self.asked_about != Some(frame)
        }

        /// Whether a request may go out now: none is out and the pace has passed.
        pub fn may_request(&self) -> bool {
            let paced = self.next_request.is_some_and(|at| Instant::now() < at);
            !paced && !self.requested.load(Ordering::Acquire)
        }

        /// Lets go of `frame`, which no held face is cut from any more: pixels for the next
        /// copy to reuse, an analysed frame's copy for the renderer's pool.
        fn release(&mut self, frame: DetectionFrame) {
            match frame {
                DetectionFrame::Pixels { pixels, .. } => self.spare_frame = Some(pixels),
                DetectionFrame::Texture(copy) => self.released_copies.push(copy),
            }
        }

        /// Takes the analysed frames' copies that held faces were cut from, to go back in the
        /// pool.
        pub(crate) fn take_released_copies(&mut self) -> impl Iterator<Item = Arc<FrameCopy>> + '_ {
            self.released_copies.drain(..)
        }

        /// Whether a finished detection waits for the next [`LiveFaces::exchange`].
        pub fn answer_waiting(&self) -> bool {
            self.answer.lock().is_ok_and(|answer| answer.is_some())
        }

        /// The held faces, for `frame`'s blobs. On the frame they were attached to they count as
        /// found there, so a frame analysed again with new settings cuts their windows again.
        /// Elsewhere they keep the IDs they had there.
        pub fn faces_on(&self, frame: i64) -> impl Iterator<Item = Blob> + '_ {
            self.held.iter().flat_map(move |held| {
                held.blobs.iter().enumerate().map(move |(i, blob)| Blob {
                    reused_from: (held.frame != frame)
                        .then_some((held.frame, held.first_index + i)),
                    window_waits: held.window_waits,
                    ..*blob
                })
            })
        }

        /// The frame the held faces and bodies were found in, if that was pixels at depth `C`.
        pub fn found_in<C: Channel>(&self) -> Option<View<'_, C>> {
            let DetectionFrame::Pixels {
                pixels,
                width,
                height,
            } = &self.held.as_ref()?.found_in
            else {
                return None;
            };
            let pixels = pixels.downcast_ref::<Vec<Argb<C>>>()?;
            Some(View::from_pixels(pixels, *width, *height))
        }

        /// The analysed frame's copy the held faces and bodies were found in, if they were
        /// found on the GPU.
        pub(crate) fn found_in_copy(&self) -> Option<&wgpu::TextureView> {
            match &self.held.as_ref()?.found_in {
                DetectionFrame::Texture(copy) => Some(&copy.view),
                DetectionFrame::Pixels { .. } => None,
            }
        }

        /// The size of the frame the held faces and bodies were found in, if that was a copy
        /// on the GPU or pixels at depth `C`.
        pub(crate) fn found_in_size<C: Channel>(&self) -> Option<(i32, i32)> {
            let found_in = &self.held.as_ref()?.found_in;
            match found_in {
                DetectionFrame::Pixels { pixels, .. } if !pixels.is::<Vec<Argb<C>>>() => None,
                _ => Some(found_in.size()),
            }
        }

        /// Whether the held faces' windows leave a trail of `trail_len` frames before frame `next`,
        /// the next that can cut any.
        pub fn windows_leave_before(&self, next: i64, trail_len: i64) -> bool {
            self.held
                .as_ref()
                .is_some_and(|held| held.windows_on + trail_len < next)
        }

        /// Records that `frame` has windows of its own for the held faces.
        pub fn windows_cut_on(&mut self, frame: i64) {
            if let Some(held) = &mut self.held {
                held.windows_on = frame;
            }
        }

        /// A request for `parts`, and the parts it looks for: bodies have a pace of their own.
        fn start_request(&self, parts: FaceParts) -> (Request, FaceParts) {
            let looked_for_bodies =
                parts.body && self.next_bodies.is_none_or(|at| Instant::now() >= at);
            self.requested.store(true, Ordering::Release);
            let request = Request {
                answer: Arc::clone(&self.answer),
                requested: Arc::clone(&self.requested),
                failed_read: Arc::clone(&self.failed_read),
                generation: self.generation,
                looked_for_bodies,
            };
            let run_parts = FaceParts {
                body: looked_for_bodies,
                ..parts
            };
            (request, run_parts)
        }

        /// Starts a detection of `frame` in the page's worker. Returns whether the frame
        /// counts as asked, which it doesn't while PicoDet, which `parts` need, still loads.
        #[cfg(target_arch = "wasm32")]
        fn request<C: Channel>(
            &mut self,
            frame: AnalysedImage<'_, C>,
            parts: FaceParts,
            cells: usize,
        ) -> bool {
            // A browser draws only from textures, so pixels are never shown.
            let AnalysedImage::Texture { copy, face_inputs } = frame else {
                return true;
            };
            let Some(models) = crate::web_faces::models() else {
                return true;
            };
            let Some(inputs) = face_inputs.map(Arc::clone) else {
                return false;
            };
            let bodies_loading = parts.body && crate::web_faces::loading_bodies(&models);
            let copy = Arc::clone(copy);
            let (request, run_parts) = self.start_request(FaceParts {
                body: parts.body && models.finds_bodies(),
                ..parts
            });
            wasm_bindgen_futures::spawn_local(async move {
                let started = Instant::now();
                let found = crate::web_faces::find(&models, &copy, inputs, run_parts, cells).await;
                if request.wanted() {
                    let found = found.map(|found| (found, DetectionFrame::Texture(copy)));
                    request.answer(started, found);
                }
            });
            !bodies_loading
        }

        /// Sends a detection of `frame` to the worker. Returns whether the frame counts as
        /// asked: a request went out, or no models run to answer one. It doesn't when:
        /// - the worker thread couldn't start,
        /// - `frame` is a copy with no readback to read it through,
        /// - the worker's queue is gone.
        #[cfg(not(target_arch = "wasm32"))]
        fn request<C: Channel>(
            &mut self,
            frame: AnalysedImage<'_, C>,
            parts: FaceParts,
            cells: usize,
        ) -> bool {
            // Failed models find nothing, so a copy of the frame would be wasted.
            if super::runs_on().is_none() {
                return true;
            }
            let Some(worker) = worker() else {
                return false;
            };
            let (request, run_parts) = self.start_request(parts);
            // A panic in a broken runtime counts as no faces, so the request still gets an
            // answer. A failed read gives `None`, which leaves the faces held.
            let find: Box<dyn FnOnce() -> Option<(super::Found, DetectionFrame)> + Send> =
                match frame {
                    AnalysedImage::Pixels(view) => {
                        let mut pixels: Vec<Argb<C>> = self
                            .spare_frame
                            .take()
                            .and_then(|spare| spare.downcast::<Vec<Argb<C>>>().ok())
                            .and_then(|spare| Arc::try_unwrap(spare).ok())
                            .unwrap_or_default();
                        pixels.clear();
                        for y in 0..view.height {
                            pixels.extend_from_slice(view.row(y));
                        }
                        let (width, height) = (view.width, view.height);
                        Box::new(move || {
                            let image = super::packed_image(&pixels, width, height);
                            let find = || super::find_in(&image, run_parts, cells);
                            let found = catch_unwind(AssertUnwindSafe(find)).unwrap_or_default();
                            let pixels = Arc::new(pixels);
                            Some((
                                found,
                                DetectionFrame::Pixels {
                                    pixels,
                                    width,
                                    height,
                                },
                            ))
                        })
                    }
                    AnalysedImage::Texture {
                        face_inputs: None, ..
                    } => return false,
                    AnalysedImage::Texture {
                        copy,
                        face_inputs: Some(inputs),
                    } => {
                        let (copy, inputs) = (Arc::clone(copy), Arc::clone(inputs));
                        Box::new(move || {
                            let find = || super::find_on_gpu(&copy, &inputs, run_parts, cells);
                            let found = catch_unwind(AssertUnwindSafe(find))
                                .unwrap_or_else(|_| Some(super::Found::default()))?;
                            Some((found, DetectionFrame::Texture(copy)))
                        })
                    }
                };
            let job = move || {
                if request.wanted() {
                    let started = Instant::now();
                    request.answer(started, find());
                }
            };
            #[cfg(test)]
            {
                self.requests_sent += 1;
            }
            worker.send(Box::new(job)).is_ok()
        }

        /// Drops the faces held and any answer on its way: the frames changed, a render stopped
        /// asking for faces, or a render isn't live, so what the next live one holds would be from
        /// wherever the host was before. Also drops a replaced copy not yet back in the pool,
        /// which may be on a device that is gone.
        pub fn forget(&mut self) {
            if Arc::strong_count(&self.answer) > 1 {
                self.answer = Arc::default();
            } else if let Ok(mut answer) = self.answer.lock() {
                *answer = None;
            }
            self.held = None;
            self.released_copies.clear();
            self.asked_about = None;
            self.next_bodies = None;
            // A read still running marks the old one.
            self.failed_read = Arc::default();
        }

        pub fn holds_faces(&self) -> bool {
            self.held.is_some()
        }

        /// Whether the held faces wait for the next answer to make windows. On macOS the faces
        /// of every second answer do ([`WINDOWS_FROM_EVERY_SECOND_ANSWER`]).
        pub fn windows_wait(&self) -> bool {
            self.held.as_ref().is_some_and(|held| held.window_waits)
        }

        /// Forgets which frame was asked about, so the next [`LiveFaces::exchange`] may ask
        /// about it.
        pub fn forget_asked(&mut self) {
            self.asked_about = None;
        }

        #[cfg(test)]
        pub fn hold(&mut self, parts: FaceParts, blobs: Vec<Blob>, frame: i64, first_index: usize) {
            self.parts = parts;
            self.held = Some(HeldFaces {
                frame,
                first_index,
                blobs,
                found_in: no_pixels(),
                windows_on: frame,
                window_waits: false,
            });
        }

        #[cfg(test)]
        pub fn hold_pixels(&mut self, pixels: Vec<Argb<u8>>, width: i32, height: i32) {
            let held = self.held.as_mut().expect("faces held");
            let pixels = Arc::new(pixels);
            held.found_in = DetectionFrame::Pixels {
                pixels,
                width,
                height,
            };
        }

        /// Leaves an answer as the worker would, with its frame all `found_in`, by a detection
        /// that looked for bodies or not. This and the other test answers count as asked for
        /// `parts` in the current generation.
        #[cfg(test)]
        pub fn answer_with(
            &mut self,
            parts: FaceParts,
            blobs: Vec<Blob>,
            found_in: Argb<u8>,
            (width, height): (i32, i32),
            looked_for_bodies: bool,
        ) {
            let pixels = Arc::new(vec![found_in; (width * height) as usize]);
            self.parts = parts;
            *self.answer.lock().unwrap() = Some(Detection {
                blobs,
                generation: self.generation,
                looked_for_bodies,
                started: Instant::now(),
                took: Duration::ZERO,
                body_time: None,
                found_in: DetectionFrame::Pixels {
                    pixels,
                    width,
                    height,
                },
            });
        }

        /// Leaves an answer as a detection that took `took` would, having looked for bodies or not.
        #[cfg(test)]
        pub fn answer_after(
            &mut self,
            parts: FaceParts,
            blobs: Vec<Blob>,
            took: Duration,
            looked_for_bodies: bool,
        ) {
            self.parts = parts;
            *self.answer.lock().unwrap() = Some(Detection {
                blobs,
                generation: self.generation,
                looked_for_bodies,
                started: Instant::now(),
                took,
                body_time: looked_for_bodies.then_some(took),
                found_in: no_pixels(),
            });
        }

        /// Answers a request for `parts` with what a detection that started at `started`
        /// found.
        #[cfg(test)]
        pub(crate) fn answer_found(
            &mut self,
            parts: FaceParts,
            started: Instant,
            found: super::Found,
        ) {
            self.parts = parts;
            let (request, _) = self.start_request(parts);
            request.answer(started, Some((found, no_pixels())));
        }

        /// Leaves an answer as a request sent before the last change of parts would.
        #[cfg(test)]
        pub fn answer_from_earlier_generation(&mut self, blobs: Vec<Blob>) {
            *self.answer.lock().unwrap() = Some(Detection {
                blobs,
                generation: self.generation.wrapping_sub(1),
                looked_for_bodies: true,
                started: Instant::now(),
                took: Duration::ZERO,
                body_time: None,
                found_in: no_pixels(),
            });
        }

        /// Leaves an answer found in `copy`, an analysed frame's copy, as the worker would, by
        /// a detection that looked for bodies or not.
        #[cfg(test)]
        pub(crate) fn answer_in_copy(
            &mut self,
            parts: FaceParts,
            blobs: Vec<Blob>,
            copy: Arc<FrameCopy>,
            looked_for_bodies: bool,
        ) {
            self.parts = parts;
            *self.answer.lock().unwrap() = Some(Detection {
                blobs,
                generation: self.generation,
                looked_for_bodies,
                started: Instant::now(),
                took: Duration::ZERO,
                body_time: None,
                found_in: DetectionFrame::Texture(copy),
            });
        }

        /// Whether a request of this instance is queued or running.
        pub fn request_out(&self) -> bool {
            self.requested.load(Ordering::Acquire)
        }

        /// Returns once the worker has answered the request out, if any. Panics after 10 s.
        #[cfg(test)]
        pub fn wait_for_answer(&self) {
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.requested.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "the face worker didn't answer");
                std::thread::yield_now();
            }
        }
    }
}

/// Keeps the models from running while the guard lives.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub fn lock_models() -> std::sync::MutexGuard<'static, Option<segcam_face::Segmenter>> {
    wait();
    models::lock().expect("the models have loaded")
}

pub use live::LiveFaces;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use models::FAILED_FINDS;
#[cfg(not(target_arch = "wasm32"))]
pub use models::{ready, runs_on, start, wait};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use models::{release_on_d3d12_adapter, set_aside_on_d3d12_adapter};

#[cfg(target_arch = "wasm32")]
pub use crate::web_faces::{hold_load, ready, runs_on, start};

/// The `parts` in `frame`, each face and then its parts, then the bodies. `cells` is the luma
/// grid's cell count, which blob sizes are measured in. Waits for the models to load: a live
/// render checks [`ready`] first and draws without faces until then. With `hidden_color` the
/// models see colour weighted by alpha ([`RenderSettings::hidden_color`]).
///
/// Models that stop working get as long as a lost device ([`next_device_wait`]) to load again.
/// If they don't, the answer is what was found without them. Returns `None`, which is not an
/// answer to keep, if they fail and `device_lost` says the render's device is gone too.
///
/// [`next_device_wait`]: crate::incremental::next_device_wait
/// [`RenderSettings::hidden_color`]: crate::RenderSettings::hidden_color
#[cfg(not(target_arch = "wasm32"))]
pub fn find<C: Channel>(
    frame: &View<C>,
    parts: FaceParts,
    cells: usize,
    hidden_color: bool,
    device_lost: impl Fn() -> bool,
) -> Option<Vec<Blob>> {
    if !parts.any() {
        return Some(Vec::new());
    }
    wait();
    // The models read rows of one slice, and a host's rows may have gaps between them.
    let mut pixels = Vec::with_capacity((frame.width.max(0) * frame.height.max(0)) as usize);
    for y in 0..frame.height {
        pixels.extend_from_slice(frame.row(y));
    }
    if hidden_color {
        for p in &mut pixels {
            *p = weigh_color(*p);
        }
    }
    let image = packed_image(&pixels, frame.width, frame.height);
    let find = || find_in(&image, parts, cells);
    let wait = crate::incremental::next_device_wait();
    models::find_through_loss(&models::RELOAD, wait, find, device_lost).map(|found| found.blobs)
}

/// A frame of tightly packed rows as the models read it. The models sample the pixels at
/// their own sizes, so the frame isn't converted first.
#[cfg(not(target_arch = "wasm32"))]
fn packed_image<C: Channel>(pixels: &[Argb<C>], width: i32, height: i32) -> segcam_face::Image<'_> {
    use segcam_face::{Image, Pixels};

    Image {
        pixels: match size_of::<C>() {
            1 => Pixels::Argb8(bytemuck::cast_slice(pixels)),
            2 => Pixels::Argb16(bytemuck::cast_slice(pixels)),
            _ => Pixels::ArgbF32(bytemuck::cast_slice(pixels)),
        },
        width: width.max(0) as usize,
        height: height.max(0) as usize,
        stride: width.max(0) as usize,
    }
}

/// What [`find_in`] found, and how long its body detection took if it ran one.
#[derive(Default)]
pub(crate) struct Found {
    pub(crate) blobs: Vec<Blob>,
    pub(crate) body_time: Option<std::time::Duration>,
    /// Faces may be missing: a model's run failed, or the models wait to load again.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(dead_code, reason = "a page only renders live")
    )]
    pub(crate) failed: bool,
    /// How long the find spent loading models, which says nothing about the next one.
    pub(crate) load_time: std::time::Duration,
}

/// The frame an analysis reads: its pixels, or its RGBA8 copy on the GPU. A live detection
/// reads the copy through `face_inputs`, the readback that makes the models' inputs; without
/// one, faces are not looked for in the copy.
#[derive(Clone, Copy)]
pub(crate) enum AnalysedImage<'a, C> {
    Pixels(&'a View<'a, C>),
    Texture {
        copy: &'a std::sync::Arc<crate::analysed_frame::FrameCopy>,
        face_inputs:
            Option<&'a std::sync::Arc<std::sync::Mutex<crate::face_inputs::FaceInputReadback>>>,
    },
}

impl<C> AnalysedImage<'_, C> {
    pub(crate) fn size(&self) -> (i32, i32) {
        match self {
            Self::Pixels(view) => (view.width, view.height),
            Self::Texture { copy, .. } => {
                let (width, height) = copy.size();
                (width as i32, height as i32)
            }
        }
    }
}

/// How long the face worker waits for model inputs made on the GPU. A wait that runs out
/// finds nothing in that frame.
pub(crate) const INPUT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// [`find_in`] in `copy`, an analysed frame's RGBA8 copy. YuNet's and PicoDet's inputs are
/// made from it on the GPU and read back first, a face's mesh crop when the mesh asks.
/// Returns `None` when a read failed, so the faces held stay.
#[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
fn find_on_gpu(
    copy: &crate::analysed_frame::FrameCopy,
    readback: &std::sync::Mutex<crate::face_inputs::FaceInputReadback>,
    parts: FaceParts,
    cells: usize,
) -> Option<Found> {
    use crate::face_inputs::ModelInput;

    let faces = parts.face || parts.eyes || parts.mouth;
    let mut inputs = Vec::new();
    if faces {
        inputs.push(ModelInput::YuNet);
    }
    if parts.body {
        inputs.push(ModelInput::PicoDet);
    }
    if inputs.is_empty() {
        return Some(Found::default());
    }
    let size = copy.size();
    let read = lock_readback(readback).read(&copy.view, size, &inputs, INPUT_TIMEOUT);
    let bytes = read.ok()?;
    let yunet_bytes = if faces {
        3 * segcam_face::yunet::INPUT.pow(2)
    } else {
        0
    };
    let (yunet, picodet) = bytes.split_at(yunet_bytes);
    let frame = GpuModelInputs {
        size: (size.0 as usize, size.1 as usize),
        yunet: faces.then_some(yunet),
        picodet: parts.body.then_some(picodet),
        copy: &copy.view,
        readback,
        failed_read: Default::default(),
    };
    let found = find_in(&frame, parts, cells);
    (!frame.failed_read.into_inner()).then_some(found)
}

/// [`find_in`] in `copy`, an analysed frame's RGBA8 copy, with Vision. Vision's input, the
/// frame scaled as Vision scales it, is made from the copy on the GPU and read back.
/// Returns `None` when the read failed, so the faces held stay.
#[cfg(target_os = "macos")]
fn find_on_gpu(
    copy: &crate::analysed_frame::FrameCopy,
    readback: &std::sync::Mutex<crate::face_inputs::FaceInputReadback>,
    parts: FaceParts,
    cells: usize,
) -> Option<Found> {
    use crate::face_inputs::{ModelInput, VisionInput};

    let input = VisionInput::for_frame(copy.size());
    let inputs = [ModelInput::Vision(input)];
    let read = lock_readback(readback).read(&copy.view, copy.size(), &inputs, INPUT_TIMEOUT);
    let bytes = read.ok()?;
    Some(find_in(&input.image(&bytes), parts, cells))
}

/// Locks `readback` for one read. A read that panicked leaves at most a slot taken, which the
/// next read frees, so a poisoned lock is still used.
pub(crate) fn lock_readback(
    readback: &std::sync::Mutex<crate::face_inputs::FaceInputReadback>,
) -> std::sync::MutexGuard<'_, crate::face_inputs::FaceInputReadback> {
    readback
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The models' inputs for a frame on the GPU: the detectors' bytes read back, and the
/// readback that makes a mesh crop's bytes from the frame's copy.
#[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
struct GpuModelInputs<'a> {
    size: (usize, usize),
    yunet: Option<&'a [u8]>,
    picodet: Option<&'a [u8]>,
    copy: &'a vfx_core::wgpu::TextureView,
    readback: &'a std::sync::Mutex<crate::face_inputs::FaceInputReadback>,
    /// A mesh crop's read failed during this detection.
    failed_read: std::sync::atomic::AtomicBool,
}

#[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
impl segcam_face::ModelInputs for GpuModelInputs<'_> {
    fn frame_size(&self) -> (usize, usize) {
        self.size
    }

    fn fill_yunet(&self, input: &mut [f32]) -> Option<f64> {
        segcam_face::yunet::fill_input_from_bytes(self.yunet?, input)?;
        Some(segcam_face::yunet::scale(self.size.0, self.size.1))
    }

    fn fill_picodet(&self, input: &mut [f32]) -> Option<()> {
        segcam_face::picodet::fill_input_from_bytes(self.picodet?, input)
    }

    fn fill_mesh(&self, crop: &segcam_face::mesh::Crop, input: &mut [f32]) -> Option<()> {
        use crate::face_inputs::ModelInput;
        use std::sync::atomic::Ordering;

        // Each read can wait up to its timeout while the models' lock is held, so after a
        // failed read this detection's other faces don't read.
        if self.failed_read.load(Ordering::Relaxed) {
            return None;
        }
        let mut readback = lock_readback(self.readback);
        let size = (self.size.0 as u32, self.size.1 as u32);
        let crop = [ModelInput::Mesh(crop)];
        let read = readback.read(self.copy, size, &crop, INPUT_TIMEOUT);
        if read.is_err() {
            self.failed_read.store(true, Ordering::Relaxed);
        }
        segcam_face::mesh::fill_input_from_bytes(&read.ok()?, input)
    }
}

/// [`find`] in `frame`, once the models have loaded.
#[cfg(not(target_arch = "wasm32"))]
fn find_in(frame: &dyn segcam_face::ModelInputs, parts: FaceParts, cells: usize) -> Found {
    let Some(mut slot) = models::lock() else {
        return Found::default();
    };
    #[cfg(test)]
    if let Some(left) = models::FAILED_FINDS.get().checked_sub(1) {
        models::FAILED_FINDS.set(left);
        return Found {
            failed: true,
            ..Found::default()
        };
    }
    let started = std::time::Instant::now();
    let reload_planned = models::keep_working(&mut slot);
    let load_time = started.elapsed();
    let Some(segmenter) = slot.as_mut() else {
        return Found {
            failed: reload_planned,
            ..Found::default()
        };
    };
    let blobs = blobs(segmenter.find(frame, wanted_parts(parts)), cells);
    let body_time = segmenter.body_time().filter(|_| parts.body);
    Found {
        blobs,
        body_time,
        failed: segmenter.failed(),
        load_time,
    }
}

pub(crate) fn wanted_parts(parts: FaceParts) -> segcam_face::Parts {
    segcam_face::Parts {
        face: parts.face,
        eyes: parts.eyes,
        mouth: parts.mouth,
        body: parts.body,
    }
}

/// The segments a find gave, as blobs on a luma grid of `cells`.
pub(crate) fn blobs(segments: &[segcam_face::Segment], cells: usize) -> Vec<Blob> {
    use segcam_face::Kind;

    use crate::motion::NormRect;

    let norm = |r: segcam_face::Rect| NormRect {
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
    };
    let blob = |s: &segcam_face::Segment| Blob {
        bounds: norm(s.rect),
        cell_count: (s.rect.w * s.rect.h * cells as f64).round() as i32,
        kind: match s.kind {
            Kind::Face => SegmentKind::Face,
            Kind::EyeLeft => SegmentKind::EyeLeft,
            Kind::EyeRight => SegmentKind::EyeRight,
            Kind::Mouth => SegmentKind::Mouth,
            Kind::Body => SegmentKind::Body,
        },
        reused_from: None,
        window_waits: false,
        detected_bounds: s.detected.map(norm),
        landmarks: s
            .landmarks
            .map(|points| points.map(|(x, y)| (x as f32, y as f32))),
    };
    segments.iter().map(blob).collect()
}

/// A page can't wait for the models, and only a render that isn't live would ask it to.
#[cfg(target_arch = "wasm32")]
pub fn find<C: Channel>(
    _frame: &View<C>,
    _parts: FaceParts,
    _cells: usize,
    _hidden_color: bool,
    _device_lost: impl Fn() -> bool,
) -> Option<Vec<Blob>> {
    Some(Vec::new())
}

/// The browser's models don't run on the page's GPU device.
#[cfg(target_arch = "wasm32")]
pub(crate) fn release_on_d3d12_adapter(_adapter: &vfx_core::wgpu::AdapterInfo) {}

#[cfg(target_arch = "wasm32")]
pub(crate) fn set_aside_on_d3d12_adapter(_adapter: &vfx_core::wgpu::AdapterInfo) {}

/// The best face in `blobs`, 0 to 1 of the source frame: the model's box, not the one segcam
/// draws. No face: `face` at 0 alone. No models: nothing, so a host's own tracker can run.
pub fn readings(models_loaded: bool, blobs: &[Blob]) -> Vec<Reading> {
    if !models_loaded {
        return Vec::new();
    }
    let Some(face_index) = blobs.iter().position(|b| b.kind == SegmentKind::Face) else {
        return vec![Reading::new("face", 0.0)];
    };
    let face = blobs[face_index];
    let found = face.detected_bounds.unwrap_or(face.bounds);
    let (x, y, w, h) = (found.x, found.y, found.w, found.h);
    let mut readings = vec![
        Reading::new("face", 1.0),
        Reading::new("facex", (x + w / 2.0) as f32),
        Reading::new("facey", (y + h / 2.0) as f32),
        Reading::new("facesize", w as f32),
    ];
    let mut push_point = |x_name: &'static str, y_name: &'static str, (x, y): (f32, f32)| {
        readings.push(Reading::new(x_name, x));
        readings.push(Reading::new(y_name, y));
    };
    if let Some([a, b, nose, mouth_a, mouth_b]) = face.landmarks {
        // Named by their side of the screen, so mirrored footage doesn't swap them.
        let (left, right) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        let mouth = ((mouth_a.0 + mouth_b.0) / 2.0, (mouth_a.1 + mouth_b.1) / 2.0);
        push_point("eyelx", "eyely", left);
        push_point("eyerx", "eyery", right);
        push_point("nosex", "nosey", nose);
        push_point("mouthx", "mouthy", mouth);
    } else {
        // Vision has only the parts asked for, right behind their face.
        for part in blobs[face_index + 1..]
            .iter()
            .take_while(|b| b.kind != SegmentKind::Face)
        {
            let centre = (
                (part.bounds.x + part.bounds.w / 2.0) as f32,
                (part.bounds.y + part.bounds.h / 2.0) as f32,
            );
            match part.kind {
                SegmentKind::EyeLeft => push_point("eyelx", "eyely", centre),
                SegmentKind::EyeRight => push_point("eyerx", "eyery", centre),
                SegmentKind::Mouth => push_point("mouthx", "mouthy", centre),
                _ => {}
            }
        }
    }
    readings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::NormRect;
    use std::time::Duration;

    #[test]
    fn faces_on_marks_reuse_after_found_frame() {
        let mut live = LiveFaces::default();
        live.hold(
            FaceParts::default(),
            vec![Blob::default(), Blob::default()],
            5,
            3,
        );
        let reused: Vec<_> = live.faces_on(5).map(|b| b.reused_from).collect();
        assert_eq!(reused, [None, None]);
        let reused: Vec<_> = live.faces_on(6).map(|b| b.reused_from).collect();
        assert_eq!(reused, [Some((5, 3)), Some((5, 4))]);
    }

    /// A detection on the GPU whose read times out leaves the faces held.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn failed_read_keeps_held_faces() {
        use crate::face_inputs::tests::{frame_copy, noise};
        use crate::face_inputs::{FaceInputPass, FaceInputReadback};

        let _gpu_lock = crate::gpu::gpu_test_lock();
        wait();
        assert!(runs_on().is_some(), "no face models");
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (64, 36);
        let copy = std::sync::Arc::new(frame_copy(device, queue, &noise(size), size));
        let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
        readback.times_out = true;
        let inputs = std::sync::Arc::new(std::sync::Mutex::new(readback));
        let image = AnalysedImage::<u8>::Texture {
            copy: &copy,
            face_inputs: Some(&inputs),
        };
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let mut live = LiveFaces::default();
        live.hold(parts, vec![Blob::default()], 0, 0);
        live.exchange(image, parts, 1, 1, 0);
        assert_eq!(live.requests_sent, 1);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while live.request_out() {
            assert!(
                std::time::Instant::now() < deadline,
                "the request never ended"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        live.exchange(image, parts, 1, 2, 0);
        assert_eq!(live.faces_on(2).count(), 1, "the held face went");
    }

    /// Two detections in a row that leave bodies out carry the bodies over to their own copy,
    /// and hand back each copy they replace.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn body_skips_release_copies() {
        use std::sync::Arc;

        use crate::face_inputs::tests::{frame_copy, noise};

        let _gpu_lock = crate::gpu::gpu_test_lock();
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (4, 4);
        let copy = || Arc::new(frame_copy(device, queue, &noise(size), size));
        let parts = FaceParts {
            face: true,
            body: true,
            ..FaceParts::default()
        };
        let blob = |kind| Blob {
            kind,
            ..Blob::default()
        };
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        // A request these renders send waits until the end, so only these answers arrive.
        let _stuck = hold_worker();
        let mut live = LiveFaces::default();
        let (bodies, first_skip, second_skip) = (copy(), copy(), copy());
        let answers = [
            (SegmentKind::Body, Arc::clone(&bodies), true),
            (SegmentKind::Face, Arc::clone(&first_skip), false),
            (SegmentKind::Face, Arc::clone(&second_skip), false),
        ];
        for (frame, (kind, found_in, looked_for_bodies)) in (1..).zip(answers) {
            live.answer_in_copy(parts, vec![blob(kind)], found_in, looked_for_bodies);
            live.exchange(AnalysedImage::Pixels(&view), parts, 1, frame, 0);
        }
        let released: Vec<_> = live.take_released_copies().collect();
        for (copy, name) in [(&bodies, "the bodies'"), (&first_skip, "the first skip's")] {
            let back = released.iter().any(|c| Arc::ptr_eq(c, copy));
            assert!(back, "{name} copy didn't come back");
        }
        let kinds: Vec<_> = live.faces_on(3).map(|b| b.kind).collect();
        assert_eq!(kinds, [SegmentKind::Face, SegmentKind::Body]);
        let held = live.found_in_copy();
        assert!(held.is_some_and(|view| *view == second_skip.view));
    }

    /// A detection that left bodies out cuts the held body's window from its own frame, at
    /// the box the body was found with.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn body_skip_cuts_from_answer_frame() {
        use crate::motion::{NormRect, Segmentation};

        let _gpu_lock = crate::gpu::gpu_test_lock();
        let context = crate::gpu::test_context();
        let (w, h) = (32, 32);
        let parts = FaceParts {
            face: true,
            body: true,
            ..FaceParts::default()
        };
        let red = |red| Argb::<u8> {
            alpha: 255,
            red,
            green: 0,
            blue: 0,
        };
        let filled = |r| vec![red(r); (w * h) as usize];
        let blob = |kind, x| Blob {
            bounds: NormRect {
                x,
                y: 0.25,
                w: 0.25,
                h: 0.5,
            },
            kind,
            ..Blob::default()
        };
        let _stuck = hold_worker();
        let mut live = LiveFaces::default();
        live.hold(parts, vec![blob(SegmentKind::Body, 0.5)], 0, 0);
        live.hold_pixels(filled(120), w, h);
        let skip = vec![blob(SegmentKind::Face, 0.1)];
        live.answer_with(parts, skip, red(200), (w, h), false);
        let current = filled(50);
        let view = View::from_pixels(&current, w, h);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        let motion = Segmentation {
            blobs: live.faces_on(1).collect(),
            ..Segmentation::default()
        };
        let faces_size = live.found_in_size::<u8>();
        let tiles =
            crate::render::frame_tiles(&motion, Some((w, h)), faces_size, 1, (w, h), false, false);
        let mut pass = crate::swarm_pass::SwarmPass::new(context.swarm.clone());
        let faces = live.found_in::<u8>();
        let placed = pass
            .cut_tiles(&tiles, Some(&view), faces.as_ref(), false, h)
            .expect("the atlas has room");
        let reds = Vec::from_iter(placed.slots.iter().map(|slot| {
            let at = slot.tile_at().expect("a tile with pixels");
            pass.read_tile_texels(at, (1, 1))[0][1]
        }));
        assert_eq!(reds, [200, 200], "the face, then the body");
    }

    /// What a forget does to a request that is out.
    #[cfg(not(target_os = "macos"))]
    mod forget {
        use super::*;

        /// A read that fails after a forget doesn't pace the requests that follow it.
        #[test]
        fn drops_failed_read() {
            use std::sync::{Arc, Mutex};

            use crate::face_inputs::tests::{frame_copy, noise};
            use crate::face_inputs::{FaceInputPass, FaceInputReadback};

            let _gpu_lock = crate::gpu::gpu_test_lock();
            // No request goes out before the models have loaded.
            drop(lock_models());
            let context = crate::gpu::test_context();
            let (device, queue) = (context.swarm.device(), context.swarm.queue());
            let size = (64, 36);
            let copy = Arc::new(frame_copy(device, queue, &noise(size), size));
            let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
            readback.times_out = true;
            let inputs = Arc::new(Mutex::new(readback));
            let parts = FaceParts {
                face: true,
                ..FaceParts::default()
            };
            let image = AnalysedImage::<u8>::Texture {
                copy: &copy,
                face_inputs: Some(&inputs),
            };
            let mut live = LiveFaces::default();
            // Waits out a job of an earlier test, so this one starts during the sleep.
            drop(hold_worker());
            // The job waits for the readback inside its read, past the check that its answer is
            // still wanted.
            let reading = lock_readback(&inputs);
            live.exchange(image, parts, 1, 0, 0);
            std::thread::sleep(Duration::from_millis(500));
            live.forget();
            drop(reading);
            // The worker starts this job once the forgotten one has ended.
            drop(hold_worker());
            live.exchange(image, parts, 1, 1, 0);
            assert_eq!(
                live.requests_sent, 2,
                "the forgotten read paced the next request"
            );
        }

        /// A request forgotten while its job runs leaves the instance without its answer, and once
        /// the job ends nothing holds the frame copy it was asked about.
        #[test]
        fn cuts_off_running_request() {
            use std::sync::{Arc, Mutex};

            use crate::face_inputs::tests::{frame_copy, noise};
            use crate::face_inputs::{FaceInputPass, FaceInputReadback};

            let _gpu_lock = crate::gpu::gpu_test_lock();
            // The job reads its inputs, then waits here for the models.
            let models = lock_models();
            let context = crate::gpu::test_context();
            let (device, queue) = (context.swarm.device(), context.swarm.queue());
            let size = (64, 36);
            let copy = Arc::new(frame_copy(device, queue, &noise(size), size));
            let copy_alive = Arc::downgrade(&copy);
            let readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
            let inputs = Arc::new(Mutex::new(readback));
            let parts = FaceParts {
                face: true,
                ..FaceParts::default()
            };
            let mut live = LiveFaces::default();
            let image = AnalysedImage::<u8>::Texture {
                copy: &copy,
                face_inputs: Some(&inputs),
            };
            live.exchange(image, parts, 1, 0, 0);
            drop(copy);
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while lock_readback(&inputs).reads == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the job never started"
                );
                std::thread::yield_now();
            }
            live.forget();
            drop(models);
            // The worker starts this job once the forgotten one has ended.
            drop(hold_worker());
            assert!(
                copy_alive.upgrade().is_none(),
                "a forgotten request's copy is held"
            );
            assert!(!live.answer_waiting(), "a forgotten request's answer waits");
        }

        /// A request forgotten while it waits for the worker doesn't run the models, and once its
        /// job ends nothing holds the frame copy it was asked about.
        #[test]
        fn cuts_off_queued_request() {
            use std::sync::{Arc, Mutex};

            use crate::face_inputs::tests::{frame_copy, noise};
            use crate::face_inputs::{FaceInputPass, FaceInputReadback};

            let _gpu_lock = crate::gpu::gpu_test_lock();
            wait();
            assert!(runs_on().is_some(), "no face models");
            let context = crate::gpu::test_context();
            let (device, queue) = (context.swarm.device(), context.swarm.queue());
            let size = (64, 36);
            let copy = Arc::new(frame_copy(device, queue, &noise(size), size));
            let copy_alive = Arc::downgrade(&copy);
            let readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
            let inputs = Arc::new(Mutex::new(readback));
            let parts = FaceParts {
                face: true,
                ..FaceParts::default()
            };
            let mut live = LiveFaces::default();
            let stuck = hold_worker();
            let image = AnalysedImage::<u8>::Texture {
                copy: &copy,
                face_inputs: Some(&inputs),
            };
            live.exchange(image, parts, 1, 0, 0);
            assert_eq!(live.requests_sent, 1);
            drop(copy);
            live.forget();
            drop(stuck);
            // The worker starts this job once the forgotten one has ended.
            drop(hold_worker());
            assert!(
                copy_alive.upgrade().is_none(),
                "a forgotten request's copy is held"
            );
            assert_eq!(
                lock_readback(&inputs).reads,
                0,
                "a forgotten request ran the models"
            );
        }
    }

    /// A held frame whose detection on the GPU failed to read is asked about again.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn failed_read_repeats_request() {
        use crate::face_inputs::tests::{frame_copy, noise};
        use crate::face_inputs::{FaceInputPass, FaceInputReadback};

        let _gpu_lock = crate::gpu::gpu_test_lock();
        wait();
        assert!(runs_on().is_some(), "no face models");
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (64, 36);
        let copy = std::sync::Arc::new(frame_copy(device, queue, &noise(size), size));
        let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
        readback.times_out = true;
        let inputs = std::sync::Arc::new(std::sync::Mutex::new(readback));
        let image = AnalysedImage::<u8>::Texture {
            copy: &copy,
            face_inputs: Some(&inputs),
        };
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let mut live = LiveFaces::default();
        live.exchange(image, parts, 1, 1, 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while live.request_out() {
            assert!(
                std::time::Instant::now() < deadline,
                "the request never ended"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(live.unasked(1), "the failed frame counts as asked");
        while live.requests_sent < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "the held frame wasn't asked about after the pace"
            );
            live.exchange(image, parts, 1, 1, 0);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Gives the face worker a job that runs until the returned sender drops, so a request sent
    /// meanwhile waits in the queue. It returns once the worker has started that job.
    fn hold_worker() -> std::sync::mpsc::Sender<()> {
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (started, has_started) = std::sync::mpsc::channel();
        let job: live::Job = Box::new(move || {
            let _ = started.send(());
            let _ = released.recv();
        });
        live::worker()
            .expect("a face worker")
            .send(job)
            .expect("the worker takes jobs");
        has_started.recv().expect("the worker started the job");
        release
    }

    /// While the worker is stuck, renders that keep forgetting still queue one copy of the frame.
    #[test]
    fn forgetting_keeps_one_request_queued() {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        wait();
        assert!(runs_on().is_some(), "no face models");
        let stuck = hold_worker();
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let mut live = LiveFaces::default();
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        for frame in 1..4 {
            live.forget();
            live.exchange(AnalysedImage::Pixels(&view), parts, 1, frame, 0);
        }
        assert_eq!(live.requests_sent, 1);
        drop(stuck);
    }

    /// Returns the faces of a held frame after this: a request for `asked`, a switch to each of
    /// `switches` while it is out, and once it has ended, an exchange with the last parts.
    fn after_switches(asked: FaceParts, switches: &[FaceParts]) -> LiveFaces {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        wait();
        assert!(runs_on().is_some(), "no face models");
        let stuck = hold_worker();
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let mut live = LiveFaces::default();
        live.exchange(AnalysedImage::Pixels(&view), asked, 1, 0, 0);
        for &parts in switches {
            live.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        }
        assert_eq!(live.requests_sent, 1);
        drop(stuck);
        // The worker takes this job once the request's has ended.
        let answered = hold_worker();
        let last = switches.last().copied().unwrap_or(asked);
        live.exchange(AnalysedImage::Pixels(&view), last, 1, 0, 0);
        drop(answered);
        live
    }

    fn face_and_eyes() -> (FaceParts, FaceParts) {
        let face = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        (face, FaceParts { eyes: true, ..face })
    }

    /// Which answers a parts change lets through.
    mod generation {
        use super::*;

        /// Eyes switched off and on again while a request is out: its answer never shows, and
        /// the frame is asked about again.
        #[test]
        fn switch_back_drops_answer() {
            let (face, eyes) = face_and_eyes();
            let live = after_switches(eyes, &[face, eyes]);
            assert!(
                !live.holds_faces(),
                "the answer from before the switch shows"
            );
            assert_eq!(live.requests_sent, 2, "the frame wasn't asked about again");
        }

        /// Eyes switched off while a request is out: its answer never shows.
        #[test]
        fn change_drops_answer() {
            let (face, eyes) = face_and_eyes();
            let live = after_switches(eyes, &[face]);
            assert!(!live.holds_faces(), "the answer for other parts shows");
            assert_eq!(live.requests_sent, 2, "the frame wasn't asked about again");
        }

        /// The answer to a request with no switch while it was out shows.
        #[test]
        fn unchanged_takes_answer() {
            let (_, eyes) = face_and_eyes();
            let live = after_switches(eyes, &[]);
            assert!(live.holds_faces(), "the answer was dropped");
        }
    }

    /// A slow detection holds the next request back, and a quick one doesn't.
    #[test]
    fn slow_detection_delays_next_request() {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        let models = lock_models();
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let mut slow = LiveFaces::default();
        slow.answer_after(parts, Vec::new(), Duration::from_secs(3600), true);
        slow.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        slow.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        assert_eq!(slow.requests_sent, 0, "asked while the device is busy");
        let mut quick = LiveFaces::default();
        quick.answer_after(parts, Vec::new(), Duration::ZERO, true);
        quick.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        assert_eq!(quick.requests_sent, 1);
        drop(models);
    }

    #[test]
    fn model_load_keeps_request_pace() {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        let models = lock_models();
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let load_time = Duration::from_secs(10);
        let started = std::time::Instant::now().checked_sub(load_time);
        let found = Found {
            load_time,
            ..Found::default()
        };
        let mut live = LiveFaces::default();
        live.answer_found(parts, started.expect("10 s since boot"), found);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        assert_eq!(live.requests_sent, 1, "the load held the request back");
        drop(models);
    }

    /// A detection that left bodies out keeps the bodies held, and one that looked for them
    /// replaces them.
    #[test]
    fn detection_without_bodies_keeps_held_bodies() {
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            body: true,
            ..FaceParts::default()
        };
        let blob = |kind| Blob {
            kind,
            ..Blob::default()
        };
        let kinds = |live: &LiveFaces| live.faces_on(1).map(|b| b.kind).collect::<Vec<_>>();
        let busy = Duration::from_secs(3600);
        let mut live = LiveFaces::default();
        live.hold(parts, vec![blob(SegmentKind::Body)], 0, 0);
        live.answer_after(parts, vec![blob(SegmentKind::Face)], busy, false);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        assert_eq!(kinds(&live), [SegmentKind::Face, SegmentKind::Body]);
        live.answer_after(parts, vec![blob(SegmentKind::Face)], busy, true);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        assert_eq!(kinds(&live), [SegmentKind::Face]);
    }

    /// An answer that was on its way when the renders moved elsewhere never attaches.
    #[test]
    fn forget_discards_answer_in_flight() {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        let models = lock_models();
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let mut live = LiveFaces::default();
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 0, 0);
        live.forget();
        drop(models);
        while live.request_out() {
            std::thread::yield_now();
        }
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        assert!(!live.holds_faces());
    }

    /// Takes one answer per frame from frame 1 on, the faces at each answer's `x`es, and returns
    /// each frame's faces as `faces_on` gives them.
    #[cfg(target_os = "macos")]
    fn faces_by_answer(answers: &[&[f64]]) -> Vec<Vec<Blob>> {
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let face = |x| Blob {
            bounds: NormRect {
                x,
                y: 0.2,
                w: 0.2,
                h: 0.2,
            },
            kind: SegmentKind::Face,
            ..Blob::default()
        };
        let busy = Duration::from_secs(3600);
        let mut live = LiveFaces::default();
        (1..)
            .zip(answers)
            .map(|(frame, xs)| {
                live.answer_after(parts, xs.iter().copied().map(face).collect(), busy, true);
                live.exchange(AnalysedImage::Pixels(&view), parts, 1, frame, 0);
                live.faces_on(frame).collect()
            })
            .collect()
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn windows_every_second_answer() {
        let one_face: &[f64] = &[0.1];
        let faces = faces_by_answer(&[one_face; 4]);
        let waits: Vec<_> = faces.iter().map(|f| f[0].window_waits).collect();
        assert_eq!(waits, [false, true, false, true]);
    }

    /// After the held faces are dropped, the next answer makes windows.
    #[test]
    #[cfg(target_os = "macos")]
    fn forget_lets_next_answer_make_windows() {
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let parts = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let face = Blob {
            kind: SegmentKind::Face,
            ..Blob::default()
        };
        let busy = Duration::from_secs(3600);
        let mut live = LiveFaces::default();
        live.answer_after(parts, vec![face], busy, true);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 1, 0);
        live.forget();
        live.answer_after(parts, vec![face], busy, true);
        live.exchange(AnalysedImage::Pixels(&view), parts, 1, 2, 0);
        assert!(!live.faces_on(2).next().unwrap().window_waits);
    }

    /// After a change of parts, an answer for the parts before is dropped and the first one for
    /// the new parts makes windows; the one after waits.
    #[test]
    #[cfg(target_os = "macos")]
    fn parts_change_lets_next_answer_make_windows() {
        let pixels = vec![crate::pixel::Argb::<u8>::default(); 16];
        let view = View::from_pixels(&pixels, 4, 4);
        let faces = FaceParts {
            face: true,
            ..FaceParts::default()
        };
        let eyes = FaceParts {
            eyes: true,
            ..FaceParts::default()
        };
        let face = Blob {
            kind: SegmentKind::Face,
            ..Blob::default()
        };
        let busy = Duration::from_secs(3600);
        let mut live = LiveFaces::default();
        live.answer_after(faces, vec![face], busy, true);
        live.exchange(AnalysedImage::Pixels(&view), faces, 1, 1, 0);
        assert!(!live.faces_on(1).next().unwrap().window_waits);
        live.exchange(AnalysedImage::Pixels(&view), eyes, 1, 2, 0);
        live.answer_from_earlier_generation(vec![face]);
        live.exchange(AnalysedImage::Pixels(&view), eyes, 1, 3, 0);
        assert!(live.faces_on(3).next().is_none());
        let waits: Vec<_> = (4..6)
            .map(|frame| {
                live.answer_after(eyes, vec![face], busy, true);
                live.exchange(AnalysedImage::Pixels(&view), eyes, 1, frame, 0);
                live.faces_on(frame).next().unwrap().window_waits
            })
            .collect();
        assert_eq!(waits, [false, true]);
    }

    /// A face first seen on an answer whose windows wait gets its window from the next answer.
    #[test]
    #[cfg(target_os = "macos")]
    fn window_of_face_seen_between_comes_next_answer() {
        let faces = faces_by_answer(&[&[0.1], &[0.1, 0.6], &[0.1, 0.6]]);
        let windows = |frame: usize| {
            let motion = crate::motion::Segmentation {
                blobs: faces[frame].clone(),
                ..crate::motion::Segmentation::default()
            };
            crate::render::frame_tiles(&motion, Some((4, 4)), None, 1, (4, 4), false, false).len()
        };
        assert_eq!([windows(0), windows(1), windows(2)], [1, 0, 2]);
    }

    /// The boxes Overlay and the mattes draw follow every answer, windows or not.
    #[test]
    #[cfg(target_os = "macos")]
    fn faces_on_bounds_follow_every_answer() {
        let answers: [&[f64]; 4] = [&[0.1], &[0.3], &[0.5, 0.7], &[0.2]];
        let faces = faces_by_answer(&answers);
        for (shown, xs) in faces.iter().zip(answers) {
            let shown: Vec<_> = shown.iter().map(|b| b.bounds.x).collect();
            assert_eq!(shown, xs);
        }
    }

    #[test]
    fn windows_leave_before_resets_on_cut() {
        let mut live = LiveFaces::default();
        live.hold(FaceParts::default(), vec![Blob::default()], 10, 0);
        assert!(!live.windows_leave_before(16, 6));
        assert!(live.windows_leave_before(17, 6));
        live.windows_cut_on(16);
        assert!(!live.windows_leave_before(17, 6));
    }

    /// A panic while the models ran doesn't leave every later find without faces.
    #[test]
    fn panic_under_models_lock_leaves_them_usable() {
        let _gpu_lock = crate::gpu::gpu_test_lock();
        wait();
        let panicked = std::thread::spawn(|| {
            let _models = lock_models();
            panic!("as a broken runtime would");
        });
        assert!(panicked.join().is_err());
        assert!(models::lock().is_some());
        assert!(!models::MODELS.is_poisoned());
    }

    fn reading_value(readings: &[Reading], name: &str) -> Option<f32> {
        let reading = readings.iter().find(|r| r.name == name)?;
        Some(reading.value)
    }

    /// A panic while the readback was locked leaves later reads working. Not on macOS, where
    /// Vision doesn't make crops.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn poisoned_readback_still_reads() {
        use crate::face_inputs::tests::{frame_copy, noise};
        use crate::face_inputs::{FaceInputPass, FaceInputReadback};
        use segcam_face::ModelInputs;

        let _lock = crate::gpu::gpu_test_lock();
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (64, 36);
        let copy = frame_copy(device, queue, &noise(size), size);
        let pass = FaceInputPass::new(device, queue);
        let readback = std::sync::Mutex::new(FaceInputReadback::new(pass));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = readback.lock();
            panic!("a read failed");
        }));
        assert!(panicked.is_err() && readback.is_poisoned());
        let inputs = GpuModelInputs {
            size: (64, 36),
            yunet: None,
            picodet: None,
            copy: &copy.view,
            readback: &readback,
            failed_read: Default::default(),
        };
        let crop = segcam_face::mesh::Crop {
            centre: (32.0, 18.0),
            size: 30.0,
            angle: 0.0,
        };
        let mut input = vec![0.0; 3 * segcam_face::mesh::INPUT.pow(2)];
        assert!(inputs.fill_mesh(&crop, &mut input).is_some(), "no crop");
    }

    /// After a mesh crop's read fails, the detection's later crops don't read. Not on macOS,
    /// where Vision doesn't make crops.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn failed_crop_skips_later_crops() {
        use segcam_face::ModelInputs;

        use crate::face_inputs::tests::{frame_copy, noise};
        use crate::face_inputs::{FaceInputPass, FaceInputReadback};

        let _lock = crate::gpu::gpu_test_lock();
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let size = (64, 36);
        let copy = frame_copy(device, queue, &noise(size), size);
        let mut readback = FaceInputReadback::new(FaceInputPass::new(device, queue));
        readback.times_out = true;
        let readback = std::sync::Mutex::new(readback);
        let inputs = GpuModelInputs {
            size: (64, 36),
            yunet: None,
            picodet: None,
            copy: &copy.view,
            readback: &readback,
            failed_read: Default::default(),
        };
        let crop = segcam_face::mesh::Crop {
            centre: (32.0, 18.0),
            size: 30.0,
            angle: 0.0,
        };
        let mut input = vec![0.0; 3 * segcam_face::mesh::INPUT.pow(2)];
        for _ in 0..4 {
            assert!(inputs.fill_mesh(&crop, &mut input).is_none(), "a crop");
        }
        assert_eq!(lock_readback(&readback).reads, 1);
    }

    /// Face Mesh finds the same landmarks, within a pixel, in a crop made on the GPU as in
    /// the CPU's crop of the same frame.
    #[test]
    #[cfg(not(target_os = "macos"))]
    #[ignore = "needs SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
    fn gpu_crop_landmarks_match_cpu() {
        use segcam_face::runtime::{Device, OrtFaceMesh, OrtYuNet};
        use segcam_face::{Detector, FACE_MESH_MODEL, Image, Landmarker, Pixels, YUNET_MODEL};

        use crate::face_inputs::tests::{frame_copy, portrait};
        use crate::face_inputs::{FaceInputPass, FaceInputReadback};

        let (argb, (width, height)) = portrait();
        let image = Image {
            pixels: Pixels::Argb8(&argb),
            width: width as usize,
            height: height as usize,
            stride: width as usize,
        };
        let mut yunet = OrtYuNet::new(YUNET_MODEL, Device::Cpu).expect("YuNet loads");
        let face = yunet.detect(&image).first().copied().expect("a face");
        let mut mesh = OrtFaceMesh::new(FACE_MESH_MODEL, Device::Cpu).expect("the mesh loads");
        let cpu = mesh
            .landmarks(&image, &face)
            .expect("landmarks from the CPU crop");

        let _lock = crate::gpu::gpu_test_lock();
        let context = crate::gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let copy = frame_copy(device, queue, &argb, (width, height));
        let pass = FaceInputPass::new(device, queue);
        let readback = std::sync::Mutex::new(FaceInputReadback::new(pass));
        let inputs = GpuModelInputs {
            size: (width as usize, height as usize),
            yunet: None,
            picodet: None,
            copy: &copy.view,
            readback: &readback,
            failed_read: Default::default(),
        };
        let gpu = mesh
            .landmarks(&inputs, &face)
            .expect("landmarks from the GPU crop");
        let pixels = |(x, y): (f64, f64)| (x * f64::from(width), y * f64::from(height));
        let farthest = cpu
            .iter()
            .zip(&gpu)
            .map(|(&a, &b)| {
                let (a, b) = (pixels(a), pixels(b));
                (a.0 - b.0).abs().max((a.1 - b.1).abs())
            })
            .fold(0.0, f64::max);
        assert!(farthest <= 1.0, "a landmark moved {farthest} pixels");
    }

    fn face_blob() -> Blob {
        Blob {
            bounds: NormRect {
                x: 0.25,
                y: 0.5,
                w: 0.5,
                h: 0.25,
            },
            kind: SegmentKind::Face,
            ..Blob::default()
        }
    }

    #[test]
    fn no_face_reads_zero() {
        let motion = Blob::default();
        assert_eq!(readings(true, &[motion]), [Reading::new("face", 0.0)]);
    }

    #[test]
    fn failed_models_give_no_readings() {
        assert_eq!(readings(false, &[Blob::default()]), []);
    }

    #[test]
    fn readings_use_detected_box() {
        let found = Blob {
            detected_bounds: Some(NormRect {
                x: 0.0,
                y: 0.25,
                w: 0.25,
                h: 0.5,
            }),
            ..face_blob()
        };
        let r = readings(true, &[found]);
        assert_eq!(reading_value(&r, "facex"), Some(0.125));
        assert_eq!(reading_value(&r, "facey"), Some(0.5));
        assert_eq!(reading_value(&r, "facesize"), Some(0.25));
    }

    #[test]
    fn yunet_landmarks_fill_all_variables() {
        let found = Blob {
            landmarks: Some([
                (0.75, 0.5),
                (0.25, 0.5),
                (0.5, 0.625),
                (0.25, 0.75),
                (0.75, 0.875),
            ]),
            ..face_blob()
        };
        let r = readings(true, &[Blob::default(), found]);
        assert_eq!(r.len(), 12);
        assert_eq!(reading_value(&r, "face"), Some(1.0));
        assert_eq!(reading_value(&r, "facex"), Some(0.5));
        assert_eq!(reading_value(&r, "facey"), Some(0.625));
        assert_eq!(reading_value(&r, "facesize"), Some(0.5));
        assert_eq!(
            reading_value(&r, "eyelx"),
            Some(0.25),
            "the eye left on screen"
        );
        assert_eq!(reading_value(&r, "eyerx"), Some(0.75));
        assert_eq!(reading_value(&r, "nosey"), Some(0.625));
        assert_eq!(reading_value(&r, "mouthx"), Some(0.5));
        assert_eq!(reading_value(&r, "mouthy"), Some(0.8125));
    }

    #[test]
    fn parts_replace_missing_landmarks() {
        let part = |kind, x| Blob {
            bounds: NormRect {
                x,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            },
            kind,
            ..Blob::default()
        };
        let r = readings(
            true,
            &[
                face_blob(),
                part(SegmentKind::Mouth, 0.25),
                face_blob(),
                part(SegmentKind::Mouth, 0.5),
            ],
        );
        assert_eq!(reading_value(&r, "mouthx"), Some(0.5));
        assert_eq!(reading_value(&r, "nosex"), None);
    }
}
