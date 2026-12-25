//! The face models of a page, which every instance on it shares. They download on the first
//! render that wants faces, or when the page calls [`start`]. A browser that can't run them says so in its console, and
//! segcam goes on without faces.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use segcam_face::web::{WebError, WebInputs, WebSegmenter};
use web_time::Instant;

use crate::analysed_frame::FrameCopy;
use crate::face_inputs::{FaceInputReadback, ModelInput, read_in_page};
use crate::faces::{Found, INPUT_TIMEOUT, blobs, wanted_parts};
use crate::render::FaceParts;

/// Models that stop after running this long are loaded again. Ones that stop sooner would
/// only stop again.
const RELOAD_AFTER: Duration = Duration::from_secs(60);

enum State {
    Unloaded,
    Loading,
    Loaded(Rc<WebSegmenter>, Instant),
    Failed,
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State::Unloaded) };
    static HELD: Cell<bool> = const { Cell::new(false) };
    /// Whether PicoDet's load was started. It stays set after one that failed.
    static BODIES_STARTED: Cell<bool> = const { Cell::new(false) };
    static BODIES_FAILED: Cell<bool> = const { Cell::new(false) };
}

/// While `held`, no load starts, and segcam draws without faces. A page holds the download
/// while it would be in the way.
pub fn hold_load(held: bool) {
    HELD.set(held);
}

/// Starts loading YuNet and Face Mesh, once, unless [`hold_load`] holds it.
pub fn start() {
    let unloaded = STATE.with_borrow(|state| matches!(state, State::Unloaded));
    if unloaded && !HELD.get() {
        STATE.set(State::Loading);
        wasm_bindgen_futures::spawn_local(async {
            let started = Instant::now();
            let loaded = WebSegmenter::load().await;
            STATE.set(match loaded {
                Ok(models) => {
                    let ms = started.elapsed().as_millis();
                    let message = format!("segcam Motion: face models ready in {ms} ms");
                    web_sys::console::info_1(&message.into());
                    State::Loaded(Rc::new(models), Instant::now())
                }
                Err(error) => {
                    warn("no faces in this browser", &error);
                    State::Failed
                }
            });
        });
    }
}

/// Whether the models have loaded, or failed to.
pub fn ready() -> bool {
    start();
    STATE.with_borrow(|state| matches!(state, State::Loaded(..) | State::Failed))
}

/// Where the models run, once they have loaded.
pub fn runs_on() -> Option<&'static str> {
    models().map(|_| "CPU")
}

/// What a report shows in place of [`runs_on`] once the models have failed.
pub(crate) fn failure() -> Option<&'static str> {
    STATE.with_borrow(|state| matches!(state, State::Failed).then_some("unavailable"))
}

pub(crate) fn models() -> Option<Rc<WebSegmenter>> {
    STATE.with_borrow(|state| match state {
        State::Loaded(models, _) => Some(Rc::clone(models)),
        _ => None,
    })
}

/// Whether PicoDet is still on its way. The first call starts its load.
pub(crate) fn loading_bodies(models: &Rc<WebSegmenter>) -> bool {
    if !BODIES_STARTED.replace(true) {
        let loading = Rc::clone(models);
        wasm_bindgen_futures::spawn_local(async move {
            let Err(error) = loading.load_bodies().await else {
                return;
            };
            // Models that stopped meanwhile load again with their own PicoDet.
            if self::models().is_some_and(|current| Rc::ptr_eq(&current, &loading)) {
                warn("no bodies in this browser", &error);
                BODIES_FAILED.set(true);
            }
        });
    }
    !models.finds_bodies() && !BODIES_FAILED.get()
}

/// The `parts` in `copy`, an analysed frame's copy, or `None` when its pixels couldn't be
/// read, so the faces held stay.
pub(crate) async fn find(
    models: &WebSegmenter,
    copy: &FrameCopy,
    readback: Arc<Mutex<FaceInputReadback>>,
    parts: FaceParts,
    cells: usize,
) -> Option<Found> {
    let frame = PageInputs { copy, readback };
    match models.find(&frame, wanted_parts(parts)).await {
        Ok(found) => found.map(|found| Found {
            blobs: blobs(&found.segments, cells),
            body_time: found.body_time,
        }),
        Err(error) => {
            stopped(&error);
            Some(Found::default())
        }
    }
}

/// Lets go of models that stopped, once for all the requests that were out.
fn stopped(error: &WebError) {
    STATE.with_borrow_mut(|state| {
        let State::Loaded(_, since) = state else {
            return;
        };
        warn("the face models stopped", error);
        *state = if since.elapsed() >= RELOAD_AFTER {
            BODIES_STARTED.set(false);
            State::Unloaded
        } else {
            State::Failed
        };
    });
}

fn warn(what: &str, error: &WebError) {
    web_sys::console::warn_1(&format!("segcam Motion: {what}: {error}").into());
}

struct PageInputs<'a> {
    copy: &'a FrameCopy,
    readback: Arc<Mutex<FaceInputReadback>>,
}

impl PageInputs<'_> {
    async fn read(&self, inputs: &[ModelInput<'_>]) -> Option<Vec<u8>> {
        let (view, size) = (&self.copy.view, self.copy.size());
        read_in_page(&self.readback, view, size, inputs, INPUT_TIMEOUT)
            .await
            .ok()
    }
}

impl WebInputs for PageInputs<'_> {
    fn frame_size(&self) -> (usize, usize) {
        let (width, height) = self.copy.size();
        (width as usize, height as usize)
    }

    async fn detector_bytes(&self, faces: bool, bodies: bool) -> Option<Vec<u8>> {
        let yunet = faces.then_some(ModelInput::YuNet);
        let picodet = bodies.then_some(ModelInput::PicoDet);
        let inputs: Vec<_> = yunet.into_iter().chain(picodet).collect();
        self.read(&inputs).await
    }

    async fn mesh_bytes(&self, crop: &segcam_face::mesh::Crop) -> Option<Vec<u8>> {
        self.read(&[ModelInput::Mesh(crop)]).await
    }
}
