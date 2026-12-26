//! The models in a browser, on ONNX Runtime Web. They run in a Web Worker (`web/worker.js`),
//! so a detection never blocks the page. The worker, the runtime and the models are files
//! beside the page, which download when a [`WebSegmenter`] loads.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;
use std::time::Duration;

use js_sys::{Array, Float32Array, Function, Object, Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{ErrorEvent, MessageEvent, Window, Worker, WorkerOptions, WorkerType};
use web_time::Instant;

use crate::{Body, Face, Kind, Parts, Segment, mesh, picodet, push_face, yunet};

/// The worker's script, relative to the page.
const WORKER_SCRIPT: &str = "segcam-face/worker.js";

/// How long a load may go without a byte arriving, or take to set up its model.
const LOAD_TIMEOUT: Duration = Duration::from_secs(60);
/// How long the worker may take over one run of a model.
const RUN_TIMEOUT: Duration = Duration::from_secs(20);

/// Why the models don't run, in the browser's words.
#[derive(Debug)]
pub enum WebError {
    /// A file didn't arrive. Another load may get it.
    Download(String),
    /// The worker took too long over a run.
    Silent,
    /// This browser can't run them.
    Unusable(String),
}

impl fmt::Display for WebError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Download(message) | Self::Unusable(message) => f.write_str(message),
            Self::Silent => f.write_str("the face worker stopped answering"),
        }
    }
}

impl std::error::Error for WebError {}

impl From<JsValue> for WebError {
    fn from(error: JsValue) -> Self {
        let message = Reflect::get(&error, &"message".into()).ok();
        let text = error.as_string().or_else(|| message?.as_string());
        Self::Unusable(text.unwrap_or_else(|| format!("{error:?}")))
    }
}

fn window() -> Result<Window, WebError> {
    web_sys::window().ok_or_else(|| WebError::Unusable("no window".into()))
}

fn property(of: &JsValue, name: &str) -> JsValue {
    Reflect::get(of, &name.into()).unwrap_or_default()
}

/// The error in the worker's `{ error, download }`, or in the event of a worker that broke.
fn failure(of: &JsValue) -> WebError {
    if let Some(error) = property(of, "error").as_string() {
        return match property(of, "download").is_truthy() {
            true => WebError::Download(error),
            false => WebError::Unusable(error),
        };
    }
    // A script that didn't arrive gives an event without a message.
    match property(of, "message").as_string() {
        Some(message) if !message.is_empty() => WebError::Unusable(message),
        _ => WebError::Download("the face worker didn't start".into()),
    }
}

/// A promise that resolves with `undefined` after `time`, and its timer's handle.
fn timer(window: &Window, time: Duration) -> Result<(Promise, i32), WebError> {
    let ms = i32::try_from(time.as_millis()).unwrap_or(i32::MAX);
    let mut handle = Ok(0);
    let promise = Promise::new(&mut |resolve, _| {
        handle = window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
    });
    Ok((promise, handle?))
}

/// Lets the page run for `time`.
pub async fn sleep(time: Duration) -> Result<(), WebError> {
    JsFuture::from(timer(&window()?, time)?.0).await?;
    Ok(())
}

/// Where the models read their inputs from, as [`crate::ModelInputs`], for a page: it can't
/// block on the GPU, so it awaits the bytes. They are in the order the models'
/// `fill_input_from_bytes` take. `None` means that a read failed.
pub trait WebInputs {
    /// The frame's width and height in pixels.
    fn frame_size(&self) -> (usize, usize);

    /// YuNet's bytes if `faces`, then PicoDet's if `bodies`.
    fn detector_bytes(&self, faces: bool, bodies: bool) -> impl Future<Output = Option<Vec<u8>>>;

    fn mesh_bytes(&self, crop: &mesh::Crop) -> impl Future<Output = Option<Vec<u8>>>;
}

/// What one detection found.
#[derive(Default)]
pub struct WebSegments {
    pub segments: Vec<Segment>,
    /// How long PicoDet ran, or `None` if it didn't.
    pub body_time: Option<Duration>,
}

/// A model's file beside the worker, its input's shape, and how a byte of each of the input's
/// planes becomes a float: `byte * gain + offset`.
struct Model {
    file: &'static str,
    dims: [usize; 4],
    scaling: &'static [(f32, f32)],
}

const YUNET: Model = Model {
    file: "yunet",
    dims: [1, 3, yunet::INPUT, yunet::INPUT],
    scaling: &[(1.0, 0.0)],
};
const FACE_MESH: Model = Model {
    file: "face_mesh",
    dims: [1, mesh::INPUT, mesh::INPUT, 3],
    scaling: &[(1.0 / 255.0, 0.0)],
};
const PICODET: Model = Model {
    file: "picodet",
    dims: [1, 3, picodet::INPUT, picodet::INPUT],
    scaling: &picodet::BYTE_SCALING,
};

/// A run's outputs by name, in the model's order, and how long it took.
struct Outputs {
    maps: Vec<(String, Vec<f32>)>,
    time: Duration,
}

/// A request the worker hasn't answered.
struct Call {
    /// Takes the worker's message, or an `ErrorEvent` when the worker broke.
    resolve: Function,
    /// When it was posted, or last reported progress.
    heard: Instant,
}

/// The requests a worker hasn't answered, by their ID.
type Calls = Rc<RefCell<HashMap<u32, Call>>>;

/// A worker that answers each posted `{ id, ... }` with `{ id, answer }` or
/// `{ id, error, download }`, after any number of `{ id, progress }`.
struct FaceWorker {
    worker: Worker,
    calls: Calls,
    last_id: Cell<u32>,
    _on_message: Closure<dyn FnMut(MessageEvent)>,
    _on_error: Closure<dyn FnMut(ErrorEvent)>,
}

impl FaceWorker {
    fn start() -> Result<Self, WebError> {
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        let worker = Worker::new_with_options(WORKER_SCRIPT, &options)?;
        let calls = Calls::default();
        let waiting = Rc::clone(&calls);
        let on_message = Closure::<dyn FnMut(_)>::new(move |event: MessageEvent| {
            let data = event.data();
            let id = property(&data, "id").as_f64().unwrap_or_default() as u32;
            if !property(&data, "progress").is_undefined() {
                if let Some(call) = waiting.borrow_mut().get_mut(&id) {
                    call.heard = Instant::now();
                }
                return;
            }
            let answered = waiting.borrow_mut().remove(&id);
            if let Some(call) = answered {
                let _ = call.resolve.call1(&JsValue::NULL, &data);
            }
        });
        let waiting = Rc::clone(&calls);
        let on_error = Closure::<dyn FnMut(_)>::new(move |event: ErrorEvent| {
            event.prevent_default();
            for (_, call) in waiting.take() {
                let _ = call.resolve.call1(&JsValue::NULL, &event);
            }
        });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        Ok(Self {
            worker,
            calls,
            last_id: Cell::new(0),
            _on_message: on_message,
            _on_error: on_error,
        })
    }

    /// Posts `request`, moving the buffers in `transfer` to the worker, and returns its answer.
    /// It fails when the worker is silent for `timeout`.
    async fn call<const N: usize>(
        &self,
        request: [(&str, JsValue); N],
        transfer: &Array,
        timeout: Duration,
    ) -> Result<JsValue, WebError> {
        let id = self.last_id.get().wrapping_add(1);
        self.last_id.set(id);
        let message = Object::new();
        for (name, value) in request.into_iter().chain([("id", id.into())]) {
            Reflect::set(&message, &name.into(), &value)?;
        }
        let answer = Promise::new(&mut |resolve, _| {
            let heard = Instant::now();
            self.calls.borrow_mut().insert(id, Call { resolve, heard });
        });
        let window = window()?;
        self.worker.post_message_with_transfer(&message, transfer)?;
        let mut wait = timeout;
        let answer = loop {
            let (expiry, handle) = timer(&window, wait)?;
            let first = JsFuture::from(Promise::race(&Array::of2(&answer, &expiry))).await;
            window.clear_timeout_with_handle(handle);
            let mut calls = self.calls.borrow_mut();
            let Some(call) = calls.get(&id) else {
                break first?;
            };
            wait = timeout.saturating_sub(call.heard.elapsed());
            if wait.is_zero() {
                calls.remove(&id);
                return Err(WebError::Silent);
            }
        };
        let result = property(&answer, "answer");
        if result.is_undefined() {
            return Err(failure(&answer));
        }
        Ok(result)
    }

    async fn load(&self, model: &Model) -> Result<(), WebError> {
        let request = [("load", model.file.into())];
        let loaded = self.call(request, &Array::new(), LOAD_TIMEOUT).await;
        loaded.map_err(|error| match error {
            WebError::Silent => WebError::Download(format!("{} stopped arriving", model.file)),
            error => error,
        })?;
        // The first run is slower than the rest.
        let bytes = vec![0; model.dims.iter().product()];
        self.run(model, &bytes).await?;
        Ok(())
    }

    async fn run(&self, model: &Model, bytes: &[u8]) -> Result<Outputs, WebError> {
        let bytes = Uint8Array::from(bytes);
        let numbers = |numbers: &mut dyn Iterator<Item = f64>| -> JsValue {
            numbers.map(JsValue::from_f64).collect::<Array>().into()
        };
        let scaling = model.scaling.iter();
        let request = [
            ("run", model.file.into()),
            ("dims", numbers(&mut model.dims.iter().map(|&d| d as f64))),
            (
                "gain",
                numbers(&mut scaling.clone().map(|s| f64::from(s.0))),
            ),
            ("offset", numbers(&mut scaling.map(|s| f64::from(s.1)))),
            ("bytes", bytes.clone().into()),
        ];
        let transfer = Array::of1(&bytes.buffer());
        let answer = self.call(request, &transfer, RUN_TIMEOUT).await?;
        let property = |name: &str| Reflect::get(&answer, &name.into());
        let names = property("names")?.dyn_into::<Array>()?;
        let outputs = property("outputs")?.dyn_into::<Array>()?;
        let mut maps = Vec::new();
        for (name, output) in names.iter().zip(outputs.iter()) {
            let output = output.dyn_into::<Float32Array>()?;
            maps.push((name.as_string().unwrap_or_default(), output.to_vec()));
        }
        let ms = property("ms")?.as_f64().unwrap_or_default();
        Ok(Outputs {
            maps,
            time: Duration::from_secs_f64(ms.max(0.0) / 1000.0),
        })
    }
}

impl Drop for FaceWorker {
    fn drop(&mut self) {
        self.worker.set_onmessage(None);
        self.worker.set_onerror(None);
        self.worker.terminate();
    }
}

/// The models in their worker. After any method's error the worker can't be relied on: drop
/// the segmenter.
pub struct WebSegmenter {
    worker: FaceWorker,
    bodies_loaded: Cell<bool>,
}

impl WebSegmenter {
    /// Starts the worker and loads YuNet and Face Mesh.
    pub async fn load() -> Result<Self, WebError> {
        let worker = FaceWorker::start()?;
        worker.load(&YUNET).await?;
        worker.load(&FACE_MESH).await?;
        Ok(Self {
            worker,
            bodies_loaded: Cell::new(false),
        })
    }

    /// Loads PicoDet. [`Self::find`] leaves bodies out until then.
    pub async fn load_bodies(&self) -> Result<(), WebError> {
        self.worker.load(&PICODET).await?;
        self.bodies_loaded.set(true);
        Ok(())
    }

    pub fn finds_bodies(&self) -> bool {
        self.bodies_loaded.get()
    }

    /// The `parts` in `frame`, in the order [`crate::FaceSegmenter::find`] gives them, or
    /// `None` when an input couldn't be read.
    pub async fn find(
        &self,
        frame: &impl WebInputs,
        parts: Parts,
    ) -> Result<Option<WebSegments>, WebError> {
        let find_faces = parts.face || parts.eyes || parts.mouth;
        let find_bodies = parts.body && self.finds_bodies();
        if !find_faces && !find_bodies {
            return Ok(Some(WebSegments::default()));
        }
        let Some(bytes) = frame.detector_bytes(find_faces, find_bodies).await else {
            return Ok(None);
        };
        let yunet_len = if find_faces {
            YUNET.dims.iter().product()
        } else {
            0
        };
        let (yunet_bytes, picodet_bytes) = bytes.split_at(yunet_len);
        let size = frame.frame_size();
        let mut segments = Vec::new();
        if find_faces {
            for face in &self.faces(yunet_bytes, size).await? {
                let mut outline = None;
                if parts.eyes || parts.mouth {
                    let crop = mesh::crop(size, face);
                    let Some(bytes) = frame.mesh_bytes(&crop).await else {
                        return Ok(None);
                    };
                    outline = self.landmarks(&bytes, &crop, size).await?;
                }
                push_face(&mut segments, size, face, parts, outline.as_deref());
            }
        }
        let mut body_time = None;
        if find_bodies {
            let (bodies, time) = self.bodies(picodet_bytes).await?;
            segments.extend(bodies.iter().map(|b| Segment::new(Kind::Body, b.rect)));
            body_time = Some(time);
        }
        Ok(Some(WebSegments {
            segments,
            body_time,
        }))
    }

    async fn faces(&self, bytes: &[u8], size: (usize, usize)) -> Result<Vec<Face>, WebError> {
        let outputs = self.worker.run(&YUNET, bytes).await?;
        let mut maps: [&[f32]; 12] = [&[]; 12];
        for (map, name) in maps.iter_mut().zip(yunet::OUTPUTS) {
            let output = outputs.maps.iter().find(|(output, _)| output == name);
            let missing = || WebError::Unusable(format!("YuNet has no output {name}"));
            *map = &output.ok_or_else(missing)?.1;
        }
        let scale = yunet::scale(size.0, size.1);
        Ok(yunet::faces(
            &maps,
            size,
            scale,
            yunet::SEGMENTER_SCORE,
            yunet::NMS_THRESHOLD,
            yunet::MAX_FACES,
        ))
    }

    async fn landmarks(
        &self,
        bytes: &[u8],
        crop: &mesh::Crop,
        size: (usize, usize),
    ) -> Result<Option<Vec<(f64, f64)>>, WebError> {
        let outputs = self.worker.run(&FACE_MESH, bytes).await?;
        let [(_, points), (_, presence), ..] = outputs.maps.as_slice() else {
            return Err(WebError::Unusable("Face Mesh has too few outputs".into()));
        };
        let presence = presence.first().copied().unwrap_or(f32::MIN);
        Ok(mesh::landmarks_from(points, presence, crop, size))
    }

    async fn bodies(&self, bytes: &[u8]) -> Result<(Vec<Body>, Duration), WebError> {
        let outputs = self.worker.run(&PICODET, bytes).await?;
        let maps: Vec<&[f32]> = outputs.maps.iter().map(|(_, map)| map.as_slice()).collect();
        let Some(maps) = maps.first_chunk::<8>() else {
            return Err(WebError::Unusable("PicoDet has too few outputs".into()));
        };
        let bodies = picodet::bodies(
            maps,
            picodet::SCORE_THRESHOLD,
            picodet::NMS_THRESHOLD,
            picodet::MAX_AREA,
        );
        Ok((bodies, outputs.time))
    }
}
