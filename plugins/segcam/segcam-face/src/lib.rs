//! Face, eye, mouth and body detection for segcam's effects. Callers pass in [`Image`]s and get
//! [`Segment`]s back.
//!
//! On macOS they come from Apple's Vision, as in segcam 1.1. Other platforms get YuNet faces,
//! Face Mesh V2 eyes and mouths (or YuNet's landmarks without it) and PicoDet-S bodies, on ONNX
//! Runtime ([`runtime`], with the `onnx` feature). [`Segmenter::best`] picks the right one.

#[cfg(all(windows, feature = "onnx"))]
pub mod directml;
pub mod mesh;
pub mod picodet;
#[cfg(feature = "onnx")]
pub mod runtime;
#[cfg(target_os = "macos")]
pub mod vision;
#[cfg(target_arch = "wasm32")]
pub mod web;
pub mod yunet;

use std::time::{Duration, Instant};

pub use picodet::Body;
pub use yunet::Face;

/// Every caller that makes or drops a D3D12 device takes this lock. This crate takes the
/// lock around each DirectML session. Do not hold it while calling into this crate: it is
/// not reentrant.
#[cfg(not(target_arch = "wasm32"))]
pub use vfx_core::d3d12_device_lock;

/// Forgets the device the ONNX Runtime models were picked for, as
/// [`runtime::forget_cpu_pick`] does, and returns whether it did. A build without ONNX
/// Runtime has no pick, so it returns false.
pub fn forget_cpu_pick() -> bool {
    #[cfg(feature = "onnx")]
    return runtime::forget_cpu_pick();
    #[cfg(not(feature = "onnx"))]
    false
}

/// Cancels a model load under way, as [`runtime::cancel_load`] does. A build without ONNX Runtime
/// has none.
pub fn cancel_load() {
    #[cfg(feature = "onnx")]
    runtime::cancel_load();
}

/// The bundled YuNet model, `face_detection_yunet_2023mar.onnx`.
#[cfg(feature = "onnx")]
pub const YUNET_MODEL: &[u8] = include_bytes!("../models/yunet.onnx");

/// The bundled MediaPipe Face Mesh V2 landmark model, converted to ONNX.
#[cfg(feature = "onnx")]
pub const FACE_MESH_MODEL: &[u8] = include_bytes!("../models/face_mesh.onnx");

/// The bundled PicoDet-S 416 person detector, `picodet_s_416_coco_lcnet.onnx`.
#[cfg(feature = "onnx")]
pub const PICODET_MODEL: &[u8] = include_bytes!("../models/picodet.onnx");

/// Four-channel pixels, top row first.
#[derive(Clone, Copy, Debug)]
pub enum Pixels<'a> {
    Rgba8(&'a [u8]),
    Bgra8(&'a [u8]),
    Argb8(&'a [u8]),
    /// ARGB at After Effects' 16 bits, where white is 32768.
    Argb16(&'a [u16]),
    /// ARGB from 0 to 1.
    ArgbF32(&'a [f32]),
    /// RGBA from 0 to 1.
    RgbaF32(&'a [f32]),
}

#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub pixels: Pixels<'a>,
    pub width: usize,
    pub height: usize,
    /// Pixels from the start of one row to the next.
    pub stride: usize,
}

impl Image<'_> {
    /// Whether the size is non-zero and the pixels cover it.
    pub fn is_usable(&self) -> bool {
        let channels = match self.pixels {
            Pixels::Rgba8(data) | Pixels::Bgra8(data) | Pixels::Argb8(data) => data.len(),
            Pixels::Argb16(data) => data.len(),
            Pixels::ArgbF32(data) | Pixels::RgbaF32(data) => data.len(),
        };
        self.width > 0
            && self.height > 0
            && self.stride >= self.width
            && channels >= ((self.height - 1) * self.stride + self.width) * 4
    }

    /// Red, green and blue from 0 to 255 at a pixel inside a usable image.
    #[inline]
    pub fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        // The models were fitted to 8-bit input: deep ARGB rounds to its 8-bit value.
        let byte = |unit: f32| (unit.clamp(0.0, 1.0) * 255.0 + 0.5).floor();
        let i = (y * self.stride + x) * 4;
        match self.pixels {
            Pixels::Rgba8(d) => [d[i], d[i + 1], d[i + 2]].map(f32::from),
            Pixels::Bgra8(d) => [d[i + 2], d[i + 1], d[i]].map(f32::from),
            Pixels::Argb8(d) => [d[i + 1], d[i + 2], d[i + 3]].map(f32::from),
            Pixels::Argb16(d) => {
                [d[i + 1], d[i + 2], d[i + 3]].map(|v| byte(f32::from(v) / 32768.0))
            }
            Pixels::ArgbF32(d) => [d[i + 1], d[i + 2], d[i + 3]].map(byte),
            Pixels::RgbaF32(d) => [d[i], d[i + 1], d[i + 2]].map(|v| v.clamp(0.0, 1.0) * 255.0),
        }
    }
}

/// Where the models read their inputs from: a frame's pixels, or inputs made from the frame
/// elsewhere, such as on a GPU. YuNet's and PicoDet's fills give exactly the values
/// [`Image`]'s give. A mesh crop may take a neighbouring pixel where a sample point lies
/// within a rounding step of a pixel edge. A fill returns `None` when it can't make the
/// input, for an unusable frame or inputs that never arrived; the model then finds nothing.
pub trait ModelInputs: Sync {
    /// The frame's width and height in pixels.
    fn frame_size(&self) -> (usize, usize);

    /// Fills YuNet's input as [`yunet::fill_input`] does and returns the scale it used.
    fn fill_yunet(&self, input: &mut [f32]) -> Option<f64>;

    /// Fills PicoDet's input as [`picodet::fill_input`] does.
    fn fill_picodet(&self, input: &mut [f32]) -> Option<()>;

    /// Fills the mesh's input with `crop` as [`mesh::fill_input`] does.
    fn fill_mesh(&self, crop: &mesh::Crop, input: &mut [f32]) -> Option<()>;

    /// The frame as pixels, `None` for a GPU frame.
    fn image(&self) -> Option<&Image<'_>> {
        None
    }
}

impl ModelInputs for Image<'_> {
    fn frame_size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn fill_yunet(&self, input: &mut [f32]) -> Option<f64> {
        yunet::fill_input(self, input)
    }

    fn fill_picodet(&self, input: &mut [f32]) -> Option<()> {
        picodet::fill_input(self, input)
    }

    fn fill_mesh(&self, crop: &mesh::Crop, input: &mut [f32]) -> Option<()> {
        mesh::fill_input(self, crop, input)
    }

    fn image(&self) -> Option<&Image<'_>> {
        Some(self)
    }
}

/// A rectangle normalized to the frame: origin top-left, y down.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    fn iou(&self, other: &Rect) -> f64 {
        let w = (self.x + self.w).min(other.x + other.w) - self.x.max(other.x);
        let h = (self.y + self.h).min(other.y + other.h) - self.y.max(other.y);
        if w <= 0.0 || h <= 0.0 {
            return 0.0;
        }
        let overlap = w * h;
        overlap / (self.w * self.h + other.w * other.h - overlap)
    }

    /// The smallest rectangle holding `points`.
    fn bounding(points: impl IntoIterator<Item = (f64, f64)>) -> Rect {
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (x, y) in points {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }

    fn clamped(self) -> Rect {
        let (x0, y0) = (self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0));
        let (x1, y1) = (
            (self.x + self.w).clamp(0.0, 1.0),
            (self.y + self.h).clamp(0.0, 1.0),
        );
        Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }
}

/// What a segment is. Eyes are named by the side of the image they are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Face,
    EyeLeft,
    EyeRight,
    Mouth,
    Body,
}

/// A found face, face part or body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub kind: Kind,
    pub rect: Rect,
    /// On a face, the box the model found, before it was sized to match segcam 1.1.
    pub detected: Option<Rect>,
    /// On a face, YuNet's five points (see [`Face::landmarks`]). Vision gives none.
    pub landmarks: Option<[(f64, f64); 5]>,
}

/// Which segments to find.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parts {
    pub face: bool,
    pub eyes: bool,
    pub mouth: bool,
    pub body: bool,
}

/// Vision on macOS, or the models on ONNX Runtime.
pub enum Segmenter {
    #[cfg(target_os = "macos")]
    Vision(vision::VisionSegmenter),
    /// The models and the device they run on.
    #[cfg(feature = "onnx")]
    Ort(Box<runtime::OrtSegmenter>, runtime::Device),
}

impl Segmenter {
    /// Vision on macOS, or the models on the fastest device, or `None` if neither loads (or,
    /// without the `onnx` feature, outside macOS).
    pub fn best() -> Option<Self> {
        #[cfg(target_os = "macos")]
        if vision::VisionSegmenter::available() {
            return Some(Self::Vision(vision::VisionSegmenter::default()));
        }
        #[cfg(feature = "onnx")]
        return runtime::fastest(true, true)
            .map(|(segmenter, device)| Self::Ort(Box::new(segmenter), device));
        #[cfg(not(feature = "onnx"))]
        None
    }

    /// Where the models run, for a log line: Vision, or the ONNX Runtime device.
    pub fn runs_on(&self) -> String {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(_) => "Vision".to_owned(),
            #[cfg(feature = "onnx")]
            Self::Ort(_, device) => device.to_string(),
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => unreachable!("without a backend, best() makes no segmenter"),
        }
    }

    /// Which of the optional models loaded: the mesh, for eyes and mouths, and bodies. A load during
    /// a reset can get the detector and miss these, which a later load puts right.
    pub fn optional_models(&self) -> (bool, bool) {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(_) => (true, true),
            #[cfg(feature = "onnx")]
            Self::Ort(segmenter, _) => (segmenter.mesh.is_some(), segmenter.bodies.is_some()),
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => (false, false),
        }
    }

    /// Whether the models' runs keep failing, as they do once a driver reset takes their device.
    pub fn failing(&self) -> bool {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(_) => false,
            #[cfg(feature = "onnx")]
            Self::Ort(segmenter, _) => {
                segmenter.detector.failing()
                    || segmenter.bodies.as_ref().is_some_and(BodyDetector::failing)
            }
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => false,
        }
    }

    /// Whether a model's run failed in the last [`Segmenter::find`], which can then lack
    /// segments. Vision doesn't report a failed request.
    pub fn failed(&self) -> bool {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(_) => false,
            #[cfg(feature = "onnx")]
            Self::Ort(segmenter, _) => segmenter.failed,
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => false,
        }
    }

    /// How long finding bodies took in the last [`Segmenter::find`] that looked for them. The body
    /// detector runs beside the faces. None before the first such find, and from Vision, which
    /// finds everything in one request.
    pub fn body_time(&self) -> Option<Duration> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(_) => None,
            #[cfg(feature = "onnx")]
            Self::Ort(segmenter, _) => segmenter.body_time,
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => None,
        }
    }

    /// The `parts` in `frame`: each face and then its parts, then the bodies. Vision reads
    /// whole frames, so it finds nothing in a frame without [`ModelInputs::image`].
    pub fn find(&mut self, frame: &dyn ModelInputs, parts: Parts) -> &[Segment] {
        match self {
            #[cfg(target_os = "macos")]
            Self::Vision(segmenter) => match frame.image() {
                Some(image) => segmenter.find(image, parts),
                None => &[],
            },
            #[cfg(feature = "onnx")]
            Self::Ort(segmenter, _) => segmenter.find(frame, parts),
            #[cfg(not(any(target_os = "macos", feature = "onnx")))]
            _ => unreachable!(
                "without a backend, best() makes no segmenter: {:?} {parts:?}",
                frame.frame_size()
            ),
        }
    }
}

/// Finds faces in a frame, best first.
pub trait Detector {
    fn detect(&mut self, frame: &dyn ModelInputs) -> Vec<Face>;

    /// Whether the model's run failed in the last [`Detector::detect`].
    fn failed(&self) -> bool {
        false
    }

    /// Whether its last few runs all failed.
    fn failing(&self) -> bool {
        false
    }
}

/// Face landmarks normalized to the frame, indexed as MediaPipe Face Mesh's.
pub trait Landmarker {
    fn landmarks(&mut self, frame: &dyn ModelInputs, face: &Face) -> Option<Vec<(f64, f64)>>;

    /// Whether the model's run failed in the last [`Landmarker::landmarks`].
    fn failed(&self) -> bool {
        false
    }
}

/// Finds people in a frame, best first.
pub trait BodyDetector: Send {
    fn detect(&mut self, frame: &dyn ModelInputs) -> Vec<Body>;

    /// Whether the model's run failed in the last [`BodyDetector::detect`].
    fn failed(&self) -> bool {
        false
    }

    /// Whether its last few runs all failed.
    fn failing(&self) -> bool {
        false
    }
}

/// Turns detections into segments, sized to match segcam 1.1.
pub struct FaceSegmenter<D, M, B> {
    pub detector: D,
    pub mesh: Option<M>,
    pub bodies: Option<B>,
    segments: Vec<Segment>,
    /// How long the body detector took in the last find that ran it.
    pub body_time: Option<Duration>,
    /// Whether a model's run failed in the last find, which can then lack segments.
    pub failed: bool,
}

/// Face boxes are square, as tall as YuNet's box and moved down by this fraction of its height.
const FACE_OFFSET_Y: f64 = 0.09;
/// The smallest eye or mouth box, as a fraction of the frame.
const MIN_PART: f64 = 0.02;

// Eye and mouth sizes relative to the face when there is no mesh, fitted to segcam 1.1.
const EYE_WIDTH: f64 = 0.26;
const EYE_HEIGHT: f64 = 0.18;
const MOUTH_WIDTH: f64 = 1.35;
const MOUTH_HEIGHT: f64 = 0.2;
/// The mouth box sits below the line between the mouth corners by this fraction of its height.
const MOUTH_OFFSET_Y: f64 = 0.1;
/// Eye and mouth boxes are the mesh's outlines scaled by these factors.
const EYE_OUTLINE_SCALE: f64 = 1.7;
const LIP_OUTLINE_SCALE: f64 = 1.27;

/// Finds bodies beside the faces. One thread kept for the process, so finding starts none: see
/// `on_workers` in vfx-host for why a thread per frame is a problem in a show. It isn't one of the
/// frame workers, since a detection takes far longer than a band of pixels.
static BODY_WORKER: std::sync::LazyLock<Option<rayon::ThreadPool>> = std::sync::LazyLock::new(
    || {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|_| "segcam body detection".to_owned())
            .build()
            .inspect_err(|e| eprintln!("segcam-face: no body detection thread, bodies are found in turn with faces: {e}"))
            .ok()
    },
);

impl<D: Detector, M: Landmarker, B: BodyDetector> FaceSegmenter<D, M, B> {
    pub fn new(detector: D, mesh: Option<M>, bodies: Option<B>) -> Self {
        Self {
            detector,
            mesh,
            bodies,
            segments: Vec::new(),
            body_time: None,
            failed: false,
        }
    }

    /// The `parts` in `frame`: each face and then its parts, then the bodies.
    pub fn find(&mut self, frame: &dyn ModelInputs, parts: Parts) -> &[Segment] {
        self.segments.clear();
        let mut bodies = self.bodies.take();
        let mut found = Vec::new();
        let mut body_time = None;
        let (mut faces_failed, mut bodies_failed) = (false, false);
        let mut find_faces = || {
            if parts.face || parts.eyes || parts.mouth {
                let faces = self.detector.detect(frame);
                faces_failed = self.detector.failed();
                for face in &faces {
                    let mesh = self.mesh.as_mut().filter(|_| parts.eyes || parts.mouth);
                    let outline = mesh.and_then(|mesh| {
                        let outline = mesh.landmarks(frame, face);
                        faces_failed |= mesh.failed();
                        outline
                    });
                    let size = frame.frame_size();
                    push_face(&mut self.segments, size, face, parts, outline.as_deref());
                }
            }
        };
        let finding = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            match bodies.as_mut().filter(|_| parts.body) {
                Some(bodies) => {
                    // A body detector's panic costs this frame's bodies, never the faces, and the
                    // detector is kept for the next frame.
                    let mut detect = || {
                        let started = Instant::now();
                        let detect = std::panic::AssertUnwindSafe(|| bodies.detect(frame));
                        found = std::panic::catch_unwind(detect).unwrap_or_default();
                        bodies_failed = bodies.failed();
                        body_time = Some(started.elapsed());
                    };
                    match &*BODY_WORKER {
                        Some(worker) => worker.in_place_scope(|scope| {
                            scope.spawn(|_| detect());
                            find_faces();
                        }),
                        None => {
                            detect();
                            find_faces();
                        }
                    }
                }
                None => find_faces(),
            }
        }));
        // The body detector goes back before a face detector's panic carries on to the caller,
        // which would otherwise lose it for the rest of the process.
        self.bodies = bodies;
        self.failed = faces_failed || bodies_failed;
        if body_time.is_some() {
            self.body_time = body_time;
        }
        if let Err(panic) = finding {
            std::panic::resume_unwind(panic);
        }
        self.segments
            .extend(found.iter().map(|body| Segment::new(Kind::Body, body.rect)));
        &self.segments
    }
}

impl Segment {
    fn new(kind: Kind, rect: Rect) -> Self {
        Self {
            kind,
            rect,
            detected: None,
            landmarks: None,
        }
    }
}

/// Adds the `parts` of `face`, found in a frame of `width` by `height`. The eyes and mouth
/// come from `outline`, the mesh's landmarks, or without one from the detector's points.
fn push_face(
    segments: &mut Vec<Segment>,
    (width, height): (usize, usize),
    face: &Face,
    parts: Parts,
    outline: Option<&[(f64, f64)]>,
) {
    let r = face.rect;
    if parts.face {
        let w = r.h * height as f64 / width.max(1) as f64;
        let square = Rect {
            x: r.x + (r.w - w) / 2.0,
            y: r.y + r.h * FACE_OFFSET_Y,
            w,
            h: r.h,
        };
        segments.push(Segment {
            detected: Some(r),
            landmarks: Some(face.landmarks),
            ..Segment::new(Kind::Face, square.clamped())
        });
    }
    let mut push = |kind, rect| segments.push(Segment::new(kind, rect));
    if let Some(points) = outline {
        let bound = |indices: &[usize], scale: f64| {
            scaled_bounding_box(indices.iter().map(|&i| points[i]), scale)
        };
        if parts.eyes {
            push(Kind::EyeLeft, bound(&mesh::LEFT_EYE, EYE_OUTLINE_SCALE));
            push(Kind::EyeRight, bound(&mesh::RIGHT_EYE, EYE_OUTLINE_SCALE));
        }
        if parts.mouth {
            push(Kind::Mouth, bound(&mesh::OUTER_LIPS, LIP_OUTLINE_SCALE));
        }
        return;
    }

    let [left_eye, right_eye, _nose, mouth_left, mouth_right] = face.landmarks;
    if parts.eyes {
        let (w, h) = (r.w * EYE_WIDTH, r.h * EYE_HEIGHT);
        push(Kind::EyeLeft, box_around(left_eye, w, h));
        push(Kind::EyeRight, box_around(right_eye, w, h));
    }
    if parts.mouth {
        let (w, h) = (
            (mouth_right.0 - mouth_left.0).abs() * MOUTH_WIDTH,
            r.h * MOUTH_HEIGHT,
        );
        let centre = (
            (mouth_left.0 + mouth_right.0) / 2.0,
            (mouth_left.1 + mouth_right.1) / 2.0 + h * MOUTH_OFFSET_Y,
        );
        push(Kind::Mouth, box_around(centre, w, h));
    }
}

/// The bounding box of `points`, scaled about its centre.
fn scaled_bounding_box(points: impl Iterator<Item = (f64, f64)>, scale: f64) -> Rect {
    let b = Rect::bounding(points);
    box_around((b.x + b.w / 2.0, b.y + b.h / 2.0), b.w * scale, b.h * scale)
}

/// Non-maximum suppression: from the best score down, keeps up to `max` items that overlap no kept
/// item by more than `threshold`.
fn non_max_suppression<T>(
    mut items: Vec<T>,
    rect: impl Fn(&T) -> Rect,
    score: impl Fn(&T) -> f32,
    threshold: f32,
    max: usize,
) -> Vec<T> {
    items.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let mut kept: Vec<T> = Vec::new();
    for item in items {
        if kept.len() == max {
            break;
        }
        if kept
            .iter()
            .all(|k| rect(k).iou(&rect(&item)) <= f64::from(threshold))
        {
            kept.push(item);
        }
    }
    kept
}

/// A `w` x `h` box around `centre`, at least [`MIN_PART`] on each side and clamped to the frame.
fn box_around(centre: (f64, f64), w: f64, h: f64) -> Rect {
    let (w, h) = (w.max(MIN_PART), h.max(MIN_PART));
    Rect {
        x: centre.0 - w / 2.0,
        y: centre.1 - h / 2.0,
        w,
        h,
    }
    .clamped()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(pixels: Pixels) -> [f32; 3] {
        let image = Image {
            pixels,
            width: 1,
            height: 1,
            stride: 1,
        };
        image.rgb(0, 0)
    }

    struct OneFace;
    impl Detector for OneFace {
        fn detect(&mut self, _: &dyn ModelInputs) -> Vec<Face> {
            let rect = Rect {
                x: 0.4,
                y: 0.4,
                w: 0.2,
                h: 0.2,
            };
            vec![Face {
                rect,
                landmarks: [(0.5, 0.5); 5],
                score: 1.0,
            }]
        }
    }
    struct NoMesh;
    impl Landmarker for NoMesh {
        fn landmarks(&mut self, _: &dyn ModelInputs, _: &Face) -> Option<Vec<(f64, f64)>> {
            None
        }
    }
    /// Panics on its first run and finds one body after.
    struct PanicsOnce(bool);
    impl BodyDetector for PanicsOnce {
        fn detect(&mut self, _: &dyn ModelInputs) -> Vec<Body> {
            if !self.0 {
                self.0 = true;
                panic!("body detector failed");
            }
            vec![Body {
                rect: Rect {
                    x: 0.1,
                    y: 0.1,
                    w: 0.5,
                    h: 0.8,
                },
                score: 1.0,
            }]
        }
    }

    #[test]
    fn body_panic_drops_only_that_frames_bodies() {
        let pixels = [0u8; 4 * 4 * 4];
        let image = Image {
            pixels: Pixels::Argb8(&pixels),
            width: 4,
            height: 4,
            stride: 4,
        };
        let all = Parts {
            face: true,
            eyes: false,
            mouth: false,
            body: true,
        };
        let mut segmenter = FaceSegmenter::new(OneFace, None::<NoMesh>, Some(PanicsOnce(false)));
        let kinds = |s: &[Segment]| s.iter().map(|s| s.kind).collect::<Vec<_>>();
        assert_eq!(kinds(segmenter.find(&image, all)), [Kind::Face]);
        assert!(segmenter.bodies.is_some());
        assert_eq!(kinds(segmenter.find(&image, all)), [Kind::Face, Kind::Body]);
    }

    /// Finds nothing on its first run, which fails, and one face after.
    #[derive(Default)]
    struct FailsOnce {
        runs: u32,
    }
    impl Detector for FailsOnce {
        fn detect(&mut self, frame: &dyn ModelInputs) -> Vec<Face> {
            self.runs += 1;
            match self.runs {
                1 => Vec::new(),
                _ => OneFace.detect(frame),
            }
        }

        fn failed(&self) -> bool {
            self.runs == 1
        }
    }

    #[test]
    fn failed_holds_for_one_find() {
        let pixels = [0u8; 4 * 4 * 4];
        let image = Image {
            pixels: Pixels::Argb8(&pixels),
            width: 4,
            height: 4,
            stride: 4,
        };
        let face = Parts {
            face: true,
            ..Parts::default()
        };
        let mut segmenter =
            FaceSegmenter::new(FailsOnce::default(), None::<NoMesh>, None::<PanicsOnce>);
        assert!(segmenter.find(&image, face).is_empty());
        assert!(segmenter.failed, "a failed run counts as no face");
        assert_eq!(segmenter.find(&image, face).len(), 1);
        assert!(!segmenter.failed);
    }

    /// Panics on every run.
    struct PanickingFaces;
    impl Detector for PanickingFaces {
        fn detect(&mut self, _: &dyn ModelInputs) -> Vec<Face> {
            panic!("face detector failed")
        }
    }

    #[test]
    fn face_panic_keeps_body_detector() {
        let pixels = [0u8; 4 * 4 * 4];
        let image = Image {
            pixels: Pixels::Argb8(&pixels),
            width: 4,
            height: 4,
            stride: 4,
        };
        let all = Parts {
            face: true,
            eyes: false,
            mouth: false,
            body: true,
        };
        let mut segmenter =
            FaceSegmenter::new(PanickingFaces, None::<NoMesh>, Some(PanicsOnce(true)));
        let finding = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            segmenter.find(&image, all);
        }));
        assert!(finding.is_err(), "the face detector's panic was swallowed");
        assert!(segmenter.bodies.is_some(), "the body detector was lost");
    }

    #[test]
    fn deep_argb_rounds_to_byte_value() {
        assert_eq!(
            rgb(Pixels::Argb8(&[255, 10, 128, 255])),
            [10.0, 128.0, 255.0]
        );
        let white = 32768.0;
        let from_8_bit = |v: f32| (v / 255.0 * white) as u16;
        assert_eq!(
            rgb(Pixels::Argb16(&[
                32768,
                from_8_bit(10.0),
                from_8_bit(128.0),
                40000
            ])),
            [10.0, 128.0, 255.0]
        );
        assert_eq!(
            rgb(Pixels::ArgbF32(&[1.0, 10.0 / 255.0, 128.0 / 255.0, 1.5])),
            [10.0, 128.0, 255.0]
        );
    }
}
