//! Video files as a source (native only). `ffprobe` on PATH describes them. Where the GPU can decode
//! one, `gpu_video` plays it. Else an `ffmpeg` process does.
//!
//! Live playback through ffmpeg: it writes raw ARGB frames to a pipe, and a reader thread queues them with
//! their times. A loop that falls behind loses the oldest. A file played from its start loops
//! inside one ffmpeg process, so the picture has no gap at the loop. Recording goes through
//! [`Encoder`].

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vfx_core::Gpu;
use vfx_core::cpu::{Argb, Channel};

#[cfg(gpu_input)]
use crate::{
    gpu_video::{self, Clip, Decoder},
    planar::{Colour, Matrix, Nv12Upload},
};

/// Decoded frames waiting for the render loop, at most. A render loop that stays behind sits at
/// a full queue, so this is also how many frames late it shows the picture.
const MAX_QUEUED: usize = 2;
/// As [`MAX_QUEUED`], for a camera: it is live, so the newest frame is the one to show.
const MAX_QUEUED_LIVE: usize = 1;

/// File extensions treated as video when dropped on the window.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "mkv", "webm", "avi", "gif", "wmv"];

pub fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Where frames come from.
#[derive(Clone)]
pub enum Input {
    File(PathBuf),
    /// A camera by the name `cameras` lists, in a mode it supports (`None` leaves ffmpeg's
    /// default).
    Camera(String, Option<CameraMode>),
}

/// A frame size and rate a camera can deliver.
#[derive(Clone, Copy)]
pub struct CameraMode {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// The camera modes to try, in order. ffmpeg's default is often a different shape than the
/// camera's usual feed (a portrait size for a landscape camera, which stretches the image),
/// and each camera takes only some sizes and rates.
const CAMERA_MODES: [Option<CameraMode>; 4] = [
    Some(CameraMode {
        width: 1280,
        height: 720,
        fps: 30,
    }),
    Some(CameraMode {
        width: 640,
        height: 480,
        fps: 30,
    }),
    Some(CameraMode {
        width: 1920,
        height: 1080,
        fps: 60,
    }),
    None,
];

impl Input {
    /// The ffmpeg / ffprobe arguments that open this input.
    fn args(&self) -> Vec<OsString> {
        let mut args: Vec<OsString> = Vec::new();
        match self {
            Input::File(path) => args.extend(["-i".into(), path.into()]),
            Input::Camera(name, mode) => {
                let (format, device) = if cfg!(target_os = "windows") {
                    ("dshow", format!("video={name}"))
                } else if cfg!(target_os = "macos") {
                    ("avfoundation", name.clone())
                } else {
                    ("v4l2", name.clone())
                };
                args.extend(["-f".into(), format.into()]);
                if let Some(m) = mode {
                    args.extend([
                        "-video_size".into(),
                        format!("{}x{}", m.width, m.height).into(),
                        "-framerate".into(),
                        m.fps.to_string().into(),
                    ]);
                }
                args.extend(["-i".into(), device.into()]);
            }
        }
        args
    }

    pub fn name(&self) -> String {
        match self {
            Input::File(path) => path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            Input::Camera(name, _) => format!("Webcam: {name}"),
        }
    }
}

/// The camera a run starts on: a Mac's built-in one ("MacBook Pro Camera", or "FaceTime HD
/// Camera" on older Macs), never a desk view or an iPhone, else the first camera listed.
pub fn default_camera(cameras: &[String]) -> Option<String> {
    let built_in = |name: &&String| {
        let lower = name.to_lowercase();
        (lower.contains("macbook") || lower.contains("facetime") || lower.contains("built-in"))
            && !lower.contains("desk view")
    };
    cameras
        .iter()
        .find(built_in)
        .or_else(|| cameras.first())
        .cloned()
}

/// The cameras ffmpeg can open, by name.
pub fn cameras() -> Vec<String> {
    if cfg!(target_os = "linux") {
        let mut devices: Vec<String> = std::fs::read_dir("/dev")
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().to_string_lossy().into_owned())
            .filter(|p| p.starts_with("/dev/video"))
            .collect();
        devices.sort();
        return devices;
    }
    let format = if cfg!(target_os = "windows") {
        "dshow"
    } else {
        "avfoundation"
    };
    let Ok(out) = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-list_devices",
            "true",
            "-f",
            format,
            "-i",
            "dummy",
        ])
        .stdin(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    // ffmpeg lists devices on stderr.
    let text = String::from_utf8_lossy(&out.stderr);
    if cfg!(target_os = "windows") {
        // [dshow @ ...] "USB Camera" (video)
        text.lines()
            .filter(|l| l.ends_with("(video)"))
            .filter_map(|l| l.split('"').nth(1).map(str::to_string))
            .collect()
    } else {
        // [AVFoundation indev @ ...] [0] FaceTime HD Camera, up to the audio devices.
        text.lines()
            .skip_while(|l| !l.contains("video devices"))
            .skip(1)
            .take_while(|l| !l.contains("audio devices"))
            .filter_map(|l| l.split("] ").nth(2).map(str::to_string))
            .collect()
    }
}

/// Why a video could not be opened, played or recorded; the text is shown in the panel.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("couldn't start ffprobe (is it on PATH?): {0}")]
    ProbeSpawn(#[source] std::io::Error),
    #[error(
        "ffprobe got no answer in {} s; for a camera, check that the app that started the \
         preview may use it (System Settings, Privacy & Security, Camera)",
        PROBE_TIMEOUT.as_secs()
    )]
    ProbeTimeout,
    #[error("couldn't wait for ffprobe: {0}")]
    ProbeWait(#[source] std::io::Error),
    #[error("no video stream found")]
    NoVideoStream,
    #[error("no frame rate the camera supports worked")]
    NoCameraMode,
    #[error("couldn't start ffmpeg (is it on PATH?): {0}")]
    DecodeSpawn(#[source] std::io::Error),
    #[error("couldn't start ffmpeg (is it on PATH?): {0}")]
    EncodeSpawn(#[source] std::io::Error),
    #[error("ffmpeg stopped accepting frames")]
    EncoderClosed,
    #[error("the frame size changed")]
    FrameSizeChanged,
    #[error("ffmpeg failed ({0})")]
    EncodeFailed(std::process::ExitStatus),
    #[error("nothing was recorded")]
    NothingRecorded,
    #[error("couldn't wait for ffmpeg: {0}")]
    EncodeWait(#[source] std::io::Error),
}

/// How long ffprobe may take. A camera the app may not use doesn't answer at all (macOS can hold
/// the request for the permission), and the probe runs on the window's thread.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// What `command` (an ffprobe) prints, or [`VideoError::ProbeTimeout`] if it takes longer than
/// `timeout`, when it is stopped.
fn probe_output(mut command: Command, timeout: Duration) -> Result<Vec<u8>, VideoError> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(VideoError::ProbeSpawn)?;
    let until = Instant::now() + timeout;
    // ffprobe prints a few lines, far less than a pipe holds, so it never waits on the read.
    loop {
        match child.try_wait().map_err(VideoError::ProbeWait)? {
            Some(_) => break,
            None if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(VideoError::ProbeTimeout);
            }
        }
    }
    let mut out = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout
            .read_to_end(&mut out)
            .map_err(VideoError::ProbeWait)?;
    }
    Ok(out)
}

/// What ffprobe says about an input, plus the size frames are decoded at.
#[derive(Clone)]
pub struct Info {
    pub input: Input,
    /// Decoded size: the input's, scaled to fit the preview's limit, even.
    pub size: (u32, u32),
    /// As ffprobe reports it ("30000/1001"), given to ffmpeg's fps filter so the rate stays exact.
    pub rate: String,
    pub fps: f64,
    /// Infinite for cameras.
    pub duration: f64,
    /// Frames ffmpeg delivers per pass of a file, when that count is exact: ffprobe reports it
    /// and the rate is constant. The reader counts frames to find the loop, and a count that
    /// is off by one would move the loop one frame further each pass over a show. `None` plays
    /// each pass in its own process.
    frames_per_pass: Option<u64>,
    /// Fitted into `size` with transparent padding, not scaled to it (see [`Info::fitted`]).
    pub fit: bool,
    /// The file's own size.
    #[cfg(gpu_input)]
    source_size: (u32, u32),
    /// The colours of a file the GPU can decode, `None` for one that only ffmpeg plays here.
    #[cfg(gpu_input)]
    planar: Option<Colour>,
    /// ffmpeg sends the frames as NV12, for [`Video::draw_oldest`] to convert, not as ARGB.
    nv12: bool,
    /// The values use all of 0 to 255, as in MJPEG.
    full_range: bool,
}

impl Info {
    /// Decodes into `size`, keeping the input's shape and padding the rest with transparent
    /// pixels, so a layer lines up with a frame of that size.
    pub fn fitted(mut self, size: (u32, u32)) -> Self {
        // Padding changes nothing for an upright picture of that size, and the GPU's decoder
        // doesn't pad.
        #[cfg(gpu_input)]
        let fits = self.size == size && self.planar.is_some();
        #[cfg(not(gpu_input))]
        let fits = false;
        self.fit = !fits;
        self.size = size;
        self
    }

    /// The file, unless this is a camera.
    pub fn file(&self) -> Option<&Path> {
        match &self.input {
            Input::File(path) => Some(path),
            Input::Camera(..) => None,
        }
    }

    pub fn probe(input: Input, max_side: u32) -> Result<Self, VideoError> {
        let candidates = match &input {
            Input::File(_) => vec![input.clone()],
            Input::Camera(name, _) => CAMERA_MODES
                .iter()
                .map(|&mode| Input::Camera(name.clone(), mode))
                .collect(),
        };
        for input in candidates {
            let mut command = Command::new("ffprobe");
            command
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name,pix_fmt,\
                     color_range,color_space,field_order:stream_side_data=rotation:format=duration",
                    "-of",
                    "default=noprint_wrappers=1",
                ])
                .args(input.args());
            let out = probe_output(command, PROBE_TIMEOUT)?;
            let text = String::from_utf8_lossy(&out);
            let field = |key: &str| {
                text.lines()
                    .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
                    .map(str::trim)
            };
            let (w, h): (u32, u32) = match (
                field("width").and_then(|v| v.parse().ok()),
                field("height").and_then(|v| v.parse().ok()),
            ) {
                (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
                // A camera refuses a mode it doesn't support; try the next one.
                _ if matches!(input, Input::Camera(..)) => continue,
                _ => return Err(VideoError::NoVideoStream),
            };
            let rate = field("avg_frame_rate")
                .filter(|r| parse_rate(r).is_some())
                .unwrap_or("30")
                .to_string();
            let fps = parse_rate(&rate).unwrap_or(30.0);
            // Still images and some streams have no duration; treat them as one frame.
            let duration = match input {
                Input::Camera(..) => f64::INFINITY,
                Input::File(_) => field("duration")
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| *d > 0.0)
                    .unwrap_or(1.0 / fps),
            };
            let frames_per_pass = field("nb_frames")
                .and_then(|v| v.parse().ok())
                .filter(|&frames| frames > 0)
                .filter(|_| field("r_frame_rate") == Some(rate.as_str()));

            let scale = (max_side as f32 / w.max(h) as f32).min(1.0);
            let even = |v: u32| ((v as f32 * scale) as u32 & !1).max(2);
            return Ok(Self {
                input,
                size: (even(w), even(h)),
                rate,
                fps,
                duration,
                frames_per_pass,
                fit: false,
                #[cfg(gpu_input)]
                source_size: (w, h),
                #[cfg(gpu_input)]
                planar: planar_colour(field),
                nv12: false,
                full_range: field("color_range") == Some("pc")
                    || field("pix_fmt").is_some_and(|format| format.starts_with("yuvj")),
            });
        }
        Err(VideoError::NoCameraMode)
    }

    /// The colours [`Self::decode_command`] brings NV12 to. ffmpeg reads an untagged camera as
    /// BT.601.
    #[cfg(gpu_input)]
    fn nv12_colour(&self) -> Colour {
        Colour {
            matrix: Matrix::Bt601,
            full_range: self.full_range,
            ten_bit: false,
        }
    }

    /// The length of a frame's buffer, in pixels of four bytes. NV12 has 12 bits a pixel.
    fn buffer_len(&self) -> usize {
        let pixels = (self.size.0 * self.size.1) as usize;
        match self.nv12 {
            true => pixels * 3 / 8,
            false => pixels,
        }
    }

    /// The frames per pass of a process decoding from `start` seconds, if it loops. Only a pass
    /// from the very start loops: with `-ss`, ffmpeg's accurate seek trim also applies to later
    /// passes and cuts their beginnings.
    fn looping_pass(&self, start: f64, pace: Pace) -> Option<u64> {
        self.frames_per_pass
            .filter(|_| start == 0.0 && pace == Pace::Live)
    }

    /// ffmpeg arguments that decode this input to raw ARGB at `size` on stdout, from `start`
    /// seconds (files only). No `-re`: it hands over the first half second at once.
    fn decode_command(&self, start: f64, pace: Pace) -> Command {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error"]);
        let camera = self.file().is_none();
        if camera {
            cmd.args(["-fflags", "nobuffer"]);
        } else if start > 0.0 {
            cmd.args(["-ss", &format!("{start:.3}")]);
        }
        if self.looping_pass(start, pace).is_some() {
            cmd.args(["-stream_loop", "-1"]);
        }
        let (w, h) = self.size;
        // Through RGBA first: swscale rounds YUV to ARGB differently, up to 3 levels off.
        let mut filter = if self.nv12 {
            let range = if self.full_range { "pc" } else { "tv" };
            format!("scale={w}:{h}:out_range={range}:out_color_matrix=bt601,format=nv12")
        } else if self.fit {
            format!(
                "format=rgba,scale={w}:{h}:force_original_aspect_ratio=decrease,\
                 pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black@0"
            )
        } else {
            format!("scale={w}:{h},format=rgba")
        };
        // The fps filter holds each frame until the next, which a camera's can't wait for.
        if !camera {
            filter += &format!(",fps={}", self.rate);
        }
        cmd.args(self.input.args()).args(["-an", "-vf"]).arg(filter);
        if pace == Pace::OneFrame {
            cmd.args(["-frames:v", "1"]);
        }
        if camera {
            cmd.args(["-fps_mode", "passthrough"]);
        }
        let pixels = if self.nv12 { "nv12" } else { "argb" };
        cmd.args(["-pix_fmt", pixels, "-f", "rawvideo", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        cmd
    }
}

/// The colours of a stream both the GPU's decoder and [`crate::planar`] take: upright progressive
/// H.264 or H.265, 4:2:0 in 8 or 10 bits. `field` looks up what ffprobe said.
#[cfg(gpu_input)]
fn planar_colour<'a>(field: impl Fn(&str) -> Option<&'a str>) -> Option<Colour> {
    let ten_bit = field("pix_fmt") == Some("yuv420p10le");
    let decodes = matches!(field("codec_name"), Some("h264" | "hevc"))
        && (ten_bit || matches!(field("pix_fmt"), Some("yuv420p" | "yuvj420p")))
        && matches!(field("field_order"), None | Some("progressive" | "unknown"))
        // A display matrix that only flips has the rotation 0.
        && field("rotation").is_none();
    let matrix = match field("color_space") {
        Some("bt709") => Matrix::Bt709,
        // swscale reads an untagged video as BT.601.
        None | Some("unknown" | "smpte170m" | "bt470bg") => Matrix::Bt601,
        Some(_) => return None,
    };
    decodes.then_some(Colour {
        matrix,
        full_range: field("color_range") == Some("pc"),
        ten_bit,
    })
}

fn parse_rate(rate: &str) -> Option<f64> {
    let (n, d) = rate.split_once('/').unwrap_or((rate, "1"));
    let fps = n.parse::<f64>().ok()? / d.parse::<f64>().ok()?;
    (fps.is_finite() && fps > 0.0).then_some(fps)
}

#[derive(Clone, Copy, PartialEq)]
enum Pace {
    /// Real time, to the end.
    Live,
    /// Just the first frame (a paused seek).
    OneFrame,
}

/// Live playback that can pause and seek. Each seek replaces the ffmpeg process with
/// one started at the new position; a reader thread per process queues its frames, and
/// frames from a replaced process are ignored. The caller restarts a process that ended; one
/// started at the beginning of a file with an exact frame count keeps looping instead.
pub struct Video {
    pub info: Info,
    state: Arc<Mutex<DecoderState>>,
    /// Plays the file in ffmpeg's place while it can.
    #[cfg(gpu_input)]
    gpu: Option<Decoder>,
    /// Draws a camera's NV12 frames.
    #[cfg(gpu_input)]
    camera: Option<CameraFrames>,
}

#[cfg(gpu_input)]
#[derive(Default)]
struct CameraFrames {
    /// The frame taken last.
    nv12: Vec<Argb<u8>>,
    /// Made for the device at hand with its first frame.
    upload: Option<Nv12Upload>,
}

struct DecodedFrame {
    pixels: Vec<Argb<u8>>,
    time: f64,
}

struct DecoderState {
    /// Bumped on every seek, so old reader threads know to stop.
    generation: u64,
    child: Option<Child>,
    /// Oldest first, at most [`MAX_QUEUED`].
    queue: VecDeque<DecodedFrame>,
    /// Buffers to decode into again, so a frame allocates nothing.
    free_buffers: Vec<Vec<Argb<u8>>>,
    /// The time of the frame last taken, or where the last seek landed.
    position: f64,
    /// Where the current decode started, in seconds.
    start: f64,
    /// Frames the current decode has delivered in this pass of the file.
    frames_in_pass: u64,
    /// Frames that arrived since the last [`Video::take_arrived_count`], dropped ones too.
    arrived: u64,
    /// A frame of a later pass was taken since the last [`Video::take_jumped`].
    looped: bool,
    /// This process took over from the GPU's decoder while playing: its first frame is a jump.
    took_over: bool,
    playing: bool,
    /// A playing process ended (the caller starts another with `seek`).
    ended: bool,
}

impl Video {
    /// Starts playing `input`, scaled to fit `max_side`. With a `gpu`, frames may come from
    /// [`Self::draw_oldest`] in place of [`Self::take_oldest`].
    pub fn open(input: Input, max_side: u32, gpu: Option<&Gpu>) -> Result<Self, VideoError> {
        let info = Info::probe(input, max_side)?;
        Self::start_playing(info, gpu)
    }

    /// As [`Self::open`], fitted into `size` (see [`Info::fitted`]).
    pub fn open_fitted(
        input: Input,
        size: (u32, u32),
        gpu: Option<&Gpu>,
    ) -> Result<Self, VideoError> {
        let info = Info::probe(input, size.0.max(size.1))?.fitted(size);
        Self::start_playing(info, gpu)
    }

    /// As [`Self::open_fitted`] through ffmpeg, for an input probed before.
    pub fn start_fitted(info: Info, size: (u32, u32)) -> Result<Self, VideoError> {
        Self::start_playing(info.fitted(size), None)
    }

    #[cfg_attr(not(gpu_input), allow(unused_variables))]
    #[cfg_attr(not(gpu_input), allow(unused_mut))]
    fn start_playing(mut info: Info, gpu: Option<&Gpu>) -> Result<Self, VideoError> {
        #[cfg(gpu_input)]
        let decoder = gpu.and_then(|gpu| gpu_decoder(&info, gpu));
        #[cfg(gpu_input)]
        {
            info.nv12 = info.file().is_none()
                && !info.fit
                && nv12_fills_pixels(info.size)
                && gpu.is_some_and(is_hardware);
        }
        let video = Self {
            info,
            #[cfg(gpu_input)]
            gpu: decoder,
            #[cfg(gpu_input)]
            camera: None,
            state: Arc::new(Mutex::new(DecoderState {
                generation: 0,
                child: None,
                queue: VecDeque::new(),
                free_buffers: Vec::new(),
                position: 0.0,
                start: 0.0,
                frames_in_pass: 0,
                arrived: 0,
                looped: false,
                took_over: false,
                playing: true,
                ended: false,
            })),
        };
        #[cfg(gpu_input)]
        let decodes = video.gpu.is_some();
        #[cfg(not(gpu_input))]
        let decodes = false;
        if !decodes {
            video.seek(0.0, true)?;
        }
        Ok(video)
    }

    /// Plays `info` on `gpu` whatever its vendor.
    #[cfg(all(test, gpu_input))]
    pub fn start_on_gpu(info: Info, gpu: &Gpu) -> Option<Self> {
        let decoder = start_decoder(&info, gpu)?;
        let mut video = Self::start_playing(info, None).ok()?;
        video.gpu = Some(decoder);
        Some(video)
    }

    /// Whether frames come from [`Self::draw_oldest`].
    pub fn on_gpu(&self) -> bool {
        #[cfg(gpu_input)]
        return self.gpu.is_some() || self.info.nv12;
        #[cfg(not(gpu_input))]
        return false;
    }

    /// Draws the oldest waiting frame into `target`, of the size in `info`, and returns its time.
    /// When the GPU can't play the file, ffmpeg goes on from the same place.
    #[cfg(gpu_input)]
    pub fn draw_oldest(&mut self, gpu: &Gpu, target: &vfx_core::Frame) -> Option<f64> {
        if self.info.nv12 {
            let mut camera = self.camera.take().unwrap_or_default();
            let time = self.take_waiting(&mut camera.nv12);
            if time.is_some() {
                let new = || Nv12Upload::new(gpu, self.info.size, self.info.nv12_colour());
                let upload = camera.upload.get_or_insert_with(new);
                upload.draw(gpu, bytemuck::cast_slice(&camera.nv12), target);
            }
            self.camera = Some(camera);
            return time;
        }
        let decoder = self.gpu.as_mut()?;
        let time = decoder.draw_oldest(gpu, target);
        if let Some(why) = decoder.take_failure() {
            eprintln!(
                "preview: {} plays through ffmpeg: {why}",
                self.info.input.name()
            );
            let (position, playing) = (decoder.position(), decoder.playing());
            self.gpu = None;
            match self.seek(position, playing) {
                Ok(()) => self.state.lock().unwrap().took_over = playing,
                Err(e) => eprintln!("preview: {e}"),
            }
        }
        time
    }

    /// Plays as if `slept` had passed at once, on the GPU's decoder.
    #[cfg(all(test, gpu_input))]
    pub fn advance_clock(&self, slept: Duration) {
        self.gpu.as_ref().unwrap().advance_clock(slept);
    }

    /// Drops what the GPU's decoder has on the device, before the device goes.
    #[cfg(gpu_input)]
    pub fn release_device(&mut self) {
        if let Some(camera) = &mut self.camera {
            camera.upload = None;
        }
        if let Some(decoder) = &mut self.gpu {
            decoder.release_device();
        }
    }

    /// Goes on decoding for a new device.
    #[cfg(gpu_input)]
    pub fn use_device(&mut self, gpu: &Gpu) {
        if let Some(decoder) = &mut self.gpu {
            decoder.use_device(gpu_video::device(gpu));
        }
    }

    /// Restarts decoding at `position` seconds, playing on or showing just that
    /// frame. Cameras always play live from now.
    pub fn seek(&self, position: f64, play: bool) -> Result<(), VideoError> {
        let camera = self.info.file().is_none();
        // Past the end this shows the last frame, whose time only the file knows.
        #[cfg(gpu_input)]
        if let Some(decoder) = &self.gpu {
            decoder.seek(position.clamp(0.0, self.info.duration), play);
            return Ok(());
        }
        let position = if camera {
            0.0
        } else {
            position.clamp(0.0, (self.info.duration - 1.0 / self.info.fps).max(0.0))
        };
        let pace = if play || camera {
            Pace::Live
        } else {
            Pace::OneFrame
        };

        let mut s = self.state.lock().unwrap();
        if let Some(mut old) = s.child.take() {
            let _ = old.kill();
            let _ = old.wait();
        }
        let mut child = self
            .info
            .decode_command(position, pace)
            .spawn()
            .map_err(VideoError::DecodeSpawn)?;
        let mut stdout = child.stdout.take().expect("stdout is piped");
        s.generation += 1;
        s.child = Some(child);
        s.position = position;
        s.start = position;
        s.frames_in_pass = 0;
        s.looped = false;
        s.took_over = false;
        s.playing = play || camera;
        s.ended = false;
        while let Some(old) = s.queue.pop_front() {
            s.free_buffers.push(old.pixels);
        }

        let generation = s.generation;
        let state = Arc::clone(&self.state);
        let size = self.info.buffer_len();
        let max_queued = match camera {
            true => MAX_QUEUED_LIVE,
            false => MAX_QUEUED,
        };
        let (fps, duration) = (self.info.fps, self.info.duration);
        let looping_pass = self.info.looping_pass(position, pace);
        let mut pixels = s
            .free_buffers
            .pop()
            .unwrap_or_else(|| bytemuck::zeroed_vec(size));
        let mut first_frame_at = None;
        let mut frames_read = 0u32;
        std::thread::spawn(move || {
            // Ends at the end of the file, or when a seek or drop kills this ffmpeg.
            while stdout
                .read_exact(bytemuck::cast_slice_mut(&mut pixels))
                .is_ok()
            {
                let now = Instant::now();
                let first = *first_frame_at.get_or_insert(now);
                if !camera {
                    // Due by the clock from the process's first frame, whatever the pass, so a
                    // loop doesn't restart the pacing; a late one goes straight on.
                    let since_first = Duration::from_secs_f64(f64::from(frames_read) / fps);
                    let due = first + since_first;
                    std::thread::sleep(due.saturating_duration_since(now));
                    frames_read += 1;
                }
                let mut s = state.lock().unwrap();
                if s.generation != generation {
                    return;
                }
                // A camera's rate is only nominal: it may drop frames, as in low light.
                let time = match camera {
                    true => now.duration_since(first).as_secs_f64(),
                    false => (s.start + s.frames_in_pass as f64 / fps).min(duration),
                };
                s.frames_in_pass += 1;
                if looping_pass == Some(s.frames_in_pass) {
                    s.frames_in_pass = 0;
                }
                s.arrived += 1;
                let next = if s.queue.len() == max_queued {
                    s.queue.pop_front().map(|oldest| oldest.pixels)
                } else {
                    s.free_buffers.pop()
                };
                let next = next.unwrap_or_else(|| bytemuck::zeroed_vec(size));
                let pixels = std::mem::replace(&mut pixels, next);
                s.queue.push_back(DecodedFrame { pixels, time });
            }
            let mut s = state.lock().unwrap();
            if s.generation == generation && s.playing {
                s.ended = true;
            }
        });
        Ok(())
    }

    /// Swaps the oldest waiting frame into `pixels`, recycling the old buffer; returns its time.
    /// Nothing while [`Self::draw_oldest`] has the frames.
    pub fn take_oldest(&self, pixels: &mut Vec<Argb<u8>>) -> Option<f64> {
        (!self.on_gpu()).then(|| self.take_waiting(pixels))?
    }

    fn take_waiting(&self, pixels: &mut Vec<Argb<u8>>) -> Option<f64> {
        let mut s = self.state.lock().unwrap();
        let frame = s.queue.pop_front()?;
        let old = std::mem::replace(pixels, frame.pixels);
        // A buffer from another video, of another size, would put the pipe out of step.
        if old.len() == self.info.buffer_len() {
            s.free_buffers.push(old);
        }
        // Compared here, not where the reader wraps: that frame may be dropped from the queue.
        s.looped |= frame.time < s.position || std::mem::take(&mut s.took_over);
        s.position = frame.time;
        Some(frame.time)
    }

    /// Whether playback jumped by itself since the last call, as back to the start of the file
    /// inside its process. A seek clears it.
    pub fn take_jumped(&self) -> bool {
        #[cfg(gpu_input)]
        if let Some(decoder) = &self.gpu {
            return decoder.take_jumped();
        }
        std::mem::take(&mut self.state.lock().unwrap().looped)
    }

    /// As [`Video::take_oldest`], skipping to the newest waiting frame.
    pub fn take_newest(&self, pixels: &mut Vec<Argb<u8>>) -> Option<f64> {
        {
            let mut s = self.state.lock().unwrap();
            while s.queue.len() > 1 {
                let old = s.queue.pop_front().expect("more than one");
                s.free_buffers.push(old.pixels);
            }
        }
        self.take_oldest(pixels)
    }

    pub fn take_arrived_count(&self) -> u64 {
        #[cfg(gpu_input)]
        if let Some(decoder) = &self.gpu {
            return decoder.take_arrived_count();
        }
        std::mem::take(&mut self.state.lock().unwrap().arrived)
    }

    /// Where playback is in the file (or how long a camera has run), in seconds.
    pub fn position(&self) -> f64 {
        #[cfg(gpu_input)]
        if let Some(decoder) = &self.gpu {
            return decoder.position();
        }
        self.state.lock().unwrap().position
    }

    pub fn playing(&self) -> bool {
        #[cfg(gpu_input)]
        if let Some(decoder) = &self.gpu {
            return decoder.playing();
        }
        self.state.lock().unwrap().playing
    }

    /// Whether a playing process has ended and its last frame was taken.
    pub fn ended(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.ended && s.queue.is_empty()
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        let mut s = self.state.lock().unwrap();
        s.generation += 1;
        if let Some(mut child) = s.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Whether an NV12 frame of `size` ends on a whole pixel of a buffer with four bytes in each.
#[cfg(gpu_input)]
fn nv12_fills_pixels((width, height): (u32, u32)) -> bool {
    (width * height).is_multiple_of(8)
}

/// Whether `gpu` is a graphics card, not the system's software renderer.
#[cfg(gpu_input)]
fn is_hardware(gpu: &Gpu) -> bool {
    gpu.device.adapter_info().device_type != wgpu::DeviceType::Cpu
}

/// The decoder that plays `info` on `gpu`, if there can be one. Only NVIDIA's
/// drivers and Apple's own chips are tested; `VFX_PREVIEW_DECODE` set to `gpu`
/// tries any, and set to `ffmpeg` none.
#[cfg(gpu_input)]
fn gpu_decoder(info: &Info, gpu: &Gpu) -> Option<Decoder> {
    const NVIDIA: u32 = 0x10DE;
    let allowed = match std::env::var("VFX_PREVIEW_DECODE").as_deref() {
        Ok("gpu") => true,
        Ok("ffmpeg") => false,
        _ if cfg!(windows) => gpu.device.adapter_info().vendor == NVIDIA,
        _ => cfg!(target_arch = "aarch64"),
    };
    allowed.then(|| start_decoder(info, gpu)).flatten()
}

/// Starts the GPU's decoder on a file whose format it takes.
#[cfg(gpu_input)]
fn start_decoder(info: &Info, gpu: &Gpu) -> Option<Decoder> {
    let colour = info.planar.filter(|_| !info.fit)?;
    let (width, height) = info.source_size;
    if width % 2 != 0 || height % 2 != 0 {
        return None;
    }
    let clip = Clip {
        path: info.file()?.to_path_buf(),
        size: info.source_size,
        colour,
        fps: info.fps,
        constant_rate: info.frames_per_pass.is_some(),
    };
    Decoder::start(clip, gpu_video::device(gpu), info.duration)
        .inspect_err(|e| eprintln!("preview: no video decoder thread: {e}"))
        .ok()
}

/// Puts this process in a Windows job object that kills everything in it when the
/// process ends, however it ends, so ffmpeg and ffplay never outlive the app (they
/// inherit the job). Elsewhere this does nothing; the `Drop`s still clean up on a
/// normal exit.
pub fn kill_children_on_exit() {
    #[cfg(windows)]
    // SAFETY: plain Win32 calls with a zeroed, correctly sized limits struct. The job
    // handle is deliberately never closed: Windows closes it when the process ends,
    // which is what kills the job.
    unsafe {
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return;
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        AssignProcessToJobObject(job, GetCurrentProcess());
    }
}

/// Frames per second in a recording. Frames arrive at the live rate and are timed by the
/// wall clock, so a slow frame repeats rather than speeding the recording up.
const RECORD_FPS: u32 = 30;

/// Records frames to an H.264 MP4 as they arrive. The sound isn't recorded.
pub struct Encoder {
    child: Child,
    stdin: Option<ChildStdin>,
    argb_scratch: Vec<Argb<u8>>,
}

impl Encoder {
    /// A `size` with an odd side gets a black row or column, since yuv420p needs even ones.
    pub fn record(size: (u32, u32), out: &Path) -> Result<Self, VideoError> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "argb", "-s",
            ])
            .arg(format!("{}x{}", size.0, size.1))
            .args(["-use_wallclock_as_timestamps", "1", "-i", "-"])
            .arg("-vf")
            .arg(format!("pad=ceil(iw/2)*2:ceil(ih/2)*2,fps={RECORD_FPS}"))
            .args(["-c:v", "libx264"])
            .args(["-pix_fmt", "yuv420p", "-crf", "18"])
            .arg(out)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(VideoError::EncodeSpawn)?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            argb_scratch: Vec::new(),
        })
    }

    pub fn write(&mut self, pixels: &[Argb<u8>]) -> Result<(), VideoError> {
        self.stdin
            .as_mut()
            .expect("open until finish")
            .write_all(bytemuck::cast_slice(pixels))
            .map_err(|_| VideoError::EncoderClosed)
    }

    pub fn write_float(&mut self, pixels: &[f32]) -> Result<(), VideoError> {
        let mut argb_scratch = std::mem::take(&mut self.argb_scratch);
        argb_scratch.clear();
        argb_scratch.extend(pixels.as_chunks::<4>().0.iter().map(|&[r, g, b, a]| Argb {
            alpha: u8::from_unit(a),
            red: u8::from_unit(r),
            green: u8::from_unit(g),
            blue: u8::from_unit(b),
        }));
        let written = self.write(&argb_scratch);
        self.argb_scratch = argb_scratch;
        written
    }

    /// Closes the input and waits for ffmpeg to finish the file.
    pub fn finish(mut self) -> Result<(), VideoError> {
        drop(self.stdin.take());
        match self.child.wait() {
            Ok(status) if status.success() => Ok(()),
            Ok(status) => Err(VideoError::EncodeFailed(status)),
            Err(e) => Err(VideoError::EncodeWait(e)),
        }
    }

    /// As [`Encoder::finish`], but keeps `out` where ffmpeg failed and it still plays, and gives why
    /// it failed. Removes `out` and fails where it doesn't play, or no frame was `written`.
    pub fn finish_playable(
        self,
        out: &Path,
        written: bool,
    ) -> Result<Option<VideoError>, VideoError> {
        let failure = match self.finish() {
            Ok(()) if written => return Ok(None),
            Ok(()) => VideoError::NothingRecorded,
            Err(e) => e,
        };
        if written && Info::probe(Input::File(out.to_path_buf()), u32::MAX).is_ok() {
            return Ok(Some(failure));
        }
        let _ = std::fs::remove_file(out);
        Err(failure)
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // Only reached without `finish` on cancel or error: stop and leave the partial file.
        if self.stdin.take().is_some() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Plays a file's sound through ffplay (no window), from `start` seconds. None
/// for cameras.
pub struct SoundPlayer(Child);

impl SoundPlayer {
    pub fn play(info: &Info, start: f64) -> Option<Self> {
        let path = info.file()?;
        Command::new("ffplay")
            .args(["-v", "quiet", "-nodisp", "-autoexit", "-vn", "-ss"])
            .arg(format!("{start:.3}"))
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()
            .map(Self)
    }
}

impl Drop for SoundPlayer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probe that never answers is stopped, and one that does is read.
    #[cfg(unix)]
    #[test]
    fn probe_gives_up_on_silence() {
        let mut sleeper = Command::new("sleep");
        sleeper.arg("30");
        let start = Instant::now();
        let result = probe_output(sleeper, Duration::from_millis(200));
        assert!(matches!(result, Err(VideoError::ProbeTimeout)));
        assert!(start.elapsed() < Duration::from_secs(5));
        let mut echo = Command::new("echo");
        echo.arg("width=640");
        let out = probe_output(echo, Duration::from_secs(5)).unwrap();
        assert_eq!(out, b"width=640\n");
    }

    #[test]
    fn default_camera_prefers_built_in() {
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let list = names(&[
            "Jame iphone Camera",
            "MacBook Pro Desk View Camera",
            "MacBook Pro Camera",
        ]);
        assert_eq!(default_camera(&list).as_deref(), Some("MacBook Pro Camera"));
        let list = names(&["OBS Virtual Camera", "FaceTime HD Camera"]);
        assert_eq!(default_camera(&list).as_deref(), Some("FaceTime HD Camera"));
        let list = names(&["USB Camera", "Other"]);
        assert_eq!(default_camera(&list).as_deref(), Some("USB Camera"));
        assert_eq!(default_camera(&[]), None);
    }

    fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
        let until = Instant::now() + Duration::from_secs(10);
        while !ready() {
            assert!(Instant::now() < until, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn test_clip(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vfx-preview-{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
            .arg("testsrc2=size=160x120:rate=25:duration=3")
            .args(["-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());
        clip
    }

    /// Seeks paused and playing, and reports the end. Needs ffmpeg:
    /// `cargo test -p vfx-preview -- --ignored`.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn seeks_pauses_and_ends() {
        let video = Video::open(Input::File(test_clip("seek-test")), 1920, None).unwrap();
        assert!(video.playing());
        let mut pixels = Vec::new();

        // Paused seek: one frame, and the position stays put.
        video.seek(2.0, false).unwrap();
        assert!(!video.playing());
        wait_for("the paused frame", || {
            video.take_oldest(&mut pixels).is_some()
        });
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            (video.position() - 2.0).abs() < 0.05,
            "{}",
            video.position()
        );
        assert!(!video.ended());

        // A playing seek near the end plays on to the end of the clip.
        video.seek(2.0, true).unwrap();
        wait_for("the end", || {
            video.take_oldest(&mut pixels);
            video.ended()
        });
        assert!(video.position() > 2.8, "{}", video.position());
    }

    /// Playing from the start wraps time at the frame count, in the same process and with the
    /// same picture as the first pass, and reports the loop once.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn file_loops_in_one_process() {
        let video = Video::open(Input::File(test_clip("loop-test")), 1920, None).unwrap();
        assert_eq!(video.info.frames_per_pass, Some(75));
        let child = |video: &Video| {
            let s = video.state.lock().unwrap();
            (s.generation, s.child.as_ref().unwrap().id())
        };
        let process = child(&video);

        let mut pixels = Vec::new();
        wait_for("the first frame", || {
            video.take_oldest(&mut pixels).is_some()
        });
        assert_eq!(video.position(), 0.0);
        let first_pass = pixels.clone();
        wait_for("the next pass", || {
            video.take_oldest(&mut pixels);
            video.take_jumped()
        });
        assert_eq!(video.position(), 0.0);
        assert!(first_pass == pixels, "the next pass starts elsewhere");
        assert!(!video.take_jumped());
        assert!(!video.ended());
        assert_eq!(child(&video), process);
    }

    /// A seek away from the start ends with its process, at the file's end, and the caller's
    /// restart from the start then loops.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn seek_from_middle_ends_and_restart_loops() {
        let video = Video::open(Input::File(test_clip("seek-loop-test")), 1920, None).unwrap();
        video.seek(2.5, true).unwrap();
        let mut pixels = Vec::new();
        wait_for("the end", || {
            video.take_oldest(&mut pixels);
            video.ended()
        });
        assert!(!video.take_jumped());
        video.seek(0.0, true).unwrap();
        wait_for("the next pass", || {
            video.take_oldest(&mut pixels);
            video.take_jumped()
        });
        assert!(!video.ended());
    }

    /// Without an exact count a file keeps one process per pass: mkv doesn't report one, and
    /// a variable rate doesn't give one.
    #[test]
    fn inexact_frame_count_does_not_loop() {
        let dir = std::env::temp_dir().join("vfx-preview-count-test");
        std::fs::create_dir_all(&dir).unwrap();
        let encode = |name: &str, filter: &str| {
            let clip = dir.join(name);
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
                .arg("testsrc2=size=160x120:rate=25:duration=1")
                .args(["-vf", filter, "-fps_mode", "vfr", "-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .unwrap();
            assert!(made.success());
            Info::probe(Input::File(clip), 160).unwrap().frames_per_pass
        };
        assert_eq!(encode("constant.mp4", "null"), Some(25));
        assert_eq!(encode("constant.mkv", "null"), None);
        let gap_after_12_frames = "settb=1/1000,setpts='(N/25+if(gt(N,12),0.2,0))/TB'";
        assert_eq!(encode("variable.mp4", gap_after_12_frames), None);
    }

    /// A camera's frames look as they do when ffmpeg converts them to RGBA. A still stands in for
    /// the camera.
    #[cfg(gpu_input)]
    #[test]
    #[ignore = "needs ffmpeg and a GPU"]
    fn camera_nv12_shows_ffmpeg_colours() {
        let (_turn, gpu) = crate::test_gpu();
        let clip = test_clip("camera-test");
        // As webcams send them: raw NV12, and MJPEG with twice its chroma, in full range.
        for (format, range) in [("nv12", "tv"), ("yuvj422p", "pc")] {
            let mut info = Info::probe(Input::File(clip.clone()), 1920).unwrap();
            let size = info.size;
            let raw = |filter: &str, pixels: &str| {
                let camera = format!("format={format},setparams=range={range},");
                Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&clip)
                    .args(["-vf", &(camera + filter), "-frames:v", "1"])
                    .args(["-pix_fmt", pixels, "-f", "rawvideo", "-"])
                    .output()
                    .unwrap()
                    .stdout
            };
            info.input = Input::Camera("test".into(), None);
            let filter = |info: &Info| {
                let command = info.decode_command(0.0, Pace::Live);
                let mut args = command.get_args().skip_while(|arg| *arg != "-vf");
                args.nth(1).unwrap().to_str().unwrap().to_owned()
            };
            let expected = raw(&filter(&info), "rgba");
            info.nv12 = true;
            info.full_range = range == "pc";
            let nv12 = raw(&filter(&info), "nv12");
            assert_eq!(nv12.len(), info.buffer_len() * 4);
            let target =
                vfx_core::Frame::new(&gpu, size.0, size.1, wgpu::TextureFormat::Rgba8Unorm);
            Nv12Upload::new(&gpu, size, info.nv12_colour()).draw(&gpu, &nv12, &target);
            let shown = target.read_rgba8(&gpu);
            let off = shown.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
            // The halved chroma changes colours at edges, but not how bright they are.
            let brightness = |rgba: &[u8]| -> Vec<f64> {
                let texels = rgba.as_chunks::<4>().0.iter();
                texels
                    .map(|&[r, g, b, _]| {
                        0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b)
                    })
                    .collect()
            };
            let (ours, theirs) = (brightness(&shown), brightness(&expected));
            let mean = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / ours.len() as f64;
            assert!(
                mean < 1.5,
                "{format}: {mean} levels brighter or darker on average"
            );
            if format == "nv12" {
                let over = off.clone().filter(|&levels| levels > 1).count();
                let share = over as f64 / shown.len() as f64;
                let arm = cfg!(target_arch = "aarch64");
                let largest = off.max().unwrap();
                assert!(largest <= 5, "nv12: {largest} levels off");
                assert!(share < 0.02 || arm, "nv12: {share} over a level off");
            }
        }
    }

    #[cfg(gpu_input)]
    #[test]
    fn nv12_needs_whole_pixels() {
        for size in [(1280, 720), (640, 480), (1920, 1080), (750, 1332)] {
            assert!(nv12_fills_pixels(size), "{size:?}");
        }
        assert!(!nv12_fills_pixels((750, 1334)));
    }

    #[cfg(gpu_input)]
    #[test]
    fn turned_files_go_to_ffmpeg() {
        let clip = test_clip("turned-test");
        let copy = |name: &str, args: &[&str]| {
            let copy = clip.with_file_name(name);
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-y"])
                .args(args)
                .arg("-i")
                .arg(&clip)
                .args(["-c", "copy"])
                .arg(&copy)
                .status()
                .unwrap();
            assert!(made.success());
            let info = Info::probe(Input::File(copy), 1920).unwrap();
            let size = info.size;
            (info.planar.is_some(), info.fitted(size).fit)
        };
        assert_eq!(copy("upright.mp4", &[]), (true, false));
        assert_eq!(copy("flipped.mp4", &["-display_vflip"]), (false, true));
        let turned = copy("turned.mp4", &["-display_rotation", "90"]);
        assert_eq!(turned, (false, true));
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn slow_loop_drops_oldest_frames() {
        let video = Video::open(Input::File(test_clip("queue-test")), 1920, None).unwrap();
        wait_for("the first frame", || video.take_arrived_count() > 0);
        std::thread::sleep(Duration::from_millis(400));
        let arrived = video.take_arrived_count();
        assert!(arrived <= 13, "{arrived} frames in 0.4 s at 25 fps");

        let mut pixels = Vec::new();
        let first = video.take_oldest(&mut pixels).expect("a waiting frame");
        assert!(first > 0.2, "{first} is an old frame");
        assert_eq!(video.position(), first);
        let second = video.take_oldest(&mut pixels).expect("a second one");
        assert_eq!(video.position(), second);
        assert!(
            (second - first - 1.0 / 25.0).abs() < 1e-3,
            "{first} {second}"
        );
    }

    /// One buffer taken in turn from two sizes, as a layer's is when its video changes.
    #[test]
    fn wrong_size_buffer_not_decoded() {
        let clip = test_clip("sizes-test");
        let large = Video::open(Input::File(clip.clone()), 160, None).unwrap();
        let small = Video::open(Input::File(clip), 80, None).unwrap();
        let mut pixels = Vec::new();
        for video in [&large, &small, &large, &small] {
            let size = video.info.buffer_len();
            wait_for("a frame", || video.take_newest(&mut pixels).is_some());
            assert_eq!(pixels.len(), size);
            let free_buffers = &video.state.lock().unwrap().free_buffers;
            assert!(free_buffers.iter().all(|buffer| buffer.len() == size));
        }
    }

    /// A frame's bytes are ffmpeg's plain RGBA decode, in ARGB order.
    #[test]
    fn decoding_keeps_rgba_bytes() {
        let clip = test_clip("bytes-test");
        for side in [160, 80] {
            let info = Info::probe(Input::File(clip.clone()), side).unwrap();
            let (w, h) = info.size;
            let filter = format!("scale={w}:{h},fps={}", info.rate);
            let plain = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&clip)
                .args(["-an", "-vf", &filter, "-frames:v", "1"])
                .args(["-pix_fmt", "rgba", "-f", "rawvideo", "-"])
                .output()
                .unwrap()
                .stdout;

            let video = Video::start_playing(info, None).unwrap();
            let mut pixels = Vec::new();
            wait_for("a frame", || video.take_oldest(&mut pixels).is_some());
            assert_eq!(pixels.len() * 4, plain.len());
            for (p, rgba) in pixels.iter().zip(plain.as_chunks::<4>().0) {
                assert_eq!([p.red, p.green, p.blue, p.alpha], *rgba);
            }
        }
    }
}

#[cfg(test)]
mod record_tests {
    use super::{Encoder, Info, Input, VideoError};
    use std::path::{Path, PathBuf};

    #[test]
    fn encoder_records_mp4() {
        let name = format!("vfx-preview-record-test-{}.mp4", std::process::id());
        let out = std::env::temp_dir().join(name);
        let mut encoder = Encoder::record((64, 48), &out).expect("ffmpeg starts");
        let frame = vec![vfx_core::cpu::Argb::<u8>::default(); 64 * 48];
        let float = vec![0.5f32; 64 * 48 * 4];
        for _ in 0..5 {
            encoder.write(&frame).expect("frame written");
            encoder.write_float(&float).expect("frame written");
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        encoder.finish().expect("ffmpeg finishes");
        let len = std::fs::metadata(&out).expect("file written").len();
        assert!(len > 0, "{len}");
        let _ = std::fs::remove_file(&out);
    }

    /// A recording called `name` with `frames` frames, more than the pipe holds from 6 on, so
    /// ffmpeg is up by then.
    fn recording(name: &str, frames: u32) -> (Encoder, PathBuf) {
        recording_of_size((64, 48), name, frames)
    }

    fn recording_of_size(size: (u32, u32), name: &str, frames: u32) -> (Encoder, PathBuf) {
        let name = format!("vfx-preview-{name}-{}.mp4", std::process::id());
        let out = std::env::temp_dir().join(name);
        let mut encoder = Encoder::record(size, &out).expect("ffmpeg starts");
        let frame = vec![vfx_core::cpu::Argb::<u8>::default(); (size.0 * size.1) as usize];
        for _ in 0..frames {
            encoder.write(&frame).expect("frame written");
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        (encoder, out)
    }

    fn played_size(out: &Path) -> Option<(u32, u32)> {
        let info = Info::probe(Input::File(out.to_path_buf()), 1920);
        info.ok().map(|info| info.size)
    }

    #[test]
    fn early_stop_keeps_file() {
        let (encoder, out) = recording("early-stop", 8);
        assert!(matches!(encoder.finish_playable(&out, true), Ok(None)));
        assert_eq!(played_size(&out), Some((64, 48)));
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn odd_size_is_padded() {
        let (encoder, out) = recording_of_size((63, 47), "odd-size", 8);
        assert!(matches!(encoder.finish_playable(&out, true), Ok(None)));
        assert_eq!(played_size(&out), Some((64, 48)));
        let _ = std::fs::remove_file(&out);
    }

    /// ffmpeg told to stop finishes the file, then exits with an error.
    #[cfg(unix)]
    #[test]
    fn stopped_ffmpeg_keeps_file() {
        let (encoder, out) = recording("stopped", 20);
        let pid = encoder.child.id().to_string();
        let status = std::process::Command::new("kill").arg(pid).status();
        assert!(status.expect("kill runs").success());
        let failure = encoder.finish_playable(&out, true);
        assert!(matches!(failure, Ok(Some(VideoError::EncodeFailed(_)))));
        assert_eq!(played_size(&out), Some((64, 48)));
        let _ = std::fs::remove_file(&out);
    }

    /// A killed ffmpeg leaves a file with no index, which nothing plays.
    #[test]
    fn unplayable_file_is_removed() {
        let (mut encoder, out) = recording("killed", 20);
        encoder.child.kill().expect("killed");
        assert!(encoder.finish_playable(&out, true).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn empty_file_is_removed() {
        let (encoder, out) = recording("empty", 0);
        let failure = encoder.finish_playable(&out, false);
        assert!(matches!(failure, Err(VideoError::NothingRecorded)));
        assert!(!out.exists());
    }
}
