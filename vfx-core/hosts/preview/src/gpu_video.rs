//! Video files decoded on the GPU, without a trip through RAM: pacing, looping and seeking, the same
//! on every platform.
//!
//! A platform's module decodes. It has these, with the errors in its `DecodeError`, whose `may_pass`
//! says that trying again can help:
//!
//! - `Device`: what `Session::open` needs to know of the preview's device, from `device`.
//! - `Session`: a file open for one device, on the worker thread. `open`, `seek` to the keyframe at
//!   or before a time, `read` the next sample in display order with the first at 0, and make a
//!   sample into a `picture`, which a seek saves for the frames it passes over.
//! - `Picture`: a decoded frame. Dropping it gives its memory back.
//! - `Importer`: a picture's [`Planes`](crate::planar::Planes) on the preview's device, on the
//!   render thread.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use vfx_core::{Frame, Gpu};

#[cfg(target_os = "macos")]
use crate::av_foundation as platform;
#[cfg(windows)]
use crate::media_foundation as platform;
use crate::planar::{Colour, PlanarPass};

pub use platform::device;
use platform::{DecodeError, Device, Importer, Picture, Sample, Session};

/// Frames due but not drawn yet, at most, as for a file ffmpeg decodes.
const MAX_DUE: usize = 2;
/// Frames decoded before they are drawn, which cover the seek a loop takes.
const AHEAD: usize = 6;
/// A frame later than this isn't caught up with: playback goes on from it, as after the computer slept.
const MAX_LATE: Duration = Duration::from_secs(1);
/// How often a decoder may be opened again, after it worked and failed or when its device wasn't to
/// be had.
const MAX_REOPENS: u32 = 3;
const REOPEN_DELAY: Duration = Duration::from_millis(200);

/// A file as ffprobe described it.
#[derive(Clone, Debug)]
pub struct Clip {
    pub path: PathBuf,
    /// Even.
    pub size: (u32, u32),
    pub colour: Colour,
    pub fps: f64,
    /// The rate is constant, so frame `n` has the time `n / fps` exactly.
    pub constant_rate: bool,
}

/// Plays a file: orders go in through [`Self::seek`], frames come out of [`Self::draw_oldest`]. It
/// loops by itself.
pub struct Decoder {
    shared: Arc<Shared>,
    clip: Clip,
    importer: Importer,
    pass: Option<PlanarPass>,
    /// While there is no device: since when.
    released: Option<Instant>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct State {
    stop: bool,
    /// The device to decode for, `None` while the preview has none.
    device: Option<Device>,
    /// Bumped when the preview's device changes.
    epoch: u64,
    /// Where to play from, and how often that was asked.
    target: f64,
    seeks: u64,
    playing: bool,
    /// Oldest first, at most [`AHEAD`]. A pause keeps them.
    queue: VecDeque<Decoded>,
    /// The instant at which `run_time` 0 was due, set when playback has its first frame.
    clock: Option<Instant>,
    /// The time of the frame last drawn, or where the last seek landed.
    position: f64,
    /// [`Decoded::run_time`] at `position`.
    run_position: f64,
    /// A frame was drawn since the last seek.
    drawn: bool,
    duration: f64,
    /// Playback went somewhere by itself: to the start at the end, or past time it didn't play.
    jumped: bool,
    arrived: u64,
    failed: Option<DecodeError>,
}

struct Decoded {
    picture: Picture,
    /// In the file. For a frame on screen since before a seek's target, the target.
    time: f64,
    /// Since the last seek, over every loop.
    run_time: f64,
}

impl Decoder {
    /// Starts playing `clip` from its start, for `device`.
    pub fn start(clip: Clip, device: Device, duration: f64) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                stop: false,
                device: Some(device),
                epoch: 0,
                target: 0.0,
                seeks: 1,
                playing: true,
                queue: VecDeque::new(),
                clock: None,
                position: 0.0,
                run_position: 0.0,
                drawn: false,
                duration,
                jumped: false,
                arrived: 0,
                failed: None,
            }),
            wake: Condvar::new(),
        });
        let worker = Worker {
            clip: clip.clone(),
            shared: Arc::clone(&shared),
        };
        std::thread::Builder::new()
            .name("video decoder".into())
            .spawn(move || worker.run())?;
        Ok(Self {
            shared,
            clip,
            importer: Importer::default(),
            pass: None,
            released: None,
        })
    }

    /// Goes to `position`, playing on or showing just that frame.
    pub fn seek(&self, position: f64, play: bool) {
        let mut s = self.shared.lock();
        // The frame drawn last is still up, and the next ones are waiting.
        let stays = s.drawn && position == s.position;
        if stays && s.playing != play {
            s.playing = play;
            s.clock = None;
        } else {
            s.go_to(position, play);
        }
        drop(s);
        self.shared.wake.notify_all();
    }

    /// Plays as if `slept` had passed at once.
    #[cfg(test)]
    pub fn advance_clock(&self, slept: Duration) {
        let mut s = self.shared.lock();
        s.clock = s.clock.and_then(|clock| clock.checked_sub(slept));
    }

    /// Why this file can't play here, once that is known.
    pub fn take_failure(&self) -> Option<DecodeError> {
        self.shared.lock().failed.take()
    }

    pub fn position(&self) -> f64 {
        self.shared.lock().position
    }

    pub fn playing(&self) -> bool {
        self.shared.lock().playing
    }

    /// Whether playback jumped by itself since the last call. It says so once a frame from there
    /// is drawn, whose time is the new [`Self::position`].
    pub fn take_jumped(&self) -> bool {
        let mut s = self.shared.lock();
        s.drawn && std::mem::take(&mut s.jumped)
    }

    /// Frames that came due since the last call, drawn or not.
    pub fn take_arrived_count(&self) -> u64 {
        std::mem::take(&mut self.shared.lock().arrived)
    }

    /// Draws the oldest frame that is due into `target` and returns its time.
    pub fn draw_oldest(&mut self, gpu: &Gpu, target: &Frame) -> Option<f64> {
        // Runs the callbacks that free shared textures.
        let _ = vfx_core::poll_device(&gpu.device, wgpu::PollType::Poll);
        let mut s = self.shared.lock();
        let Decoded { picture, time, .. } = s.take_due(Instant::now())?;
        drop(s);
        self.shared.wake.notify_all();

        let planes = match self.importer.planes(gpu, &picture, self.clip.size) {
            Ok(planes) => planes,
            Err(e) => {
                let mut s = self.shared.lock();
                s.failed = Some(e);
                s.stop = true;
                drop(s);
                self.shared.wake.notify_all();
                return None;
            }
        };
        let size = (target.width, target.height);
        let (source, colour) = (self.clip.size, self.clip.colour);
        let pass = match self.pass.take() {
            Some(pass) if pass.fits(source, size, colour) => pass,
            _ => PlanarPass::new(gpu, source, size, colour),
        };
        pass.draw(gpu, &planes, target);
        self.pass = Some(pass);
        gpu.queue.on_submitted_work_done(move || drop(picture));
        Some(time)
    }

    /// Drops everything on the preview's device, and the decoder's own, before that device goes.
    pub fn release_device(&mut self) {
        self.importer = Importer::default();
        self.pass = None;
        self.released = Some(Instant::now());
        let mut s = self.shared.lock();
        s.device = None;
        s.epoch += 1;
        s.queue.clear();
        drop(s);
        self.shared.wake.notify_all();
    }

    /// Goes on for a new device, as far into the file as the time without one took.
    pub fn use_device(&mut self, device: Device) {
        let gap = (self.released.take()).map_or(0.0, |since| since.elapsed().as_secs_f64());
        let mut s = self.shared.lock();
        s.device = Some(device);
        s.epoch += 1;
        let playing = s.playing;
        let position = match playing {
            true => (s.position + gap) % s.duration,
            false => s.position,
        };
        s.go_to(position, playing);
        s.jumped = playing;
        drop(s);
        self.shared.wake.notify_all();
    }
}

impl Drop for Decoder {
    /// Doesn't wait for the worker, which has nothing of the preview's device and may be inside a
    /// call that takes long.
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_all();
    }
}

impl State {
    fn go_to(&mut self, position: f64, play: bool) {
        self.target = position;
        self.position = position;
        self.run_position = 0.0;
        self.seeks += 1;
        self.playing = play;
        self.drawn = false;
        self.jumped = false;
        self.clock = None;
        self.queue.clear();
    }

    /// The oldest frame due at `now`. While paused that is the first after a seek, and no other.
    fn take_due(&mut self, now: Instant) -> Option<Decoded> {
        if self.playing {
            let first = Duration::from_secs_f64(self.queue.front()?.run_time);
            let clock_at = |run_time| now.checked_sub(run_time).unwrap_or(now);
            // Playback starts at `position`, as the sound does, however long that frame stays.
            let start = Duration::from_secs_f64(self.run_position);
            let clock = *self.clock.get_or_insert(clock_at(start));
            if now.saturating_duration_since(clock + first) > MAX_LATE {
                self.clock = Some(clock_at(first));
                self.jumped = true;
            }
            self.drop_late(now);
            if self.time_until_due(0, now)? > Duration::ZERO {
                return None;
            }
        } else if self.drawn {
            return None;
        }
        let frame = self.queue.pop_front()?;
        self.arrived += 1;
        self.jumped |= self.drawn && frame.time < self.position;
        self.position = frame.time;
        self.run_position = frame.run_time;
        self.drawn = true;
        Some(frame)
    }

    /// How long after `now` the frame at `index` of the queue is due, by a clock that is set.
    fn time_until_due(&self, index: usize, now: Instant) -> Option<Duration> {
        let due = self.clock? + Duration::from_secs_f64(self.queue.get(index)?.run_time);
        Some(due.saturating_duration_since(now))
    }

    /// Drops the oldest frames while more than [`MAX_DUE`] are due, as a render loop that draws too
    /// seldom leaves them, and returns when the next one goes. After a gap of [`MAX_LATE`] it drops
    /// none: [`Self::take_due`] goes on from there.
    fn drop_late(&mut self, now: Instant) -> Option<Duration> {
        while self.playing {
            let first = self.clock? + Duration::from_secs_f64(self.queue.front()?.run_time);
            if now.saturating_duration_since(first) > MAX_LATE {
                break;
            }
            let wait = self.time_until_due(MAX_DUE, now)?;
            if wait > Duration::ZERO {
                return Some(wait);
            }
            self.queue.pop_front();
            self.arrived += 1;
        }
        None
    }

    /// Whether the worker should decode another frame.
    fn wants_frame(&self) -> bool {
        match self.playing {
            true => self.queue.len() < AHEAD,
            false => !self.drawn && self.queue.is_empty(),
        }
    }
}

struct Worker {
    clip: Clip,
    shared: Arc<Shared>,
}

/// Where a session is in its file.
#[derive(Default)]
struct Progress {
    /// Frames before this time are decoded and passed over.
    from: f64,
    /// A frame's time in the file plus this is its [`Decoded::run_time`].
    run_time_offset: f64,
    /// The end of the last frame read in this pass.
    end: f64,
    /// Read already, to find that the frame before it was the one on screen.
    next: Option<Sample>,
}

impl Worker {
    fn run(self) {
        let mut reopens = 0;
        loop {
            let (device, epoch) = {
                let mut s = self.shared.lock();
                loop {
                    if s.stop {
                        return;
                    }
                    if let Some(device) = s.device {
                        break (device, s.epoch);
                    }
                    s = self.shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            };
            let mut delivered = false;
            let played = self.play(device, epoch, &mut delivered);
            let mut s = self.shared.lock();
            let Err(why) = played else { continue };
            if s.epoch != epoch || s.stop {
                continue;
            }
            // A driver reset reaches this device before the preview has seen its own.
            if (delivered || why.may_pass()) && reopens < MAX_REOPENS {
                reopens += 1;
                let (position, playing) = (s.position, s.playing);
                s.go_to(position, playing);
                s.jumped = playing;
                drop(s);
                eprintln!("preview: video decoder: {why}, opening it again");
                std::thread::sleep(REOPEN_DELAY);
                continue;
            }
            s.failed = Some(why);
            return;
        }
    }

    /// Plays on one device until told to stop or to change it.
    fn play(&self, device: Device, epoch: u64, delivered: &mut bool) -> Result<(), DecodeError> {
        let mut session = Session::open(&self.clip, device)?;
        let mut progress = Progress::default();
        let mut seeks = 0;
        loop {
            let mut s = self.shared.lock();
            if s.stop || s.epoch != epoch {
                return Ok(());
            }
            if s.seeks != seeks {
                seeks = s.seeks;
                let target = s.target;
                drop(s);
                progress = Progress {
                    from: target,
                    run_time_offset: -target,
                    ..Progress::default()
                };
                session.seek(target)?;
                continue;
            }
            let next_drop = s.drop_late(Instant::now());
            if !s.wants_frame() {
                match next_drop {
                    Some(wait) => drop(self.shared.wake.wait_timeout(s, wait)),
                    None => drop(self.shared.wake.wait(s)),
                }
                continue;
            }
            drop(s);
            let changed = |s: &State| s.stop || s.epoch != epoch || s.seeks != seeks;
            let decoded =
                self.decode(&mut session, &mut progress, || changed(&self.shared.lock()))?;
            let mut s = self.shared.lock();
            if let Some(frame) = decoded
                && !changed(&s)
            {
                s.queue.push_back(frame);
                *delivered = true;
            }
        }
    }

    /// The next frame, from the start again after the end. `None` when `orders_changed` first.
    fn decode(
        &self,
        session: &mut Session,
        progress: &mut Progress,
        orders_changed: impl Fn() -> bool,
    ) -> Result<Option<Decoded>, DecodeError> {
        let half_frame = 0.5 / self.clip.fps;
        let mut passed_over: Option<(Sample, f64)> = None;
        // Where the search for the frame starts, further back each time a seek lands past it.
        let (mut start, mut back) = (progress.from, 1.0);
        let (sample, time) = loop {
            if orders_changed() {
                return Ok(None);
            }
            let read = match progress.next.take() {
                Some(next) => Some(next),
                None => session.read()?,
            };
            let Some(sample) = read else {
                // A seek past the last frame shows that one: the sound can go on after it.
                if let Some((last, time)) = passed_over.take() {
                    progress.run_time_offset = -time;
                    break (last, time);
                }
                if progress.end > 0.0 {
                    progress.run_time_offset += progress.end;
                    progress.end = 0.0;
                    progress.from = 0.0;
                    session.seek(0.0)?;
                } else if start > 0.0 {
                    start = (progress.from - back).max(0.0);
                    back *= 4.0;
                    session.seek(start)?;
                } else {
                    return Err(DecodeError::Empty);
                }
                continue;
            };
            let time = self.on_grid(sample.time);
            if time < progress.from - half_frame {
                passed_over = Some((sample, time));
                continue;
            }
            if time > progress.from + half_frame && progress.from > 0.0 {
                if let Some((held, _)) = passed_over.take() {
                    progress.next = Some(sample);
                    break (held, progress.from);
                }
                if start > 0.0 {
                    start = (progress.from - back).max(0.0);
                    back *= 4.0;
                    session.seek(start)?;
                    continue;
                }
            }
            break (sample, time);
        };
        progress.end = time + 1.0 / self.clip.fps;
        // Reached, so every frame from here on is wanted.
        progress.from = 0.0;
        Ok(Some(Decoded {
            picture: session.picture(sample)?,
            time,
            run_time: (progress.run_time_offset + time).max(0.0),
        }))
    }

    /// `time` as a constant rate has it exactly.
    fn on_grid(&self, time: f64) -> f64 {
        match self.clip.constant_rate {
            true => (time * self.clip.fps).round() / self.clip.fps,
            false => time,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::Command;

    use super::*;
    use crate::video::{Info, Input, Video};
    use vfx_core::cpu::Argb;

    /// ffmpeg's colours round another way on ARM, by up to this.
    const LEVELS: u8 = if cfg!(target_arch = "aarch64") { 2 } else { 0 };

    /// The largest difference where the picture is scaled or 10 bit.
    const MAX_LEVELS: u8 = if cfg!(target_arch = "aarch64") { 4 } else { 5 };

    /// A device that takes the decoder's pictures.
    #[cfg(target_os = "macos")]
    fn planar_gpu() -> Gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            ..Default::default()
        }))
        .unwrap();
        Gpu::from_parts(device, queue)
    }

    /// A D3D12 device that takes the decoder's pictures, on the adapter
    /// `WGPU_ADAPTER_NAME` names.
    #[cfg(windows)]
    fn planar_gpu() -> Gpu {
        let request = vfx_core::device::DeviceRequest {
            order: vec![vfx_core::device::Backend::Dx12],
            ..vfx_core::device::DeviceRequest::from_env()
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters =
            pollster::block_on(vfx_core::device::adapters(&instance, &request, |_| true));
        let adapter = adapters.first().expect("a D3D12 adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_FORMAT_NV12
                | wgpu::Features::TEXTURE_FORMAT_P010
                | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            ..Default::default()
        }))
        .unwrap();
        Gpu::from_parts(device, queue)
    }

    fn pixels(args: &[&str]) -> &'static str {
        match args.contains(&"main10") {
            true => "yuv420p10le",
            false => "yuv420p",
        }
    }

    /// A moving picture, encoded with `args`.
    fn clip(name: &str, source: &str, args: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join("vfx-preview-decoder");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
            .args(args)
            .args(["-pix_fmt", pixels(args)])
            .arg(&path)
            .status()
            .unwrap();
        assert!(made.success());
        path
    }

    const SMALL: &str = "testsrc2=size=640x360:rate=25:duration=3";

    fn eventually<T>(what: &str, mut ready: impl FnMut() -> Option<T>) -> T {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(value) = ready() {
                return value;
            }
            assert!(Instant::now() < until, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The file on the GPU's decoder, with the frame it draws into.
    struct Player {
        gpu: Gpu,
        video: Video,
        target: Frame,
    }

    impl Player {
        fn open(path: &Path) -> Self {
            let gpu = planar_gpu();
            let info = Info::probe(Input::File(path.to_path_buf()), 1920).unwrap();
            let (w, h) = info.size;
            let target = Frame::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
            let video = Video::start_on_gpu(info, &gpu).expect("a file the GPU decodes");
            Self { gpu, video, target }
        }

        /// The time of the next frame.
        fn next(&mut self) -> f64 {
            eventually("a frame", || {
                let time = self.video.draw_oldest(&self.gpu, &self.target);
                assert!(self.video.on_gpu(), "it fell back to ffmpeg");
                time
            })
        }

        fn rgba(&self) -> Vec<u8> {
            self.target.read_rgba8(&self.gpu)
        }
    }

    /// The first `count` frames as ffmpeg converts them.
    fn ffmpeg_frames(path: &Path, (w, h): (u32, u32), count: usize) -> Vec<Vec<u8>> {
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-an", "-vf", &format!("scale={w}:{h},format=rgba")])
            .args(["-frames:v", &count.to_string()])
            .args(["-pix_fmt", "rgba", "-f", "rawvideo", "-"])
            .output()
            .unwrap();
        (out.stdout.chunks((w * h * 4) as usize))
            .map(<[u8]>::to_vec)
            .collect()
    }

    /// How many values differ by more than one level, and the largest difference.
    fn difference(a: &[u8], b: &[u8]) -> (usize, u8) {
        assert_eq!(a.len(), b.len());
        let off = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
        (off.clone().filter(|&d| d > 1).count(), off.max().unwrap())
    }

    /// The [`difference`] to ffmpeg of each of `frames`, sought while paused.
    fn compare(path: &Path, frames: &[usize]) -> Vec<(usize, u8)> {
        let mut player = Player::open(path);
        let (size, fps) = (player.video.info.size, player.video.info.fps);
        let expected = ffmpeg_frames(path, size, frames.iter().max().unwrap() + 1);
        (frames.iter())
            .map(|&n| {
                let time = n as f64 / fps;
                player.video.seek(time, false).unwrap();
                let shown = player.next();
                assert!((shown - time).abs() < 1e-6, "frame {n}: {shown} for {time}");
                difference(&player.rgba(), &expected[n])
            })
            .collect()
    }

    mod decoded_bytes {
        use super::*;

        fn assert_equal_ffmpeg(name: &str, source: &str, args: &[&str]) {
            let _turn = crate::test_gpu();
            let path = clip(name, source, args);
            let frames = [0, 1, 37, 36, 74];
            for (n, off) in frames.into_iter().zip(compare(&path, &frames)) {
                assert!((0..=LEVELS).contains(&off.1), "frame {n}: {off:?}");
            }
        }

        /// At most `share` of a frame's values are more than one level from ffmpeg's. On ARM
        /// ffmpeg's own are up to three levels dark, so there only the largest difference counts.
        fn assert_near_ffmpeg(path: &Path, frames: &[usize], share: f64) {
            let (w, h) = Info::probe(Input::File(path.into()), 1920).unwrap().size;
            for (over, largest) in compare(path, frames) {
                let over = over as f64 / f64::from(w * h * 3);
                assert!(largest <= MAX_LEVELS, "{largest} levels off");
                assert!(
                    over < share || cfg!(target_arch = "aarch64"),
                    "{over} of the values are more than one level off"
                );
            }
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn untagged_h264_equals_ffmpeg() {
            assert_equal_ffmpeg("untagged.mp4", SMALL, &["-c:v", "libx264"]);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn bt709_equals_ffmpeg() {
            let args = ["-c:v", "libx264", "-colorspace", "bt709"];
            assert_equal_ffmpeg("bt709.mp4", SMALL, &args);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn full_range_equals_ffmpeg() {
            let tags = "h264_metadata=matrix_coefficients=1:video_full_range_flag=1";
            assert_equal_ffmpeg("full.mp4", SMALL, &["-c:v", "libx264", "-bsf:v", tags]);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.265"]
        fn h265_equals_ffmpeg() {
            assert_equal_ffmpeg("h265.mp4", SMALL, &["-c:v", "libx265", "-tag:v", "hvc1"]);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.265"]
        fn ten_bit_near_ffmpeg() {
            let _turn = crate::test_gpu();
            let args = ["-c:v", "libx265", "-tag:v", "hvc1", "-profile:v", "main10"];
            let path = clip("ten.mp4", SMALL, &args);
            assert_near_ffmpeg(&path, &[0, 37], 0.01);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn cropped_height_equals_ffmpeg() {
            let source = "testsrc2=size=1280x546:rate=30000/1001:duration=3";
            assert_equal_ffmpeg("cropped.mp4", source, &["-c:v", "libx264"]);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn scaled_4k_near_ffmpeg() {
            let _turn = crate::test_gpu();
            let source = "testsrc2=size=3840x2160:rate=25:duration=1";
            let path = clip(
                "4k.mp4",
                source,
                &["-c:v", "libx264", "-preset", "ultrafast"],
            );
            assert_near_ffmpeg(&path, &[0, 13], 0.005);
        }
    }

    mod playback {
        use super::*;

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn loop_goes_on_at_first_frame() {
            let _turn = crate::test_gpu();
            let path = clip("loop.mp4", SMALL, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            assert_eq!(player.next(), 0.0);
            let started = Instant::now();
            for n in 1..80 {
                let (time, expected) = (player.next(), f64::from(n % 75) / 25.0);
                assert!((time - expected).abs() < 1e-9, "frame {n}: {time}");
            }
            let took = started.elapsed().as_secs_f64();
            assert!((took - 79.0 / 25.0).abs() < 0.1, "79 frames took {took} s");
            assert!(player.video.take_jumped());
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn resume_shows_next_frame() {
            let _turn = crate::test_gpu();
            let path = clip("pause.mp4", SMALL, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            let shown = (0..10).map(|_| player.next()).last().unwrap();
            player.video.seek(shown, false).unwrap();
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(player.video.draw_oldest(&player.gpu, &player.target), None);
            assert_eq!(player.video.position(), shown);
            player.video.seek(shown, true).unwrap();
            for n in 1..6 {
                let time = player.next();
                assert!((time - shown - f64::from(n) / 25.0).abs() < 1e-9, "{time}");
            }
        }

        /// The rate of the last frames is far above the average.
        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn pause_near_variable_end_stays() {
            let _turn = crate::test_gpu();
            let fast_end = "settb=1/1000,setpts='if(lt(N,20),N/10,2+(N-20)/60)/TB'";
            let args = ["-vf", fast_end, "-fps_mode", "vfr", "-c:v", "libx264"];
            let path = clip("fast-end.mp4", SMALL, &args);
            let mut player = Player::open(&path);
            player.video.seek(2.5, true).unwrap();
            let shown = eventually("the last frames", || {
                let time = player.next();
                (time > 2.88).then_some(time)
            });
            player.video.seek(shown, false).unwrap();
            assert_eq!(player.video.position(), shown);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn slow_draws_keep_time() {
            let _turn = crate::test_gpu();
            let source = "testsrc2=size=640x360:rate=60:duration=8";
            let path = clip("slow-draws.mp4", source, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            let first = player.next();
            let started = Instant::now();
            // Long enough for a lag of a sixth of the time to pass `MAX_LATE`.
            while started.elapsed() < Duration::from_secs(7) {
                std::thread::sleep(Duration::from_millis(100));
                let time = player.next() - first;
                let late = started.elapsed().as_secs_f64() - time;
                assert!(late.abs() < 0.1, "{late} s behind after {time} s");
            }
            assert!(!player.video.take_jumped());
        }

        /// The clock counts the time the computer slept.
        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn sleep_resumes_at_next_frame() {
            let _turn = crate::test_gpu();
            let path = clip("sleep.mp4", SMALL, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            let shown = (0..5).map(|_| player.next()).last().unwrap();
            player.video.advance_clock(Duration::from_secs(60));
            let time = player.next();
            assert!(
                (time - shown - 1.0 / 25.0).abs() < 1e-9,
                "{time} after {shown}"
            );
            assert!(player.video.take_jumped());
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn seek_past_end_shows_last_frame() {
            let _turn = crate::test_gpu();
            let path = clip("end.mp4", SMALL, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            player.video.seek(100.0, false).unwrap();
            assert!((player.next() - 74.0 / 25.0).abs() < 1e-9);
        }

        /// The sound goes on for 3 s after the picture.
        fn long_sound() -> PathBuf {
            let args = ["-c:v", "libx264", "-c:a", "aac"];
            let sound = ["-f", "lavfi", "-i", "sine=duration=6"];
            clip("sound.mp4", SMALL, &[&sound[..], &args].concat())
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn seek_past_picture_end_shows_last_frame() {
            let _turn = crate::test_gpu();
            let mut player = Player::open(&long_sound());
            player.video.seek(5.0, false).unwrap();
            assert!((player.next() - 74.0 / 25.0).abs() < 1e-9);
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn loop_keeps_time_after_seek_past_end() {
            let _turn = crate::test_gpu();
            let mut player = Player::open(&long_sound());
            player.video.seek(5.0, true).unwrap();
            assert!((player.next() - 74.0 / 25.0).abs() < 1e-9);
            let started = Instant::now();
            for n in 0..25 {
                assert!((player.next() - f64::from(n) / 25.0).abs() < 1e-9);
            }
            let took = started.elapsed().as_secs_f64();
            assert!((took - 1.0).abs() < 0.1, "25 frames took {took} s");
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn new_device_shows_paused_frame() {
            let _turn = crate::test_gpu();
            let path = clip("device.mp4", SMALL, &["-c:v", "libx264"]);
            let mut player = Player::open(&path);
            player.video.seek(1.2, false).unwrap();
            player.next();
            let picture = player.rgba();
            player.video.release_device();
            player.gpu = planar_gpu();
            let (w, h) = player.video.info.size;
            player.target = Frame::new(&player.gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
            player.video.use_device(&player.gpu);
            assert!((player.next() - 1.2).abs() < 1e-9);
            assert!(picture == player.rgba(), "another picture");
            assert!(!player.video.take_jumped());
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn variable_rate_keeps_timestamps() {
            let _turn = crate::test_gpu();
            let gap = "settb=1/1000,setpts='(N/25+if(gt(N,12),0.2,0))/TB'";
            let args = ["-vf", gap, "-fps_mode", "vfr", "-c:v", "libx264"];
            let path = clip("variable.mp4", SMALL, &args);
            let mut player = Player::open(&path);
            // The first draw is slow: played, the frames behind it would come too late.
            player.video.seek(0.0, false).unwrap();
            assert_eq!(player.next(), 0.0);
            player.video.seek(0.0, true).unwrap();
            let times: Vec<f64> = (1..15).map(|_| player.next()).collect();
            assert!((times[11] - 0.48).abs() < 2e-3, "{times:?}");
            assert!((times[12] - 0.72).abs() < 2e-3, "{times:?}");
        }

        #[test]
        #[ignore = "needs ffmpeg and a GPU that decodes H.264"]
        fn held_frame_keeps_duration() {
            let _turn = crate::test_gpu();
            let hold = "settb=1/1000,setpts='(N/25+if(gt(N,12),1,0))/TB'";
            let args = ["-vf", hold, "-fps_mode", "vfr", "-c:v", "libx264"];
            let path = clip("held.mp4", SMALL, &args);
            let mut player = Player::open(&path);
            // On screen from 0.48 to 1.52.
            player.video.seek(0.72, true).unwrap();
            assert_eq!(player.next(), 0.72);
            let held = Instant::now();
            let expected = ffmpeg_frames(&path, (640, 360), 13);
            assert_eq!(difference(&player.rgba(), &expected[12]), (0, 0));
            assert!((player.next() - 1.52).abs() < 2e-3);
            let shown = held.elapsed().as_secs_f64();
            assert!((shown - 0.8).abs() < 0.1, "held for {shown} s");

            player.video.seek(0.72, true).unwrap();
            assert_eq!(player.next(), 0.72);
            player.video.seek(0.72, false).unwrap();
            player.video.seek(0.72, true).unwrap();
            let resumed = Instant::now();
            assert!((player.next() - 1.52).abs() < 2e-3);
            let shown = resumed.elapsed().as_secs_f64();
            assert!(
                (shown - 0.8).abs() < 0.1,
                "held for {shown} s after a pause"
            );
        }

        /// Media Foundation has no reader for NUT.
        #[test]
        #[ignore = "needs ffmpeg and a GPU"]
        fn unreadable_file_falls_back_to_ffmpeg() {
            let _turn = crate::test_gpu();
            let path = clip("other.nut", SMALL, &["-c:v", "libx264"]);
            let gpu = planar_gpu();
            let info = Info::probe(Input::File(path), 1920).unwrap();
            let target = Frame::new(&gpu, 640, 360, wgpu::TextureFormat::Rgba8Unorm);
            let mut video = Video::start_on_gpu(info, &gpu).unwrap();
            eventually("the fallback", || {
                video.draw_oldest(&gpu, &target);
                (!video.on_gpu()).then_some(())
            });
            assert!(!video.take_jumped(), "before ffmpeg's first frame");
            let mut pixels: Vec<Argb<u8>> = Vec::new();
            assert_eq!(
                eventually("a frame", || video.take_oldest(&mut pixels)),
                0.0
            );
            assert!(video.take_jumped(), "the sound goes on ahead");
        }
    }
}
