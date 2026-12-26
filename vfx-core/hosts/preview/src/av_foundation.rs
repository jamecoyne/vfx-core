//! Video files decoded by AVFoundation on macOS. The hardware decoder's pictures stay in GPU
//! memory: each is an IOSurface whose luma and chroma planes wgpu samples, with no copy.
//!
//! This only decodes. [`crate::gpu_video`] paces and loops.

use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;
use objc2_av_foundation::{
    AVAssetReader, AVAssetReaderStatus, AVAssetReaderTrackOutput, AVAssetTrack, AVMediaTypeVideo,
    AVURLAsset,
};
use objc2_core_foundation::{CFRetained, CFString};
use objc2_core_media::{CMTime, CMTimeRange, kCMTimePositiveInfinity};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetHeightOfPlane, CVPixelBufferGetIOSurface,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidthOfPlane,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
};
use objc2_foundation::{NSDictionary, NSNumber, NSString, NSURL};
use vfx_core::Gpu;
use vfx_core::wgpu;

use crate::gpu_video::Clip;
use crate::metal_surface::{self, ImportError};
use crate::planar::{Colour, Planes};

/// Why a file doesn't open or a picture can't be shown.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("the path isn't one a URL can hold")]
    Path,
    #[error("no video track")]
    NoTrack,
    #[error("AVFoundation can't decode this file: {0}")]
    Decode(String),
    #[error("the picture isn't in GPU memory")]
    NoSurface,
    #[error(transparent)]
    Import(#[from] ImportError),
    #[error("its pictures are {0:?} pixels, not the size ffprobe gave")]
    Size((u32, u32)),
    #[error("it has no frames")]
    Empty,
}

impl DecodeError {
    /// AVFoundation opens a file without a device, so every error is final.
    pub fn may_pass(&self) -> bool {
        false
    }
}

/// AVFoundation decodes the same for every device.
#[derive(Clone, Copy)]
pub struct Device;

pub fn device(_: &Gpu) -> Device {
    Device
}

/// A file's pictures in order.
pub struct Session {
    asset: Retained<AVURLAsset>,
    track: Retained<AVAssetTrack>,
    size: (u32, u32),
    colour: Colour,
    /// The first picture's time in the file, which the others count from.
    start: f64,
    /// Where the track ends, from its first picture.
    duration: f64,
    /// Seconds a picture is shown.
    frame_time: f64,
    reader: Reader,
    /// The first picture, read to learn `start`.
    first: Option<CFRetained<CVPixelBuffer>>,
}

struct Reader {
    reader: Retained<AVAssetReader>,
    output: Retained<AVAssetReaderTrackOutput>,
}

/// A picture, and its time from the file's first in seconds.
pub struct Sample {
    picture: Picture,
    pub time: f64,
}

/// A decoded picture. The decoder doesn't reuse its memory until this is dropped.
pub struct Picture(CFRetained<CVPixelBuffer>);

// SAFETY: a pixel buffer's reference count is atomic, and nothing writes to a decoded picture.
unsafe impl Send for Picture {}

impl Session {
    /// Opens `clip` at its first picture.
    pub fn open(clip: &Clip, _: Device) -> Result<Self, DecodeError> {
        autoreleasepool(|_| {
            // SAFETY: plain getters on a loaded track.
            let (asset, track, range, rate) = unsafe {
                let (asset, track) = video_track(clip)?;
                let (range, rate) = (track.timeRange(), f64::from(track.nominalFrameRate()));
                (asset, track, range, rate)
            };
            let mut reader = Reader::open(&asset, &track, clip.colour, None)?;
            let (first, start) = reader.next()?.ok_or(DecodeError::Empty)?;
            // SAFETY: plain functions of numbers.
            let end = unsafe { range.start.seconds() + range.duration.seconds() };
            Ok(Self {
                asset,
                track,
                size: clip.size,
                colour: clip.colour,
                start,
                duration: end - start,
                frame_time: if rate > 0.0 { 1.0 / rate } else { 0.0 },
                reader,
                first: Some(first),
            })
        })
    }

    /// Goes to the picture shown at `time`, or to one shortly before it. A
    /// reader only reads forward, so this opens another.
    pub fn seek(&mut self, time: f64) -> Result<(), DecodeError> {
        let from = (time.min(self.duration) - self.frame_time).max(0.0);
        let from = (from > 0.0).then_some(self.start + from);
        self.first = None;
        // The pool also takes what the last reader leaves behind.
        autoreleasepool(|_| {
            self.reader = Reader::open(&self.asset, &self.track, self.colour, from)?;
            Ok(())
        })
    }

    /// The next picture. It waits for the decoder.
    pub fn read(&mut self) -> Result<Option<Sample>, DecodeError> {
        let (buffer, time) = match self.first.take() {
            Some(first) => (first, self.start),
            None => match self.reader.next()? {
                Some(next) => next,
                None => return Ok(None),
            },
        };
        Ok(Some(Sample {
            picture: Picture(buffer),
            time: time - self.start,
        }))
    }

    pub fn picture(&mut self, sample: Sample) -> Result<Picture, DecodeError> {
        match sample.picture.size() {
            size if size == self.size => Ok(sample.picture),
            size => Err(DecodeError::Size(size)),
        }
    }
}

/// The file and its first video track.
///
/// # Safety
/// Called inside an autorelease pool.
unsafe fn video_track(
    clip: &Clip,
) -> Result<(Retained<AVURLAsset>, Retained<AVAssetTrack>), DecodeError> {
    let path = clip.path.to_str().ok_or(DecodeError::Path)?;
    // SAFETY: plain calls on objects made here.
    unsafe {
        let url = NSURL::fileURLWithPath(&NSString::from_str(path));
        let asset = AVURLAsset::URLAssetWithURL_options(&url, None);
        let video = AVMediaTypeVideo.ok_or(DecodeError::NoTrack)?;
        #[expect(deprecated, reason = "the replacement calls back on another thread")]
        let track = asset.tracksWithMediaType(video).firstObject();
        Ok((asset, track.ok_or(DecodeError::NoTrack)?))
    }
}

impl Reader {
    /// Reads `track` from the picture at or after `from` seconds in the file.
    fn open(
        asset: &AVURLAsset,
        track: &AVAssetTrack,
        colour: Colour,
        from: Option<f64>,
    ) -> Result<Self, DecodeError> {
        // SAFETY: plain calls on objects made here or by `video_track`, on one
        // thread. The settings hold a number, a boolean and an empty dictionary
        // under keys that take those.
        autoreleasepool(|_| unsafe {
            let reader = AVAssetReader::assetReaderWithAsset_error(asset)
                .map_err(|e| DecodeError::Decode(e.localizedDescription().to_string()))?;
            let output = AVAssetReaderTrackOutput::initWithTrack_outputSettings(
                AVAssetReaderTrackOutput::alloc(),
                track,
                Some(&picture_settings(colour)),
            );
            output.setAlwaysCopiesSampleData(false);
            if !reader.canAddOutput(&output) {
                return Err(DecodeError::Decode("it has no output in two planes".into()));
            }
            reader.addOutput(&output);
            if let Some(from) = from {
                reader.setTimeRange(CMTimeRange {
                    start: CMTime::with_seconds(from, 600_000),
                    duration: kCMTimePositiveInfinity,
                });
            }
            let opened = Self { reader, output };
            match opened.reader.startReading() {
                true => Ok(opened),
                false => Err(opened.failure()),
            }
        })
    }

    fn next(&mut self) -> Result<Option<(CFRetained<CVPixelBuffer>, f64)>, DecodeError> {
        autoreleasepool(|_| {
            loop {
                // SAFETY: the output was added to a reader that is reading.
                let Some(sample) = (unsafe { self.output.copyNextSampleBuffer() }) else {
                    // SAFETY: a plain getter.
                    return match unsafe { self.reader.status() } {
                        AVAssetReaderStatus::Failed => Err(self.failure()),
                        _ => Ok(None),
                    };
                };
                // SAFETY: plain getters on a live sample.
                let (image, time) = unsafe {
                    let time = sample.presentation_time_stamp().seconds();
                    (sample.image_buffer(), time)
                };
                // A sample may hold only a marker, such as an edit's gap.
                if let Some(buffer) = image {
                    return Ok(Some((buffer, time)));
                }
            }
        })
    }

    fn failure(&self) -> DecodeError {
        // SAFETY: a plain getter.
        let error = unsafe { self.reader.error() };
        DecodeError::Decode(error.map_or("no reason given".into(), |e| {
            e.localizedDescription().to_string()
        }))
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // SAFETY: a reader may be cancelled at any time after it started.
        unsafe { self.reader.cancelReading() };
    }
}

#[derive(Default)]
pub struct Importer {}

impl Importer {
    pub fn planes(
        &mut self,
        gpu: &Gpu,
        picture: &Picture,
        _: (u32, u32),
    ) -> Result<Planes, DecodeError> {
        picture.planes(gpu)
    }
}

impl Picture {
    fn size(&self) -> (u32, u32) {
        (
            CVPixelBufferGetWidthOfPlane(&self.0, 0) as u32,
            CVPixelBufferGetHeightOfPlane(&self.0, 0) as u32,
        )
    }

    /// The picture's planes as textures on `gpu`. Keep the picture until the GPU is done with
    /// them: after that the decoder may write another picture there.
    fn planes(&self, gpu: &Gpu) -> Result<Planes, DecodeError> {
        use wgpu::TextureFormat::{R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm};
        let ten_bit = [
            kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        ]
        .contains(&CVPixelBufferGetPixelFormatType(&self.0));
        let (luma, chroma) = match ten_bit {
            true => (R16Unorm, Rg16Unorm),
            false => (R8Unorm, Rg8Unorm),
        };
        let surface = CVPixelBufferGetIOSurface(Some(&self.0)).ok_or(DecodeError::NoSurface)?;
        Ok(Planes {
            luma: metal_surface::import(gpu, &surface, 0, luma)?,
            chroma: metal_surface::import(gpu, &surface, 1, chroma)?,
        })
    }
}

/// 4:2:0 in two planes, in memory Metal can share. The depth and range are the file's own, so the
/// decoder hands over the values as they are.
fn picture_settings(colour: Colour) -> Retained<NSDictionary<NSString, AnyObject>> {
    // SAFETY: constant strings.
    let keys = unsafe {
        [
            kCVPixelBufferPixelFormatTypeKey,
            kCVPixelBufferMetalCompatibilityKey,
            kCVPixelBufferIOSurfacePropertiesKey,
        ]
    };
    let keys = keys.map(|key: &CFString| -> &NSString { key.as_ref() });
    let format = NSNumber::new_u32(match (colour.ten_bit, colour.full_range) {
        (false, true) => kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        (false, false) => kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        (true, true) => kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
        (true, false) => kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
    });
    let shared = NSNumber::new_bool(true);
    let surface = NSDictionary::<NSString, AnyObject>::new();
    let values: [&AnyObject; 3] = [format.as_ref(), shared.as_ref(), surface.as_ref()];
    NSDictionary::from_slices(&keys, &values)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use objc2_core_video::{
        CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
        CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    };
    use vfx_core::Frame;

    use super::*;
    use crate::planar::{Matrix, PlanarPass};

    const SIZE: (u32, u32) = (320, 180);
    const FPS: f64 = 30.0;
    const FRAMES: usize = 40;

    /// A moving test pattern encoded by ffmpeg with `args`, in a folder of its own.
    fn pattern(name: &str, args: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vfx-avf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let source = format!("testsrc2=s={}x{}:r=30:d=2", SIZE.0, SIZE.1);
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", &source])
            .args(["-frames:v", &FRAMES.to_string()])
            .args(args)
            .arg(&path)
            .status()
            .expect("ffmpeg starts");
        assert!(status.success(), "ffmpeg made no {name}");
        path
    }

    /// Every frame of `path` as ffmpeg decodes it to `format`, of `bytes` a frame.
    fn ffmpeg_frames(path: &Path, format: &str, bytes: usize) -> Vec<Vec<u8>> {
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-vf", &format!("format={format}"), "-f", "rawvideo", "-"])
            .output()
            .expect("ffmpeg starts");
        out.stdout.chunks_exact(bytes).map(<[u8]>::to_vec).collect()
    }

    /// The picture's bytes as NV12 or P010: its luma rows, then its chroma
    /// rows.
    fn plane_bytes(picture: &Picture, sample_bytes: usize) -> Vec<u8> {
        let row_bytes = SIZE.0 as usize * sample_bytes;
        let read_only = CVPixelBufferLockFlags::ReadOnly;
        let mut bytes = Vec::new();
        // SAFETY: the planes are read between the lock and the unlock, each row inside its plane.
        unsafe {
            assert_eq!(CVPixelBufferLockBaseAddress(&picture.0, read_only), 0);
            for plane in 0..2 {
                let start = CVPixelBufferGetBaseAddressOfPlane(&picture.0, plane).cast::<u8>();
                let stride = CVPixelBufferGetBytesPerRowOfPlane(&picture.0, plane);
                for row in 0..CVPixelBufferGetHeightOfPlane(&picture.0, plane) {
                    let row = start.add(row * stride);
                    bytes.extend_from_slice(std::slice::from_raw_parts(row, row_bytes));
                }
            }
            CVPixelBufferUnlockBaseAddress(&picture.0, read_only);
        }
        bytes
    }

    const BT601_VIDEO_RANGE: Colour = Colour {
        matrix: Matrix::Bt601,
        full_range: false,
        ten_bit: false,
    };

    fn clip(path: PathBuf, colour: Colour) -> Clip {
        Clip {
            path,
            size: SIZE,
            colour,
            fps: FPS,
            constant_rate: true,
        }
    }

    /// A Metal device with 16 bit textures, which `device::open` doesn't
    /// request.
    fn metal_gpu() -> Gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            ..Default::default()
        }))
        .unwrap();
        Gpu::from_parts(device, queue)
    }

    struct Screen {
        gpu: Gpu,
        pass: PlanarPass,
        target: Frame,
    }

    impl Screen {
        fn new(colour: Colour) -> Self {
            let gpu = metal_gpu();
            let pass = PlanarPass::new(&gpu, SIZE, SIZE, colour);
            let target = Frame::new(&gpu, SIZE.0, SIZE.1, wgpu::TextureFormat::Rgba8Unorm);
            Self { gpu, pass, target }
        }

        fn show(&self, picture: &Picture) -> Vec<u8> {
            let planes = picture.planes(&self.gpu).unwrap();
            self.pass.draw(&self.gpu, &planes, &self.target);
            bytemuck::cast_slice(&self.target.read_rgba8(&self.gpu)).to_vec()
        }
    }

    /// The decoded planes are ffmpeg's to the byte. The colours are within two
    /// levels of its: swscale rounds them another way on ARM than on x86, which
    /// [`PlanarPass`] follows. At 10 bits swscale's red and blue are about two
    /// levels dark on ARM: at most 1 in 5000 values is over four levels off,
    /// and none over ten.
    fn assert_equals_ffmpeg(name: &str, args: &[&str], colour: Colour) {
        let path = pattern(name, args);
        let pixels = (SIZE.0 * SIZE.1) as usize;
        let (format, sample_bytes) = match colour.ten_bit {
            true => ("p010le", 2),
            false => ("nv12", 1),
        };
        let ffmpeg_planes = ffmpeg_frames(&path, format, pixels * 3 / 2 * sample_bytes);
        let colours = ffmpeg_frames(&path, "rgba", pixels * 4);
        assert_eq!((ffmpeg_planes.len(), colours.len()), (FRAMES, FRAMES));
        let (tolerance, max_outliers, max_difference) = match colour.ten_bit {
            true => (4, pixels * 4 / 5000, 10),
            false => (2, 0, 2),
        };
        let screen = Screen::new(colour);
        let mut session = Session::open(&clip(path, colour), Device).unwrap();
        for (n, (expected, colours)) in ffmpeg_planes.iter().zip(&colours).enumerate() {
            let Some(Sample { picture, time }) = session.read().unwrap() else {
                panic!("ended at frame {n}");
            };
            assert!((time - n as f64 / FPS).abs() < 1e-3, "frame {n} at {time}");
            assert!(
                plane_bytes(&picture, sample_bytes) == *expected,
                "frame {n}: plane bytes differ"
            );
            let shown = screen.show(&picture);
            let off = shown.iter().zip(colours).map(|(a, b)| a.abs_diff(*b));
            let over = off.clone().filter(|&levels| levels > tolerance).count();
            assert!(
                over <= max_outliers,
                "frame {n}: {over} colours are over {tolerance} levels off"
            );
            assert!(
                off.max() <= Some(max_difference),
                "frame {n}: a colour is over {max_difference} levels off"
            );
        }
        assert!(session.read().unwrap().is_none());
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn untagged_h264_equals_ffmpeg() {
        let args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2"];
        let colour = Colour {
            matrix: Matrix::Bt601,
            full_range: false,
            ten_bit: false,
        };
        assert_equals_ffmpeg("untagged.mp4", &args, colour);
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn bt709_h265_equals_ffmpeg() {
        let args = [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ];
        let colour = Colour {
            matrix: Matrix::Bt709,
            full_range: false,
            ten_bit: false,
        };
        assert_equals_ffmpeg("bt709.mov", &args, colour);
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn full_range_equals_ffmpeg() {
        let args = [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=pc",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_range",
            "pc",
        ];
        let colour = Colour {
            matrix: Matrix::Bt709,
            full_range: true,
            ten_bit: false,
        };
        assert_equals_ffmpeg("full.mp4", &args, colour);
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn ten_bit_h265_equals_ffmpeg() {
        let args = [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error",
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            "yuv420p10le",
            "-colorspace",
            "bt709",
        ];
        let colour = Colour {
            matrix: Matrix::Bt709,
            full_range: false,
            ten_bit: true,
        };
        assert_equals_ffmpeg("ten.mov", &args, colour);
    }

    /// The first picture after a seek isn't later than the one asked for, and is at most one
    /// before it.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn seek_lands_at_or_before() {
        let args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "15"];
        let mut session =
            Session::open(&clip(pattern("seek.mp4", &args), BT601_VIDEO_RANGE), Device).unwrap();
        for frame in [20, 3, 0, FRAMES - 1] {
            let asked = frame as f64 / FPS;
            session.seek(asked).unwrap();
            let Some(Sample { time, .. }) = session.read().unwrap() else {
                panic!("nothing at frame {frame}");
            };
            let before = (asked - time) * FPS;
            assert!((-0.01..=1.01).contains(&before), "frame {frame}: {time} s");
        }
    }

    #[test]
    fn open_fails_on_missing_file() {
        let missing = clip(PathBuf::from("/nowhere/clip.mp4"), BT601_VIDEO_RANGE);
        assert!(Session::open(&missing, Device).is_err());
    }
}
