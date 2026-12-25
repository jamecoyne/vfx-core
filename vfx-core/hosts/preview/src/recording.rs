//! A recording of the output, and where its file goes.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::controls::final_recording_length;
use crate::video::{Encoder, VideoError};

/// A recording in progress: the output so far, in a temporary file until it's saved.
pub struct Recording {
    pub encoder: Encoder,
    path: PathBuf,
    /// The frame size it was started at; ffmpeg needs every frame to be this size.
    pub size: (u32, u32),
    /// `--record`: `path` is where it stays, with no save prompt.
    final_path: bool,
    /// A frame went to the encoder, which takes one size.
    pub written: bool,
    pub started: Instant,
}

/// A recording's file, whole.
pub struct Finished {
    pub path: PathBuf,
    final_path: bool,
    /// As the panel shows it.
    pub length: String,
    /// Why it ended, where nobody asked it to.
    stopped: Option<VideoError>,
}

impl Recording {
    /// Records into `path`, which is the file itself with `final_path`, or a temporary one until it
    /// is saved.
    pub fn start(size: (u32, u32), path: PathBuf, final_path: bool) -> Result<Self, VideoError> {
        Ok(Self {
            encoder: Encoder::record(size, &path)?,
            path,
            size,
            final_path,
            written: false,
            started: Instant::now(),
        })
    }

    /// Whether the file is where it stays.
    pub fn has_final_path(&self) -> bool {
        self.final_path
    }

    /// Starts over at another `size`, before the first frame.
    pub fn restart(self, size: (u32, u32)) -> Result<Self, VideoError> {
        let Self {
            encoder,
            path,
            final_path,
            ..
        } = self;
        drop(encoder);
        Self::start(size, path, final_path)
    }

    /// Waits for ffmpeg to finish the file. `stopped` is why the recording ended, where nobody asked
    /// it to. Without a file that plays it fails, with the first reason there was.
    pub fn finish(self, stopped: Option<VideoError>) -> Result<Finished, VideoError> {
        let length = final_recording_length(self.started.elapsed());
        match self.encoder.finish_playable(&self.path, self.written) {
            Ok(failure) => Ok(Finished {
                path: self.path,
                final_path: self.final_path,
                length,
                stopped: stopped.or(failure),
            }),
            Err(e) => Err(stopped.unwrap_or(e)),
        }
    }

    /// Finishes the file and keeps it without a prompt, in the user's videos folder unless it has a
    /// place. Returns what to tell the user, and prints it where something went wrong.
    pub fn keep(self, stopped: Option<VideoError>) -> String {
        let result = match self.finish(stopped) {
            Ok(finished) if finished.stopped.is_none() => return finished.keep(),
            Ok(finished) => finished.keep(),
            Err(e) => format!("Recording failed: {e}"),
        };
        eprintln!("preview: {result}");
        result
    }
}

impl Finished {
    /// "Recording stopped" and why, to go before what became of the file. Empty where it was asked
    /// to stop.
    pub fn stopped(&self) -> String {
        (self.stopped.as_ref()).map_or_else(String::new, |e| format!("Recording stopped: {e}. "))
    }

    fn keep(self) -> String {
        let stopped = self.stopped();
        let moved = match self.final_path {
            true => None,
            false => videos_folder().and_then(|folder| move_into(&self.path, &folder).ok()),
        };
        let path = moved.unwrap_or(self.path);
        format!("{stopped}Kept {}, {} long", path.display(), self.length)
    }
}

/// Moves `file` into `folder` under a name nothing there has. On an error it stays where it is.
fn move_into(file: &Path, folder: &Path) -> std::io::Result<PathBuf> {
    let mut number = 1;
    let out = loop {
        let out = folder.join(format!("VFX Preview recording {number}.mp4"));
        match std::fs::File::create_new(&out) {
            Ok(_) => break out,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => number += 1,
            Err(e) => return Err(e),
        }
    };
    // A copy, since the temporary folder may be on another drive.
    if let Err(e) = std::fs::copy(file, &out) {
        let _ = std::fs::remove_file(&out);
        return Err(e);
    }
    let _ = std::fs::remove_file(file);
    Ok(out)
}

/// The user's Videos folder, wherever they moved it.
#[cfg(windows)]
fn videos_folder() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{FOLDERID_Videos, KF_FLAG_DEFAULT, SHGetKnownFolderPath};

    // SAFETY: the returned string ends in a zero and is read before it is freed, once.
    unsafe {
        let path = SHGetKnownFolderPath(&FOLDERID_Videos, KF_FLAG_DEFAULT, None).ok()?;
        let folder = std::ffi::OsString::from_wide(path.as_wide());
        CoTaskMemFree(Some(path.as_ptr().cast()));
        Some(folder.into())
    }
}

#[cfg(not(windows))]
fn videos_folder() -> Option<PathBuf> {
    let name = if cfg!(target_os = "macos") {
        "Movies"
    } else {
        "Videos"
    };
    Some(std::env::home_dir()?.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("vfx-preview-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn move_into_keeps_existing_files() {
        let folder = temp_folder("move");
        let mut moved = Vec::new();
        for text in ["first", "second"] {
            let file = folder.join("recording.tmp");
            std::fs::write(&file, text).unwrap();
            moved.push(move_into(&file, &folder).unwrap());
            assert!(!file.exists());
        }
        let texts = moved
            .iter()
            .map(|path| std::fs::read_to_string(path).unwrap());
        assert_eq!(texts.collect::<Vec<_>>(), ["first", "second"]);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn move_into_missing_folder_leaves_file() {
        let folder = temp_folder("move-missing");
        let file = folder.join("recording.tmp");
        std::fs::write(&file, "text").unwrap();
        assert!(move_into(&file, &folder.join("missing")).is_err());
        assert!(file.exists());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn stopped_recording_names_reason_and_file() {
        let folder = temp_folder("stopped");
        let path = folder.join("recording.mp4");
        let mut recording = Recording::start((64, 48), path.clone(), true).expect("ffmpeg starts");
        for _ in 0..8 {
            let frame = vec![vfx_core::cpu::Argb::<u8>::default(); 64 * 48];
            recording.encoder.write(&frame).expect("frame written");
            recording.written = true;
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        let result = recording.keep(Some(VideoError::FrameSizeChanged));
        let start = format!(
            "Recording stopped: the frame size changed. Kept {}",
            path.display()
        );
        assert!(result.starts_with(&start), "{result}");
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(&folder);
    }
}
