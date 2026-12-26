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
    path: PathBuf,
    final_path: bool,
    /// As the panel shows it.
    length: String,
    /// Why it ended, where nobody asked it to.
    stopped: Option<VideoError>,
}

/// A recording couldn't go where the user chose.
#[derive(Debug, thiserror::Error)]
#[error("Couldn't save {}: {source}. {kept}", .chosen.display())]
pub struct SaveError {
    chosen: PathBuf,
    source: std::io::Error,
    /// Where it is instead, as [`Recording::keep`] says it.
    kept: String,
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

    /// Saves to the file the user `chose` and returns what to tell them. With none chosen the
    /// recording is discarded, or kept as [`Recording::keep`] does when `quitting`: a key meant for
    /// the window can cancel the dialog then. It is also kept where saving fails.
    pub fn save(self, chose: Option<&Path>, quitting: bool) -> Result<String, SaveError> {
        self.save_or_move(chose, quitting, videos_folder().as_deref())
    }

    fn save_or_move(
        self,
        chose: Option<&Path>,
        quitting: bool,
        folder: Option<&Path>,
    ) -> Result<String, SaveError> {
        let stopped = self.stopped();
        let Some(out) = chose else {
            if quitting {
                return Ok(self.keep_in(folder));
            }
            let _ = std::fs::remove_file(&self.path);
            return Ok(format!("{stopped}Recording discarded"));
        };
        let replaces = out.exists();
        // A copy, since the temporary folder may be on another drive.
        if let Err(source) = std::fs::copy(&self.path, out) {
            if !replaces {
                let _ = std::fs::remove_file(out);
            }
            return Err(SaveError {
                chosen: out.to_owned(),
                source,
                kept: self.keep_in(folder),
            });
        }
        let _ = std::fs::remove_file(&self.path);
        Ok(format!(
            "{stopped}Saved {}, {} long",
            out.display(),
            self.length
        ))
    }

    fn keep(self) -> String {
        self.keep_in(videos_folder().as_deref())
    }

    /// Without a `folder` that takes it, the file stays where it is.
    fn keep_in(self, folder: Option<&Path>) -> String {
        let stopped = self.stopped();
        let moved = match self.final_path {
            true => None,
            false => folder.and_then(|folder| move_into(&self.path, folder).ok()),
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

    /// A finished recording in a temporary folder, and that folder.
    fn finished(name: &str) -> (Finished, PathBuf) {
        let folder = temp_folder(name);
        let path = folder.join("recording.tmp");
        std::fs::write(&path, "recording").unwrap();
        let finished = Finished {
            path,
            final_path: false,
            length: "0:06".into(),
            stopped: None,
        };
        (finished, folder)
    }

    mod save {
        use super::*;

        const KEPT: &str = "VFX Preview recording 1.mp4";

        #[test]
        fn moves_to_chosen_file() {
            let (finished, folder) = finished("chosen");
            let (temporary, out) = (finished.path.clone(), folder.join("chosen.mp4"));
            let text = finished.save_or_move(Some(&out), true, Some(&folder));
            assert_eq!(text.unwrap(), format!("Saved {}, 0:06 long", out.display()));
            assert_eq!(std::fs::read_to_string(&out).unwrap(), "recording");
            assert!(!temporary.exists());
            let _ = std::fs::remove_dir_all(&folder);
        }

        #[test]
        fn cancel_discards() {
            let (finished, folder) = finished("cancel");
            let text = finished.save_or_move(None, false, Some(&folder));
            assert_eq!(text.unwrap(), "Recording discarded");
            assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
            let _ = std::fs::remove_dir_all(&folder);
        }

        #[test]
        fn cancel_on_quit_keeps() {
            let (finished, folder) = finished("cancel-quit");
            let text = finished.save_or_move(None, true, Some(&folder)).unwrap();
            assert!(text.contains(KEPT), "{text}");
            assert!(folder.join(KEPT).exists());
            let _ = std::fs::remove_dir_all(&folder);
        }

        #[test]
        fn failure_keeps() {
            let (finished, folder) = finished("failure");
            let out = folder.join("missing").join("chosen.mp4");
            let error = finished.save_or_move(Some(&out), false, Some(&folder));
            let text = error.unwrap_err().to_string();
            assert!(
                text.starts_with("Couldn't save") && text.contains(KEPT),
                "{text}"
            );
            assert!(folder.join(KEPT).exists());
            let _ = std::fs::remove_dir_all(&folder);
        }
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
