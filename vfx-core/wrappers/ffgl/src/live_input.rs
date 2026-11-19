//! A CPU effect's frames when the host's frame also reaches it as a texture. The current
//! frame's pixels are read only if the effect asks for them. A repeat is detected from a
//! sample of rows.

use vfx_core::cpu::{Argb, FrameSource, History, Image, View};

/// How many rows a sample takes in a 1080 row frame. Other heights scale it.
const ROWS_AT_1080: u32 = 32;

/// Evenly spaced rows of the input, ascending, that stand for the whole frame when detecting
/// a repeat. A change that touches none of these rows counts as a repeat.
pub fn sampled_rows(height: u32) -> impl Iterator<Item = u32> {
    let count = (height * ROWS_AT_1080)
        .div_ceil(1080)
        .clamp(1, height.max(1));
    (0..count).map(move |i| (2 * i + 1) * height / (2 * count))
}

/// The last frame's sampled rows.
#[derive(Default)]
pub struct RowSample {
    rows: Vec<u8>,
}

impl RowSample {
    /// Stores `sample` as the last frame's rows and returns whether it equals the previous.
    /// `sample` then holds the previous rows, so its allocation can be reused.
    pub fn repeats(&mut self, sample: &mut Vec<u8>) -> bool {
        let same = !self.rows.is_empty() && self.rows == *sample;
        std::mem::swap(&mut self.rows, sample);
        same
    }

    /// Forgets the last frame, so the next sample is never a repeat.
    pub fn clear(&mut self) {
        self.rows.clear();
    }
}

/// Fills the current frame's pixels, straight and top down, or fails.
pub type ReadFrame<'a, E> = &'a mut dyn FnMut(&mut [Argb<u8>]) -> Result<(), E>;

/// The frames a render reads. Earlier frames come from `history`, and the current frame's
/// pixels from `read`, on the first request. A failed read hands over no frame and is kept in
/// `failed`, so the host can fail the render.
pub struct LiveFrames<'a, E> {
    pub history: &'a mut History<u8>,
    pub read: ReadFrame<'a, E>,
    pub pixels: &'a mut Vec<Argb<u8>>,
    pub failed: Option<E>,
    read_done: bool,
}

impl<'a, E> LiveFrames<'a, E> {
    pub fn new(
        history: &'a mut History<u8>,
        read: ReadFrame<'a, E>,
        pixels: &'a mut Vec<Argb<u8>>,
    ) -> Self {
        Self {
            history,
            read,
            pixels,
            failed: None,
            read_done: false,
        }
    }
}

impl<E> FrameSource for LiveFrames<'_, E> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        if index + 1 != self.history.len() {
            return self.history.with_frame(index, f);
        }
        let (w, h) = self.history.size();
        if !self.read_done {
            self.read_done = true;
            self.pixels.resize(w as usize * h as usize, Argb::default());
            if let Err(e) = (self.read)(self.pixels) {
                self.failed = Some(e);
            }
        }
        match self.failed {
            Some(_) => f(None),
            None => f(Some(Image::U8(View::from_pixels(self.pixels, w, h)))),
        }
    }

    fn live(&self) -> bool {
        self.history.live()
    }

    fn fixed(&self) -> bool {
        self.history.fixed()
    }

    fn held(&self) -> usize {
        self.history.held()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of `height` rows of 4 bytes, each row's bytes `row(y)`.
    fn frame(height: u32, row: impl Fn(u32) -> u8) -> Vec<Vec<u8>> {
        (0..height).map(|y| vec![row(y); 4]).collect()
    }

    fn sample(frame: &[Vec<u8>]) -> Vec<u8> {
        sampled_rows(frame.len() as u32)
            .flat_map(|y| frame[y as usize].clone())
            .collect()
    }

    mod row_sample {
        use super::*;

        #[test]
        fn held_frame_repeats() {
            let mut last = RowSample::default();
            let still = frame(1080, |y| y as u8);
            assert!(!last.repeats(&mut sample(&still)));
            assert!(last.repeats(&mut sample(&still)));
        }

        #[test]
        fn sampled_row_change_is_new() {
            let mut last = RowSample::default();
            let first = frame(1080, |y| y as u8);
            let row = sampled_rows(1080).nth(5).unwrap();
            let changed = frame(1080, |y| if y == row { 0xff } else { y as u8 });
            last.repeats(&mut sample(&first));
            assert!(!last.repeats(&mut sample(&changed)));
        }

        /// The sample's limit: a change between sampled rows isn't seen.
        #[test]
        fn unsampled_row_change_repeats() {
            let mut last = RowSample::default();
            let first = frame(1080, |y| y as u8);
            let row = sampled_rows(1080).nth(5).unwrap() + 1;
            let changed = frame(1080, |y| if y == row { 0xff } else { y as u8 });
            last.repeats(&mut sample(&first));
            assert!(last.repeats(&mut sample(&changed)));
        }

        #[test]
        fn clear_makes_next_new() {
            let mut last = RowSample::default();
            let still = frame(90, |_| 7);
            last.repeats(&mut sample(&still));
            last.clear();
            assert!(!last.repeats(&mut sample(&still)));
        }
    }

    #[test]
    fn sampled_rows_scale_with_height() {
        assert_eq!(sampled_rows(1080).count(), 32);
        assert_eq!(sampled_rows(2160).count(), 64);
        assert_eq!(sampled_rows(1).collect::<Vec<_>>(), [0]);
        assert!(sampled_rows(720).all(|y| y < 720));
    }

    #[test]
    fn current_pixels_read_once() {
        let mut history = History::<u8>::default();
        history.resize(2, 1);
        history.push_slot(0, 0);
        let mut reads = 0;
        let mut read = |pixels: &mut [Argb<u8>]| -> Result<(), ()> {
            reads += 1;
            pixels.fill(Argb {
                alpha: 255,
                red: 9,
                green: 9,
                blue: 9,
            });
            Ok(())
        };
        let mut pixels = Vec::new();
        let mut frames = LiveFrames::new(&mut history, &mut read, &mut pixels);
        for _ in 0..2 {
            frames.with_frame(0, &mut |image| assert!(image.is_some()));
        }
        assert!(frames.failed.is_none());
        assert_eq!(reads, 1);
    }

    #[test]
    fn failed_read_hands_over_no_frame() {
        let mut history = History::<u8>::default();
        history.resize(2, 1);
        history.push_slot(0, 0);
        let mut read = |_: &mut [Argb<u8>]| Err("locked");
        let mut pixels = Vec::new();
        let mut frames = LiveFrames::new(&mut history, &mut read, &mut pixels);
        frames.with_frame(0, &mut |image| assert!(image.is_none()));
        assert_eq!(frames.failed, Some("locked"));
    }
}
