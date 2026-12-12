//! A CPU effect's frames when the host's frame also reaches it as a texture. On Windows the
//! current frame's pixels are read only if the effect asks for them. On macOS the wrapper reads
//! the current frame whole on every call to compare it with the last one, and an effect that
//! asks for the pixels gets them from a read of its own.

use vfx_core::cpu::{Argb, FrameSource, History, Image, View};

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
