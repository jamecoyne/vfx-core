//! Overlay and the mattes, drawn with render passes over the frame. The CPU lays out
//! every box, chip and glyph in whole output pixels, so the GPU only copies the frame,
//! masks it and fills rects.

use bytemuck::{Pod, Zeroable};
use vfx_core::wgpu;

use crate::font;
use crate::motion::{Blob, Segmentation};
use crate::pixel::{Channel, Color, make_pixel};
use crate::render::{
    OutputMode, OverlayLayout, PileEntry, PixelRect, RenderSettings, blob_label,
    norm_rect_to_pixels, window_title,
};

/// What a mark's fragments show. Must match the `MARK_` constants in output_pass.wgsl.
#[derive(Clone, Copy)]
enum Shape {
    Fill = 0,
    /// The frame under the mark.
    Frame = 1,
    /// The fill where the glyph has a pixel.
    Glyph = 2,
}

/// One rect of Overlay or Box matte. Must match `Mark` in output_pass.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct MarkInstance {
    rect: [i32; 4],
    /// The fill as the host stores it, red, green, blue and alpha, each from 0 to 1.
    color: [f32; 4],
    /// The [`Shape`], the glyph's first column in [`font::atlas`], the output pixels a font
    /// pixel takes, and how many of the swarm's windows the mark lies over.
    shape: [u32; 4],
}

pub(crate) const MARK_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Sint32x4, 1 => Float32x4, 2 => Uint32x4];

/// The frame a mode draws under its marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backdrop {
    /// The canvas stays transparent outside the marks.
    Clear,
    Frame,
    /// The frame cut out by the motion mask.
    Masked,
}

/// The motion mask as the GPU reads it: one byte a grid cell, 255 inside and 0 outside.
pub(crate) struct MaskGrid {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<u8>,
    /// Where each canvas column, then each canvas row, samples the grid: the first cell and
    /// the weight of the next, in two rows of `max(w, h)`. They are worked out in `f64` as
    /// the CPU matte did, which a shader can't.
    pub samples: Vec<[f32; 2]>,
    pub samples_width: u32,
}

impl MaskGrid {
    fn new(motion: &Segmentation, (w, h): (i32, i32)) -> Self {
        let samples_width = w.max(h);
        let mut samples = vec![[0.0; 2]; 2 * samples_width as usize];
        let axes = [(w, motion.width, 0), (h, motion.height, samples_width)];
        for (canvas, cells, row) in axes {
            for i in 0..canvas {
                let at = (f64::from(i) + 0.5) / f64::from(canvas) * f64::from(cells) - 0.5;
                let first = at.floor();
                samples[(row + i) as usize] = [first as f32, (at - first) as f32];
            }
        }
        Self {
            width: motion.width as u32,
            height: motion.height as u32,
            texels: motion
                .mask
                .iter()
                .map(|&m| if m != 0 { 255 } else { 0 })
                .collect(),
            samples,
            samples_width: samples_width as u32,
        }
    }
}

/// What Overlay, Motion matte or Box matte draws on one frame, or Overlay's boxes and
/// labels over the swarm, in output pixels.
pub struct Marks {
    pub(crate) backdrop: Backdrop,
    pub(crate) instances: Vec<MarkInstance>,
    pub(crate) mask: Option<MaskGrid>,
}

impl Marks {
    /// What `s.mode` draws on a `(w, h)` canvas at depth `C` from `motion`, the analysis of
    /// frame `number`, whose number the labels show. `None` for Swarm.
    pub fn new<C: Channel>(
        s: &RenderSettings,
        motion: &Segmentation,
        number: i64,
        (w, h): (i32, i32),
    ) -> Option<Self> {
        let marks = match s.mode {
            OutputMode::Overlay => Self {
                backdrop: Backdrop::Frame,
                instances: overlay::<C>(
                    &motion.blobs,
                    (0..motion.blobs.len()).map(|i| (0, i)),
                    number,
                    s,
                    (w, h),
                ),
                mask: None,
            },
            OutputMode::Matte => {
                let has_grid = motion.width > 0 && motion.height > 0;
                let mask = has_grid.then(|| MaskGrid::new(motion, (w, h)));
                Self {
                    backdrop: if mask.is_some() {
                        Backdrop::Masked
                    } else {
                        Backdrop::Clear
                    },
                    instances: Vec::new(),
                    mask,
                }
            }
            OutputMode::BoxMatte => Self {
                backdrop: Backdrop::Clear,
                instances: box_matte(&motion.blobs, s.mirror, (w, h)),
                mask: None,
            },
            OutputMode::Swarm => return None,
        };
        Some(marks)
    }

    /// Overlay's boxes and labels for a swarm of frame `number` that draws `windows`, oldest
    /// first, from `motion`, the analysis of frame `analysed`. `None` unless `s` asks for
    /// them.
    ///
    /// Also `None` when `analysed` is older than the trail. The swarm doesn't analyse such a
    /// frame, so a kept render could draw boxes that a fresh render doesn't have.
    pub fn over_swarm<C: Channel>(
        s: &RenderSettings,
        motion: &Segmentation,
        analysed: i64,
        number: i64,
        windows: &[PileEntry],
        size: (i32, i32),
    ) -> Option<Self> {
        let in_trail = number - analysed < i64::from(s.trail_frames.max(1));
        let shown = s.mode == OutputMode::Swarm && s.swarm_overlay && in_trail;
        shown.then(|| Self {
            backdrop: Backdrop::Clear,
            instances: overlay::<C>(
                &motion.blobs,
                stacked(&motion.blobs, analysed, windows),
                analysed,
                s,
                size,
            ),
            mask: None,
        })
    }
}

/// The index of each blob of frame `analysed`, after how many of `windows` its marks lie
/// over, lowest first. That is its own window and those under it. Without a window of its
/// own, it is the windows of earlier frames.
fn stacked(blobs: &[Blob], analysed: i64, windows: &[PileEntry]) -> Vec<(u32, usize)> {
    let earlier = windows.iter().take_while(|p| p.frame < analysed).count();
    let mut stacked: Vec<(u32, usize)> = (blobs.iter().enumerate())
        .map(|(i, blob)| {
            let title = window_title(blob, analysed, i);
            let own = windows.iter().rposition(|p| p.tile.title == title);
            (own.map_or(earlier, |at| at + 1) as u32, i)
        })
        .collect();
    stacked.sort_unstable();
    stacked
}

/// `c` at full alpha as a host at depth `C` stores it, as fractions of white.
fn stored<C: Channel>(c: Color) -> [f32; 4] {
    let p = make_pixel::<C>(c, 1.0);
    [p.red, p.green, p.blue, p.alpha].map(Channel::to_unit)
}

fn push(marks: &mut Vec<MarkInstance>, r: PixelRect, color: [f32; 4], shape: [u32; 4]) {
    if !r.is_empty() {
        marks.push(MarkInstance {
            rect: [r.x, r.y, r.w, r.h],
            color,
            shape,
        });
    }
}

/// Each blob's box stroke, then its ID chip and label. `order` gives how many windows a
/// blob's marks lie over, then its index: a later blob's marks cover an earlier one's.
fn overlay<C: Channel>(
    blobs: &[Blob],
    order: impl IntoIterator<Item = (u32, usize)>,
    number: i64,
    s: &RenderSettings,
    (w, h): (i32, i32),
) -> Vec<MarkInstance> {
    let box_color = stored::<C>(s.box_color);
    let black = stored::<C>(Color::default());
    let layout = OverlayLayout::new(h);
    let (line, scale, pad) = (layout.line, layout.text_scale, layout.chip_padding());
    let mut marks = Vec::new();
    for (windows_under, i) in order {
        let blob = &blobs[i];
        let fill = [Shape::Fill as u32, 0, 0, windows_under];
        let r = norm_rect_to_pixels(&blob.bounds, w, h, s.mirror);
        if s.boxes {
            for edge in [
                PixelRect::new(r.x, r.y, r.w, line),
                PixelRect::new(r.x, r.y + r.h - line, r.w, line),
                PixelRect::new(r.x, r.y, line, r.h),
                PixelRect::new(r.x + r.w - line, r.y, line, r.h),
            ] {
                push(&mut marks, edge, box_color, fill);
            }
        }
        if !s.labels {
            continue;
        }
        let label = blob_label(blob, number, i);
        let chip = layout.chip(r, &label);
        push(&mut marks, chip, box_color, fill);
        let glyph_size = (font::GLYPH_WIDTH * scale, font::GLYPH_HEIGHT * scale);
        for (k, c) in (0..).zip(label.chars()) {
            let x = chip.x + pad + k * font::ADVANCE * scale;
            let at = PixelRect::new(x, chip.y + pad, glyph_size.0, glyph_size.1);
            let glyph = [
                Shape::Glyph as u32,
                font::atlas_x(c) as u32,
                scale as u32,
                windows_under,
            ];
            push(&mut marks, at, black, glyph);
        }
    }
    marks
}

/// The frame inside each blob's box. A pixel is inside when its centre is, tested in the
/// unmirrored frame's fractions as the boxes are.
fn box_matte(blobs: &[Blob], mirror: bool, (w, h): (i32, i32)) -> Vec<MarkInstance> {
    let frame = [Shape::Frame as u32, 0, 0, 0];
    let mut marks = Vec::new();
    for blob in blobs {
        let b = &blob.bounds;
        let (x0, x1) = centres_within(b.x, b.w, w);
        let (y0, y1) = centres_within(b.y, b.h, h);
        let x = if mirror { w - x1 } else { x0 };
        push(
            &mut marks,
            PixelRect::new(x, y0, x1 - x0, y1 - y0),
            [0.0; 4],
            frame,
        );
    }
    marks
}

/// The pixels `i` of `0..n` whose centres `(i + 0.5) / n` lie in `start..start + len`,
/// as a range `(first, end)`.
fn centres_within(start: f64, len: f64, n: i32) -> (i32, i32) {
    let centre = |i: i32| (f64::from(i) + 0.5) / f64::from(n);
    let first_from = |edge: f64| {
        let guess = (edge * f64::from(n) - 0.5).ceil().clamp(0.0, f64::from(n)) as i32;
        let mut i = guess;
        while i > 0 && centre(i - 1) >= edge {
            i -= 1;
        }
        while i < n && centre(i) < edge {
            i += 1;
        }
        i
    };
    let first = first_from(start);
    (first, first_from(start + len).max(first))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{NormRect, SegmentKind};

    fn blob(x: f64, y: f64, w: f64, h: f64) -> Blob {
        Blob {
            bounds: NormRect { x, y, w, h },
            cell_count: 1,
            kind: SegmentKind::Motion,
            reused_from: None,
            window_waits: false,
            detected_bounds: None,
            landmarks: None,
        }
    }

    #[test]
    fn centres_within_keeps_inside_centres() {
        for n in [1, 7, 180, 1080] {
            for (start, len) in [
                (0.0, 1.0),
                (0.1, 0.25),
                (0.5, 0.5),
                (0.333, 0.0),
                (0.9, 0.3),
            ] {
                let (first, end) = centres_within(start, len, n);
                for i in 0..n {
                    let u = (f64::from(i) + 0.5) / f64::from(n);
                    let inside = u >= start && u < start + len;
                    assert_eq!(inside, (first..end).contains(&i), "{n} {start} {len} {i}");
                }
            }
        }
    }

    mod over_swarm {
        use super::*;
        use crate::pixel::{Argb, View, ViewMut};
        use crate::swarm::Tile;
        use vfx_core::cpu::{FrameSource, Image};

        const SIZE: (i32, i32) = (160, 90);

        struct Frames<'a>(&'a [Vec<Argb<u8>>]);

        impl FrameSource for Frames<'_> {
            fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                f(Some(Image::U8(View::from_pixels(
                    &self.0[index],
                    SIZE.0,
                    SIZE.1,
                ))));
            }
        }

        fn marked_swarm() -> RenderSettings {
            RenderSettings {
                mode: OutputMode::Swarm,
                background_frames: 4,
                trail_frames: 2,
                swarm_overlay: true,
                ..RenderSettings::default()
            }
        }

        /// How often motion detection runs over 8 frames, rendered in order by one renderer.
        fn detections(s: &RenderSettings) -> usize {
            crate::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
            let frames = vec![vec![Argb::<u8>::default(); (SIZE.0 * SIZE.1) as usize]; 8];
            let mut renderer = crate::IncrementalRenderer::default();
            let mut out = frames[0].clone();
            let before = crate::motion::DETECTIONS.get();
            for n in 0..frames.len() {
                let view = &mut ViewMut::from_pixels(&mut out, SIZE.0, SIZE.1);
                renderer
                    .render_frame(s, &mut Frames(&frames[..=n]), n + 1, n as i64, view)
                    .expect("a render");
            }
            crate::motion::DETECTIONS.get() - before
        }

        #[test]
        fn detects_once_per_frame() {
            let alone = RenderSettings {
                swarm_overlay: false,
                ..marked_swarm()
            };
            assert_eq!(detections(&marked_swarm()), 8);
            assert_eq!(detections(&alone), 8);
        }

        #[test]
        fn analysis_before_trail_draws_nothing() {
            let motion = Segmentation {
                blobs: vec![blob(0.1, 0.2, 0.3, 0.4)],
                ..Segmentation::default()
            };
            let s = marked_swarm();
            let marks = |analysed| Marks::over_swarm::<u8>(&s, &motion, analysed, 9, &[], SIZE);
            assert!(marks(8).is_some());
            assert!(marks(7).is_none());
        }

        /// An eye's window lies under those of motion, though its blob comes last. A face
        /// whose window an earlier frame made keeps that window's place.
        #[test]
        fn marks_follow_windows() {
            let eye = Blob {
                kind: SegmentKind::EyeLeft,
                ..blob(0.1, 0.1, 0.1, 0.1)
            };
            let reused = Blob {
                reused_from: Some((4, 0)),
                ..eye
            };
            let blobs = [blob(0.1, 0.2, 0.3, 0.4), eye, reused];
            let tiles = [(reused, 4, 0), (eye, 5, 1), (blobs[0], 5, 0)].map(|(blob, frame, i)| {
                let title = window_title(&blob, frame, i);
                (frame, Tile::new(&blob, None, title, SIZE.0, SIZE.1, false))
            });
            let windows = tiles.each_ref().map(|(frame, tile)| PileEntry {
                tile,
                frame: *frame,
                index: 0,
            });
            assert_eq!(stacked(&blobs, 5, &windows), [(1, 2), (2, 1), (3, 0)]);
            assert_eq!(stacked(&blobs[..1], 5, &windows[..2]), [(1, 0)]);
        }
    }

    mod box_matte {
        use super::*;

        #[test]
        fn mirrors_spans() {
            let blobs = [blob(0.1, 0.2, 0.3, 0.4)];
            let plain = box_matte(&blobs, false, (100, 50));
            let mirrored = box_matte(&blobs, true, (100, 50));
            assert_eq!(plain[0].rect, [10, 10, 30, 20]);
            assert_eq!(mirrored[0].rect, [60, 10, 30, 20]);
        }

        #[test]
        fn skips_thin_box() {
            let marks = box_matte(&[blob(0.11, 0.2, 0.002, 0.4)], false, (100, 50));
            assert!(marks.is_empty());
        }
    }
}
