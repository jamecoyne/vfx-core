//! Overlay and the mattes, drawn with render passes over the frame. The CPU lays out
//! every box, chip and glyph in whole output pixels, so the GPU only copies the frame,
//! masks it and fills rects.

use bytemuck::{Pod, Zeroable};
use vfx_core::wgpu;

use crate::font;
use crate::motion::{Blob, Segmentation};
use crate::pixel::{Channel, Color, make_pixel};
use crate::render::{
    OutputMode, OverlayLayout, PixelRect, RenderSettings, blob_label, norm_rect_to_pixels,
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
    /// The [`Shape`], the glyph's first column in [`font::atlas`], and the output pixels a
    /// font pixel takes.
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

/// What Overlay, Motion matte or Box matte draws on one frame, in output pixels.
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
                instances: overlay::<C>(&motion.blobs, number, s, (w, h)),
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

/// Each blob's box stroke, then its ID chip and label, in blob order: a later blob's
/// marks cover an earlier one's.
fn overlay<C: Channel>(
    blobs: &[Blob],
    number: i64,
    s: &RenderSettings,
    (w, h): (i32, i32),
) -> Vec<MarkInstance> {
    let box_color = stored::<C>(s.box_color);
    let black = stored::<C>(Color::default());
    let fill = [Shape::Fill as u32, 0, 0, 0];
    let layout = OverlayLayout::new(h);
    let (line, scale, pad) = (layout.line, layout.text_scale, layout.chip_padding());
    let mut marks = Vec::new();
    for (i, blob) in blobs.iter().enumerate() {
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
                0,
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
