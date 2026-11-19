//! The swarm's windows: segcam's desktop collage. Every segment of every recent frame
//! becomes a frozen tile of the frame it was cut from, drawn as the macOS window segcam
//! makes for it: title bar, buttons, rounded corners and shadow, from pixels baked out of
//! a real one (`chrome.rs`). This lays the windows out and makes their title bars and
//! shadow tables; `swarm_pass` cuts and draws them on the GPU. The title bar is laid out
//! at 1x and sampled up or down for other canvas sizes.

use crate::chrome::{self, Glyph};
use crate::font;
use crate::motion::Blob;
use crate::pixel::Color;
use crate::render::{PixelRect, fit_text, intersect, norm_rect_to_pixels, text_height, text_width};

/// The frame a [`Tile`] is cut from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TileFrame {
    /// The analysed frame.
    #[default]
    Analysed,
    /// The frame a live render's held faces and bodies were found in.
    Faces,
}

/// One frozen tile of the collage: where it sits on the canvas and what of the frame it
/// was cut from it shows. Its pixels are cut into the GPU's tile atlas, at the size it is
/// drawn, clipped to the canvas. Its title bar is made where it is drawn.
#[derive(Clone, Debug, Default)]
pub struct Tile {
    /// Where the picture sits on the canvas, before clipping.
    pub content_rect: PixelRect,
    /// The clipped part of `content_rect` whose pixels are kept.
    pub clipped_rect: PixelRect,
    /// The segment's box in the frame the tile is cut from, in that frame's pixels. `None`
    /// where there is no frame, or where nothing of the tile or the box is left to cut.
    pub crop: Option<PixelRect>,
    pub cut_from: TileFrame,
    pub title: String,
    /// Buried under a later tile or past the pile's end: still counted, never drawn.
    pub hidden: bool,
}

/// Everything a tile paints: its picture and the title bar above it, as one opaque rect.
pub fn window_rect(content_rect: PixelRect, title_height: i32) -> PixelRect {
    PixelRect::new(
        content_rect.x,
        content_rect.y - title_height,
        content_rect.w,
        content_rect.h + title_height,
    )
}

/// segcam's SwarmCanvas measures were made for a 1920x1080 canvas; they scale with height.
#[derive(Clone, Copy, Debug)]
pub struct SwarmMetrics {
    pub scale: f64,
    pub title_height: i32,
    pub min_width: i32,
    pub min_height: i32,
    pub font_scale: i32,
}

impl SwarmMetrics {
    pub fn new(canvas_height: i32) -> Self {
        let scale = f64::from(canvas_height) / 1080.0;
        let at = |px: f64| (px * scale).round() as i32;
        Self {
            scale,
            title_height: 8.max(at(28.0)),
            min_width: 16.max(at(120.0)),
            min_height: 4.max(at(28.0)),
            font_scale: 1.max(at(2.0)),
        }
    }
}

impl Tile {
    /// The tile segcam makes for `blob` on a `canvas_w` x `canvas_h` canvas, cut from a
    /// frame of `frame_size`, with no pixels yet.
    pub fn new(
        blob: &Blob,
        frame_size: Option<(i32, i32)>,
        title: String,
        canvas_w: i32,
        canvas_h: i32,
        mirrored: bool,
    ) -> Self {
        let m = SwarmMetrics::new(canvas_h);
        let mut r = norm_rect_to_pixels(&blob.bounds, canvas_w, canvas_h, mirrored);
        if r.w < m.min_width {
            r.x -= (m.min_width - r.w) / 2;
            r.w = m.min_width;
        }
        if r.h < m.min_height {
            r.y -= (m.min_height - r.h) / 2;
            r.h = m.min_height;
        }
        // A window's title bar stays on the canvas. macOS holds segcam 1.1's windows under the
        // menu bar the same way, moved and never resized; a canvas has no menu bar, so the
        // limit is its top edge. The other edges stay open: macOS lets a window it moves run
        // off them.
        r.y = r.y.max(m.title_height);
        let clipped_rect = intersect(r, PixelRect::new(0, 0, canvas_w, canvas_h));
        // The segment's own box, stretched over the (possibly grown) tile, as segcam draws
        // its snapshot into the window.
        let crop = frame_size
            .filter(|&(w, h)| w > 0 && h > 0)
            .map(|(w, h)| {
                intersect(
                    norm_rect_to_pixels(&blob.bounds, w, h, false),
                    PixelRect::new(0, 0, w, h),
                )
            })
            .filter(|crop| !crop.is_empty() && !clipped_rect.is_empty());
        Self {
            content_rect: r,
            clipped_rect,
            crop,
            cut_from: TileFrame::Analysed,
            title,
            hidden: false,
        }
    }
}

// ---------------------------------------------------------------------------------------
// The title

fn rgb(p: &[u8]) -> Color {
    Color {
        r: f32::from(p[0]) / 255.0,
        g: f32::from(p[1]) / 255.0,
        b: f32::from(p[2]) / 255.0,
    }
}

fn mix(a: Color, b: Color, t: f32) -> Color {
    Color {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
    }
}

/// The title's fixed part, letter by letter, for deciding where an ellipsis goes. Advances
/// and ink boxes are the title font's; the space takes whatever the baked strip leaves over.
struct PrefixLetter {
    ch: char,
    advance: f64,
    ink_min: f64,
    ink_max: f64,
}

const fn letter(ch: char, advance: f64, ink_min: f64, ink_max: f64) -> PrefixLetter {
    PrefixLetter {
        ch,
        advance,
        ink_min,
        ink_max,
    }
}

pub const TITLE_PREFIX: &str = "LO.FI.SCI.FI motion#";
const PREFIX_LETTERS: [PrefixLetter; 20] = [
    letter('L', 7.6552734375, 1.11083984375, 7.10302734375),
    letter('O', 10.146728515625, 0.70458984375, 9.521484375),
    letter('.', 4.443359375, 1.142578125, 3.376953125),
    letter('F', 7.690185546875, 1.11083984375, 7.109375),
    letter('I', 4.0625, 1.11083984375, 3.02783203125),
    letter('.', 4.443359375, 1.142578125, 3.376953125),
    letter('S', 8.699462890625, 0.69189453125, 8.08056640625),
    letter('C', 9.5595703125, 0.70458984375, 8.98193359375),
    letter('I', 4.0625, 1.11083984375, 3.02783203125),
    letter('.', 4.443359375, 1.142578125, 3.376953125),
    letter('F', 7.690185546875, 1.11083984375, 7.109375),
    letter('I', 4.0625, 1.11083984375, 3.02783203125),
    letter(' ', 0.0, 0.0, 0.0),
    letter('m', 12.04150390625, 0.9267578125, 11.25439453125),
    letter('o', 7.97900390625, 0.57763671875, 7.4775390625),
    letter('t', 5.28759765625, 0.36181640625, 4.75439453125),
    letter('i', 3.65625, 0.8251953125, 2.91357421875),
    letter('o', 7.97900390625, 0.57763671875, 7.4775390625),
    letter('n', 8.077392578125, 0.9267578125, 7.29345703125),
    letter('#', 8.65185546875, 0.22216796875, 8.505859375),
];

fn find_glyph(c: char) -> Option<&'static Glyph> {
    chrome::GLYPHS.iter().find(|g| g.ch == c)
}

fn kerning(a: char, b: char) -> f64 {
    if a == '#' {
        return match b {
            '0'..='9' => chrome::HASH_KERN[b as usize - '0' as usize],
            '.' => chrome::HASH_KERN[10],
            _ => 0.0,
        };
    }
    chrome::KERNING
        .iter()
        .find(|k| k.a == a && k.b == b)
        .map_or(0.0, |k| k.amount)
}

/// A title laid out the way the title bar lays it out: the fixed part is one baked strip,
/// each character after it a baked glyph at its fractional advance, rounded to the pixel
/// (the glyphs were taken from real windows at one phase, so a digit can sit up to half a
/// pixel from where AppKit's sub-pixel placement would put it). A title too wide for the
/// bar is squeezed a little, then truncated with an ellipsis, as the real bar does.
#[derive(Default)]
pub struct TitleLayout {
    /// False: not a segcam title; use the bitmap font.
    pub baked: bool,
    /// Where the title starts, in bar pixels.
    pub origin: i32,
    /// Columns of the prefix strip to draw.
    pub prefix_cols: i32,
    /// Each glyph after the prefix, at its x from the title origin.
    pub glyphs: Vec<(&'static Glyph, i32)>,
}

pub fn layout_title(title: &str, bar_width: i32) -> TitleLayout {
    let mut out = TitleLayout::default();
    let Some(number) = title.strip_prefix(TITLE_PREFIX) else {
        return out;
    };

    // Every character's position, the fixed part included.
    struct Char {
        glyph: Option<&'static Glyph>,
        pos: f64,
        ink_min: f64,
        ink_max: f64,
    }
    let mut chars = Vec::new();
    let mut space_advance = chrome::PREFIX_ADVANCE;
    for l in &PREFIX_LETTERS {
        space_advance -= l.advance;
    }
    let mut x = 0.0;
    for l in &PREFIX_LETTERS {
        chars.push(Char {
            glyph: None,
            pos: x,
            ink_min: l.ink_min,
            ink_max: l.ink_max,
        });
        x += if l.ch == ' ' {
            space_advance
        } else {
            l.advance
        };
    }
    let mut prev = '#';
    for c in number.chars() {
        let Some(g) = find_glyph(c) else {
            return out;
        };
        x += kerning(prev, g.ch);
        chars.push(Char {
            glyph: Some(g),
            pos: x,
            ink_min: g.ink_min,
            ink_max: g.ink_max,
        });
        x += g.advance;
        prev = g.ch;
    }
    let total = x;
    let (first, last) = (&chars[0], &chars[chars.len() - 1]);
    let first_ink = first.pos + first.ink_min;
    let last_ink = last.pos + last.ink_max;
    let ellipsis = find_glyph('\u{2026}');

    out.baked = true;
    let available = bar_width - chrome::TITLE_MIN_ORIGIN - 1 - chrome::TITLE_RIGHT_GAP;
    let ink_width = last_ink - first_ink;
    let prefix_len = PREFIX_LETTERS.len();
    let place = |out: &mut TitleLayout, c: &Char, shift: f64| {
        let glyph = c
            .glyph
            .expect("only characters after the prefix are placed");
        out.glyphs.push((glyph, (c.pos + shift).round() as i32));
    };

    if ink_width <= f64::from(available) {
        out.origin = chrome::TITLE_MIN_ORIGIN.max((bar_width - total.ceil() as i32) / 2);
        out.prefix_cols = chrome::PREFIX_COLS;
        for c in &chars[prefix_len..] {
            place(&mut out, c, 0.0);
        }
        return out;
    }
    out.origin = chrome::TITLE_MIN_ORIGIN;
    if ink_width - f64::from(available) <= chrome::TITLE_TIGHTENING * ink_width
        && !number.is_empty()
    {
        // The bar squeezes the whole title; the fixed part here is a strip that can't be
        // squeezed, so the characters after it take up the slack between them.
        out.prefix_cols = chrome::PREFIX_COLS;
        let span = last.pos - chrome::PREFIX_ADVANCE;
        let want = f64::from(available) + first_ink - last.ink_max - chrome::PREFIX_ADVANCE;
        let s = if span > 0.0 {
            0.6f64.max(want / span)
        } else {
            1.0
        };
        for c in &chars[prefix_len..] {
            let shifted = chrome::PREFIX_ADVANCE + (c.pos - chrome::PREFIX_ADVANCE) * s;
            place(&mut out, c, shifted - c.pos);
        }
        return out;
    }
    // Truncate: the most of the title that still fits with an ellipsis after it.
    let ellipsis_ink = ellipsis.map_or(0.0, |e| e.ink_max);
    let keep = (1..chars.len())
        .rev()
        .find(|&n| chars[n].pos + ellipsis_ink - first_ink <= f64::from(available))
        .unwrap_or(0);
    if keep == 0 {
        return out;
    }
    if keep < prefix_len {
        let end = chars[keep - 1].pos + chars[keep - 1].ink_max;
        out.prefix_cols = chrome::PREFIX_COLS.min(end.ceil() as i32 + 1);
    } else {
        out.prefix_cols = chrome::PREFIX_COLS;
        for c in &chars[prefix_len..keep] {
            place(&mut out, c, 0.0);
        }
    }
    if let Some(e) = ellipsis {
        out.glyphs.push((e, chars[keep].pos.round() as i32));
    }
    out
}

/// One title bar at 1x, `w` pixels wide: the bar's rows, corners and buttons, then the title.
pub fn render_title_bar(w: i32, title: &str) -> Vec<Color> {
    use chrome::*;
    let mut bar = vec![Color::default(); (w * TITLE_BAR_HEIGHT) as usize];
    let at = |table: &[u8], i: i32| rgb(&table[(i * 3) as usize..]);
    for y in 0..TITLE_BAR_HEIGHT {
        for x in 0..w {
            let mut p = at(&TITLE_BAR_ROWS, y);
            if y < CORNER_BLOCK {
                if x < CORNER_BLOCK && x < (w + 1) / 2 {
                    p = at(&CORNER_TL, y * CORNER_BLOCK + x);
                } else if x >= w - CORNER_BLOCK {
                    p = at(&CORNER_TR, y * CORNER_BLOCK + x - (w - CORNER_BLOCK));
                }
            }
            let (bx, by) = (x - BUTTONS_X, y - BUTTONS_Y);
            if (0..BUTTONS_H).contains(&by) && (0..BUTTONS_W).contains(&bx) {
                p = at(&BUTTONS, by * BUTTONS_W + bx);
            }
            bar[(y * w + x) as usize] = p;
        }
    }

    let ink = rgb(&INK);
    let mut paint = |x: i32, row: i32, coverage: u8| {
        if x < 0 || x >= w || coverage == 0 {
            return;
        }
        let p = &mut bar[((TEXT_TOP + row) * w + x) as usize];
        *p = mix(*p, ink, f32::from(coverage) / 255.0);
    };
    let layout = layout_title(title, w);
    if layout.baked {
        for row in 0..TEXT_ROWS {
            for col in 0..layout.prefix_cols {
                let coverage = PREFIX_COVERAGE[(row * PREFIX_COLS + col) as usize];
                paint(layout.origin + col, row, coverage);
            }
            for &(g, gx) in &layout.glyphs {
                for col in 0..g.cols {
                    let coverage = g.coverage[(row * g.cols + col) as usize];
                    paint(layout.origin + gx + g.offset + col, row, coverage);
                }
            }
        }
        return bar;
    }

    // Not a segcam title: the bitmap font, centred, in the title's ink.
    let (left, right) = (26, 8);
    let text = fit_text(title, w - left - right, 2);
    let tx = left + (w - left - right - text_width(&text, 2)) / 2;
    let ty = (TITLE_BAR_HEIGHT - text_height(2)) / 2;
    for (i, c) in (0..).zip(text.chars()) {
        for (gy, bits) in (0..).zip(font::glyph(c)) {
            for gx in 0..font::GLYPH_WIDTH {
                if bits & (1 << (font::GLYPH_WIDTH - 1 - gx)) == 0 {
                    continue;
                }
                for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let x = tx + i * font::ADVANCE * 2 + gx * 2 + sx;
                    let y = ty + gy * 2 + sy;
                    if (0..w).contains(&x) && (0..TITLE_BAR_HEIGHT).contains(&y) {
                        bar[(y * w + x) as usize] = ink;
                    }
                }
            }
        }
    }
    bar
}

// ---------------------------------------------------------------------------------------
// The window

/// The window's shadow: a Gaussian-blurred copy of the window's rounded shape, a little lower,
/// fitted to a screen capture (within a level of the real one). Away from the corners that is
/// the blur of a box, which is separable; `corner` holds what the rounded corners take away
/// from it, tabulated once per canvas scale.
pub struct ShadowKernel {
    pub sigma: f64,
    pub offset_y: f64,
    /// How far the shadow is drawn past the frame.
    pub reach: i32,
    /// The corner table covers offsets `corner_min_offset..corner_min_offset + corner_size` from
    /// a corner.
    pub(crate) corner_min_offset: i32,
    pub(crate) corner_size: i32,
    pub(crate) corner_table: Vec<f32>,
}

impl ShadowKernel {
    pub fn new(scale: f64) -> Self {
        let sigma = chrome::SHADOW_SIGMA * scale;
        let offset_y = chrome::SHADOW_OFFSET_Y * scale;
        let radius = f64::from(chrome::CORNER_RADIUS) * scale;
        let reach = (3.0 * sigma + offset_y).ceil() as i32;
        let corner_min_offset = -((3.0 * sigma).ceil() as i32);
        let corner_size = (radius + 3.0 * sigma).ceil() as i32 - corner_min_offset;

        // The corner square's pixels that lie outside the quarter circle: the shape is missing
        // them, so the box blur counts them and they come back off.
        let r = radius.ceil() as i32;
        let mut missing = Vec::new();
        for u in 0..r {
            for v in 0..r {
                let (pu, pv) = (f64::from(u) + 0.5, f64::from(v) + 0.5);
                if (radius - pu).hypot(radius - pv) > radius {
                    missing.push((pu, pv));
                }
            }
        }
        let norm = 1.0 / (2.0 * std::f64::consts::PI * sigma * sigma);
        let mut corner_table = vec![0f32; (corner_size * corner_size) as usize];
        for j in 0..corner_size {
            for i in 0..corner_size {
                let (ox, oy) = (
                    f64::from(corner_min_offset + i) + 0.5,
                    f64::from(corner_min_offset + j) + 0.5,
                );
                let s: f64 = missing
                    .iter()
                    .map(|&(mx, my)| {
                        let (dx, dy) = (ox - mx, oy - my);
                        (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
                    })
                    .sum();
                corner_table[(j * corner_size + i) as usize] = (s * norm) as f32;
            }
        }
        Self {
            sigma,
            offset_y,
            reach,
            corner_min_offset,
            corner_size,
            corner_table,
        }
    }

    /// `window` grown by how far the shadow reaches.
    pub fn shadow_rect(&self, window: PixelRect) -> PixelRect {
        PixelRect::new(
            window.x - self.reach,
            window.y - self.reach,
            window.w + 2 * self.reach,
            window.h + 2 * self.reach,
        )
    }
}

/// A tile's title bar at 1x, as the bar atlas holds it.
#[derive(Clone, Debug, Default)]
pub struct TitleBar {
    pub(crate) width: i32,
    pub(crate) pixels: Vec<Color>,
}

impl TitleBar {
    pub fn new(tile: &Tile, m: &SwarmMetrics) -> Self {
        let width = Self::width(tile, m);
        Self {
            width,
            pixels: render_title_bar(width, &tile.title),
        }
    }

    fn width(tile: &Tile, m: &SwarmMetrics) -> i32 {
        let window = window_rect(tile.content_rect, m.title_height);
        1.max((f64::from(window.w) / m.scale).round() as i32)
    }
}

/// The shadow kernel at `scale`. Building the corner table is slow, and hosts alternate between a
/// few canvas sizes (viewer and output), so the last `CACHE_SIZE` kernels are cached.
pub fn shadow_kernel(scale: f64) -> std::sync::Arc<ShadowKernel> {
    const CACHE_SIZE: usize = 4;
    static KERNEL_CACHE: std::sync::Mutex<Vec<(f64, std::sync::Arc<ShadowKernel>)>> =
        std::sync::Mutex::new(Vec::new());
    let mut cache = KERNEL_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = match cache.iter().position(|(s, _)| *s == scale) {
        Some(i) => cache.remove(i).1,
        None => std::sync::Arc::new(ShadowKernel::new(scale)),
    };
    if cache.len() == CACHE_SIZE {
        cache.remove(0);
    }
    cache.push((scale, kernel.clone()));
    kernel
}
