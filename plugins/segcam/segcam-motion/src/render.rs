//! What a render is asked for and the layout it draws: the settings, the luma grid, boxes
//! and labels in output pixels, and the swarm's tiles and pile. Rows run top to bottom.
//! Pixels are premultiplied unless [`RenderSettings::straight_alpha`].

use std::collections::VecDeque;

use crate::font;
use crate::incremental::IncrementalRenderer;
use crate::motion::{
    Blob, LumaGrid, MotionSettings, NormRect, SegmentKind, Segmentation, ThresholdSettings,
};
use crate::pixel::{Argb, Channel, Color, Depth, View, ViewMut};
use crate::swarm::{self, SwarmMetrics, Tile, TileFrame};
use vfx_core::cpu::FrameSource;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// The picture, each segment stroked as a box and marked with its ID chip.
    Overlay = 1,
    /// The picture, cut out by the motion mask itself.
    Matte,
    /// The picture, cut out by the segments' boxes.
    BoxMatte,
    /// segcam's desktop collage, drawn into the frame.
    Swarm,
}

impl OutputMode {
    pub const NAMES: [&str; 4] = ["Overlay", "Motion matte", "Box matte", "Swarm"];

    /// From the 0-based value of the `output` parameter.
    pub fn from_choice(choice: i32) -> Option<Self> {
        match choice {
            0 => Some(Self::Overlay),
            1 => Some(Self::Matte),
            2 => Some(Self::BoxMatte),
            3 => Some(Self::Swarm),
            _ => None,
        }
    }
}

/// What finds the segments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DetectionMode {
    /// What moved against a background of the frames before.
    #[default]
    Motion,
    /// What is brighter (or darker) than a level, frame by frame.
    Threshold,
    /// Only the ticked face parts, as segcam 1.1 does with Motion and Threshold both off.
    FacesOnly,
}

/// Which faces, face parts and bodies become segments too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaceParts {
    pub face: bool,
    pub eyes: bool,
    pub mouth: bool,
    pub body: bool,
}

impl FaceParts {
    pub fn any(&self) -> bool {
        self.face || self.eyes || self.mouth || self.body
    }
}

/// What the swarm's windows sit on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwarmBackground {
    /// The canvas stays transparent, for whatever is behind the layer.
    #[default]
    Transparent,
    Source,
    Black,
}

/// Which frames are analysed: those whose number divides by `every`, the frame rate over
/// [`Self::ANALYSIS_RATE`], rounded, at most 4. A frame between analyses shows the last one.
/// `faces_every` is 1 or 2: faces are found on every analysis, or on every second one with the
/// analysis between reusing the faces of the one before, as segcam does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalysisStep {
    pub every: i64,
    pub faces_every: i64,
}

/// How many analyses a live render's face finding covers. On macOS, where faces come from Vision,
/// a live render asks for faces on every analysed picture, and an answer that comes back late is
/// drawn when it arrives.
#[cfg(target_os = "macos")]
const LIVE_FACES_EVERY: i64 = 1;
#[cfg(not(target_os = "macos"))]
const LIVE_FACES_EVERY: i64 = 2;

impl AnalysisStep {
    pub const EVERY_FRAME: Self = Self {
        every: 1,
        faces_every: 2,
    };
    /// The analyses a second a high frame rate comes down to, as segcam 1.1 plays a file.
    pub const ANALYSIS_RATE: f64 = 60.0;
    /// The largest `every`.
    pub const MAX_EVERY: i64 = 4;

    /// For a clip at `frame_rate` frames a second; every frame where that isn't known.
    pub fn for_frame_rate(frame_rate: Option<f64>) -> Self {
        let every = frame_rate
            .filter(|r| r.is_finite() && *r > 0.0)
            .map_or(1, |r| (r / Self::ANALYSIS_RATE).round() as i64);
        Self {
            every: every.clamp(1, Self::MAX_EVERY),
            ..Self::EVERY_FRAME
        }
    }

    /// This step for a live render, which finds faces on every [`LIVE_FACES_EVERY`]th analysis.
    /// A render that may be exported keeps the step it was given.
    pub fn live(self) -> Self {
        Self {
            faces_every: LIVE_FACES_EVERY,
            ..self
        }
    }

    /// The analysis `frame` shows when frames start at `first`: its own, or the last before it.
    pub fn analysis_frame(self, frame: i64, first: i64) -> i64 {
        (frame - frame.rem_euclid(self.every)).max(first)
    }
}

impl Default for AnalysisStep {
    fn default() -> Self {
        Self::EVERY_FRAME
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderSettings {
    pub mode: OutputMode,
    pub detection_mode: DetectionMode,
    pub motion: MotionSettings,
    pub threshold: ThresholdSettings,
    pub faces: FaceParts,
    /// How many analyses before each one build its background.
    pub background_frames: i32,
    pub grid_width: i32,
    pub mirror: bool,
    pub boxes: bool,
    pub labels: bool,
    /// The host's pixels are straight, so a matte touches alpha only.
    pub straight_alpha: bool,
    /// Transparent pixels of the host's straight frames may hold colour that isn't meant to be
    /// seen. Detection and the swarm's windows weigh colour by alpha then.
    pub hidden_color: bool,
    pub box_color: Color,
    /// Swarm: how many frames back tiles are spawned from. Within them a window stays until
    /// `max_tiles` newer ones push it out, as in segcam 1.1.
    pub trail_frames: i32,
    /// Swarm: the pile size, oldest recycled first.
    pub max_tiles: i32,
    pub swarm_background: SwarmBackground,
    /// Swarm: windows show the current frame where they sit, rather than the frame they
    /// were cut from.
    pub live_windows: bool,
    /// Swarm: Overlay's boxes and labels of the analysis shown, over the windows.
    pub swarm_overlay: bool,
    pub analysis_step: AnalysisStep,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            mode: OutputMode::Overlay,
            detection_mode: DetectionMode::Motion,
            motion: MotionSettings::default(),
            threshold: ThresholdSettings::default(),
            faces: FaceParts::default(),
            background_frames: 64,
            grid_width: 192,
            mirror: false,
            boxes: true,
            labels: true,
            straight_alpha: false,
            hidden_color: false,
            box_color: Color {
                r: 0.25,
                g: 1.0,
                b: 0.4,
            },
            trail_frames: 60,
            max_tiles: 100,
            swarm_background: SwarmBackground::Transparent,
            live_windows: false,
            swarm_overlay: false,
            analysis_step: AnalysisStep::EVERY_FRAME,
        }
    }
}

impl RenderSettings {
    /// The luma grid of `frame` that segments are found on.
    pub(crate) fn luma_grid<C: Channel>(&self, frame: &View<C>) -> LumaGrid {
        if self.hidden_color {
            downsample_visible(frame, self.grid_width)
        } else {
            downsample(frame, self.grid_width)
        }
    }

    /// segcam 1.1's look, for comparing with the app: Swarm of motion and every face part, the
    /// longest trail so windows go by count, analysing as 1.1 does at the clip's `frame_rate`.
    pub fn segcam_1_1_preset(frame_rate: Option<f64>) -> Self {
        Self {
            mode: OutputMode::Swarm,
            faces: FaceParts {
                face: true,
                eyes: true,
                mouth: true,
                body: true,
            },
            trail_frames: 120,
            analysis_step: AnalysisStep::for_frame_rate(frame_rate),
            ..Self::default()
        }
    }
}

/// How many frames before the current one [`render`] wants: the background, the swarm's trail or
/// the way back to the analysis shown, and with faces the analysis whose faces it reuses.
pub fn previous_frames_needed(s: &RenderSettings) -> i32 {
    let every = s.analysis_step.every as i32;
    history_frames(s)
        + if s.mode == OutputMode::Swarm {
            s.trail_frames.max(1) - 1
        } else {
            every - 1
        }
        + i32::from(s.faces.any()) * every
}

/// How many frames before a frame its detection reaches back: the background's analyses, for
/// motion.
pub fn history_frames(s: &RenderSettings) -> i32 {
    match s.detection_mode {
        DetectionMode::Motion => s.background_frames.max(1) * s.analysis_step.every as i32,
        DetectionMode::Threshold | DetectionMode::FacesOnly => 0,
    }
}

/// The label segcam would give segment `index` (0-based, biggest first) of frame `frame`.
/// IDs are per frame, never tracked: a thing standing still in front of the camera is a new
/// segment on every frame.
pub fn segment_label(kind: SegmentKind, frame: i64, index: usize) -> String {
    format!("{}#{frame}.{}", kind.name(), index + 1)
}

/// The label of `blob`, segment `index` of frame `frame`, or the one it had if it was reused.
pub fn blob_label(blob: &Blob, frame: i64, index: usize) -> String {
    let (frame, index) = blob.reused_from.unwrap_or((frame, index));
    segment_label(blob.kind, frame, index)
}

/// The title of the window that the swarm makes of `blob`, segment `index` of frame `frame`.
pub(crate) fn window_title(blob: &Blob, frame: i64, index: usize) -> String {
    format!("LO.FI.SCI.FI {}", blob_label(blob, frame, index))
}

/// Box-averages a frame down to `target_width` columns, preserving aspect: the same four
/// samples per cell segcam takes, Rec.601 luma.
pub fn downsample<C: Channel>(v: &View<C>, target_width: i32) -> LumaGrid {
    let mut pixels = Vec::new();
    let (width, height) = for_each_cell(v, target_width, |samples| {
        pixels.push(mean_byte(samples.map(luma)));
    });
    LumaGrid {
        width,
        height,
        pixels,
        hidden: Vec::new(),
    }
}

/// [`downsample`] of a straight frame's visible colour: luma is weighted by alpha, and cells
/// whose four samples are all transparent are marked hidden.
fn downsample_visible<C: Channel>(v: &View<C>, target_width: i32) -> LumaGrid {
    let (mut pixels, mut hidden) = (Vec::new(), Vec::new());
    let (width, height) = for_each_cell(v, target_width, |samples| {
        let alphas = samples.map(|p| p.alpha.to_unit().clamp(0.0, 1.0));
        let weighted = std::array::from_fn(|i| luma(samples[i]) * alphas[i]);
        pixels.push(mean_byte(weighted));
        hidden.push(alphas == [0.0; 4]);
    });
    if !hidden.contains(&true) {
        hidden.clear();
    }
    LumaGrid {
        width,
        height,
        pixels,
        hidden,
    }
}

/// Rec.601 luma from 0 to 255.
fn luma<C: Channel>(p: &Argb<C>) -> f32 {
    255.0 * (0.114 * p.blue.to_unit() + 0.587 * p.green.to_unit() + 0.299 * p.red.to_unit())
}

fn mean_byte([a, b, c, d]: [f32; 4]) -> u8 {
    ((a + b + c + d) / 4.0).clamp(0.0, 255.0) as u8
}

/// Calls `cell` with the four samples of each cell of `v`'s grid, row by row, and returns the
/// grid's width and height, 0 where it has no cells.
fn for_each_cell<C: Channel>(
    v: &View<C>,
    target_width: i32,
    mut cell: impl FnMut([&Argb<C>; 4]),
) -> (i32, i32) {
    if v.is_empty() || target_width <= 0 {
        return (0, 0);
    }
    let (src_w, src_h) = (v.width, v.height);
    let gw = target_width.min(src_w);
    let gh = 1.max((f64::from(gw) * f64::from(src_h) / f64::from(src_w)).round() as i32);
    let scale = |i: i32, n: i32, d: i32| (i64::from(i) * i64::from(n) / i64::from(d)) as i32;

    for gy in 0..gh {
        let y0 = scale(gy, src_h, gh);
        let y1 = (y0 + 1).max(scale(gy + 1, src_h, gh));
        let row_a = v.row(y0);
        let row_b = v.row((src_h - 1).min((y0 + y1) / 2));
        for gx in 0..gw {
            let x0 = scale(gx, src_w, gw);
            let x1 = (x0 + 1).max(scale(gx + 1, src_w, gw));
            let xb = (src_w - 1).min((x0 + x1) / 2) as usize;
            let x0 = x0 as usize;
            cell([&row_a[x0], &row_a[xb], &row_b[x0], &row_b[xb]]);
        }
    }
    (gw, gh)
}

/// A rect in output pixels with a top-left origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl PixelRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }
}

pub fn intersect(a: PixelRect, b: PixelRect) -> PixelRect {
    let (x0, y0) = (a.x.max(b.x), a.y.max(b.y));
    let (x1, y1) = ((a.x + a.w).min(b.x + b.w), (a.y + a.h).min(b.y + b.h));
    PixelRect::new(x0, y0, (x1 - x0).max(0), (y1 - y0).max(0))
}

/// True if `outer` covers every pixel of `inner`. An empty `inner` is covered by anything.
pub fn contains(outer: PixelRect, inner: PixelRect) -> bool {
    if inner.is_empty() {
        return true;
    }
    inner.x >= outer.x
        && inner.y >= outer.y
        && inner.x + inner.w <= outer.x + outer.w
        && inner.y + inner.h <= outer.y + outer.h
}

/// Normalized → output pixels, mirrored about the vertical centre line if asked.
pub fn norm_rect_to_pixels(r: &NormRect, width: i32, height: i32, mirrored: bool) -> PixelRect {
    let x = if mirrored { 1.0 - r.x - r.w } else { r.x };
    let (w, h) = (f64::from(width), f64::from(height));
    let (x0, y0) = ((x * w).floor() as i32, (r.y * h).floor() as i32);
    let (x1, y1) = (
        ((x + r.w) * w).ceil() as i32,
        ((r.y + r.h) * h).ceil() as i32,
    );
    PixelRect::new(x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
}

pub fn text_width(text: &str, scale: i32) -> i32 {
    if text.is_empty() {
        0
    } else {
        text.len() as i32 * font::ADVANCE * scale - scale
    }
}

pub fn text_height(scale: i32) -> i32 {
    font::GLYPH_HEIGHT * scale
}

/// The longest prefix of `text` that fits in `width`, with ".." where it was cut.
pub fn fit_text(text: &str, width: i32, scale: i32) -> String {
    if text_width(text, scale) <= width {
        return text.to_string();
    }
    (0..text.len())
        .rev()
        .filter(|&n| text.is_char_boundary(n))
        .map(|n| format!("{}..", &text[..n]))
        .find(|cut| text_width(cut, scale) <= width)
        .unwrap_or_default()
}

/// The overlay's measures at a canvas height.
pub(crate) struct OverlayLayout {
    pub line: i32,
    pub text_scale: i32,
}

impl OverlayLayout {
    pub fn new(canvas_height: i32) -> Self {
        Self {
            line: 2.max((f64::from(canvas_height) / 540.0).round() as i32),
            text_scale: 1.max((f64::from(canvas_height) / 600.0).round() as i32),
        }
    }

    /// The gap between an ID chip's edge and its text.
    pub fn chip_padding(&self) -> i32 {
        2 * self.text_scale
    }

    /// The ID chip of box `r`: on the box's top edge, outside it; inside if the box is at the top.
    pub fn chip(&self, r: PixelRect, label: &str) -> PixelRect {
        let (scale, pad) = (self.text_scale, self.chip_padding());
        let mut chip = PixelRect::new(
            r.x,
            r.y - text_height(scale) - 2 * pad,
            text_width(label, scale) + 2 * pad,
            text_height(scale) + 2 * pad,
        );
        if chip.y < 0 {
            chip.y = r.y;
        }
        chip
    }
}

/// The tiles a frame's blobs become, titled with their labels, cut from a frame of
/// `frame_size` or, for faces and bodies, `faces_size`. They go bottom to top as segcam 1.1 stacks
/// one analysis: faces and their parts, bodies, then motion or threshold regions,
/// biggest first.
/// Reused faces already have windows from their own frame, and faces whose window waits get one
/// from the next answer, so they get tiles only if `include_reused_faces` asks for them.
pub fn frame_tiles(
    motion: &Segmentation,
    frame_size: Option<(i32, i32)>,
    faces_size: Option<(i32, i32)>,
    number: i64,
    (canvas_w, canvas_h): (i32, i32),
    mirrored: bool,
    include_reused_faces: bool,
) -> Vec<Tile> {
    let blobs = &motion.blobs;
    let is_region = |b: usize| {
        matches!(
            blobs[b].kind,
            SegmentKind::Motion | SegmentKind::ThresholdRegion
        )
    };
    let faces = (0..blobs.len()).filter(|&b| {
        !is_region(b)
            && (include_reused_faces || (blobs[b].reused_from.is_none() && !blobs[b].window_waits))
    });
    let order = faces.chain((0..blobs.len()).filter(|&b| is_region(b)));
    order
        .map(|b| {
            let blob = &blobs[b];
            let title = window_title(blob, number, b);
            let (cut_from, size) = match faces_size {
                Some(size) if !is_region(b) => (TileFrame::Faces, Some(size)),
                _ => (TileFrame::Analysed, frame_size),
            };
            let mut tile = Tile::new(blob, size, title, canvas_w, canvas_h, mirrored);
            tile.cut_from = cut_from;
            tile
        })
        .collect()
}

/// A cached tile in a [`Pile`], with its frame and its index in that frame's tiles.
#[derive(Clone, Copy)]
pub struct PileEntry<'a> {
    pub tile: &'a Tile,
    pub frame: i64,
    pub index: usize,
}

/// An entry of a [`Pile`], with what it adds to the pile's byte budget.
struct PiledTile<'a> {
    entry: PileEntry<'a>,
    /// A newer tile covers it whole, so it isn't drawn.
    buried: bool,
    /// What it adds to the pile's `stored_pixels`: 0 once buried.
    counted_pixels: usize,
}

/// segcam's pile, oldest first. It is only trimmed by count, so a window stays until
/// `max_tiles` newer ones push it out. The byte budget is a last resort for extreme piles.
pub struct Pile<'a> {
    tiles: VecDeque<PiledTile<'a>>,
    stored_pixels: usize,
    title_height: i32,
    canvas: PixelRect,
    max_tiles: usize,
}

impl<'a> Pile<'a> {
    const BYTE_BUDGET: usize = 768 << 20;

    pub fn new(canvas_w: i32, canvas_h: i32, max_tiles: i32) -> Self {
        Self {
            tiles: VecDeque::new(),
            stored_pixels: 0,
            title_height: SwarmMetrics::new(canvas_h).title_height,
            canvas: PixelRect::new(0, 0, canvas_w, canvas_h),
            max_tiles: max_tiles.max(1) as usize,
        }
    }

    /// Adds `tile` on top, burying older tiles it covers and trimming the oldest.
    pub fn push(&mut self, entry: PileEntry<'a>) {
        let tile = entry.tile;
        let tile_pixels = tile
            .crop
            .map_or(0, |_| (tile.clipped_rect.w * tile.clipped_rect.h) as usize);
        self.stored_pixels += tile_pixels;
        let cover = swarm::window_rect(entry.tile.content_rect, self.title_height);
        for older in self.tiles.iter_mut().filter(|t| !t.buried) {
            let visible = intersect(
                swarm::window_rect(older.entry.tile.content_rect, self.title_height),
                self.canvas,
            );
            if contains(cover, visible) {
                older.buried = true;
                self.stored_pixels -= older.counted_pixels;
                older.counted_pixels = 0;
            }
        }
        self.tiles.push_back(PiledTile {
            entry,
            buried: entry.tile.hidden,
            counted_pixels: tile_pixels,
        });
        while self.tiles.len() > self.max_tiles
            || (self.stored_pixels * size_of::<Argb<u8>>() > Self::BYTE_BUDGET
                && self.tiles.len() > 1)
        {
            if let Some(oldest) = self.tiles.pop_front() {
                self.stored_pixels -= oldest.counted_pixels;
            }
        }
    }

    /// The entries still drawn, oldest first.
    pub fn visible_entries(&self) -> impl Iterator<Item = PileEntry<'a>> + '_ {
        self.tiles.iter().filter(|t| !t.buried).map(|t| t.entry)
    }
}

/// Renders the last of `frame_count` frames into `out`. `frame_number` is that frame's
/// number, used for the IDs; the frame `k` before it is `frame_number - k`. Frames at
/// another depth than `out` count as missing. It draws on the process's GPU, and fails
/// while there is none.
pub fn render<C: Depth>(
    s: &RenderSettings,
    frames: &mut dyn FrameSource,
    frame_count: usize,
    frame_number: i64,
    out: &mut ViewMut<C>,
) -> Result<(), vfx_core::RenderError> {
    IncrementalRenderer::default().render_frame(s, frames, frame_count, frame_number, out)
}
