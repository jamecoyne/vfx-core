//! Incremental segcam Motion render. Caches each frame's luma grid, analysis and tiles, keyed
//! by a hash of its pixels and an `AnalysisKey`. Where earlier frames can change upstream
//! (OpenFX), a render reads every frame it depends on and recomputes only what a changed hash
//! invalidates. Where they are immutable ([`FrameSource::fixed`]: a host's own frame history, as
//! in Resolume and the preview, or Resolve while it streams), it reads only uncached frames and
//! the current one, so an edit in Resolve appears when that frame renders or at the next check.
//! Output depends only on pixels and settings, never on render order, except while a live source
//! leaves frames out. The key includes the first background frame, so analysis computed near the
//! start of the frames stays valid.
//!
//! Sources holding only their newest frames ([`FrameSource::held`]) cannot supply older frames
//! again: their tiles are never recut, so new settings reach new windows only (as segcam 1.1),
//! and tiles the pile no longer draws release their pixels.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{RangeBounds, RangeInclusive};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::LazyLock;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use vfx_core::cpu::{FrameSource, Image};
use vfx_core::{Reading, RenderError, Report};
use vfx_plugin::vfx_host::by_rows;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::analysed_frame::{AnalysedFrames, FinishedFrame};
use crate::faces::{AnalysedImage, LiveFaces};
use crate::gpu::{self, AtlasAllocation, Drawer};
use crate::grid_pass::GridError;
#[cfg(not(target_arch = "wasm32"))]
use crate::grid_wait::{GridWait, WaitCounts};
use crate::motion::{self, LumaGrid, MotionSettings, Segmentation, ThresholdSettings};
use crate::output_pass::Marks;
use crate::pixel::{Argb, Channel, Depth, View, ViewMut};
use crate::render::{
    AnalysisStep, DetectionMode, FaceParts, OutputMode, Pile, PileEntry, RenderSettings,
    SwarmBackground, frame_tiles, history_frames, previous_frames_needed,
};
use crate::swarm::{self, SwarmMetrics, Tile};
use crate::swarm_pass::{DrawError, DrawFrame, Layers};
use crate::tile_gate::{Entry, OnThread};

/// The render error for a grid that couldn't be made or read back.
fn grid_failure(error: GridError) -> RenderError {
    match error {
        GridError::Readback(vfx_core::ReadbackError::DeviceLost) => RenderError::DeviceLost,
        GridError::Readback(vfx_core::ReadbackError::Timeout) => RenderError::Timeout,
        error => RenderError::Internal(Box::new(error)),
    }
}

/// What every cached frame shares; a change clears the whole history.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HistoryFormat {
    width: i32,
    height: i32,
    channel_bytes: usize,
    grid_width: i32,
    hidden_color: bool,
}

/// Settings a frame's segments depend on, besides the grids.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DetectionSettings {
    detection_mode: DetectionMode,
    motion: MotionSettings,
    background_frames: i32,
    every: i64,
    faces_every: i64,
    threshold: ThresholdSettings,
    faces: FaceParts,
}

impl DetectionSettings {
    fn new(s: &RenderSettings) -> Self {
        Self {
            detection_mode: s.detection_mode,
            motion: s.motion,
            background_frames: s.background_frames,
            every: s.analysis_step.every,
            faces_every: s.analysis_step.faces_every,
            threshold: s.threshold,
            faces: s.faces,
        }
    }
}

/// The settings that decide what is kept of a frame. The others change only which of it
/// a render draws, and how.
#[derive(Debug)]
#[expect(dead_code, reason = "read through Debug")]
pub(crate) struct KeptSettings {
    detection: DetectionSettings,
    grid_width: i32,
    mirror: bool,
}

impl KeptSettings {
    pub(crate) fn new(s: &RenderSettings) -> Self {
        Self {
            detection: DetectionSettings::new(s),
            grid_width: s.grid_width,
            mirror: s.mirror,
        }
    }
}

/// Cache key of a frame's analysis and tiles, besides its pixel hash.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AnalysisKey {
    detection: DetectionSettings,
    /// First background frame: later than usual near the start of the frames.
    background_start: i64,
    /// For a frame reusing an earlier analysis's faces: that frame and its `background_start`,
    /// since the faces keep the IDs they had there.
    face_source: Option<(i64, i64)>,
}

/// What a render knows of a frame's pixels from having read them.
#[derive(Clone, Copy, PartialEq)]
enum PixelsRead {
    /// Their hash: an upstream edit can leave the luma grid unchanged.
    Hash(u64),
    /// A live source numbers each frame once, so it doesn't pay for a hash. Any later check that
    /// does hash the frame finds it changed, so it is worked out again.
    NotHashed,
}

/// A frame's segments, with the key they were found for.
struct Analysis {
    key: AnalysisKey,
    segments: Segmentation,
}

/// A frame's tiles, with the key and mirroring they were cut for.
struct CutTiles {
    key: AnalysisKey,
    mirror: bool,
    tiles: Vec<Tile>,
}

/// What is kept of one frame for later frames' analyses and for draws. Each
/// part comes and goes on its own: a change to a frame drops the analysis of
/// the frames that used it as background, and keeps their grids.
#[derive(Default)]
struct FrameRecord {
    /// The frame's luma, which later frames' backgrounds read. Never drawn.
    grid: Option<LumaGrid>,
    analysis: Option<Analysis>,
    /// Pixels cut from the frame, freed apart from the rest once no draw shows
    /// them.
    tiles: Option<CutTiles>,
}

/// A frame's record and what the renderer knows of it.
#[derive(Default)]
struct KeptFrame {
    record: FrameRecord,
    read: Option<PixelsRead>,
    /// Under a fetch budget, an earlier frame its analysis used has changed
    /// or wasn't read. The analysis and tiles are drawn until redone.
    stale: bool,
    /// The budgeted render that last verified it or found it missing, 0 for
    /// none. Checks take the oldest first.
    last_checked: u64,
}

/// Renders of neighbouring frames that each check the earlier ones, as every render does in an
/// export slower than the host's idea of a stream. A render that comes soon enough to be a stream
/// checks nothing. The run goes on after a few of those, but playback ends it.
#[derive(Clone, Copy, Default)]
struct SlowRun {
    /// The last render's frame and when it ended, if it succeeded.
    last: Option<(i64, Instant)>,
    renders: u32,
    /// Renders in a row that were part of a stream.
    streamed: u32,
}

impl SlowRun {
    /// The most frames between two neighbours. A swapped pair steps two forward.
    const MAX_STEP: u64 = 2;

    /// Renders before a run counts as one. The first may follow an edit, and so may the one after
    /// a seek.
    const SETTLED: u32 = 3;

    /// The kept frames each render checks at least, while others still wait to be read. An edit to
    /// the whole clip shows in any of them.
    const CHECKS: usize = 2;

    /// The most renders in a row that are part of a stream. More are playback, which people pause
    /// to edit.
    const MOST_STREAMED: u32 = 8;

    /// The longest time between two renders of a run. An edit made in between would show late, so
    /// this is less than a person takes to edit a clip and start the next export.
    const MAX_GAP: Duration = Duration::from_secs(3);

    /// Starts a render of `number`, which `checks` earlier frames or is part of a stream. Returns
    /// whether it checks and goes on with a settled run.
    fn start(&mut self, number: i64, checks: bool) -> bool {
        let goes_on = self.last.take().is_some_and(|(last, ended)| {
            (1..=Self::MAX_STEP).contains(&last.abs_diff(number))
                && ended.elapsed() <= Self::MAX_GAP
        });
        self.streamed = match checks {
            true => 0,
            false => self.streamed.saturating_add(1),
        };
        if !goes_on || self.streamed > Self::MOST_STREAMED {
            self.renders = 0;
        }
        self.renders = self.renders.saturating_add(u32::from(checks));
        checks && self.renders >= Self::SETTLED
    }

    fn end(&mut self, number: i64) {
        self.last = Some((number, Instant::now()));
    }
}

/// How long a render that isn't live waits for the next device after a loss, so an editor's
/// export draws the frame on it instead of failing it. Face models that stop working get as
/// long to load again. The wait is 30 s, or
/// `SEGCAM_NEXT_DEVICE_WAIT_MS` milliseconds when that is set. The OpenFX mini host sets it
/// to test a device that doesn't come back.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn next_device_wait() -> Duration {
    static WAIT: LazyLock<Duration> = LazyLock::new(|| {
        let ms = std::env::var("SEGCAM_NEXT_DEVICE_WAIT_MS").ok();
        let ms = ms.and_then(|ms| ms.trim().parse().ok());
        ms.map_or(Duration::from_secs(30), Duration::from_millis)
    });
    *WAIT
}

#[derive(Default)]
pub struct IncrementalRenderer {
    history_format: Option<HistoryFormat>,
    kept: BTreeMap<i64, KeptFrame>,
    /// Renders under a fetch budget so far, which date
    /// [`KeptFrame::last_checked`].
    budgeted_render_count: u64,
    /// The last budgeted render from an unfixed source, which may follow an
    /// edit. A stream checks the frames checked before it.
    last_unfixed_render: u64,
    /// The budgeted render where the current run of changes was found.
    /// Frames checked before it are read oldest first with those to rebuild,
    /// so no frame is redone from an unchecked background frame.
    changes_found_at: u64,
    slow_run: SlowRun,
    /// Created on the first GPU render after the device opens, not per instance, because hosts
    /// create instances often. A frame's tiles enter the atlas on first GPU draw.
    drawer: Option<Box<Drawer>>,
    atlas: AtlasPlacements,
    /// Whether the last render's source is live, so it must not stall to stay exact.
    source_is_live: bool,
    /// A device this instance drew on was lost, and the slot hasn't given it the next
    /// one yet.
    awaiting_device: bool,
    /// A render that isn't live waited [`next_device_wait`] for the next device and none came.
    /// Renders don't wait again until a device comes.
    #[cfg(not(target_arch = "wasm32"))]
    next_device_overdue: bool,
    /// Replaces the wait for the next device. Tests set it.
    #[cfg(test)]
    test_next_device_wait: Option<std::time::Duration>,
    /// Suppresses repeat logs of the same message.
    last_reported_fault: Option<String>,
    /// `None` before the first render.
    drew_on_gpu: Option<bool>,
    /// The last live render showed an older analysis than its own frame's, lacked its frame's
    /// windows for its mirror, or left out faces whose detection or models weren't ready
    /// ([`Report::incomplete`]).
    incomplete: bool,
    /// This render may be exported under a fetch budget, so an earlier frame's windows stay out
    /// until its background is all read.
    whole_only: bool,
    /// The windows of the last render beside others didn't fit the GPU although it drew alone.
    /// The next ones don't try again until they do.
    full_alone: bool,
    /// [`RenderPlan::reused_faces_need_windows`] in the last render.
    reused_faces_had_windows: Option<bool>,
    faces_wanted: bool,
    analyser: Analyser,
    readings: Vec<Reading>,
    /// Live renders act as if the face models were still loading.
    #[cfg(test)]
    simulate_models_loading: bool,
    /// A host's texture the render may draw into instead of its output.
    texture: Option<TextureOffer>,
    /// The slot context this instance draws with when it isn't the process's.
    #[cfg(test)]
    test_slot_context: Option<&'static gpu::SlotContext>,
    /// Renders act as a browser's, which can't read the swarm back.
    #[cfg(test)]
    test_in_browser: bool,
    /// The frames of a live source whose frames are textures, on the drawer's device.
    analysed_frames: Option<AnalysedFrames>,
    /// The frame the last live render from textures rendered.
    last_texture_frame: Option<i64>,
    /// When a live render from a frame texture waits for its frame's grid.
    #[cfg(not(target_arch = "wasm32"))]
    grid_wait: GridWait,
}

/// Holds a host's texture output ([`vfx_core::FrameOut::Texture`]) offered to one
/// render, the record of the device the texture is on, and whether the render drew into
/// it.
struct TextureOffer {
    faults: vfx_core::DeviceFaults,
    frame: vfx_core::Frame,
    drawn_into: bool,
}

/// What stays the same through one render.
struct RenderPlan<'a> {
    s: &'a RenderSettings,
    number: i64,
    /// The frame at index 0 of this render's count. A source that holds fewer frames than it
    /// counts ([`FrameSource::held`]) can't hand over the oldest of them.
    window_start: i64,
    canvas: (i32, i32),
    to_analyse: BTreeSet<i64>,
    /// How many frames back a frame's background reaches.
    background: i64,
    /// Frames using a frame as background and, with faces, the next analysis.
    invalidation_reach: i64,
    trail_len: i64,
    fixed: bool,
    live: bool,
    /// The earlier frames this render may read ([`FrameSource::fetch_budget`]).
    fetch_budget: Option<usize>,
    /// The host may write this render to a file ([`FrameSource::may_be_exported`]).
    may_be_exported: bool,
    /// A live source numbers each frame once, so a number says which frame it is.
    numbers_identify_frames: bool,
    /// The current frame is analysed again to take what detection found in it, rather than an
    /// earlier frame's faces: a picture that holds still stays one frame, and only an analysis
    /// takes faces.
    takes_faces_on_held_picture: bool,
}

impl<'a> RenderPlan<'a> {
    /// Whether faces need windows on the frames that reuse them, because the trail is too short
    /// to reach the frame they were found on.
    fn reused_faces_need_windows(&self) -> bool {
        self.trail_len <= self.s.analysis_step.every
    }

    fn new(
        s: &'a RenderSettings,
        source: &dyn FrameSource,
        count: usize,
        number: i64,
        canvas: (i32, i32),
    ) -> Self {
        let window_start = number - count as i64 + 1;
        let background = i64::from(history_frames(s));
        Self {
            s,
            number,
            window_start,
            canvas,
            to_analyse: frames_to_analyse(s, number, window_start),
            background,
            invalidation_reach: background.max(i64::from(s.faces.any()) * s.analysis_step.every),
            trail_len: trail_frame_count(s),
            fixed: source.fixed(),
            live: source.live(),
            fetch_budget: source.fetch_budget(),
            may_be_exported: source.may_be_exported(),
            numbers_identify_frames: source.fixed() && source.live(),
            takes_faces_on_held_picture: false,
        }
    }

    /// The plan for rendering `frame` itself, for a live render that analyses `frame` after
    /// later frames were rendered. Its `window_start` and `to_analyse` follow the count rule
    /// of a host that hands over every frame it needs, such as the preview. A streaming
    /// history can start that frame's window elsewhere for a few frames after the background
    /// grows. The analysis is then kept and looked up under the same key, from this plan.
    fn at(&self, frame: i64) -> RenderPlan<'a> {
        let window_start = self.window_start_of(frame);
        let mut to_analyse = frames_to_analyse(self.s, frame, window_start);
        // A held frame this render analyses off the cadence stays in its own plan.
        if frame == self.number && self.to_analyse.contains(&frame) {
            to_analyse.insert(frame);
        }
        RenderPlan {
            number: frame,
            window_start,
            to_analyse,
            takes_faces_on_held_picture: false,
            ..*self
        }
    }

    /// The first frame the render of `frame` counted: `previous_frames_needed(s)` frames
    /// back, but not before frame 0, a source's first. If this render starts before frame
    /// 0, its own start is the floor instead.
    fn window_start_of(&self, frame: i64) -> i64 {
        let needed = i64::from(previous_frames_needed(self.s));
        (frame - needed).max(self.window_start.min(0))
    }

    /// The newest frame this render analyses and the frames of its background
    /// that analysis reads.
    fn newest_analysis_inputs(&self) -> BTreeSet<i64> {
        let Some(&frame) = self.to_analyse.range(..=self.number).next_back() else {
            return BTreeSet::new();
        };
        let every = self.s.analysis_step.every;
        (analysis_key(self.s, frame, self.window_start).background_start..frame)
            .filter(|f| f.rem_euclid(every) == 0)
            .chain([frame])
            .collect()
    }

    /// What a render must read when earlier frames may have changed. Frames between analyses are
    /// no analysis's input.
    fn frames_feeding_analysis(&self) -> BTreeSet<i64> {
        let oldest_analysed = self
            .to_analyse
            .first()
            .map_or(self.number, |&f| f.min(self.number));
        let oldest = (oldest_analysed - self.background).max(self.window_start);
        (oldest..=self.number)
            .filter(|f| {
                f.rem_euclid(self.s.analysis_step.every) == 0
                    || *f == self.number
                    || self.to_analyse.contains(f)
            })
            .collect()
    }
}

/// What a render under a fetch budget reads.
struct BudgetedReads {
    /// Every frame it reads, the current one included.
    read: BTreeSet<i64>,
    /// Those read to show them unchanged.
    checks: BTreeSet<i64>,
    /// Frames to rebuild left for later renders.
    deferred: Vec<i64>,
}

/// What a frame without a cached analysis draws from.
static NO_SEGMENTS: Segmentation = Segmentation {
    blobs: Vec::new(),
    mask: Vec::new(),
    width: 0,
    height: 0,
};

impl IncrementalRenderer {
    fn slot_context(&self) -> &'static gpu::SlotContext {
        #[cfg(test)]
        if let Some(slot_context) = self.test_slot_context {
            return slot_context;
        }
        &gpu::SLOT_CONTEXT
    }

    /// The drawer, once a render has drawn on the GPU.
    pub fn drawer(&self) -> Option<&Drawer> {
        self.drawer.as_deref()
    }

    /// Whether the GPU drew the last render's output.
    pub fn last_draw_on_gpu(&self) -> bool {
        self.drew_on_gpu == Some(true)
    }

    /// Draws with `drawer` from now on.
    #[cfg(test)]
    pub(crate) fn use_drawer(&mut self, drawer: Drawer) {
        self.set_drawer(Some(Box::new(drawer)));
    }

    fn set_drawer(&mut self, drawer: Option<Box<Drawer>>) {
        self.drawer = drawer;
        // The placements, and the frames a full atlas left out, belong to the old drawer.
        self.atlas = AtlasPlacements::default();
        self.analysed_frames = None;
        // Faces found on the GPU are held in a copy on the old device.
        self.analyser.live_faces.forget();
    }

    /// Offers the next render `texture` to draw into instead of its output. A swarm drawn on
    /// the GPU of the same device takes the offer, and
    /// [`IncrementalRenderer::took_texture`] says whether it did.
    pub fn offer_texture(&mut self, texture: vfx_core::GpuFrame<'_>) {
        let f = texture.frame;
        self.texture = Some(TextureOffer {
            faults: texture.gpu.faults(),
            frame: vfx_core::Frame {
                texture: f.texture.clone(),
                view: f.view.clone(),
                width: f.width,
                height: f.height,
                format: f.format,
            },
            drawn_into: false,
        });
    }

    /// How the live renders' waits for their own grids went.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn grid_waits(&self) -> WaitCounts {
        self.grid_wait.counts()
    }

    /// Whether faces found by an earlier detection are held for the next live renders.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn holds_faces(&self) -> bool {
        self.analyser.live_faces.holds_faces()
    }

    /// Returns whether the last render drew into the texture offered for it, and ends the offer.
    pub fn took_texture(&mut self) -> bool {
        self.texture.take().is_some_and(|offer| offer.drawn_into)
    }

    /// Whether this render can draw a swarm of `(w, h)` at `C` into the offered texture. That
    /// needs a texture on `drawer`'s device, of the canvas's size, and an 8-bit canvas.
    fn can_draw_into_texture<C: Channel>(&self, drawer: &Drawer, (w, h): (i32, i32)) -> bool {
        let fits = self.texture.as_ref().is_some_and(|offer| {
            (offer.frame.width, offer.frame.height) == (w as u32, h as u32)
                && drawer.draws_on(&offer.faults)
        });
        size_of::<C>() == 1 && fits
    }

    /// Renders the last of `count` frames, frame `number`, into `out`. Reads each frame the
    /// render depends on once, oldest first (from a fixed source, only uncached ones), and
    /// recomputes only what changed. It fails if the GPU failed the draw, but it still keeps
    /// what the render worked out from its frames.
    pub fn render_frame<C: Depth>(
        &mut self,
        s: &RenderSettings,
        source: &mut dyn FrameSource,
        count: usize,
        number: i64,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        self.render(s, None, source, count, number, out)
    }

    /// [`Self::render_frame`], with the current frame also as `texture` on the host's device.
    /// A live render into an 8-bit texture on the drawer's device draws from it and doesn't
    /// ask `source` for pixels. Overlay and the mattes then show the newest finished analysis
    /// over this frame. Faces still need the pixels on a software adapter.
    pub(crate) fn render<C: Depth>(
        &mut self,
        s: &RenderSettings,
        texture: Option<vfx_core::GpuFrame<'_>>,
        source: &mut dyn FrameSource,
        count: usize,
        number: i64,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        let exact = s.mode == OutputMode::Swarm && !source.live();
        if exact && source.many_at_once() && !cfg!(target_arch = "wasm32") {
            return self.render_beside_others(s, texture, source, count, number, out);
        }
        let slow_run = self.slow_run;
        let mut rendered = self.render_once(s, texture, source, count, number, out);
        // A frame that changed since the last render may uncover windows whose room went, after
        // this render chose the frames to read. The second render cuts them again.
        if exact && rendered.is_ok() && self.atlas.shows_freed() {
            // Drawing the frame again is no new render of the run.
            self.slow_run = slow_run;
            rendered = self.render_once(s, texture, source, count, number, out);
        }
        // One that failed before its submit would keep the atlas from other instances for as long
        // as this one is stopped.
        if rendered.is_err()
            && let Some(drawer) = &self.drawer
        {
            drawer.end_render();
        }
        rendered
    }

    /// [`Self::render`] for a host that renders many frames at once. It waits until the GPU has
    /// room for this one, and draws again alone if the others left too little after all.
    fn render_beside_others<C: Depth>(
        &mut self,
        s: &RenderSettings,
        texture: Option<vfx_core::GpuFrame<'_>>,
        source: &mut dyn FrameSource,
        count: usize,
        number: i64,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        let _on_thread = OnThread::new();
        let canvas = (out.width.unsigned_abs(), out.height.unsigned_abs());
        // The blended canvas, the host's copy of it and the frame, the depth buffer, and the
        // frame at 8 bit with its upload.
        let texel_bytes = 3 * size_of::<Argb<C>>() as u64 + 12;
        let entry = Entry {
            canvas,
            other_bytes: u64::from(canvas.0) * u64::from(canvas.1) * texel_bytes,
            alone: false,
        };
        self.open_drawer();
        if let Some(drawer) = &mut self.drawer {
            drawer.enter_gate(entry);
        }
        if !self.full_alone {
            self.atlas.end_eviction();
        }
        // Drawing the frame again is no new render of the run.
        let slow_run = self.slow_run;
        let mut rendered = self.render_once(s, texture, source, count, number, out);
        // Other renders held the room this one's windows needed.
        if rendered.is_ok()
            && self.atlas.evicted_before.is_some()
            && !self.full_alone
            && let Some(drawer) = self.drawer.as_mut().filter(|d| d.room_refused())
        {
            self.atlas = AtlasPlacements::default();
            drawer.start_over_alone(entry);
            self.slow_run = slow_run;
            rendered = self.render_once(s, texture, source, count, number, out);
        }
        self.full_alone = self.atlas.evicted_before.is_some();
        // A frame that changed since the last render may uncover windows whose room went, after
        // this render chose the frames to read. The second render cuts them again.
        if rendered.is_ok() && self.atlas.shows_freed() {
            self.slow_run = slow_run;
            rendered = self.render_once(s, texture, source, count, number, out);
        }
        if let Some(drawer) = &mut self.drawer {
            drawer.leave_gate();
        }
        rendered
    }

    /// [`Self::render`] without the second render for uncovered windows.
    fn render_once<C: Depth>(
        &mut self,
        s: &RenderSettings,
        texture: Option<vfx_core::GpuFrame<'_>>,
        source: &mut dyn FrameSource,
        count: usize,
        number: i64,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        self.drew_on_gpu = Some(false);
        self.incomplete = false;
        let after_live = std::mem::replace(&mut self.source_is_live, source.live());
        if out.is_empty() {
            return Ok(());
        }
        let live = RenderSettings {
            analysis_step: s.analysis_step.live(),
            ..*s
        };
        let s = if source.live() { &live } else { s };
        // Live renders can't block on model load, so they render without faces until ready.
        // Non-live renders may be exported and must block.
        let without_faces = RenderSettings {
            faces: FaceParts::default(),
            ..*s
        };
        let faces_loading = source.live() && s.faces.any() && !self.face_models_ready();
        self.incomplete = faces_loading;
        let s = if faces_loading { &without_faces } else { s };
        if count == 0 {
            for y in out.rows() {
                out.row_mut(y).fill(Argb::default());
            }
            return Ok(());
        }
        self.open_drawer();
        // The tile cuts and the draw count against one render.
        if let Some(drawer) = self.drawer.as_mut()
            && drawer.begin_render(source.live())
        {
            self.atlas = AtlasPlacements::default();
        }
        #[cfg(not(target_arch = "wasm32"))]
        let software = match &self.drawer {
            Some(drawer) => drawer.software_render(source.live())?,
            None => None,
        };
        let (w, h) = (out.width, out.height);
        let history_format = HistoryFormat {
            width: w,
            height: h,
            channel_bytes: size_of::<C>(),
            grid_width: s.grid_width,
            hidden_color: s.hidden_color,
        };
        if self.history_format != Some(history_format) {
            self.clear_history();
            self.history_format = Some(history_format);
        }
        if s.mode == OutputMode::Swarm
            && let Some(drawer) = self.drawer.as_mut()
        {
            drawer.fit_tile_atlas((w.unsigned_abs(), h.unsigned_abs()));
        }

        let mut plan = RenderPlan::new(s, source, count, number, (w, h));
        self.whole_only = plan.may_be_exported && plan.fetch_budget.is_some();
        let exact = !plan.live;
        self.atlas.begin_render(number, exact, after_live);
        self.recut_reused_faces(&plan);
        let current_hash = self.check_for_restart(&plan, source);
        if !plan.live || !s.faces.any() {
            self.analyser.live_faces.forget();
        }
        // Faces read pixels on a software adapter, except in a browser, which has no pixels.
        let faces_on_gpu = cfg!(target_arch = "wasm32")
            || self.drawer.as_deref().is_some_and(|drawer| {
                drawer.adapter().device_type != vfx_core::wgpu::DeviceType::Cpu
            });
        let from_texture = (!s.faces.any() || faces_on_gpu)
            && plan.live
            && self
                .drawer
                .as_deref()
                .is_some_and(|drawer| self.can_draw_into_texture::<C>(drawer, (w, h)));
        if from_texture
            && let Some(frame) = texture
            && self
                .drawer
                .as_ref()
                .is_some_and(|drawer| drawer.draws_on(&frame.gpu.faults()))
        {
            if self.analyses_held_frame(&plan) {
                plan.to_analyse.insert(number);
            }
            plan.takes_faces_on_held_picture = self.finds_held_faces(&plan);
            if self.held_faces_need_answer(&plan) {
                self.analyser.live_faces.forget_asked();
            }
            let drawn = self.render_from_texture::<C>(&plan, frame.frame);
            self.last_texture_frame = Some(number);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(software) = software {
                return drawn.and(software.finish());
            }
            return drawn;
        }
        // Frames older than this can't be read from this source again.
        let held = i64::try_from(source.held()).unwrap_or(i64::MAX);
        let oldest_held_frame = if plan.fixed {
            number.saturating_sub(held) + 1
        } else {
            i64::MIN
        };
        // A hash vouches for what a frame's pixels gave. Those of a frame out of the source's reach
        // get released, so a source that hands it over again later has it worked out again.
        if plan.fixed && held != i64::MAX {
            for (_, kept) in self.kept.range_mut(..oldest_held_frame) {
                kept.read = None;
            }
        }
        plan.takes_faces_on_held_picture = self.drop_analysis_for_waiting_faces(&plan);
        let swarm = s.mode == OutputMode::Swarm;
        if swarm {
            self.pin_unreadable_frames(s, plan.window_start, number, oldest_held_frame);
            // A frame whose room went while hidden and that shows again, as on a step back,
            // is read and cut again before this render draws it.
            let (w, h) = plan.canvas;
            let pile = build_pile(&self.kept, s, count, number, (w, h), self.whole_only);
            let visible: Vec<PileEntry> = pile.visible_entries().collect();
            self.atlas.note_shown(number, &visible);
            self.atlas.forget_returning(&visible);
        }
        let (mut checks, mut deferred) = (BTreeSet::new(), Vec::new());
        let (mut all_verified, mut changed) = (false, false);
        let may_start_export = plan.fetch_budget.is_some() && plan.may_be_exported && !plan.fixed;
        // Playback that isn't exported may draw frames it kept from before an edit.
        if plan.fetch_budget.is_none() || !plan.may_be_exported {
            self.slow_run = SlowRun::default();
        }
        let slow_run = self.slow_run.start(number, may_start_export);
        let frames_to_read = match plan.fetch_budget {
            None if plan.fixed => {
                self.frames_to_read(s, plan.window_start, number, oldest_held_frame)
            }
            None => plan.frames_feeding_analysis(),
            Some(budget) if may_start_export && !slow_run => {
                let reads = self.start_over_within(budget, &plan, oldest_held_frame);
                (checks, deferred) = (reads.checks, reads.deferred);
                reads.read
            }
            Some(budget) => {
                self.budgeted_render_count += 1;
                if !plan.fixed {
                    self.last_unfixed_render = self.budgeted_render_count;
                }
                let mut rebuild =
                    self.frames_to_read(s, plan.window_start, number, oldest_held_frame);
                let checked = |f: &i64| self.kept.get(f).map_or(0, |kept| kept.last_checked);
                // A frame found missing is checked for its return with the
                // verified ones, or a missing frame that is never analysed would
                // take the budget every render.
                let known_missing: Vec<i64> = rebuild
                    .iter()
                    .copied()
                    .filter(|&f| f != number && self.is_known_missing(f))
                    .collect();
                for f in &known_missing {
                    rebuild.remove(f);
                }
                let verified_from = match plan.fixed {
                    true => self.last_unfixed_render.max(self.changes_found_at),
                    false => self.changes_found_at,
                };
                let (unverified, mut verified): (Vec<i64>, Vec<i64>) = plan
                    .frames_feeding_analysis()
                    .into_iter()
                    .filter(|f| *f >= oldest_held_frame && !rebuild.contains(f))
                    .partition(|f| checked(f) < verified_from);
                // A stream checks only what may have changed before it began.
                if plan.fixed {
                    verified.clear();
                }
                verified.extend(
                    known_missing
                        .into_iter()
                        .filter(|f| !unverified.contains(f)),
                );
                verified.sort_by_key(|f| (checked(f), *f));
                verified.dedup();
                // Frames still to rebuild belong to the run that made them stale.
                all_verified = unverified.is_empty()
                    && rebuild
                        .iter()
                        .all(|f| *f == number || checked(f) >= verified_from);
                // A stream reads the frames it went over, which have nothing
                // kept, before the rest, or a frame the host skipped would wait
                // behind the checks a render that wasn't a stream left.
                let ahead: BTreeSet<i64> = match plan.fixed {
                    true => rebuild
                        .iter()
                        .copied()
                        .filter(|f| *f != number && !self.kept.contains_key(f))
                        .collect(),
                    false => BTreeSet::new(),
                };
                let analysis_inputs: BTreeSet<i64> = plan
                    .newest_analysis_inputs()
                    .into_iter()
                    .filter(|f| {
                        *f != number && *f >= oldest_held_frame && !self.kept.contains_key(f)
                    })
                    .collect();
                let unverified = BTreeSet::from_iter(unverified);
                // Playback analyses its frame from all its background at once. The limit of a
                // render that may be exported is what memory holds, so it keeps to that.
                let most_inputs = match plan.may_be_exported {
                    true => budget,
                    false => budget.saturating_mul(2),
                };
                let least_checks = if slow_run { SlowRun::CHECKS } else { 0 };
                let reads = Self::budgeted_reads(
                    rebuild,
                    &unverified,
                    &verified,
                    &analysis_inputs,
                    &ahead,
                    number,
                    (budget, most_inputs, least_checks),
                );
                (checks, deferred) = (reads.checks, reads.deferred);
                reads.read
            }
        };

        // Frames the host didn't hand over count as empty, as in a cold render. Without
        // a fetch budget nothing computed from one is cached, so it is read again next
        // time; under one it is checked again with the frames verified longest ago.
        let mut missing = BTreeSet::new();
        let mut drawn = Ok(());
        let mut cut_frames = Vec::new();
        let mut forgotten = Vec::new();
        for &frame in &frames_to_read {
            let index = (frame - plan.window_start) as usize;
            let before = self.read_before(frame);
            // A fixed source's frames are verified only when they are in `checks`; the rest reuse a
            // known hash.
            let verify = !plan.fixed || checks.contains(&frame);
            let read_known = if !verify && before.is_some() {
                before
            } else if plan.numbers_identify_frames && !verify {
                Some(PixelsRead::NotHashed)
            } else if frame == number {
                current_hash.map(PixelsRead::Hash)
            } else {
                None
            };
            let read = std::cell::Cell::new(read_known);
            // An edit since the last render, so what this one doesn't read may be old. A render of a
            // stream finds it too, in a frame that the check before the stream didn't reach.
            if frame == number && changed && self.whole_only {
                forgotten = self.forget_unread(&frames_to_read);
                // Frames between analyses are never read once they have passed, and nothing is made
                // from them.
                forgotten.retain(|f| f.rem_euclid(s.analysis_step.every) == 0);
                self.changes_found_at = self.budgeted_render_count;
            }
            // A frame found unchanged with nothing left to work out needs no pixels, and
            // converting them is most of what a check costs a host that converts. A fixed
            // source lists only frames it needs, besides checks. Decided here, after
            // earlier frames' changes have dropped what they invalidate.
            let may_skip_unchanged = verify
                && frame != number
                && (!plan.to_analyse.contains(&frame)
                    || self.is_cached(frame, &analysis_key(s, frame, plan.window_start), s));
            let mut wanted = |rows: &[&[u8]]| {
                if read_known.is_some() {
                    return true;
                }
                let hashed = PixelsRead::Hash(frame_hash(rows));
                read.set(Some(hashed));
                !(may_skip_unchanged && before == Some(hashed))
            };
            let mut use_frame = |image: Option<Image<'_>>| {
                let view = image.and_then(C::view);
                let read = read.get();
                self.note_pixels(&plan, frame, view.as_ref(), read, verify, &mut missing);
                if self.analyse_frame(&plan, frame, view.as_ref(), &missing) {
                    cut_frames.push(frame);
                }
                if frame == number {
                    // The newest frame, so every other one is analysed. Marked before the draw,
                    // or it would show windows found against part of a background.
                    self.mark_deferred_stale(&plan, &deferred);
                    self.mark_deferred_stale(&plan, &forgotten);
                    drawn = self.draw(s, count, number, view, out);
                }
            };
            source.with_frame_if_wanted(index, &mut wanted, &mut use_frame);
            let differs = |r| Some(r) != before;
            // Frames of a clip that got shorter are gone.
            changed |= verify && before.is_some() && read.get().map_or(slow_run, differs);
            // A frame the host didn't hand over goes to the back too, or it would take the
            // budget every render.
            if plan.fetch_budget.is_some()
                && (verify || before.is_none())
                && let Some(kept) = self.kept.get_mut(&frame)
            {
                kept.last_checked = self.budgeted_render_count;
            }
        }
        if changed && all_verified {
            self.changes_found_at = self.budgeted_render_count;
        }
        // The tiles of a render that faulted may be unwritten, so a later render cuts them again.
        if self.drawer.as_ref().is_some_and(|drawer| drawer.faulted()) {
            for frame in &cut_frames {
                self.atlas.frames.remove(frame);
                self.atlas.cut.remove(frame);
            }
        }
        // Under a budget note_pixels has already made a missing frame's
        // dependents stale before they were read. Doing it again here would
        // have the budget redo the oldest of them every render.
        if plan.fetch_budget.is_none() {
            for &frame in &missing {
                self.invalidate_frame(&plan, frame);
            }
        }
        let retention_radius = plan.background + plan.trail_len + 2 * AnalysisStep::MAX_EVERY;
        // Later frames are read when they come up. Keeping them from a seek would only compare
        // their hashes then with pixels that needn't match: Resolve hands over different pixels for
        // a frame in playback than for the same frame otherwise, which would clear the history.
        self.retain_frames(number - retention_radius..=number);
        // A live render goes on showing windows made under a longer background, since it can't cut
        // their frames again.
        if !plan.live {
            self.drop_products_from_before(number - retention_radius);
        }
        if swarm {
            self.release_undrawn_data(s, count, number, (w, h), oldest_held_frame);
        }
        // A detection on its way, or the one the pace still holds back, is taken by a later
        // render of the same frame.
        let faces = &self.analyser.live_faces;
        let unasked = finds_own_faces(&plan) && faces.unasked(number);
        self.incomplete |= plan.live && (faces.request_out() || faces.answer_waiting() || unasked);
        // A later render also cuts the frames that wait for the atlas to grow, if the source
        // still holds them.
        let mut readable = plan.to_analyse.range(oldest_held_frame..);
        self.incomplete |= plan.live && swarm && readable.any(|f| !self.atlas.cut.contains(f));
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(software) = software {
            drawn = drawn.and(software.finish());
        }
        // A host may fail a render it couldn't hand every frame to, so that ends the run too.
        if drawn.is_ok() && missing.is_empty() && plan.may_be_exported {
            self.slow_run.end(number);
        }
        drawn
    }

    /// Renders live from `frame`, the source's texture on the drawer's device. It starts
    /// `frame`'s grid and waits for it up to [`GridWait::bound`], outside the web build. Then
    /// it analyses `frame`, or the newest frame whose grid is back when the wait timed out or
    /// paused. The swarm cuts that frame's tiles from its copy and draws its
    /// windows. Overlay and the mattes draw that analysis over `frame`.
    fn render_from_texture<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        frame: &vfx_core::Frame,
    ) -> Result<(), RenderError> {
        let mut drawer = self.drawer.take().expect("from_texture checked the drawer");
        let drawn = self.analyse_and_draw::<C>(&mut drawer, plan, frame);
        self.drawer = Some(drawer);
        self.note_draw_failure(&drawn);
        // A device lost during the render drops the drawer, as `try_draw` does.
        if self.drawer.as_ref().is_some_and(|d| d.loss().is_some()) {
            self.device_lost();
        }
        drawn
    }

    /// The frame of grid `submitted`, this render's own, if it comes back within
    /// [`GridWait::bound`]. `None` when the render submitted no grid, waits are off or paused,
    /// or the wait timed out. A render that `analyses` its frame and submitted no grid found
    /// every readback slot busy.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_for_own_grid(
        &mut self,
        analyses: bool,
        submitted: Option<u64>,
    ) -> Result<Option<FinishedFrame>, RenderError> {
        let Some(index) = submitted else {
            if analyses {
                self.grid_wait.ring_full();
            }
            return Ok(None);
        };
        let Some(frames) = self.analysed_frames.as_mut() else {
            return Ok(None);
        };
        let Some(bound) = self.grid_wait.bound(Instant::now()) else {
            return Ok(None);
        };
        let started = Instant::now();
        let finished = frames.wait_for(index, bound).map_err(grid_failure)?;
        let now = Instant::now();
        self.grid_wait
            .record(now - started, finished.is_some(), now);
        Ok(finished)
    }

    /// The web build can't block, so it always takes the newest grid back.
    #[cfg(target_arch = "wasm32")]
    fn wait_for_own_grid(
        &mut self,
        _analyses: bool,
        _submitted: Option<u64>,
    ) -> Result<Option<FinishedFrame>, RenderError> {
        Ok(None)
    }

    fn analyse_and_draw<C: Depth>(
        &mut self,
        drawer: &mut Drawer,
        plan: &RenderPlan<'_>,
        frame: &vfx_core::Frame,
    ) -> Result<(), RenderError> {
        let (s, number, (w, h)) = (plan.s, plan.number, plan.canvas);
        let analysed_frames = self
            .analysed_frames
            .get_or_insert_with(|| drawer.analysed_frames());
        let analyses = plan.to_analyse.contains(&number);
        let submitted = if analyses {
            analysed_frames
                .submit(frame, number, s.grid_width)
                .map_err(grid_failure)?
        } else {
            None
        };
        let swarm = s.mode == OutputMode::Swarm;
        // Overlay, the mattes, the source backdrop and live windows show the newest frame.
        let shows_frame = !swarm || s.swarm_background == SwarmBackground::Source || s.live_windows;
        let current = shows_frame.then(|| analysed_frames.current(frame, number));
        // Neither tiles nor faces may come from a copy the GPU refused.
        drawer.check_device_faults()?;
        let waited = self.wait_for_own_grid(analyses, submitted)?;
        let analysed_frames = self.analysed_frames.as_mut().expect("made above");
        let finished = match waited {
            Some(finished) => Some(finished),
            None => analysed_frames.newest_finished().map_err(grid_failure)?,
        };
        // This render's own analysis, when its grid came back in time.
        let mut own_key = None;
        if let Some(mut analysed) = finished {
            let kept = self.kept.entry(analysed.number).or_default();
            kept.record.grid = Some(std::mem::take(&mut analysed.grid));
            kept.read = Some(PixelsRead::NotHashed);
            // The swarm and this render's own frame key analyses under this render's plan.
            // Marks show an earlier frame's analysis, so they key it under that frame's plan
            // (`plan.at`).
            let own = analysed.number == number;
            let frame_plan = (!swarm && !own).then(|| plan.at(analysed.number));
            let analysis_plan = frame_plan.as_ref().unwrap_or(plan);
            let key = analysis_key(s, analysed.number, analysis_plan.window_start);
            own_key = (own && !swarm).then_some(key);
            // A held frame's grid is analysed again to take its waiting face answer, or to send
            // the request the pace held back. Its kept analysis goes first, since the analysis
            // looks for faces only where it has none to reuse.
            let faces_due =
                analysed.number == number && faces_due(&self.analyser.live_faces, analysis_plan);
            if faces_due && let Some(kept) = self.kept.get_mut(&analysed.number) {
                kept.record.analysis = None;
            }
            // The key leaves out the output mode and mirror, so a swarm also needs its tiles
            // cut for this mirror after Overlay or the other mirror analysed the frame.
            let in_atlas = self.atlas.cut.contains(&analysed.number);
            let complete = KeptProducts::of(&self.kept, analysed.number, &key, s.mirror)
                .complete(s.mode, in_atlas);
            if analysis_plan.to_analyse.contains(&analysed.number) && (!complete || faces_due) {
                let face_inputs = s
                    .faces
                    .any()
                    .then(|| Arc::clone(analysed_frames.face_inputs()));
                let image = AnalysedImage::Texture {
                    copy: &analysed.copy,
                    face_inputs: face_inputs.as_ref(),
                };
                let parts = self.analyser.analyse::<C>(
                    analysis_plan,
                    &self.kept,
                    analysed.number,
                    key,
                    Some(image),
                    &BTreeSet::new(),
                    &|| false,
                );
                let kept = self.kept.entry(analysed.number).or_default();
                if let Some(analysis) = parts.analysis {
                    kept.record.analysis = Some(analysis);
                    kept.stale = false;
                    // As in `analyse_frame`.
                    kept.record.tiles = None;
                    self.atlas.frames.remove(&analysed.number);
                    self.atlas.cut.remove(&analysed.number);
                }
                if let Some(tiles) = parts.tiles {
                    let tiles = &kept.record.tiles.insert(tiles).tiles;
                    self.atlas.frames.remove(&analysed.number);
                    let (copy, mirrored) = (&analysed.copy.view, s.mirror);
                    let faces = self.analyser.live_faces.found_in_copy();
                    let cut_tiles =
                        |d: &mut Drawer| d.cut_tiles_from_texture(tiles, copy, faces, mirrored, h);
                    self.atlas.cut(analysed.number, cut_tiles, drawer, true);
                }
            }
            if let Some(analysed_frames) = self.analysed_frames.as_mut() {
                analysed_frames.release(analysed);
                for copy in self.analyser.live_faces.take_released_copies() {
                    analysed_frames.recycle(copy);
                }
            }
        }
        let shadow = swarm::shadow_kernel(SwarmMetrics::new(h).scale);
        let own =
            own_key.and_then(|key| KeptProducts::of(&self.kept, number, &key, s.mirror).analysis);
        let (analysed, motion) = match own {
            Some(motion) => (number, motion),
            None => newest_analysis(&self.kept, plan),
        };
        self.incomplete |=
            self.awaits_own_grid(plan) || own_faces_pending(&self.analyser.live_faces, plan);
        let readings = face_readings(s, motion);
        let mut visible: Vec<PileEntry> = Vec::new();
        // The tiles still up, unless a held frame off the cadence covers some only for now.
        let mut up = None;
        if swarm {
            let pile = live_pile(&self.kept, plan);
            let on_cadence = !plan.to_analyse.contains(&number)
                || analysis_frames_used(s, number, plan.window_start).any(|f| f == number);
            up = on_cadence
                .then(|| BTreeSet::from_iter(pile.visible_entries().map(|p| (p.frame, p.index))));
            visible = self.atlas.drawn_windows(number, &pile);
            self.atlas.retain_analysed(&plan.to_analyse);
        }
        let marks = Marks::new::<C>(s, motion, analysed, (w, h))
            .or_else(|| Marks::over_swarm::<C>(s, motion, analysed, number, &visible, (w, h)));
        let windows = visible.iter().filter_map(|p| {
            let allocation = self.atlas.frames.get(&p.frame)?;
            Some((p.tile, allocation.slots[p.index]))
        });
        let offer = self
            .texture
            .as_mut()
            .expect("from_texture checked the offer");
        let layers = Layers::of_mode(s.mode, windows, marks.as_ref());
        let size = (frame.width as i32, frame.height as i32);
        let shown = match &current {
            Some(view) => DrawFrame::<C>::Texture(view, size),
            None => DrawFrame::None,
        };
        let drawn = drawer.draw_into(&offer.frame, layers, shown, s, &shadow);
        self.show_readings(s, readings);
        if let Some(up) = up {
            self.hide_tiles_outside(&up, number);
        }
        // Trimmed whether or not the draw worked, so failed draws don't keep their records.
        let retention_radius = plan.background + plan.trail_len + 2 * AnalysisStep::MAX_EVERY;
        self.retain_frames(number - retention_radius..=number);
        drawn?;
        if let Some(offer) = self.texture.as_mut() {
            offer.drawn_into = true;
        }
        self.drew_on_gpu = Some(true);
        Ok(())
    }

    /// A render fails while there is no device, as the first one opens or after a loss. A
    /// render that isn't live waits for the device first, up to [`next_device_wait`].
    fn open_drawer(&mut self) {
        // Read first, so a frame offered on a new device doesn't meet a drawer on the lost one.
        if self
            .drawer
            .as_ref()
            .is_some_and(|drawer| drawer.loss().is_some())
        {
            self.device_lost();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.leave_replaced_device();
        if self.drawer.is_some() {
            return;
        }
        let coming = self.try_open_drawer();
        #[cfg(not(target_arch = "wasm32"))]
        if !self.source_is_live && coming {
            self.wait_for_next_device();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = coming;
    }

    /// Drops a healthy drawer once the slot's pipelines are built on another device, as when a
    /// host shares a new device: the frames it offers are on that one. Until that build is done the
    /// drawer keeps drawing where it is.
    #[cfg(not(target_arch = "wasm32"))]
    fn leave_replaced_device(&mut self) {
        let Some(drawer) = &self.drawer else {
            return;
        };
        let current = self.slot_context().try_wait();
        if current.is_ok_and(|context| !drawer.built_like(&context)) {
            self.set_drawer(None);
        }
    }

    /// Polls the slot for up to [`next_device_wait`] while a device is opening. It returns
    /// at once if an earlier wait timed out without a device.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_for_next_device(&mut self) {
        if self.next_device_overdue {
            return;
        }
        #[cfg(test)]
        let wait = self.test_next_device_wait.unwrap_or_else(next_device_wait);
        #[cfg(not(test))]
        let wait = next_device_wait();
        let deadline = Instant::now() + wait;
        while self.drawer.is_none() {
            if Instant::now() >= deadline {
                self.next_device_overdue = true;
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
            if !self.try_open_drawer() {
                return;
            }
        }
    }

    /// Makes a drawer if the slot has a device. It doesn't wait for one, and says whether
    /// one may still come: the slot is opening, or this instance lost its device and the
    /// slot retries.
    fn try_open_drawer(&mut self) -> bool {
        match self.slot_context().try_wait() {
            Ok(context) => {
                if let Some(drawer) = Drawer::new(context) {
                    self.last_reported_fault = None;
                    self.awaiting_device = false;
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        self.next_device_overdue = false;
                    }
                    self.set_drawer(Some(Box::new(drawer)));
                }
                self.drawer.is_none()
            }
            #[cfg(not(target_arch = "wasm32"))]
            Err(vfx_core::device::NoDevice::Opening | vfx_core::device::NoDevice::Lost(_)) => true,
            // The report says why the slot has no device, for instance when an adapter
            // override found none, so the user who set it sees why it didn't take. A failed
            // open waits for the slot's retry, and a failed pipeline build for the
            // [`vfx_core::device::DeviceBuild`]'s.
            #[cfg(not(target_arch = "wasm32"))]
            Err(why) => {
                let message = why.to_string();
                let failed_build = matches!(
                    why,
                    vfx_core::device::NoDevice::Unusable(_)
                        | vfx_core::device::NoDevice::Panicked(_)
                );
                if failed_build && self.last_reported_fault.as_ref() != Some(&message) {
                    eprintln!("segcam Motion: no GPU pipelines ({message})");
                }
                self.last_reported_fault = Some(message);
                self.awaiting_device
            }
            #[cfg(target_arch = "wasm32")]
            Err(()) => false,
        }
    }

    /// Clears the history if the source started over, or if a fixed source can't hand over the
    /// current frame, and returns the current frame's hash if that took one. A fixed source's
    /// earlier frames never change, so only the current frame is hashed: a different hash means the
    /// source restarted. A live source numbers each frame once, so its frames aren't hashed at all,
    /// and a lower number means it restarted.
    fn check_for_restart(
        &mut self,
        plan: &RenderPlan<'_>,
        source: &mut dyn FrameSource,
    ) -> Option<u64> {
        let mut current_hash = None;
        if plan.numbers_identify_frames {
            let newest_read = self.kept.iter().rev().find(|(_, k)| k.read.is_some());
            if newest_read.is_some_and(|(&newest, _)| plan.number < newest) {
                self.clear_history();
            }
        } else if plan.fixed {
            source.with_frame_if_wanted(
                (plan.number - plan.window_start) as usize,
                &mut |rows| {
                    current_hash = Some(frame_hash(rows));
                    false
                },
                &mut |_| {},
            );
            let read = self.read_before(plan.number);
            if current_hash.is_none_or(|hash| read.is_some_and(|r| r != PixelsRead::Hash(hash))) {
                self.clear_history();
            }
        }
        current_hash
    }

    /// Whether a finished detection waits while the current frame's analysis is already kept, in
    /// which case that analysis goes so this render takes the faces. A frame between analyses
    /// has none to redo, so a picture holding still there keeps the faces it shows.
    fn drop_analysis_for_waiting_faces(&mut self, plan: &RenderPlan<'_>) -> bool {
        let waiting = self.analyser.live_faces.answer_waiting();
        if !plan.numbers_identify_frames
            || !plan.s.faces.any()
            || !plan.to_analyse.contains(&plan.number)
            || !(waiting || faces_due(&self.analyser.live_faces, plan))
        {
            return false;
        }
        match self.kept.get_mut(&plan.number) {
            Some(kept) if kept.record.analysis.is_some() => {
                kept.record.analysis = None;
                true
            }
            _ => false,
        }
    }

    /// Records that `frame` was read as `read`, with its grid, and drops what a
    /// change to it invalidates if the read was to `verify` it. A frame with no
    /// pixels or no `read` counts as missing.
    fn note_pixels<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        frame: i64,
        view: Option<&View<C>>,
        read: Option<PixelsRead>,
        verify: bool,
        missing: &mut BTreeSet<i64>,
    ) {
        let (Some(v), Some(read)) = (view, read) else {
            // A frame already known missing changed nothing since it was found so.
            if !self.is_known_missing(frame) {
                self.invalidate_frame(plan, frame);
            }
            missing.insert(frame);
            // Under a fetch budget it counts as empty, as in a fresh render, so later
            // renders don't spend the budget asking for it again. Without a hash a check
            // still does.
            if plan.fetch_budget.is_some() {
                self.kept.entry(frame).or_default().record.grid = Some(LumaGrid::default());
            }
            return;
        };
        if self.read_before(frame) != Some(read) {
            // A fixed source's frame read without a check can't have changed what later
            // frames computed from it; in other sources, and in a check, an uncached frame
            // may have. So may one that was missing before.
            if verify || self.is_known_missing(frame) {
                self.invalidate_frame(plan, frame);
            }
            let kept = self.kept.entry(frame).or_default();
            kept.record.grid = Some(plan.s.luma_grid(v));
            kept.read = Some(read);
        }
    }

    /// Works out `frame`'s analysis and tiles if this render wants them and they
    /// aren't kept, keeps them in its record, and cuts the tiles into the drawer's atlas.
    /// Returns whether it cut them.
    fn analyse_frame<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        frame: i64,
        view: Option<&View<C>>,
        missing: &BTreeSet<i64>,
    ) -> bool {
        let s = plan.s;
        let swarm = s.mode == OutputMode::Swarm;
        let key = analysis_key(s, frame, plan.window_start);
        // Outside the swarm a missing analysis frame isn't analysed: the frame displaying it
        // analyses itself instead.
        let wanted = plan.to_analyse.contains(&frame) && (swarm || view.is_some())
            || !swarm
                && frame == plan.number
                && self.displayed_analysis_frame(s, plan.number, plan.window_start) == plan.number;
        if !wanted || self.is_cached(frame, &key, s) {
            return false;
        }
        let image = view.map(AnalysedImage::Pixels);
        let drawer = self.drawer.as_deref();
        let device_lost = || drawer.is_none_or(Drawer::lost);
        let analysed =
            (self.analyser).analyse(plan, &self.kept, frame, key, image, missing, &device_lost);
        let kept = self.kept.entry(frame).or_default();
        if let Some(analysis) = analysed.analysis {
            kept.record.analysis = Some(analysis);
            kept.stale = false;
            // Those of the analysis before, which Swarm would take for this one's.
            kept.record.tiles = None;
            self.atlas.frames.remove(&frame);
            self.atlas.cut.remove(&frame);
        }
        let Some(tiles) = analysed.tiles else {
            return false;
        };
        kept.record.tiles = Some(tiles);
        self.atlas.frames.remove(&frame);
        // A frame can be read again where reads have no budget, so its tiles wait for that.
        if !plan.live && plan.fetch_budget.is_none() {
            self.free_buried(plan, frame);
        }
        let tiles = (self
            .kept
            .get(&frame)
            .and_then(|kept| kept.record.tiles.as_ref()))
        .map_or(&[][..], |cut| &cut.tiles);
        let Some(drawer) = self.drawer.as_deref_mut() else {
            return false;
        };
        let faces = self.analyser.live_faces.found_in::<C>();
        let (mirrored, height) = (s.mirror, plan.canvas.1);
        let cut_tiles = |d: &mut Drawer| d.cut_tiles(tiles, view, faces.as_ref(), mirrored, height);
        self.atlas.cut(frame, cut_tiles, drawer, plan.live);
        true
    }

    /// Frees the room of the frames whose windows the frames up to `newest` bury. The frames
    /// after it only add windows on top, so those stay buried in this render's picture.
    fn free_buried(&mut self, plan: &RenderPlan<'_>, newest: i64) {
        let (s, number) = (plan.s, plan.number);
        let used = analysis_frames_used(s, number, plan.window_start).filter(|&f| f <= newest);
        let pile = pile_of(&self.kept, s, used, plan.window_start, plan.canvas, |_| {
            true
        });
        let visible = pile.visible_entries().map(|p| p.frame).collect();
        self.atlas.free_hidden(newest, &visible);
    }

    /// Frames before `oldest_held_frame` can't be re-cut. Re-key their cached results to the
    /// current settings so they stay valid; frames with no result stay empty.
    fn pin_unreadable_frames(
        &mut self,
        s: &RenderSettings,
        window_start: i64,
        number: i64,
        oldest_held_frame: i64,
    ) {
        for frame in frames_to_analyse(s, number, window_start)
            .into_iter()
            .filter(|&f| f < oldest_held_frame)
        {
            let key = analysis_key(s, frame, window_start);
            let kept = self.kept.entry(frame).or_default();
            kept.record
                .analysis
                .get_or_insert_with(|| Analysis {
                    key,
                    segments: Segmentation::default(),
                })
                .key = key;
            let tiles = kept.record.tiles.get_or_insert_with(|| CutTiles {
                key,
                mirror: s.mirror,
                tiles: Vec::new(),
            });
            (tiles.key, tiles.mirror) = (key, s.mirror);
        }
    }

    /// Releases data for unreadable frames that no later render reads. Invariant: a tile hidden
    /// by a newer one or evicted never becomes visible again, because the newer entries stay
    /// newer. Only the displayed frame's mask is read.
    fn release_undrawn_data(
        &mut self,
        s: &RenderSettings,
        count: usize,
        number: i64,
        (width, height): (i32, i32),
        oldest_held_frame: i64,
    ) {
        let mut older = self.kept.range(..oldest_held_frame);
        if !older.any(|(_, kept)| kept.record.tiles.is_some()) {
            return;
        }
        let visible: BTreeSet<(i64, usize)> = build_pile(
            &self.kept,
            s,
            count,
            number,
            (width, height),
            self.whole_only,
        )
        .visible_entries()
        .map(|p| (p.frame, p.index))
        .collect();
        self.hide_tiles_outside(&visible, oldest_held_frame);
        let oldest_displayed_analysis = number - AnalysisStep::MAX_EVERY;
        for (_, kept) in self
            .kept
            .range_mut(..oldest_held_frame.min(oldest_displayed_analysis))
        {
            if let Some(analysis) = &mut kept.record.analysis {
                analysis.segments.mask = Vec::new();
            }
        }
    }

    /// Hides the tiles of the frames before `end` that aren't in `visible`, frames with a tile's
    /// index, for good. A higher `max_tiles` doesn't bring back a window that newer ones pushed out.
    fn hide_tiles_outside(&mut self, visible: &BTreeSet<(i64, usize)>, end: i64) {
        for (&frame, kept) in self.kept.range_mut(..end) {
            let tiles = kept
                .record
                .tiles
                .iter_mut()
                .flat_map(|cut| cut.tiles.iter_mut());
            for (index, tile) in tiles.enumerate() {
                if !visible.contains(&(frame, index)) {
                    tile.hidden = true;
                    tile.crop = None;
                }
            }
        }
    }

    /// Whether a live render can find faces.
    fn face_models_ready(&self) -> bool {
        #[cfg(test)]
        if self.simulate_models_loading {
            return false;
        }
        crate::faces::ready()
    }

    /// The frames from `window_start` a render of `number` must read: those without cached
    /// motion or tiles, the analyses before them without grids, and `number`, which it draws
    /// and, outside the swarm, may analyse. None before `oldest_held_frame`.
    fn frames_to_read(
        &self,
        s: &RenderSettings,
        window_start: i64,
        number: i64,
        oldest_held_frame: i64,
    ) -> BTreeSet<i64> {
        let mut wanted = BTreeSet::from([number]);
        let grids = |frame: i64| {
            (analysis_key(s, frame, window_start)
                .background_start
                .max(oldest_held_frame)..frame)
                .filter(|&k| {
                    k.rem_euclid(s.analysis_step.every) == 0 && kept_grid(&self.kept, k).is_none()
                })
        };
        for frame in frames_to_analyse(s, number, window_start)
            .into_iter()
            .filter(|&f| f >= oldest_held_frame)
        {
            if !self.is_cached(frame, &analysis_key(s, frame, window_start), s) {
                wanted.insert(frame);
                wanted.extend(grids(frame));
            }
        }
        if s.mode != OutputMode::Swarm {
            wanted.extend(grids(number));
        }
        wanted
    }

    /// Draws frame `number`, the last of `count`, from its pixels, `frame`, and
    /// the records of the frames it shows, never other frames' pixels. Every
    /// output but the swarm draws over `frame`. It fails if the GPU failed the draw. After
    /// a lost device the drawer is dropped. After any other failure the drawer keeps its
    /// device for the next render.
    pub fn draw<C: Channel>(
        &mut self,
        s: &RenderSettings,
        count: usize,
        number: i64,
        frame: Option<View<C>>,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        self.drew_on_gpu = Some(false);
        self.update_face_readings(s, number, number - count as i64 + 1);
        let drawn = self.try_draw(s, count, number, frame, out);
        self.note_draw_failure(&drawn);
        drawn
    }

    /// Whether a live render from textures draws without the analysis its frame shows under
    /// its settings. A frame it analyses shows its own; a frame between analyses shows its
    /// analysis frame's, and a repeat of it analyses the frame itself
    /// ([`Self::analyses_held_frame`]).
    fn awaits_own_grid(&self, plan: &RenderPlan<'_>) -> bool {
        if plan.to_analyse.contains(&plan.number) {
            return !self.shows_settings(plan, plan.number);
        }
        let own = (plan.s.analysis_step).analysis_frame(plan.number, plan.window_start);
        own != plan.number && !self.shows_settings(plan, own)
    }

    /// Whether `frame`'s kept products are those of `plan`'s settings: the windows cut for its
    /// mirror in Swarm, the analysis itself in the other outputs.
    fn shows_settings(&self, plan: &RenderPlan<'_>, frame: i64) -> bool {
        let s = plan.s;
        let window_start = match s.mode {
            OutputMode::Swarm => plan.window_start,
            _ => plan.window_start_of(frame),
        };
        let key = analysis_key(s, frame, window_start);
        KeptProducts::of(&self.kept, frame, &key, s.mirror)
            .shown(s.mode, self.atlas.cut.contains(&frame))
    }

    /// Whether a live render from textures of a held frame finds its own faces rather than
    /// reusing an earlier frame's. Either the frame its faces come from has no kept products
    /// of the current settings, as after a Mirror or key change, and its copy went back to the
    /// pool, so their windows can't be cut again. Or a detection is out or its answer waits,
    /// which no later frame will take. Or no faces are held, as after a restart or a parts
    /// change, when that frame may not have been asked about. A held picture settles on its
    /// own frame's analysis, at the cost of one detection while it holds.
    fn finds_held_faces(&self, plan: &RenderPlan<'_>) -> bool {
        let source = face_source_frame(plan.s, plan.number, plan.window_start);
        let faces = &self.analyser.live_faces;
        self.repeats_held_picture(plan)
            && plan.s.faces.any()
            && source != plan.number
            && (!self.shows_settings(plan, source)
                || faces.request_out()
                || faces.answer_waiting()
                || !faces.holds_faces())
    }

    /// Whether a held frame should ask for its faces again. It should when the faces' windows
    /// wait for the next answer and the frame has nothing kept for the current settings, as
    /// after a Mirror or key change. The new answer makes the windows.
    ///
    /// No request may be out and no answer waiting, so a change sends one request: its answer
    /// is on the held frame, so its windows don't wait.
    fn held_faces_need_answer(&self, plan: &RenderPlan<'_>) -> bool {
        let source = face_source_frame(plan.s, plan.number, plan.window_start);
        let faces = &self.analyser.live_faces;
        self.repeats_held_picture(plan)
            && plan.s.faces.any()
            && source == plan.number
            && faces.windows_wait()
            && !faces.request_out()
            && !faces.answer_waiting()
            && !self.shows_settings(plan, plan.number)
    }

    /// Whether a live render from textures of a held frame between analyses analyses that
    /// frame itself, off the cadence: its analysis frame has no kept products of the current
    /// settings, as after a Mirror or key change. The frame stays in the plan while it is held,
    /// so its windows stay too. The analysis frame can't be analysed again, since its copy went
    /// back to the pool with its grid. Once playback moves on, the next render frees the held
    /// frame's windows, as for any frame its plan doesn't analyse. The cadence of later frames
    /// is unchanged. A display faster than the source renders some frames twice, which count
    /// as held: a setting that changes on every render costs at most one more analysis for
    /// each of them.
    fn analyses_held_frame(&self, plan: &RenderPlan<'_>) -> bool {
        let own = plan
            .s
            .analysis_step
            .analysis_frame(plan.number, plan.window_start);
        self.repeats_held_picture(plan) && own != plan.number && !self.shows_settings(plan, own)
    }

    /// Whether this render is of the same frame as the previous texture render, taken as a
    /// picture that holds still. It assumes a live fixed source hands a frame number over again
    /// only while its picture holds ([`FrameSource::live`]).
    fn repeats_held_picture(&self, plan: &RenderPlan<'_>) -> bool {
        self.last_texture_frame == Some(plan.number)
    }

    /// Logs a failed draw once for each message. It drops the drawer after a lost device, and after
    /// a GPU error the textures the next render can make again, since a refused one stays refused.
    /// While there is no device, the report keeps why the slot has none.
    fn note_draw_failure(&mut self, drawn: &Result<(), RenderError>) {
        let Err(error) = drawn else {
            return;
        };
        if matches!(error, RenderError::DeviceOpening) {
            return;
        }
        let message = error.to_string();
        if self.last_reported_fault.as_ref() != Some(&message) {
            eprintln!("segcam Motion: the GPU failed: {message}");
            self.last_reported_fault = Some(message);
        }
        match error {
            RenderError::DeviceLost => self.device_lost(),
            RenderError::OutOfMemory | RenderError::Gpu(_) | RenderError::Internal(_) => {
                self.drop_canvas_textures();
            }
            _ => {}
        }
    }

    /// Drops the textures and buffers made for the canvas and the live frames' copies. The trail
    /// stays, except on a drawer that never drew ([`Drawer::drop_canvas_textures`]).
    fn drop_canvas_textures(&mut self) {
        if let Some(analysed_frames) = &mut self.analysed_frames {
            analysed_frames.drop_textures();
        }
        if let Some(drawer) = &mut self.drawer
            && drawer.drop_canvas_textures()
        {
            self.atlas = AtlasPlacements::default();
        }
    }

    fn update_face_readings(&mut self, s: &RenderSettings, number: i64, window_start: i64) {
        let (_, motion) = self.displayed_analysis(s, number, window_start);
        let readings = face_readings(s, motion);
        self.show_readings(s, readings);
    }

    /// Keeps what the report shows about faces: whether `s` wants them, and `readings`.
    fn show_readings(&mut self, s: &RenderSettings, readings: Vec<Reading>) {
        self.faces_wanted = s.faces.any();
        self.readings = readings;
    }

    /// Drops the drawer if it draws on the slot's lost device `id`. The slot's loss thread
    /// calls this, because what the drawer holds keeps the removed device alive, and D3D12
    /// won't open a new device alongside it.
    pub(crate) fn release_device(&mut self, id: u64) {
        if self
            .drawer
            .as_ref()
            .is_some_and(|drawer| drawer.on_device(id))
        {
            self.device_lost();
        }
    }

    /// Drops the drawer after a device loss. The kept tiles and analysis are in
    /// RAM, so the trail continues. The next drawer starts with an empty atlas.
    pub fn device_lost(&mut self) {
        // Only an instance that drew on a device waits for the next one.
        self.awaiting_device |= self.drawer.is_some();
        self.set_drawer(None);
    }

    pub fn report(&self) -> Report {
        let mut report = Report::default();
        report.draw = self.drew_on_gpu.map(|on_gpu| match &self.drawer {
            // Browsers don't name their adapter.
            Some(drawer) if on_gpu && drawer.adapter().name.is_empty() => "GPU".to_owned(),
            Some(drawer) if on_gpu => {
                let adapter = drawer.adapter();
                format!("GPU ({}, {})", adapter.name, adapter.backend)
            }
            _ => "CPU".to_owned(),
        });
        let faces = crate::faces::runs_on();
        #[cfg(target_arch = "wasm32")]
        let faces = faces.or_else(crate::web_faces::failure);
        report.faces = faces.filter(|_| self.faces_wanted).map(str::to_owned);
        report.readings = self.readings.clone();
        report.gpu_fault = self.last_reported_fault.clone();
        report.atlas_full = self.atlas.evicted_before.is_some();
        report.atlas_bytes = self.drawer.as_ref().map_or(0, |d| d.atlas_bytes());
        report.incomplete = self.incomplete;
        report
    }

    fn try_draw<C: Channel>(
        &mut self,
        s: &RenderSettings,
        count: usize,
        number: i64,
        frame: Option<View<C>>,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        let Some(mut drawer) = self.drawer.take() else {
            return Err(RenderError::DeviceOpening);
        };
        let drawn = self.draw_gpu(&mut drawer, s, count, number, frame, out);
        self.drawer = Some(drawer);
        // The slot's loss thread skips an instance that is rendering, so this render drops
        // the drawer if its device was lost after the draw.
        if self
            .drawer
            .as_ref()
            .is_some_and(|drawer| drawer.loss().is_some())
        {
            self.device_lost();
        }
        drawn
    }

    /// The frame whose analysis frame `number` displays: the last analysed, or `number` itself
    /// when that analysis is missing.
    fn displayed_analysis_frame(&self, s: &RenderSettings, number: i64, window_start: i64) -> i64 {
        let analysis = s.analysis_step.analysis_frame(number, window_start);
        let key = analysis_key(s, analysis, window_start);
        match KeptProducts::of(&self.kept, analysis, &key, s.mirror).analysis {
            Some(_) => analysis,
            None => number,
        }
    }

    /// [`Self::displayed_analysis_frame`] and that frame's analysis; empty if it isn't cached.
    fn displayed_analysis(
        &self,
        s: &RenderSettings,
        number: i64,
        window_start: i64,
    ) -> (i64, &Segmentation) {
        let frame = self.displayed_analysis_frame(s, number, window_start);
        let key = analysis_key(s, frame, window_start);
        let motion = KeptProducts::of(&self.kept, frame, &key, s.mirror)
            .analysis
            .unwrap_or(&NO_SEGMENTS);
        (frame, motion)
    }

    fn draw_gpu<C: Channel>(
        &mut self,
        drawer: &mut Drawer,
        s: &RenderSettings,
        count: usize,
        number: i64,
        frame: Option<View<C>>,
        out: &mut ViewMut<C>,
    ) -> Result<(), RenderError> {
        let (w, h) = (out.width, out.height);
        // No render could ever draw a canvas over the device's limits.
        if !drawer.fits::<C>((w, h)) {
            return Err(RenderError::OutOfMemory);
        }
        let into_texture = self.can_draw_into_texture::<C>(drawer, (w, h));
        let m = SwarmMetrics::new(h);
        let shadow = swarm::shadow_kernel(m.scale);
        let window_start = number - count as i64 + 1;
        let mut visible: Vec<PileEntry> = Vec::new();
        if s.mode == OutputMode::Swarm {
            let pile = build_pile(&self.kept, s, count, number, (w, h), self.whole_only);
            visible = self.atlas.drawn_windows(number, &pile);
            self.atlas
                .retain_analysed(&frames_to_analyse(s, number, window_start));
        }
        let (analysis_frame, motion) = self.displayed_analysis(s, number, window_start);
        let marks = Marks::new::<C>(s, motion, analysis_frame, (w, h)).or_else(|| {
            Marks::over_swarm::<C>(s, motion, analysis_frame, number, &visible, (w, h))
        });
        let windows = visible.iter().filter_map(|p| {
            let allocation = self.atlas.frames.get(&p.frame)?;
            Some((p.tile, allocation.slots[p.index]))
        });
        let layers = Layers::of_mode(s.mode, windows, marks.as_ref());
        if into_texture && let Some(offer) = self.texture.as_mut() {
            drawer.draw_into(&offer.frame, layers, frame.as_ref().into(), s, &shadow)?;
            offer.drawn_into = true;
            self.drew_on_gpu = Some(true);
            return Ok(());
        }
        // Browsers can't wait for a readback, so a pixels output, or a texture of another
        // size or on another device, fails the render there.
        if !self.reads_back() {
            return Err(RenderError::Internal(Box::new(
                DrawError::NoReadbackInBrowser,
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            drawer.draw(out, layers, frame.as_ref(), s, &shadow)?;
            self.drew_on_gpu = Some(true);
        }
        #[cfg(target_arch = "wasm32")]
        drop(layers);
        Ok(())
    }

    /// Whether a swarm drawn on the GPU can be read back into a pixels output: everywhere
    /// but in a browser.
    fn reads_back(&self) -> bool {
        #[cfg(test)]
        if self.test_in_browser {
            return false;
        }
        cfg!(not(target_arch = "wasm32"))
    }

    /// Clears every frame. Dropping the allocations frees their atlas space; the drawer keeps its
    /// buffers, its atlas at the size it grew to, and its fault and refusal history.
    pub fn clear_history(&mut self) {
        self.kept.clear();
        self.atlas = AtlasPlacements::default();
        self.analyser.live_faces.forget();
        if let Some(analysed_frames) = &mut self.analysed_frames {
            analysed_frames.clear();
        }
    }

    /// Whether `frame` has cached motion and, for the swarm, tiles cut on the current
    /// drawer, none of it stale.
    fn is_cached(&self, frame: i64, key: &AnalysisKey, s: &RenderSettings) -> bool {
        let in_atlas = self.drawer.is_none() || self.atlas.cut.contains(&frame);
        KeptProducts::of(&self.kept, frame, key, s.mirror).complete(s.mode, in_atlas)
    }

    /// Whether a render under a fetch budget found `frame` missing and it hasn't
    /// been handed over since: it has the empty grid such a render gives it.
    fn is_known_missing(&self, frame: i64) -> bool {
        kept_grid(&self.kept, frame).is_some_and(|g| g.count() == 0)
    }

    fn read_before(&self, frame: i64) -> Option<PixelsRead> {
        self.kept.get(&frame)?.read
    }

    /// Drops `frame`'s grid and hash, and the motion and tiles of the frames that
    /// used it. Under a fetch budget those are stale instead, and drawn until they
    /// are worked out again.
    fn invalidate_frame(&mut self, plan: &RenderPlan<'_>, frame: i64) {
        if let Some(kept) = self.kept.get_mut(&frame) {
            kept.record.grid = None;
            kept.read = None;
        }
        // The frame's own work is redone while its pixels are at hand, or, for a
        // missing frame outside the swarm, not done at all, as in a fresh render.
        let dependents = match plan.fetch_budget {
            Some(_) => {
                // Empty where nothing reads the frame's background.
                self.mark_stale(frame + 1..frame + plan.invalidation_reach + 1);
                frame..=frame
            }
            None => frame..=frame + plan.invalidation_reach,
        };
        for later in dependents {
            if let Some(kept) = self.kept.get_mut(&later) {
                kept.record.analysis = None;
                kept.record.tiles = None;
            }
            self.atlas.frames.remove(&later);
            self.atlas.cut.remove(&later);
        }
    }

    fn mark_stale(&mut self, frames: impl RangeBounds<i64>) {
        for (_, kept) in self.kept.range_mut(frames) {
            kept.stale |= kept.record.analysis.is_some() || kept.record.tiles.is_some();
        }
    }

    /// Makes the frames that use a deferred frame without a grid stale, and the current frame if
    /// its face source is deferred. A deferred frame can be older than frames this render analysed,
    /// which its range covers.
    fn mark_deferred_stale(&mut self, plan: &RenderPlan<'_>, deferred: &[i64]) {
        let number = plan.number;
        if deferred.contains(&face_source_frame(plan.s, number, plan.window_start)) {
            self.mark_stale(number..=number);
        }
        for &frame in deferred {
            if kept_grid(&self.kept, frame).is_none() {
                self.mark_stale(frame..=frame + plan.invalidation_reach);
            }
        }
    }

    /// The reads of a render that may start an export, unless it goes on with a [`SlowRun`], whose
    /// renders check in turn what they keep: the newest `budget` of the earlier frames
    /// it needs, all of them checked. What was kept of any other frame goes, because an edit may
    /// have changed it and this render can't tell. The renders after it read the rest.
    fn start_over_within(
        &mut self,
        budget: usize,
        plan: &RenderPlan<'_>,
        oldest_held_frame: i64,
    ) -> BudgetedReads {
        self.budgeted_render_count += 1;
        self.last_unfixed_render = self.budgeted_render_count;
        self.changes_found_at = self.budgeted_render_count;
        let mut wanted = plan.frames_feeding_analysis();
        wanted.retain(|&f| f >= oldest_held_frame && f != plan.number);
        let mut read: BTreeSet<i64> = wanted.iter().rev().take(budget).copied().collect();
        let checks = read.clone();
        let deferred: Vec<i64> = wanted.difference(&read).copied().collect();
        read.insert(plan.number);
        self.forget_unread(&read);
        // Another output may read less of the clip than the frames kept from Swarm were made from.
        self.drop_products_from_before(wanted.first().map_or(plan.number, |&f| f));
        // What was worked out from a frame this render doesn't read goes too, the current
        // frame's own included.
        if let Some(newest) = deferred.last() {
            for (frame, kept) in self.kept.range_mut(..=newest + plan.invalidation_reach) {
                kept.record.analysis = None;
                kept.record.tiles = None;
                self.atlas.frames.remove(frame);
                self.atlas.cut.remove(frame);
            }
        }
        BudgetedReads {
            read,
            checks,
            deferred,
        }
    }

    /// Drops the analyses and tiles made from a frame before `oldest`, of which nothing is kept: a
    /// change to that one wouldn't be noticed.
    fn drop_products_from_before(&mut self, oldest: i64) {
        let from_before = |key: &AnalysisKey| {
            let source_start = key
                .face_source
                .map(|(_, background_start)| background_start);
            key.background_start.min(source_start.unwrap_or(i64::MAX)) < oldest
        };
        for (frame, kept) in &mut self.kept {
            let record = &mut kept.record;
            let analysis = record
                .analysis
                .as_ref()
                .is_some_and(|a| from_before(&a.key));
            let tiles = record.tiles.as_ref().is_some_and(|t| from_before(&t.key));
            if analysis || tiles {
                (record.analysis, record.tiles) = (None, None);
                self.atlas.frames.remove(frame);
                self.atlas.cut.remove(frame);
            }
        }
    }

    /// Drops what was kept of every frame not in `read`, and returns those frames.
    fn forget_unread(&mut self, read: &BTreeSet<i64>) -> Vec<i64> {
        let unread = self.kept.extract_if(.., |f, _| !read.contains(f));
        let unread = unread.map(|(f, _)| f).collect();
        self.atlas.frames.retain(|f, _| read.contains(f));
        self.atlas.cut.retain(|f| read.contains(f));
        self.atlas.freed.retain(|f| read.contains(f));
        self.atlas.evicted.retain(|f| read.contains(f));
        unread
    }

    /// The frames a render of `number` reads under a budget of `budget` earlier
    /// frames: the newest of `analysis_inputs`, up to `most_inputs`, then `ahead`,
    /// then the oldest of `rebuild` and `unverified`, then the first of `verified`. The reads after
    /// the analysis inputs leave room for `least_checks` of `verified`.
    fn budgeted_reads(
        rebuild: BTreeSet<i64>,
        unverified: &BTreeSet<i64>,
        verified: &[i64],
        analysis_inputs: &BTreeSet<i64>,
        ahead: &BTreeSet<i64>,
        number: i64,
        (budget, most_inputs, least_checks): (usize, usize, usize),
    ) -> BudgetedReads {
        let analysis_inputs: BTreeSet<i64> = analysis_inputs
            .iter()
            .rev()
            .take(most_inputs)
            .copied()
            .collect();
        let budget = budget.max(analysis_inputs.len());
        let rest = rebuild
            .union(unverified)
            .filter(|f| !ahead.contains(f) && !analysis_inputs.contains(f));
        let ahead = ahead.iter().filter(|f| !analysis_inputs.contains(f));
        let mut oldest = analysis_inputs
            .iter()
            .chain(ahead)
            .chain(rest)
            .copied()
            .filter(|&f| f != number);
        let least_checks = (least_checks.min(verified.len())).min(budget - analysis_inputs.len());
        let mut read: BTreeSet<i64> = oldest.by_ref().take(budget - least_checks).collect();
        let deferred = oldest.filter(|f| rebuild.contains(f)).collect();
        let room = budget - read.len();
        read.extend(verified.iter().take(room));
        let checks = read
            .iter()
            .copied()
            .filter(|f| !rebuild.contains(f))
            .collect();
        read.insert(number);
        BudgetedReads {
            read,
            checks,
            deferred,
        }
    }

    fn retain_frames(&mut self, frames: RangeInclusive<i64>) {
        self.kept.retain(|f, _| frames.contains(f));
        self.atlas.frames.retain(|f, _| frames.contains(f));
        self.atlas.cut.retain(|f| frames.contains(f));
        self.atlas.evicted.retain(|f| frames.contains(f));
    }

    /// Drops the tiles of frames that reuse an earlier one's faces when the trail got long enough
    /// to show those on their own frame, or too short. A live source can't hand them over again.
    fn recut_reused_faces(&mut self, plan: &RenderPlan<'_>) {
        let own_windows = plan.reused_faces_need_windows();
        let same = self.reused_faces_had_windows.replace(own_windows) == Some(own_windows);
        if same || plan.live {
            return;
        }
        for (frame, kept) in &mut self.kept {
            let analysis = kept.record.analysis.as_ref();
            if analysis.is_some_and(|found| found.key.face_source.is_some()) {
                kept.record.tiles = None;
                self.atlas.frames.remove(frame);
                self.atlas.cut.remove(frame);
            }
        }
    }
}

/// What analysing frames keeps that is no frame's record: live face detection,
/// whose answers arrive after the frame they were asked about.
#[derive(Default)]
struct Analyser {
    live_faces: crate::faces::LiveFaces,
    #[cfg(test)]
    face_detection_calls: u32,
}

/// The parts of a frame's record that [`Analyser::analyse`] made.
struct RecordParts {
    analysis: Option<Analysis>,
    tiles: Option<CutTiles>,
}

impl Analyser {
    /// Analyses `frame` under `key` from `image` and these records in
    /// `kept`: the grids of `frame` and of `key`'s background frames, and of
    /// the face source `key` names its grid and, if that entry isn't `stale`,
    /// its analysis. `missing` frames have no grid. Gives an analysis unless a
    /// fresh one is kept, and the swarm's tiles for a frame of `image`'s size.
    /// Gives neither if the face models failed and `device_lost` says the
    /// drawer's device is gone, so the draw fails too. The analysis would lack
    /// faces, and the render on the next device would take it as kept.
    #[expect(
        clippy::too_many_arguments,
        reason = "one call for each kind of source"
    )]
    fn analyse<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        kept: &BTreeMap<i64, KeptFrame>,
        frame: i64,
        key: AnalysisKey,
        image: Option<AnalysedImage<'_, C>>,
        missing: &BTreeSet<i64>,
        device_lost: &dyn Fn() -> bool,
    ) -> RecordParts {
        let kept_analysis = KeptProducts::of(kept, frame, &key, plan.s.mirror).fresh_analysis();
        let analysis = if kept_analysis.is_some() {
            None
        } else {
            let found = self.find_segments(plan, kept, frame, &key, image, missing, device_lost);
            let Some(segments) = found else {
                return RecordParts {
                    analysis: None,
                    tiles: None,
                };
            };
            Some(Analysis { key, segments })
        };
        let frame_size = image.map(|image| image.size());
        let segments = match &analysis {
            Some(found) => Some(&found.segments),
            None => kept_analysis,
        };
        let tiles = segments
            .filter(|_| plan.s.mode == OutputMode::Swarm)
            .map(|segments| self.cut_tiles::<C>(plan, frame, key, segments, frame_size));
        RecordParts { analysis, tiles }
    }

    /// `frame`'s segments: what moved or passed the threshold, then its faces. `None` if
    /// [`crate::faces::find`] gives none for `device_lost`.
    #[expect(clippy::too_many_arguments, reason = "the arguments of `analyse`")]
    fn find_segments<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        kept: &BTreeMap<i64, KeptFrame>,
        frame: i64,
        key: &AnalysisKey,
        image: Option<AnalysedImage<'_, C>>,
        missing: &BTreeSet<i64>,
        device_lost: &dyn Fn() -> bool,
    ) -> Option<Segmentation> {
        let s = plan.s;
        let empty = LumaGrid::default();
        let grid = kept_grid(kept, frame).unwrap_or(&empty);
        let mut motion = match s.detection_mode {
            DetectionMode::Motion => {
                let history = (key.background_start..frame)
                    .filter(|k| k.rem_euclid(s.analysis_step.every) == 0)
                    .map(|k| kept_grid(kept, k).unwrap_or(&empty));
                motion::detect_motion(history, grid, &s.motion)
            }
            DetectionMode::Threshold => motion::detect_threshold(grid, &s.threshold, &s.motion),
            DetectionMode::FacesOnly => Segmentation {
                mask: vec![0; grid.count()],
                width: grid.width,
                height: grid.height,
                ..Segmentation::default()
            },
        };
        let cells = grid.count();
        // The face source is analysed first, unless it is missing or a live
        // source left it out, which leaves it no grid, or under a fetch budget
        // an empty one, and no faces.
        let source_frame = face_source_frame(s, frame, plan.window_start);
        let source_key = analysis_key(s, source_frame, plan.window_start);
        let source_motion = key
            .face_source
            .filter(|_| !plan.takes_faces_on_held_picture)
            .filter(|_| {
                !missing.contains(&source_frame)
                    && kept_grid(kept, source_frame).is_some_and(|g| g.count() > 0)
            })
            .and_then(|_| {
                KeptProducts::of(kept, source_frame, &source_key, s.mirror).fresh_analysis()
            });
        if let Some(before) = source_motion {
            motion.blobs.extend(reused_faces(before, source_frame));
        } else if let Some(image) = image.filter(|_| s.faces.any()) {
            #[cfg(test)]
            {
                self.face_detection_calls += 1;
            }
            if plan.live {
                // A live render takes the newest faces there are, and those
                // already shown stay until newer ones arrive.
                let first_face = motion.blobs.len();
                self.live_faces
                    .exchange(image, s.faces, cells, frame, first_face);
                motion.blobs.extend(self.live_faces.faces_on(frame));
            } else if let AnalysedImage::Pixels(view) = image {
                // Any other render may be exported, so it has this frame's own
                // faces, however long they take.
                let (parts, hidden_color) = (s.faces, s.hidden_color);
                let faces = crate::faces::find(view, parts, cells, hidden_color, device_lost)?;
                motion.blobs.extend(faces);
            }
        }
        Some(motion)
    }

    /// Lays out the windows of `frame`, of `frame_size`, to be cut from it.
    fn cut_tiles<C: Depth>(
        &mut self,
        plan: &RenderPlan<'_>,
        frame: i64,
        key: AnalysisKey,
        motion: &Segmentation,
        frame_size: Option<(i32, i32)>,
    ) -> CutTiles {
        let s = plan.s;
        // Reused faces also need tiles here if the windows of held faces would leave the trail
        // before the next analysis, as a slow detection's do on a short trail.
        let next_analysis = frame + s.analysis_step.every;
        let held_windows_leaving = self
            .live_faces
            .windows_leave_before(next_analysis, plan.trail_len);
        let include_reused_faces = plan.reused_faces_need_windows() || held_windows_leaving;
        let tiles = frame_tiles(
            motion,
            frame_size,
            self.live_faces.found_in_size::<C>(),
            frame,
            plan.canvas,
            s.mirror,
            include_reused_faces,
        );
        if held_windows_leaving {
            self.live_faces.windows_cut_on(frame);
        }
        CutTiles {
            key,
            mirror: s.mirror,
            tiles,
        }
    }
}

/// Where kept frames' tiles sit in the atlas. A record holds no GPU handles,
/// and a draw changes this while the windows it draws borrow their tiles.
#[derive(Default)]
struct AtlasPlacements {
    frames: BTreeMap<i64, AtlasAllocation>,
    /// The frames whose tiles were cut on the current drawer, with room or without it in a
    /// full atlas. A frame that waits for the atlas to grow isn't one of them.
    cut: BTreeSet<i64>,
    /// Frames before this lost their room when the atlas was full, and aren't drawn.
    evicted_before: Option<i64>,
    /// The frames without room since then.
    evicted: BTreeSet<i64>,
    /// The number of the last render.
    last_number: i64,
    /// The last render's visible frames.
    shown: Option<ShownFrames>,
    /// Cut frames whose room went while none of their tiles was visible.
    freed: BTreeSet<i64>,
}

/// The frames of one render's pile, as [`AtlasPlacements::note_shown`] noted them.
struct ShownFrames {
    number: i64,
    /// Frames with a visible tile.
    visible: BTreeSet<i64>,
    /// Frames after `number` that had room, which a pile up to `number` never holds.
    later: BTreeSet<i64>,
    /// Frames cut since the note. The pile was noted before they had tiles, so it can't
    /// tell whether they show.
    cut_since: BTreeSet<i64>,
}

impl AtlasPlacements {
    /// Notes the frames with a visible tile in render `number`'s pile, `visible`. A frame
    /// with room and no tile in `visible` is hidden. When a cut needs room, hidden frames
    /// after `number` go first (left from a seek back), then those before it.
    fn note_shown(&mut self, number: i64, visible: &[PileEntry]) {
        self.shown = Some(ShownFrames {
            number,
            visible: visible.iter().map(|p| p.frame).collect(),
            later: self.frames.range(number + 1..).map(|(&f, _)| f).collect(),
            cut_since: BTreeSet::new(),
        });
    }

    /// The next hidden frame to give up its room: the oldest of those after the noted
    /// render, then the oldest before it. A frame cut since the note is never hidden.
    fn hidden_to_free(&self) -> Option<i64> {
        let shown = self.shown.as_ref()?;
        let hidden = |f: &i64| {
            self.frames.contains_key(f)
                && !shown.visible.contains(f)
                && !shown.cut_since.contains(f)
        };
        let later = shown.later.iter().copied().find(hidden);
        later.or_else(|| {
            self.frames
                .range(..shown.number)
                .map(|(&f, _)| f)
                .find(hidden)
        })
    }

    /// Frees the room of the frames before `newest` that aren't in `visible`.
    fn free_hidden(&mut self, newest: i64, visible: &BTreeSet<i64>) {
        let hidden = (self.frames).extract_if(..newest, |f, _| !visible.contains(f));
        self.freed.extend(hidden.map(|(f, _)| f));
    }

    /// The windows of `pile` that render `number` draws: its visible tiles that have room in
    /// the atlas. Notes the visible tiles of frames not evicted for [`Self::hidden_to_free`].
    fn drawn_windows<'a>(&mut self, number: i64, pile: &Pile<'a>) -> Vec<PileEntry<'a>> {
        let mut visible = pile.visible_entries().collect();
        self.remove_evicted(&mut visible);
        self.note_shown(number, &visible);
        // The marks over the swarm take their depth from a window's place in this list.
        visible.retain(|p| self.frames.contains_key(&p.frame));
        visible
    }

    /// Whether the last draw's pile shows a freed frame, whose windows that draw left out.
    fn shows_freed(&self) -> bool {
        (self.shown.as_ref()).is_some_and(|shown| !shown.visible.is_disjoint(&self.freed))
    }

    /// Forgets the cut of every freed frame with a tile in `visible`, so the render reads
    /// and cuts it again before it draws.
    fn forget_returning(&mut self, visible: &[PileEntry]) {
        for p in visible {
            if self.freed.remove(&p.frame) {
                self.cut.remove(&p.frame);
            }
        }
    }

    /// Removes from `visible` the windows of evicted frames. Once none are visible, the
    /// eviction ends.
    fn remove_evicted(&mut self, visible: &mut Vec<PileEntry>) {
        if let Some(first_kept) = self.evicted_before {
            let any_evicted = visible.iter().any(|p| p.frame < first_kept);
            visible.retain(|p| p.frame >= first_kept);
            if !any_evicted {
                self.end_eviction();
            }
        }
    }

    /// Lets evicted frames have room again. One is read and cut again once it is visible.
    fn end_eviction(&mut self) {
        self.evicted_before = None;
        self.freed.append(&mut self.evicted);
    }

    /// Starts render `number`. An eviction ends on a step back, whose pile may fit, and when an
    /// exact render repeats a frame or is the first `after_live` ones, which share their room.
    fn begin_render(&mut self, number: i64, exact: bool, after_live: bool) {
        if number < self.last_number || exact && (after_live || number == self.last_number) {
            self.end_eviction();
        }
        self.last_number = number;
    }

    /// Frees the room of every frame not in `analysed`, the frames a render analyses. A frame
    /// that a later render analyses again is read and cut again.
    fn retain_analysed(&mut self, analysed: &BTreeSet<i64>) {
        self.frames.retain(|f, _| analysed.contains(f));
        self.cut.retain(|f| analysed.contains(f));
        self.freed.retain(|f| analysed.contains(f));
        self.evicted.retain(|f| analysed.contains(f));
    }

    /// Cuts frame `frame`'s tiles into `drawer`'s atlas with `cut_tiles`, a call of
    /// [`Drawer::cut_tiles`] or [`Drawer::cut_tiles_from_texture`]. When the atlas can't
    /// grow, hidden frames give up their room first ([`Self::hidden_to_free`]). With none
    /// left it evicts the oldest frames, or this one if it is the oldest. While the atlas waits
    /// for a larger texture, the frame stays uncut for a later render. A render that isn't `live` logs the first eviction of the
    /// process.
    fn cut(
        &mut self,
        frame: i64,
        mut cut_tiles: impl FnMut(&mut Drawer) -> Option<AtlasAllocation>,
        drawer: &mut Drawer,
        live: bool,
    ) {
        static REPORTED_FULL: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        self.cut.insert(frame);
        self.freed.remove(&frame);
        if let Some(shown) = &mut self.shown {
            shown.cut_since.insert(frame);
        }
        self.evicted.remove(&frame);
        if self.evicted_before.is_some_and(|kept| frame < kept) {
            self.evicted.insert(frame);
            return;
        }
        loop {
            if let Some(allocation) = cut_tiles(drawer) {
                self.frames.insert(frame, allocation);
                return;
            }
            if drawer.atlas_growing() {
                self.cut.remove(&frame);
                return;
            }
            if let Some(hidden) = self.hidden_to_free() {
                self.frames.remove(&hidden);
                self.freed.insert(hidden);
                continue;
            }
            if !live && !REPORTED_FULL.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "segcam Motion: the tile atlas is full, so the oldest windows are left out"
                );
            }
            let evicted = self.frames.keys().next().copied();
            let Some(oldest) = evicted.filter(|&oldest| oldest < frame) else {
                self.evicted_before = Some(frame + 1);
                self.evicted.insert(frame);
                return;
            };
            self.frames.remove(&oldest);
            self.evicted.insert(oldest);
            self.evicted_before = Some(oldest + 1);
        }
    }
}

/// What `kept` holds of one frame under an analysis key and a mirror. Every read of a frame's
/// analysis or tiles under a key goes through it.
#[derive(Clone, Copy, Default)]
struct KeptProducts<'a> {
    /// The segments analysed under the key.
    analysis: Option<&'a Segmentation>,
    /// Under a fetch budget, an earlier frame the analysis read has changed or wasn't read.
    stale: bool,
    /// The tiles cut under the key for the mirror.
    tiles: Option<&'a [Tile]>,
}

impl<'a> KeptProducts<'a> {
    /// What `kept` holds of `frame` under `key`, with tiles cut for `mirror`.
    fn of(kept: &'a BTreeMap<i64, KeptFrame>, frame: i64, key: &AnalysisKey, mirror: bool) -> Self {
        let Some(entry) = kept.get(&frame) else {
            return Self::default();
        };
        let record = &entry.record;
        let analysis = record.analysis.as_ref().filter(|found| found.key == *key);
        let tiles = record
            .tiles
            .as_ref()
            .filter(|cut| cut.key == *key && cut.mirror == mirror);
        Self {
            analysis: analysis.map(|found| &found.segments),
            stale: entry.stale,
            tiles: tiles.map(|cut| cut.tiles.as_slice()),
        }
    }

    /// What `entry` holds under whatever settings it was last made.
    fn of_any_settings(entry: &'a KeptFrame) -> Self {
        let KeptFrame { record, stale, .. } = entry;
        Self {
            analysis: record.analysis.as_ref().map(|found| &found.segments),
            stale: *stale,
            tiles: record.tiles.as_ref().map(|cut| cut.tiles.as_slice()),
        }
    }

    /// The analysis unless it is stale: what later work may build on.
    fn fresh_analysis(&self) -> Option<&'a Segmentation> {
        self.analysis.filter(|_| !self.stale)
    }

    /// Whether a draw in `mode` has what it shows of the frame: in Swarm its tiles, placed in
    /// the atlas (`in_atlas`); in the other outputs its analysis, stale or not.
    fn shown(&self, mode: OutputMode, in_atlas: bool) -> bool {
        match mode {
            OutputMode::Swarm => self.tiles.is_some() && in_atlas,
            _ => self.analysis.is_some(),
        }
    }

    /// Whether the frame is ready for `mode` without a new analysis or tile cut:
    /// [`Self::shown`], with an analysis that isn't stale.
    fn complete(&self, mode: OutputMode, in_atlas: bool) -> bool {
        self.fresh_analysis().is_some() && self.shown(mode, in_atlas)
    }
}

/// How many analysis steps behind `plan`'s analysis frame [`newest_analysis`] still looks.
const MAX_ANALYSIS_AGE: i64 = 2;

/// Returns the newest frame up to `plan`'s, at most [`MAX_ANALYSIS_AGE`] analysis steps
/// behind, whose analysis is kept, with that analysis. One under the current settings goes first.
/// Without one it comes from before a setting changed, so the marks stay until the next analysis.
/// Returns `plan`'s frame and an empty analysis when there is none. A live render from
/// textures shows this; [`IncrementalRenderer::displayed_analysis`]
/// looks for the analysis of `plan`'s own frame, which arrives a render later there.
fn newest_analysis<'a>(
    kept: &'a BTreeMap<i64, KeptFrame>,
    plan: &RenderPlan<'_>,
) -> (i64, &'a Segmentation) {
    let s = plan.s;
    let step = s.analysis_step;
    let oldest =
        step.analysis_frame(plan.number, plan.window_start) - MAX_ANALYSIS_AGE * step.every;
    let newest = || kept.range(oldest..=plan.number).rev();
    let of_settings = newest().find_map(|(&frame, _)| {
        let key = analysis_key(s, frame, plan.window_start_of(frame));
        let analysis = KeptProducts::of(kept, frame, &key, s.mirror).analysis;
        analysis.map(|motion| (frame, motion))
    });
    let of_any = || {
        newest().find_map(|(&frame, entry)| {
            let analysis = KeptProducts::of_any_settings(entry).analysis;
            analysis.map(|motion| (frame, motion))
        })
    };
    of_settings
        .or_else(of_any)
        .unwrap_or((plan.number, &NO_SEGMENTS))
}

/// What the face readout shows for `motion`'s faces; empty unless the face part is on.
fn face_readings(s: &RenderSettings, motion: &Segmentation) -> Vec<Reading> {
    if !s.faces.face {
        return Vec::new();
    }
    let models_loaded = crate::faces::runs_on().is_some();
    crate::faces::readings(models_loaded, &motion.blobs)
}

fn kept_grid(kept: &BTreeMap<i64, KeptFrame>, frame: i64) -> Option<&LumaGrid> {
    kept.get(&frame)?.record.grid.as_ref()
}

/// The pile of the `kept` tiles a swarm render of frame `number`, the last of `count`, draws
/// from on a `width` x `height` canvas; empty for other outputs. With `whole_only`, an earlier
/// frame whose background isn't all read yet has no windows in it.
fn build_pile<'a>(
    kept: &'a BTreeMap<i64, KeptFrame>,
    s: &RenderSettings,
    count: usize,
    number: i64,
    (width, height): (i32, i32),
    whole_only: bool,
) -> Pile<'a> {
    let window_start = number - count as i64 + 1;
    if s.mode != OutputMode::Swarm {
        return Pile::new(width, height, s.max_tiles);
    }
    let frames = analysis_frames_used(s, number, window_start);
    pile_of(
        kept,
        s,
        frames,
        window_start,
        (width, height),
        |(frame, products)| !whole_only || !products.stale || *frame == number,
    )
}

/// The pile a live swarm render from textures draws from: the windows last cut for each frame of
/// the trail. Those from before a setting changed stay, since their frames can't be cut again. A
/// held frame analysed off the cadence has its windows on top.
fn live_pile<'a>(kept: &'a BTreeMap<i64, KeptFrame>, plan: &RenderPlan<'_>) -> Pile<'a> {
    let (s, number, (width, height)) = (plan.s, plan.number, plan.canvas);
    let mut frames = BTreeSet::from_iter(analysis_frames_used(s, number, plan.window_start));
    if plan.to_analyse.contains(&number) {
        frames.insert(number);
    }
    let products = frames
        .into_iter()
        .filter_map(|frame| Some((frame, KeptProducts::of_any_settings(kept.get(&frame)?))));
    pile_of_products(products, (width, height), s.max_tiles)
}

/// The pile of `frames`, oldest first, of those that `shown` takes.
fn pile_of<'a>(
    kept: &'a BTreeMap<i64, KeptFrame>,
    s: &RenderSettings,
    frames: impl Iterator<Item = i64>,
    window_start: i64,
    canvas: (i32, i32),
    shown: impl Fn(&(i64, KeptProducts<'a>)) -> bool,
) -> Pile<'a> {
    let products = frames.map(|frame| {
        let key = analysis_key(s, frame, window_start);
        (frame, KeptProducts::of(kept, frame, &key, s.mirror))
    });
    pile_of_products(products.filter(shown), canvas, s.max_tiles)
}

fn pile_of_products<'a>(
    products: impl Iterator<Item = (i64, KeptProducts<'a>)>,
    (width, height): (i32, i32),
    max_tiles: i32,
) -> Pile<'a> {
    let mut pile = Pile::new(width, height, max_tiles);
    for (frame, products) in products {
        for (index, tile) in products.tiles.into_iter().flatten().enumerate() {
            pile.push(PileEntry { tile, frame, index });
        }
    }
    pile
}

/// The cache key of `frame` in a render whose frames start at `window_start`.
fn analysis_key(s: &RenderSettings, frame: i64, window_start: i64) -> AnalysisKey {
    // The background's analyses end at the last one before the frame, on it or not.
    let every = s.analysis_step.every;
    let background_start = |frame: i64| {
        let last = frame - 1 - (frame - 1).rem_euclid(every);
        let oldest = last + every - i64::from(history_frames(s));
        oldest.min(frame).max(window_start)
    };
    AnalysisKey {
        detection: DetectionSettings::new(s),
        background_start: background_start(frame),
        face_source: Some(face_source_frame(s, frame, window_start))
            .filter(|&source| source != frame)
            .map(|source| (source, background_start(source))),
    }
}

/// The frames whose motion a render of `number` uses: the analysed frames of the swarm's
/// trail, or the analysis the frame shows.
fn analysis_frames_used(
    s: &RenderSettings,
    number: i64,
    window_start: i64,
) -> impl Iterator<Item = i64> {
    // The trail's oldest frame is never analysed early, or its windows would come and go with it.
    let (frames, every) = if s.mode == OutputMode::Swarm {
        (
            (number - trail_frame_count(s) + 1).max(window_start)..=number,
            s.analysis_step.every,
        )
    } else {
        let visible = s.analysis_step.analysis_frame(number, window_start);
        (visible..=visible, 1)
    };
    frames.filter(move |f| f.rem_euclid(every) == 0)
}

/// Frames drawn from, current included: the trail for the swarm, otherwise 1.
fn trail_frame_count(s: &RenderSettings) -> i64 {
    if s.mode == OutputMode::Swarm {
        i64::from(s.trail_frames.max(1))
    } else {
        1
    }
}

/// Whether the faces of `plan`'s frame, which looks for its own, are still to come: its
/// detection is out, its answer waits, or it wasn't asked about yet.
fn own_faces_pending(faces: &LiveFaces, plan: &RenderPlan<'_>) -> bool {
    finds_own_faces(plan)
        && (faces.request_out() || faces.answer_waiting() || faces.unasked(plan.number))
}

/// Whether an analysis of `plan`'s frame, which looks for its own faces, would move them on:
/// its answer waits, or the request for it may go now.
fn faces_due(faces: &LiveFaces, plan: &RenderPlan<'_>) -> bool {
    finds_own_faces(plan)
        && (faces.answer_waiting() || faces.unasked(plan.number) && faces.may_request())
}

/// Whether a render of `plan`'s frame looks for its faces itself, rather than reusing an
/// earlier frame's.
fn finds_own_faces(plan: &RenderPlan<'_>) -> bool {
    plan.s.faces.any()
        && plan.to_analyse.contains(&plan.number)
        && (plan.takes_faces_on_held_picture
            || face_source_frame(plan.s, plan.number, plan.window_start) == plan.number)
}

/// The frame whose faces `frame` shows in a render whose frames start at `window_start`. With
/// faces on every 2nd analysis ([`AnalysisStep::faces_every`]), as in segcam, the analysis
/// between reuses the one before's; with faces on every analysis, each shows its own.
fn face_source_frame(s: &RenderSettings, frame: i64, window_start: i64) -> i64 {
    let step = s.analysis_step;
    debug_assert!(
        matches!(step.faces_every, 1 | 2),
        "faces on every analysis or every second"
    );
    let before = frame - step.every;
    let between = frame.rem_euclid(step.faces_every * step.every) == step.every;
    if s.faces.any() && between && before >= window_start {
        before
    } else {
        frame
    }
}

/// The frames whose motion a render of `number` computes: those it uses, and the frames whose
/// faces they reuse.
fn frames_to_analyse(s: &RenderSettings, number: i64, window_start: i64) -> BTreeSet<i64> {
    analysis_frames_used(s, number, window_start)
        .flat_map(|f| [face_source_frame(s, f, window_start), f])
        .collect()
}

/// The faces in `motion`, frame `frame`'s, for the next analysis to reuse with their IDs, which
/// faces it had reused already got from the frame that first found them.
fn reused_faces(motion: &Segmentation, frame: i64) -> impl Iterator<Item = motion::Blob> + '_ {
    use motion::SegmentKind as Kind;
    motion
        .blobs
        .iter()
        .enumerate()
        .filter(|(_, b)| !matches!(b.kind, Kind::Motion | Kind::ThresholdRegion))
        .map(move |(i, b)| motion::Blob {
            reused_from: b.reused_from.or(Some((frame, i))),
            ..*b
        })
}

const HASH_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

fn fold_hash(hashes: impl Iterator<Item = u64>) -> u64 {
    hashes.fold(0, |h, l| {
        (h ^ l).wrapping_mul(HASH_MULTIPLIER).rotate_left(31)
    })
}

/// A hash of a row, read as u64 words in four lanes so it's limited by memory bandwidth.
fn row_hash(bytes: &[u8]) -> u64 {
    let mut lanes = [0u64; 4];
    let (words, rest) = bytes.as_chunks::<8>();
    for chunk in words.chunks(4) {
        for (lane, word) in lanes.iter_mut().zip(chunk) {
            *lane = (*lane ^ u64::from_le_bytes(*word))
                .wrapping_mul(HASH_MULTIPLIER)
                .rotate_left(29);
        }
    }
    for &b in rest {
        lanes[0] = (lanes[0] ^ u64::from(b)).wrapping_mul(HASH_MULTIPLIER);
    }
    fold_hash(lanes.into_iter())
}

/// A hash of every byte of a frame ([`FrameSource::with_frame_if_wanted`]), on the host worker
/// threads, from the rows' hashes in order, so any thread count gives the same one. A stream's
/// single frame hashes on threads too: one thread made a stream render slower at 1080p Float.
fn frame_hash(rows: &[&[u8]]) -> u64 {
    let mut hashes = vec![0u64; rows.len()];
    by_rows(&mut hashes, 1, |y, hash| {
        hash[0] = row_hash(rows[y]);
    });
    fold_hash(hashes.into_iter())
}

#[cfg(test)]
mod tests {
    use super::gpu::gpu_test_lock;
    use std::sync::Arc;
    use std::time::Duration;
    use vfx_core::wgpu;

    use vfx_core::cpu::Image;

    use super::*;
    use crate::gpu;

    const W: i32 = 160;
    const H: i32 = 90;

    struct Frames<'a>(&'a [Vec<Argb<u8>>]);

    impl FrameSource for Frames<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            f(self
                .0
                .get(index)
                .map(|p| Image::U8(View::from_pixels(p, W, H))));
        }
    }

    /// A bright square crossing a grey frame.
    fn crossing() -> Vec<Vec<Argb<u8>>> {
        (0..14)
            .map(|f| {
                (0..W * H)
                    .map(|i| {
                        let (x, y) = (i % W, i / W);
                        let inside = (6 + f * 9..30 + f * 9).contains(&x) && (30..54).contains(&y);
                        let v = if inside { 240 } else { 70 };
                        Argb {
                            alpha: 255,
                            red: v,
                            green: v / 2 + 20,
                            blue: v,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// A grey frame with bright `rects` of x, y, width and height.
    fn bright(rects: &[[i32; 4]]) -> Vec<Argb<u8>> {
        let inside = |i: i32| {
            rects
                .iter()
                .any(|&[x, y, w, h]| (x..x + w).contains(&(i % W)) && (y..y + h).contains(&(i / W)))
        };
        let level = |i| if inside(i) { 240 } else { 70 };
        (0..W * H)
            .map(|i| Argb {
                alpha: 255,
                red: level(i),
                green: level(i),
                blue: level(i),
            })
            .collect()
    }

    /// Settings under which each rect of a [`bright`] frame becomes one window.
    fn bright_windows() -> RenderSettings {
        RenderSettings {
            detection_mode: DetectionMode::Threshold,
            ..swarm_settings()
        }
    }

    /// An instance that draws on the process's device, once it has opened.
    fn renderer() -> IncrementalRenderer {
        gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
        IncrementalRenderer::default()
    }

    fn swarm_settings() -> RenderSettings {
        RenderSettings {
            mode: OutputMode::Swarm,
            background_frames: 4,
            trail_frames: 8,
            max_tiles: 20,
            ..RenderSettings::default()
        }
    }

    fn render(
        state: &mut IncrementalRenderer,
        frames: &[Vec<Argb<u8>>],
        n: usize,
    ) -> Vec<Argb<u8>> {
        try_render(state, frames, n).unwrap_or_else(|e| panic!("frame {n}: {e}"))
    }

    /// Like [`render`], but it returns the render's error.
    fn try_render(
        state: &mut IncrementalRenderer,
        frames: &[Vec<Argb<u8>>],
        n: usize,
    ) -> Result<Vec<Argb<u8>>, RenderError> {
        let s = swarm_settings();
        let needed = crate::previous_frames_needed(&s) as usize;
        let clip = &frames[n.saturating_sub(needed)..=n];
        let mut out = vec![Argb::default(); (W * H) as usize];
        let view = &mut ViewMut::from_pixels(&mut out, W, H);
        state.render_frame(&s, &mut Frames(clip), clip.len(), n as i64, view)?;
        Ok(out)
    }

    /// Playback that has dropped frames: only the current frame can be read.
    struct OnlyNewestFrame<'a> {
        frames: &'a [Vec<Argb<u8>>],
        reads: usize,
    }

    impl FrameSource for OnlyNewestFrame<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            assert_eq!(index, self.frames.len() - 1, "an older frame was asked for");
            self.reads += 1;
            f(Some(Image::U8(View::from_pixels(
                &self.frames[index],
                W,
                H,
            ))));
        }

        fn live(&self) -> bool {
            true
        }

        fn fixed(&self) -> bool {
            true
        }

        fn held(&self) -> usize {
            1
        }
    }

    /// A live render from textures trims what it keeps with nothing else in between. Its windows
    /// can't be cut again, so they outlive a shorter Background.
    #[test]
    fn trimming_keeps_tiles_of_kept_frames() {
        let _lock = gpu_test_lock();
        let s = RenderSettings {
            background_frames: 6,
            ..swarm_settings()
        };
        let frames = crossing();
        let last = frames.len() - 1;
        let mut state = renderer();
        render_budgeted(&mut state, &s, &frames, last, frames.len());
        let newest = last as i64;
        state.retain_frames(newest - 2..=newest);
        let has_tiles = |f: i64| state.kept[&f].record.tiles.is_some();
        assert!((newest - 2..=newest).all(has_tiles));
    }

    /// A stream that dropped frames reads only what it renders, and the first check after it
    /// gives what a fresh effect gives, with nothing left over from those renders.
    #[test]
    fn render_after_dropped_frames_matches_fresh() {
        let frames = crossing();
        let s = swarm_settings();
        let needed = crate::previous_frames_needed(&s) as usize;
        let mut kept = renderer();
        for n in 0..6 {
            render(&mut kept, &frames, n);
        }
        for n in [8, 10, 13] {
            let clip = &frames[n - needed.min(n)..=n];
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            kept.render_frame(&s, &mut source, clip.len(), n as i64, view)
                .unwrap();
            assert_eq!(source.reads, 1, "frame {n}");
        }
        let fresh = render(&mut renderer(), &frames, 13);
        assert!(render(&mut kept, &frames, 13) == fresh);
    }

    /// A host handing over a picture again makes no new windows: the picture after repeats is the
    /// one without them, and rendering a repeat shows what the frame before it showed.
    #[test]
    fn repeated_frames_add_nothing() {
        let frames = crossing();
        let s = swarm_settings();
        let needed = crate::previous_frames_needed(&s) as usize;
        let play = |repeats: usize| {
            let mut state = renderer();
            let mut history = vfx_core::cpu::History::<u8>::default();
            history.resize(W, H);
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            for frame in &frames {
                let mut shown = None;
                for _ in 0..=repeats {
                    history.push_slot(needed, 0).copy_from_slice(frame);
                    history.drop_repeat();
                    let count = history.len();
                    let number = history.frame_number();
                    let view = &mut ViewMut::from_pixels(&mut out, W, H);
                    state
                        .render_frame(&s, &mut history, count, number, view)
                        .unwrap();
                    assert!(
                        shown.is_none_or(|shown| shown == out),
                        "a repeat changed the picture"
                    );
                    shown = Some(out.clone());
                }
            }
            out
        };
        assert!(play(3) == play(0));
    }

    /// A frame whose faces would come from the one before looks for itself if that was dropped.
    #[test]
    fn dropped_face_source_leaves_frame_to_detect() {
        let _lock = lock_with_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let needed = crate::previous_frames_needed(&s) as usize;
        let mut state = renderer();
        for n in [4, 7, 9] {
            let clip = &frames[n - needed.min(n)..=n];
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            let calls = face_detection_calls_in(&mut state, &mut source, clip.len(), n as i64);
            assert!(calls > 0, "frame {n} didn't look for faces");
        }
    }

    /// Consecutive frames of a stream that holds only the current one look for
    /// faces on every live face analysis ([`AnalysisStep::live`]), the others taking their
    /// face source's (SPEC F7).
    #[test]
    fn stream_holding_one_frame_reuses_faces() {
        let _lock = lock_with_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let needed = crate::previous_frames_needed(&s) as usize;
        let mut state = renderer();
        let consecutive = 4..frames.len();
        let mut calls = 0;
        for n in consecutive.clone() {
            let clip = &frames[n - needed.min(n)..=n];
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            calls += face_detection_calls_in(&mut state, &mut source, clip.len(), n as i64);
        }
        let renders = consecutive.len() as u32;
        let stride = AnalysisStep::EVERY_FRAME.live().faces_every as u32;
        assert!(
            calls <= renders.div_ceil(stride) + 1,
            "{calls} detections in {renders} renders"
        );
    }

    /// Going back leaves nothing kept ahead of the frame rendered to be compared later.
    #[test]
    fn later_frames_are_not_kept() {
        let frames = crossing();
        let mut state = renderer();
        render(&mut state, &frames, 10);
        render(&mut state, &frames, 2);
        assert!(state.kept.keys().all(|&frame| frame <= 2));
    }

    const ALL_PARTS: FaceParts = FaceParts {
        face: true,
        eyes: true,
        mouth: true,
        body: true,
    };

    fn with_faces(faces: FaceParts) -> RenderSettings {
        RenderSettings {
            mode: OutputMode::Swarm,
            background_frames: 4,
            trail_frames: 6,
            max_tiles: 20,
            faces,
            ..RenderSettings::default()
        }
    }

    /// Takes the GPU tests' lock and loads the models. A test that looks for faces holds the
    /// guard to its end: on a software adapter, a render waiting for the models keeps every
    /// other render waiting.
    fn lock_with_models() -> std::sync::MutexGuard<'static, ()> {
        let lock = gpu_test_lock();
        crate::faces::wait();
        lock
    }

    /// How often a render of frame `n` looked for faces.
    fn face_detection_calls_in(
        state: &mut IncrementalRenderer,
        source: &mut dyn FrameSource,
        count: usize,
        n: i64,
    ) -> u32 {
        let s = with_faces(ALL_PARTS);
        let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
        let view = &mut ViewMut::from_pixels(&mut out, W, H);
        let before = state.analyser.face_detection_calls;
        state.render_frame(&s, source, count, n, view).unwrap();
        state.analyser.face_detection_calls - before
    }

    mod live_stride {
        use super::*;

        /// A live render on macOS sends a face request on every frame: each frame is a face
        /// frame, and the answer to the last request doesn't hold the next back.
        #[cfg(target_os = "macos")]
        #[test]
        fn vision_asks_every_frame() {
            let _lock = lock_with_models();
            let frames = crossing();
            let s = with_faces(ALL_PARTS);
            let mut state = renderer();
            let mut history = vfx_core::cpu::History::<u8>::default();
            history.resize(W, H);
            let before = crate::previous_frames_needed(&s) as usize;
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            for (n, frame) in frames.iter().enumerate() {
                history.push_slot(before, before).copy_from_slice(frame);
                let count = history.len();
                let sent = state.analyser.live_faces.requests_sent;
                let view = &mut ViewMut::from_pixels(&mut out, W, H);
                state
                    .render_frame(&s, &mut history, count, n as i64, view)
                    .unwrap();
                let requests = state.analyser.live_faces.requests_sent - sent;
                assert_eq!(requests, 1, "frame {n}");
                state.analyser.live_faces.wait_for_answer();
            }
        }

        /// A render that may be exported finds faces on every second analysis on every
        /// platform; the analysis between reuses the faces of the one before.
        #[test]
        fn export_reuses_faces_between() {
            let _lock = lock_with_models();
            let frames = crossing();
            let mut state = renderer();
            for n in 0..frames.len() {
                let calls = face_detection_calls_in(
                    &mut state,
                    &mut Frames(&frames[..=n]),
                    n + 1,
                    n as i64,
                );
                assert_eq!(
                    calls > 0,
                    n % 2 == 0,
                    "frame {n} looked for faces {calls} times"
                );
            }
        }
    }

    /// While the models load a live render doesn't look for faces, and looks once they are up.
    #[test]
    fn live_render_skips_faces_until_models_load() {
        let _lock = lock_with_models();
        let frames = crossing();
        let mut state = IncrementalRenderer {
            simulate_models_loading: true,
            ..renderer()
        };
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let before = crate::previous_frames_needed(&with_faces(ALL_PARTS)) as usize;
        let stride = AnalysisStep::EVERY_FRAME.live().faces_every as usize;
        for (n, frame) in frames.iter().enumerate() {
            state.simulate_models_loading = n < 7;
            history.push_slot(before, before).copy_from_slice(frame);
            let count = history.len();
            let face_detection_calls =
                face_detection_calls_in(&mut state, &mut history, count, n as i64);
            assert_eq!(
                face_detection_calls > 0,
                n == 7 || n > 7 && n % stride == 0,
                "frame {n}"
            );
        }
    }

    /// A live render returns while detection can't run, here since the models are locked, and an
    /// export would wait for them.
    #[test]
    fn live_render_does_not_wait_for_detection() {
        let _lock = lock_with_models();
        let models = crate::faces::lock_models();
        let (done, finished) = std::sync::mpsc::channel();
        let renders = std::thread::spawn(move || {
            let frames = crossing();
            let mut state = renderer();
            let mut history = vfx_core::cpu::History::<u8>::default();
            history.resize(W, H);
            let before = crate::previous_frames_needed(&with_faces(ALL_PARTS)) as usize;
            for (n, frame) in frames.iter().enumerate() {
                history.push_slot(before, before).copy_from_slice(frame);
                let count = history.len();
                face_detection_calls_in(&mut state, &mut history, count, n as i64);
            }
            done.send(()).unwrap();
        });
        assert!(
            finished.recv_timeout(Duration::from_secs(60)).is_ok(),
            "a live render waited for the models"
        );
        drop(models);
        renders.join().unwrap();
    }

    /// A picture that holds still takes what detection found in it, on a frame with faces of its
    /// own and on one that reuses the frame before's, and doesn't change again until there's more.
    /// On macOS the second answer's faces are held with their window waiting for the next answer.
    #[test]
    fn held_picture_keeps_found_faces() {
        let _lock = lock_with_models();
        // The worker waits behind this, so the only answers are the ones left here.
        let models = crate::faces::lock_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let before = crate::previous_frames_needed(&s) as usize;
        let mut state = renderer();
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let mut show = |state: &mut IncrementalRenderer, frame: &[Argb<u8>]| {
            history.push_slot(before, before).copy_from_slice(frame);
            history.drop_repeat();
            let (count, number) = (history.len(), history.frame_number());
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut history, count, number, view)
                .unwrap();
            out
        };
        let face = motion::Blob {
            bounds: crate::NormRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            },
            kind: motion::SegmentKind::Face,
            ..motion::Blob::default()
        };
        let second_makes_windows = !cfg!(target_os = "macos");
        for (at, red, makes_windows) in [(0, 201, true), (1, 202, second_makes_windows)] {
            let found_in = Argb {
                alpha: 255,
                red,
                green: 7,
                blue: 9,
            };
            let first = show(&mut state, &frames[at]);
            assert!(!first.contains(&found_in));
            assert!(state.analyser.live_faces.request_out());
            let requests = state.analyser.live_faces.requests_sent;
            state
                .analyser
                .live_faces
                .answer_with(ALL_PARTS, vec![face], found_in, (W, H), true);
            let with_faces = show(&mut state, &frames[at]);
            assert_eq!(
                with_faces.contains(&found_in),
                makes_windows,
                "window at frame {at}"
            );
            assert!(state.analyser.live_faces.holds_faces());
            assert!(!state.analyser.live_faces.answer_waiting());
            assert!(show(&mut state, &frames[at]) == with_faces);
            assert_eq!(state.analyser.live_faces.requests_sent, requests);
        }
        drop(models);
    }

    /// A picture that holds still, with faces on, for live renders of it.
    struct HeldPicture {
        state: IncrementalRenderer,
        history: vfx_core::cpu::History<u8>,
        s: RenderSettings,
    }

    impl HeldPicture {
        fn new() -> Self {
            let s = with_faces(ALL_PARTS);
            let before = crate::previous_frames_needed(&s) as usize;
            let mut history = vfx_core::cpu::History::<u8>::default();
            history.resize(W, H);
            history
                .push_slot(before, before)
                .copy_from_slice(&crossing()[0]);
            Self {
                state: renderer(),
                history,
                s,
            }
        }

        /// Renders the picture again and returns whether the render reported itself incomplete.
        fn render_incomplete(&mut self) -> bool {
            let (count, number) = (self.history.len(), self.history.frame_number());
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            self.state
                .render_frame(&self.s, &mut self.history, count, number, view)
                .unwrap();
            self.state.report().incomplete
        }
    }

    /// A live render of a held picture whose detection is still out reports itself incomplete.
    #[test]
    fn detection_out_reports_incomplete() {
        let _lock = lock_with_models();
        let models = crate::faces::lock_models();
        let mut held = HeldPicture::new();
        assert!(
            held.render_incomplete(),
            "a render with its detection out is complete"
        );
        drop(models);
    }

    /// What the texture path makes of a held frame's faces, which it reads from the frame's
    /// returned grid: the frame looks for its own faces (frame 4, with faces on every second
    /// analysis).
    mod texture_faces {
        use super::*;

        fn held_plan(s: &RenderSettings) -> RenderPlan<'_> {
            let number = 4;
            let count = (i64::from(crate::previous_frames_needed(s)) + 1).min(number + 1);
            RenderPlan::new(s, &Frames(&[]), count as usize, number, (W, H))
        }

        /// A waiting answer has the returned grid analysed again, and the render reports
        /// itself incomplete until it is taken.
        #[test]
        fn waiting_answer_reanalyses() {
            let s = with_faces(ALL_PARTS);
            let plan = held_plan(&s);
            let mut faces = LiveFaces::default();
            faces.answer_after(s.faces, Vec::new(), Duration::ZERO, true);
            assert!(faces_due(&faces, &plan), "the grid isn't analysed again");
            assert!(
                own_faces_pending(&faces, &plan),
                "the render reports complete"
            );
        }

        /// After an earlier frame's answer, the pace holds the frame's own request back: the
        /// render reports itself incomplete, and an analysis waits for the pace.
        #[test]
        fn paced_request_stays_pending() {
            let s = with_faces(ALL_PARTS);
            let plan = held_plan(&s);
            let pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = View::from_pixels(&pixels, W, H);
            let mut faces = LiveFaces::default();
            faces.answer_after(s.faces, Vec::new(), Duration::from_secs(3600), true);
            faces.exchange(AnalysedImage::Pixels(&view), s.faces, 1, plan.number, 0);
            assert!(
                own_faces_pending(&faces, &plan),
                "the paced frame reports complete"
            );
            assert!(
                !faces_due(&faces, &plan),
                "an analysis runs before the pace"
            );
        }

        /// A held frame rendered from a texture whose face reads fail asks about its faces on a
        /// repeat, and reports itself incomplete on every render while no answer comes.
        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn failed_read_keeps_asking() {
            let _lock = gpu_test_lock();
            crate::faces::wait();
            assert!(crate::faces::runs_on().is_some(), "no face models");
            let s = RenderSettings {
                mode: OutputMode::Overlay,
                faces: FaceParts {
                    face: true,
                    ..FaceParts::default()
                },
                ..RenderSettings::default()
            };
            let frames = crossing();
            let mut renders = TextureRenders::new((W, H));
            let mut state = IncrementalRenderer::default();
            for frame in &frames[..6] {
                renders.render(&mut state, &s, Some(frame));
            }
            let analysed = state.analysed_frames.as_mut().expect("a texture render");
            lock_inputs(analysed.face_inputs()).times_out = true;
            // An even frame finds its own faces; an odd one reuses the frame before's.
            renders.render(&mut state, &s, Some(&frames[6]));
            let asked = state.analyser.live_faces.requests_sent;
            let deadline = Instant::now() + Duration::from_secs(20);
            while state.analyser.live_faces.requests_sent < asked + 2 {
                assert!(Instant::now() < deadline, "the held frame stopped asking");
                assert!(
                    state.report().incomplete,
                    "the held frame settled without faces"
                );
                std::thread::sleep(Duration::from_millis(5));
                renders.render(&mut state, &s, None);
            }
        }

        /// Live renders from a texture on a hardware adapter's device the test shares, as the
        /// preview gives them, of frames of `size`.
        pub(super) struct TextureRenders {
            gpu: vfx_core::Gpu,
            input: vfx_core::Frame,
            output: vfx_core::Frame,
            history: vfx_core::cpu::History<u8>,
            canvas: Vec<Argb<u8>>,
            size: (i32, i32),
            _unshare: std::mem::DropGuard<(), fn(())>,
        }

        impl TextureRenders {
            pub(super) fn new(size: (i32, i32)) -> Self {
                let request = vfx_core::device::DeviceRequest::from_env();
                let gpu = vfx_core::device::open(&request).expect("a GPU device");
                assert_ne!(gpu.device.adapter_info().device_type, wgpu::DeviceType::Cpu);
                gpu.share();
                let unshare: fn(()) = |()| vfx_core::Gpu::unshare();
                crate::gpu::status().expect("segcam draws on the shared device");
                let format = wgpu::TextureFormat::Rgba8Unorm;
                let (w, h) = (size.0 as u32, size.1 as u32);
                let mut history = vfx_core::cpu::History::<u8>::default();
                history.resize(size.0, size.1);
                Self {
                    input: vfx_core::Frame::new(&gpu, w, h, format),
                    output: vfx_core::Frame::new(&gpu, w, h, format),
                    gpu,
                    history,
                    canvas: vec![Argb::default(); (w * h) as usize],
                    size,
                    _unshare: std::mem::DropGuard::new((), unshare),
                }
            }

            /// Starts the source over: the next frame rendered is frame 0 again.
            pub(super) fn restart(&mut self) {
                self.history = vfx_core::cpu::History::default();
                self.history.resize(self.size.0, self.size.1);
            }

            /// Renders `frame` as the next one under `s`, or the last one again when `None`.
            pub(super) fn render(
                &mut self,
                state: &mut IncrementalRenderer,
                s: &RenderSettings,
                frame: Option<&[Argb<u8>]>,
            ) {
                self.try_render(state, s, frame).expect("a render");
            }

            /// Like [`Self::render`], but it returns the render's error.
            pub(super) fn try_render(
                &mut self,
                state: &mut IncrementalRenderer,
                s: &RenderSettings,
                frame: Option<&[Argb<u8>]>,
            ) -> Result<(), RenderError> {
                if let Some(pixels) = frame {
                    let before = crate::previous_frames_needed(s) as usize;
                    self.history
                        .push_slot(before, before)
                        .copy_from_slice(pixels);
                    let rgba = Vec::from_iter(
                        pixels
                            .iter()
                            .flat_map(|p| [p.red, p.green, p.blue, p.alpha]),
                    );
                    self.input.write(&self.gpu, &rgba);
                }
                state.offer_texture(vfx_core::GpuFrame {
                    gpu: &self.gpu,
                    frame: &self.output,
                });
                let (count, number) = (self.history.len(), self.history.frame_number());
                let texture = vfx_core::GpuFrame {
                    gpu: &self.gpu,
                    frame: &self.input,
                };
                let (w, h) = self.size;
                let view = &mut ViewMut::from_pixels(&mut self.canvas, w, h);
                state.render(s, Some(texture), &mut self.history, count, number, view)
            }
        }

        fn lock_inputs(
            inputs: &std::sync::Mutex<crate::face_inputs::FaceInputReadback>,
        ) -> std::sync::MutexGuard<'_, crate::face_inputs::FaceInputReadback> {
            inputs
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        /// The windows cut before the face models finish loading are still up in the render after.
        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn loaded_models_keep_windows() {
            let _lock = lock_with_models();
            let mut renders = TextureRenders::new((W, H));
            let mut state = IncrementalRenderer {
                simulate_models_loading: true,
                ..IncrementalRenderer::default()
            };
            let s = RenderSettings {
                trail_frames: 60,
                ..with_faces(ALL_PARTS)
            };
            for (n, frame) in crossing().iter().enumerate() {
                state.simulate_models_loading = n < 7;
                renders.render(&mut state, &s, Some(frame));
                let count = renders.history.len();
                let number = renders.history.frame_number();
                let plan = RenderPlan::new(&s, &renders.history, count, number, (W, H));
                let pile = live_pile(&state.kept, &plan);
                let shown = BTreeSet::from_iter(pile.visible_entries().map(|p| p.frame));
                let stayed = shown.range(..7).count();
                assert!(n != 7 || stayed > 1, "render {n} shows frames {shown:?}");
            }
        }

        /// A control moved while the picture holds still: the older windows stay, and the held
        /// frame gets its own under the new value.
        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn held_picture_keeps_older_windows() {
            let _lock = gpu_test_lock();
            let mut renders = TextureRenders::new((W, H));
            let mut state = IncrementalRenderer::default();
            let before = swarm_settings();
            let frames = crossing();
            for held in [6, 7] {
                state.clear_history();
                renders.restart();
                for frame in &frames[..held] {
                    renders.render(&mut state, &before, Some(frame));
                }
                let mut after = before;
                after.motion.sensitivity += 5.0;
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    renders.render(&mut state, &after, None);
                    if !state.report().incomplete {
                        break;
                    }
                    assert!(Instant::now() < deadline, "the held frame never settled");
                }
                let (count, number) = (renders.history.len(), renders.history.frame_number());
                let mut plan = RenderPlan::new(&after, &renders.history, count, number, (W, H));
                assert!(state.shows_settings(&plan, number), "{held} frames");
                plan.to_analyse.insert(number);
                let pile = live_pile(&state.kept, &plan);
                let shown = BTreeSet::from_iter(pile.visible_entries().map(|p| p.frame));
                assert!(shown.len() > 1, "{held} frames: only {shown:?}");
            }
        }

        /// A held frame that reuses the frame before's faces, after a change those faces'
        /// windows can't be cut for: their frame's copy is gone, so the held frame finds its
        /// own faces.
        mod held_faces {
            use super::*;

            /// The portrait fixture, in which the models find a face.
            pub(super) fn portrait() -> (Vec<Argb<u8>>, (i32, i32)) {
                let (argb, (w, h)) = crate::face_inputs::tests::portrait();
                let pixels = argb
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&[alpha, red, green, blue]| Argb {
                        alpha,
                        red,
                        green,
                        blue,
                    });
                (pixels.collect(), (w as i32, h as i32))
            }

            /// Whether `frame` has windows cut under `s`'s detection settings and mirror.
            pub(super) fn has_windows(
                state: &IncrementalRenderer,
                frame: i64,
                s: &RenderSettings,
            ) -> bool {
                let tiles = state
                    .kept
                    .get(&frame)
                    .and_then(|kept| kept.record.tiles.as_ref());
                tiles.is_some_and(|cut| {
                    let detection = &cut.key.detection;
                    cut.mirror == s.mirror
                        && detection.detection_mode == s.detection_mode
                        && detection.motion == s.motion
                        && !cut.tiles.is_empty()
                })
            }

            /// Renders the portrait as frames 0 to 5 under `before` and holds frame 5, which
            /// reuses frame 4's faces, until it settles. Then it holds it under `after`: the
            /// report stays incomplete until frame 5 has windows of its own under `after`, and
            /// it settles with them.
            fn settles_on_own_faces(before: RenderSettings, after: RenderSettings) {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let (picture, size) = portrait();
                let mut renders = TextureRenders::new(size);
                let mut state = IncrementalRenderer::default();
                let deadline = Instant::now() + Duration::from_secs(20);
                let settle = |state: &mut IncrementalRenderer, renders: &mut TextureRenders| {
                    while state.report().incomplete {
                        assert!(Instant::now() < deadline, "the held frame never settled");
                        std::thread::sleep(Duration::from_millis(5));
                        renders.render(state, &before, None);
                    }
                };
                // Frame 4 takes its own faces, which frame 5 reuses.
                for _ in 0..5 {
                    renders.render(&mut state, &before, Some(&picture));
                }
                settle(&mut state, &mut renders);
                assert!(state.holds_faces(), "no face in the portrait");
                renders.render(&mut state, &before, Some(&picture));
                settle(&mut state, &mut renders);
                loop {
                    renders.render(&mut state, &after, None);
                    if has_windows(&state, 5, &after) {
                        break;
                    }
                    assert!(
                        state.report().incomplete,
                        "the held frame settled without windows of its own"
                    );
                    assert!(Instant::now() < deadline, "the held frame got no windows");
                    std::thread::sleep(Duration::from_millis(5));
                }
                while state.report().incomplete {
                    assert!(Instant::now() < deadline, "the held frame never settled");
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(&mut state, &after, None);
                }
                assert!(
                    has_windows(&state, 5, &after),
                    "the held frame's windows went"
                );
            }

            pub(super) fn faces_only() -> RenderSettings {
                RenderSettings {
                    detection_mode: DetectionMode::FacesOnly,
                    ..with_faces(FaceParts {
                        body: false,
                        ..ALL_PARTS
                    })
                }
            }

            /// A playing source sends no more face requests than every second frame finds: a held
            /// frame's own detection costs nothing while frames move. Not on macOS, where every
            /// analysis finds faces.
            #[test]
            #[cfg(not(target_os = "macos"))]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn playing_keeps_pace() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let (picture, size) = portrait();
                let mut renders = TextureRenders::new(size);
                let mut state = IncrementalRenderer::default();
                let s = RenderSettings {
                    mirror: true,
                    ..faces_only()
                };
                let frames: u32 = 20;
                for _ in 0..frames {
                    renders.render(&mut state, &s, Some(&picture));
                    std::thread::sleep(Duration::from_millis(16));
                }
                let sent = state.analyser.live_faces.requests_sent;
                assert!(
                    sent <= frames.div_ceil(2) + 1,
                    "{sent} face requests in {frames} frames"
                );
            }

            /// Renders frame 0, waits until its detection is out, and renders frame 1 while it
            /// still is, with the models locked so it stays out.
            fn frame_after_source_start(
                renders: &mut TextureRenders,
                state: &mut IncrementalRenderer,
                s: &RenderSettings,
                deadline: Instant,
            ) {
                let (picture, _) = portrait();
                renders.render(state, s, Some(&picture));
                while !state.analyser.live_faces.request_out() {
                    assert!(Instant::now() < deadline, "frame 0 was never asked about");
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(state, s, None);
                }
                renders.render(state, s, Some(&picture));
            }

            /// Frame 1 reuses frame 0's faces, so it doesn't wait for frame 0's detection. A
            /// grid back too late leaves the render incomplete whatever the faces do.
            #[test]
            #[cfg(not(target_os = "macos"))]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn moving_frame_reuses_faces() {
                let _lock = gpu_test_lock();
                let _models = crate::faces::lock_models();
                let mut renders = TextureRenders::new(portrait().1);
                let mut state = IncrementalRenderer::default();
                let (s, deadline) = (faces_only(), Instant::now() + Duration::from_secs(20));
                frame_after_source_start(&mut renders, &mut state, &s, deadline);
                assert!(
                    !state.report().incomplete || !state.atlas.cut.contains(&1),
                    "a moving frame waits for the frame before's detection"
                );
            }

            /// On macOS frame 1 finds its own faces, so it waits while frame 0's detection is
            /// out.
            #[test]
            #[cfg(target_os = "macos")]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn moving_frame_waits_for_own_faces() {
                let _lock = gpu_test_lock();
                let _models = crate::faces::lock_models();
                let mut renders = TextureRenders::new(portrait().1);
                let mut state = IncrementalRenderer::default();
                let (s, deadline) = (faces_only(), Instant::now() + Duration::from_secs(20));
                frame_after_source_start(&mut renders, &mut state, &s, deadline);
                assert!(state.report().incomplete, "frame 1 settled without faces");
                assert!(
                    state.analyser.live_faces.unasked(1),
                    "frame 1 was asked about with frame 0's detection out"
                );
            }

            /// Frame 1 is held while frame 0's detection is out: the report stays incomplete
            /// until a render takes an answer, and the frame settles with windows.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn after_source_start() {
                let _lock = gpu_test_lock();
                let models = crate::faces::lock_models();
                let mut renders = TextureRenders::new(portrait().1);
                let mut state = IncrementalRenderer::default();
                let (s, deadline) = (faces_only(), Instant::now() + Duration::from_secs(20));
                frame_after_source_start(&mut renders, &mut state, &s, deadline);
                hold_until_analysed(&mut state, &mut renders, &s, 1, deadline);
                for _ in 0..3 {
                    renders.render(&mut state, &s, None);
                    assert!(
                        state.report().incomplete,
                        "the held frame settled with frame 0's detection out"
                    );
                }
                drop(models);
                settle(&mut state, &mut renders, &s, deadline);
                assert!(state.holds_faces(), "frame 0's answer was never taken");
                assert!(has_windows(&state, 1, &s), "the held frame has no windows");
            }

            /// Holds the current frame until its tiles are cut, which a grid back too late
            /// for its first render leaves to a repeat.
            fn hold_until_analysed(
                state: &mut IncrementalRenderer,
                renders: &mut TextureRenders,
                s: &RenderSettings,
                frame: i64,
                deadline: Instant,
            ) {
                while !state.atlas.cut.contains(&frame) {
                    assert!(
                        Instant::now() < deadline,
                        "frame {frame} was never analysed"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(state, s, None);
                }
            }

            /// Holds the current frame until a render reports it complete.
            fn settle(
                state: &mut IncrementalRenderer,
                renders: &mut TextureRenders,
                s: &RenderSettings,
                deadline: Instant,
            ) {
                while state.report().incomplete {
                    assert!(Instant::now() < deadline, "the held frame never settled");
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(state, s, None);
                }
            }

            /// The source starts over while the pace holds the next request back, so frame 0
            /// isn't asked about. Frame 1, held, asks about its own faces once the pace has
            /// passed: the report stays incomplete until then, and it settles with windows.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn after_paced_restart() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let (picture, size) = portrait();
                let mut renders = TextureRenders::new(size);
                let mut state = IncrementalRenderer::default();
                let s = faces_only();
                let deadline = Instant::now() + Duration::from_secs(20);
                renders.render(&mut state, &s, Some(&picture));
                settle(&mut state, &mut renders, &s, deadline);
                // Frame 2 takes this answer, whose pace outlasts the restart.
                let took = Duration::from_secs(1);
                let faces = &mut state.analyser.live_faces;
                faces.answer_after(s.faces, Vec::new(), took, true);
                renders.render(&mut state, &s, Some(&picture));
                renders.render(&mut state, &s, Some(&picture));
                hold_until_analysed(&mut state, &mut renders, &s, 2, deadline);
                assert!(!state.analyser.live_faces.answer_waiting());
                let sent = state.analyser.live_faces.requests_sent;
                renders.restart();
                renders.render(&mut state, &s, Some(&picture));
                renders.render(&mut state, &s, Some(&picture));
                hold_until_analysed(&mut state, &mut renders, &s, 1, deadline);
                assert_eq!(
                    state.analyser.live_faces.requests_sent, sent,
                    "the pace let a request through"
                );
                for _ in 0..3 {
                    renders.render(&mut state, &s, None);
                    assert!(
                        state.report().incomplete,
                        "the held frame settled without being asked about"
                    );
                }
                settle(&mut state, &mut renders, &s, deadline);
                assert!(state.holds_faces(), "the held frame was never asked about");
                assert!(has_windows(&state, 1, &s), "the held frame has no windows");
            }

            /// The read for frame 0's request fails after the source starts over. Frame 1,
            /// held, asks about its own faces: the report stays incomplete while reads fail,
            /// and it settles with windows once one succeeds.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn after_failed_read() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let (picture, size) = portrait();
                let mut renders = TextureRenders::new(size);
                let mut state = IncrementalRenderer::default();
                let s = faces_only();
                let deadline = Instant::now() + Duration::from_secs(20);
                renders.render(&mut state, &s, Some(&picture));
                settle(&mut state, &mut renders, &s, deadline);
                // A frame after frame 0, so the next frame 0 is a restart.
                renders.render(&mut state, &s, Some(&picture));
                hold_until_analysed(&mut state, &mut renders, &s, 1, deadline);
                while !state.analyser.live_faces.may_request() {
                    assert!(Instant::now() < deadline, "the pace never passed");
                    std::thread::sleep(Duration::from_millis(5));
                }
                let analysed = state.analysed_frames.as_mut().expect("a texture render");
                lock_inputs(analysed.face_inputs()).times_out = true;
                let sent = state.analyser.live_faces.requests_sent;
                renders.restart();
                renders.render(&mut state, &s, Some(&picture));
                while state.analyser.live_faces.requests_sent == sent {
                    assert!(Instant::now() < deadline, "frame 0 was never asked about");
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(&mut state, &s, None);
                }
                while state.analyser.live_faces.request_out() {
                    assert!(Instant::now() < deadline, "the failing read never ended");
                    std::thread::sleep(Duration::from_millis(5));
                }
                renders.render(&mut state, &s, Some(&picture));
                hold_until_analysed(&mut state, &mut renders, &s, 1, deadline);
                for _ in 0..3 {
                    renders.render(&mut state, &s, None);
                    assert!(
                        state.report().incomplete,
                        "the held frame settled after a failed read"
                    );
                }
                let analysed = state.analysed_frames.as_mut().expect("a texture render");
                lock_inputs(analysed.face_inputs()).times_out = false;
                settle(&mut state, &mut renders, &s, deadline);
                assert!(state.holds_faces(), "the held frame was never asked about");
                assert!(has_windows(&state, 1, &s), "the held frame has no windows");
            }

            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn after_mirror() {
                let before = faces_only();
                settles_on_own_faces(
                    before,
                    RenderSettings {
                        mirror: true,
                        ..before
                    },
                );
            }

            /// Sensitivity is in the analysis key, so the frame before has no analysis under it.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn after_key_change() {
                let before = faces_only();
                let mut after = before;
                after.motion.sensitivity += 10.0;
                settles_on_own_faces(before, after);
            }

            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn with_motion_after_mirror() {
                let before = RenderSettings {
                    detection_mode: DetectionMode::Motion,
                    ..faces_only()
                };
                settles_on_own_faces(
                    before,
                    RenderSettings {
                        mirror: true,
                        ..before
                    },
                );
            }
        }

        /// Faces on the texture path on macOS, where Vision reads the frame's pixels.
        #[cfg(target_os = "macos")]
        mod vision {
            use super::held_faces::{faces_only, has_windows, portrait};
            use super::*;

            /// Renders the portrait from the texture until Vision's faces have windows cut
            /// from the frame's copy. Every render must stay on the texture path.
            fn render_until_windows(
                renders: &mut TextureRenders,
                state: &mut IncrementalRenderer,
                s: &RenderSettings,
            ) {
                let (pixels, _) = portrait();
                let deadline = Instant::now() + Duration::from_secs(20);
                loop {
                    renders.render(state, s, Some(&pixels));
                    let number = renders.history.frame_number();
                    assert_eq!(
                        state.last_texture_frame,
                        Some(number),
                        "left the texture path"
                    );
                    let in_copy = state.analyser.live_faces.found_in_copy().is_some();
                    if in_copy && has_windows(state, number, s) {
                        return;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "no face windows cut from the copy"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
            }

            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn windows_cut_from_copy() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let mut renders = TextureRenders::new(portrait().1);
                let mut state = IncrementalRenderer::default();
                render_until_windows(&mut renders, &mut state, &faces_only());
            }

            /// A key change on a held frame whose faces' windows wait sends one request.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn key_change_sends_one_request() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let (picture, size) = portrait();
                let before = faces_only();
                let mut after = before;
                after.motion.sensitivity += 10.0;
                let mut renders = TextureRenders::new(size);
                let mut state = IncrementalRenderer::default();
                let deadline = Instant::now() + Duration::from_secs(20);
                // Each new frame settles before the next, until the held answer is one whose
                // windows wait.
                loop {
                    renders.render(&mut state, &before, Some(&picture));
                    while state.report().incomplete {
                        assert!(Instant::now() < deadline, "a frame never settled");
                        std::thread::sleep(Duration::from_millis(5));
                        renders.render(&mut state, &before, None);
                    }
                    if state.analyser.live_faces.windows_wait() {
                        break;
                    }
                    assert!(Instant::now() < deadline, "the held windows never waited");
                }
                let number = renders.history.frame_number();
                let sent = state.analyser.live_faces.requests_sent;
                while !has_windows(&state, number, &after) || state.report().incomplete {
                    assert!(Instant::now() < deadline, "the held frame got no windows");
                    std::thread::sleep(Duration::from_millis(5));
                    renders.render(&mut state, &after, None);
                }
                let asked = state.analyser.live_faces.requests_sent - sent;
                assert_eq!(asked, 1, "requests after the key change");
            }

            /// After a loss drops the faces held in the lost device's copies, the next shared
            /// device finds faces and cuts their windows from its own copies.
            #[test]
            #[ignore = "needs a hardware GPU adapter and SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
            fn loss_recovers_on_next_device() {
                let _lock = gpu_test_lock();
                crate::faces::wait();
                assert!(crate::faces::runs_on().is_some(), "no face models");
                let s = faces_only();
                let mut state = IncrementalRenderer::default();
                let mut renders = TextureRenders::new(portrait().1);
                render_until_windows(&mut renders, &mut state, &s);
                state.device_lost();
                assert!(state.analyser.live_faces.found_in_copy().is_none());
                drop(renders);
                let mut renders = TextureRenders::new(portrait().1);
                render_until_windows(&mut renders, &mut state, &s);
            }
        }
    }

    /// A held picture whose render took an earlier frame's answer while the pace held its own
    /// request back reports itself incomplete, and a render once the pace passed asks about it.
    #[test]
    fn paced_request_reports_incomplete() {
        let _lock = lock_with_models();
        // No real answer arrives, so the request this picture sends stays out.
        let models = crate::faces::lock_models();
        let mut held = HeldPicture::new();
        // A first render without faces sets the history up, whose start forgets faces.
        let parts = std::mem::take(&mut held.s.faces);
        held.render_incomplete();
        held.s.faces = parts;
        let pace_from = Duration::from_secs(1);
        let faces = &mut held.state.analyser.live_faces;
        faces.answer_after(parts, Vec::new(), pace_from, true);
        assert!(
            held.render_incomplete(),
            "the paced picture reported itself complete"
        );
        assert_eq!(held.state.analyser.live_faces.requests_sent, 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while held.state.analyser.live_faces.requests_sent == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the picture was never asked about"
            );
            held.render_incomplete();
        }
        drop(models);
    }

    /// The render of a held picture that takes its detection's answer reports itself complete.
    #[test]
    fn taken_answer_reports_complete() {
        let _lock = lock_with_models();
        let models = crate::faces::lock_models();
        let mut held = HeldPicture::new();
        held.render_incomplete();
        drop(models);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while held.state.analyser.live_faces.request_out() {
            assert!(
                std::time::Instant::now() < deadline,
                "the detection never ended"
            );
            std::thread::yield_now();
        }
        assert!(
            !held.render_incomplete(),
            "the render that took the answer is incomplete"
        );
    }

    /// A picture whose frame the host renders again cuts its face windows from the answer to
    /// that frame's own request, which replaces the answer it stopped on.
    #[test]
    fn stopped_picture_keeps_face_windows() {
        let _lock = lock_with_models();
        // The worker waits behind this, so the only answers are the ones left here.
        let models = crate::faces::lock_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let before = crate::previous_frames_needed(&s) as usize;
        let mut state = renderer();
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let mut show = |state: &mut IncrementalRenderer, frame: &[Argb<u8>]| {
            history.push_slot(before, before).copy_from_slice(frame);
            history.drop_repeat();
            let (count, number) = (history.len(), history.frame_number());
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut history, count, number, view)
                .unwrap();
            out
        };
        let face = motion::Blob {
            bounds: crate::NormRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            },
            kind: motion::SegmentKind::Face,
            ..motion::Blob::default()
        };
        let found_in = |red| Argb {
            alpha: 255,
            red,
            green: 7,
            blue: 9,
        };
        show(&mut state, &frames[0]);
        (state.analyser.live_faces).answer_with(ALL_PARTS, vec![face], found_in(201), (W, H), true);
        show(&mut state, &frames[1]);
        (state.analyser.live_faces).answer_with(ALL_PARTS, vec![face], found_in(202), (W, H), true);
        let stopped = show(&mut state, &frames[1]);
        assert!(stopped.contains(&found_in(202)));
        drop(models);
    }

    /// A picture that holds still is asked about once, however long it holds.
    #[test]
    fn held_picture_stops_asking_for_faces() {
        let _lock = lock_with_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let before = crate::previous_frames_needed(&s) as usize;
        let mut state = renderer();
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let started = std::time::Instant::now();
        while started.elapsed() < Duration::from_secs(2) {
            history
                .push_slot(before, before)
                .copy_from_slice(&frames[0]);
            history.drop_repeat();
            let (count, number) = (history.len(), history.frame_number());
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut history, count, number, view)
                .unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(state.analyser.live_faces.requests_sent, 1);
    }

    /// A live source whose numbering restarts drops what detection found in the frames before.
    #[test]
    fn live_restart_drops_found_faces() {
        let _lock = lock_with_models();
        let frames = crossing();
        let mut state = renderer();
        let before = crate::previous_frames_needed(&with_faces(ALL_PARTS)) as usize;
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let started = std::time::Instant::now();
        let mut n = 0;
        while !state.analyser.live_faces.holds_faces() {
            assert!(started.elapsed() < Duration::from_secs(120), "no detection");
            history
                .push_slot(before, before)
                .copy_from_slice(&frames[n as usize % frames.len()]);
            let count = history.len();
            face_detection_calls_in(&mut state, &mut history, count, n);
            n += 1;
            std::thread::sleep(Duration::from_millis(5));
        }
        // Two renders in, so the lower number is certain whichever frame the detection landed on.
        for _ in 0..2 {
            history
                .push_slot(before, before)
                .copy_from_slice(&frames[n as usize % frames.len()]);
            let count = history.len();
            face_detection_calls_in(&mut state, &mut history, count, n);
            n += 1;
        }

        let mut restarted = vfx_core::cpu::History::<u8>::default();
        restarted.resize(W, H);
        restarted
            .push_slot(before, before)
            .copy_from_slice(&frames[0]);
        let count = restarted.len();
        face_detection_calls_in(&mut state, &mut restarted, count, 0);
        assert!(!state.analyser.live_faces.holds_faces());
    }

    /// Faces stay on screen however long the next detection takes, past the trail and what the
    /// frame cache keeps, in windows showing the frame they were found in.
    #[test]
    fn held_faces_survive_frame_cache_eviction() {
        let _lock = lock_with_models();
        let models = crate::faces::lock_models();
        let frames = crossing();
        let mut state = renderer();
        let face = motion::Blob {
            kind: motion::SegmentKind::Face,
            bounds: motion::NormRect {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            },
            ..motion::Blob::default()
        };
        let found_in = Argb::<u8> {
            alpha: 255,
            red: 255,
            green: 0,
            blue: 0,
        };
        let settings = with_faces(ALL_PARTS);
        let before = crate::previous_frames_needed(&settings) as usize;
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let renders = 200;
        for n in 0..renders {
            history
                .push_slot(before, before)
                .copy_from_slice(&frames[n as usize % frames.len()]);
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            let count = history.len();
            state
                .render_frame(&settings, &mut history, count, n, view)
                .unwrap();
            // The first render takes in the frame format, which clears everything.
            if n == 0 {
                state.analyser.live_faces.hold(ALL_PARTS, vec![face], 0, 0);
                let pixels = vec![found_in; (W * H) as usize];
                state.analyser.live_faces.hold_pixels(pixels, W, H);
            } else if n >= i64::from(settings.trail_frames) {
                assert!(out.contains(&found_in), "no window at {n}");
            }
        }
        drop(models);
    }

    /// A frame whose face source was left out asks for faces itself, and shows the held ones
    /// until they arrive.
    #[test]
    fn held_faces_stay_on_frames_whose_source_was_left_out() {
        let _lock = lock_with_models();
        let models = crate::faces::lock_models();
        let frames = crossing();
        let mut state = renderer();
        let face = motion::Blob {
            kind: motion::SegmentKind::Face,
            ..motion::Blob::default()
        };
        let needed = crate::previous_frames_needed(&with_faces(ALL_PARTS)) as usize;
        for n in [2, 5, 7] {
            let clip = &frames[n - needed.min(n)..=n];
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            face_detection_calls_in(&mut state, &mut source, clip.len(), n as i64);
            // The first render takes in the frame format, which clears everything.
            if n == 2 {
                state.analyser.live_faces.hold(ALL_PARTS, vec![face], 0, 0);
                continue;
            }
            let motion = &state.kept[&(n as i64)]
                .record
                .analysis
                .as_ref()
                .unwrap()
                .segments;
            let shown = motion
                .blobs
                .iter()
                .find(|b| b.kind == motion::SegmentKind::Face);
            assert_eq!(shown.and_then(|b| b.reused_from), Some((0, 0)), "frame {n}");
        }
        drop(models);
    }

    /// With all parts off and on again, a detection from before doesn't come back.
    #[test]
    fn turning_faces_off_drops_held_faces() {
        let frames = crossing();
        let mut state = renderer();
        let settings = with_faces(FaceParts::default());
        let before = crate::previous_frames_needed(&settings) as usize;
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
        for (n, frame) in frames.iter().enumerate().take(2) {
            history.push_slot(before, before).copy_from_slice(frame);
            // Past the first render, which takes in the frame format and clears everything.
            if n == 1 {
                state
                    .analyser
                    .live_faces
                    .hold(ALL_PARTS, vec![motion::Blob::default()], 0, 0);
            }
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            let count = history.len();
            state
                .render_frame(&settings, &mut history, count, n as i64, view)
                .unwrap();
        }
        assert!(!state.analyser.live_faces.holds_faces());
    }

    /// A host's own history of frames, fixed once handed over, counting the frames read.
    struct FixedFrames<'a> {
        frames: &'a [Vec<Argb<u8>>],
        reads: usize,
    }

    impl FrameSource for FixedFrames<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            self.reads += 1;
            f(self
                .frames
                .get(index)
                .map(|p| Image::U8(View::from_pixels(p, W, H))));
        }

        fn fixed(&self) -> bool {
            true
        }
    }

    /// With faces on, a fixed source's frames are read once. When analyses skip frames, the
    /// face source of the trail's oldest analysis can lie before the trail for several
    /// renders.
    #[test]
    fn faces_read_fixed_frames_once() {
        let _lock = lock_with_models();
        let s = RenderSettings {
            analysis_step: AnalysisStep {
                every: 2,
                ..AnalysisStep::EVERY_FRAME
            },
            ..with_faces(ALL_PARTS)
        };
        let frames = crossing();
        let mut state = renderer();
        for n in 0..frames.len() {
            let mut source = FixedFrames {
                frames: &frames[..=n],
                reads: 0,
            };
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut source, n + 1, n as i64, view)
                .unwrap_or_else(|e| panic!("frame {n}: {e}"));
            // The current frame, checked and then drawn, and nothing earlier.
            assert!(source.reads <= 2, "frame {n} read {}", source.reads);
        }
    }

    /// Live renders that leave frames out, then an export from there: nothing of the live stretch
    /// reaches it, neither faces held nor frames analysed.
    #[test]
    fn non_live_render_after_held_faces_matches_fresh() {
        let _lock = lock_with_models();
        let frames = crossing();
        let s = with_faces(ALL_PARTS);
        let needed = crate::previous_frames_needed(&s) as usize;
        let clip_to = |n: usize| &frames[n - needed.min(n)..=n];
        let mut state = renderer();
        for n in [6, 8, 10] {
            let clip = clip_to(n);
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            face_detection_calls_in(&mut state, &mut source, clip.len(), n as i64);
            if n == 6 {
                let face = motion::Blob {
                    kind: motion::SegmentKind::Face,
                    bounds: motion::NormRect {
                        x: 0.25,
                        y: 0.25,
                        w: 0.5,
                        h: 0.5,
                    },
                    ..motion::Blob::default()
                };
                state.analyser.live_faces.hold(ALL_PARTS, vec![face], 6, 0);
            }
        }
        for n in [11, 13] {
            let clip = clip_to(n);
            let render = |state: &mut IncrementalRenderer| {
                let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
                let view = &mut ViewMut::from_pixels(&mut out, W, H);
                state
                    .render_frame(&s, &mut Frames(clip), clip.len(), n as i64, view)
                    .unwrap();
                out
            };
            let exported = render(&mut state);
            assert!(!state.analyser.live_faces.holds_faces());
            assert!(exported == render(&mut renderer()), "frame {n}");
        }
    }

    /// New face windows show the frame the face was found in, and motion windows the current one.
    #[test]
    fn new_face_windows_cut_from_detection_frame() {
        let filled = |red| {
            vec![
                Argb::<u8> {
                    alpha: 255,
                    red,
                    green: 0,
                    blue: 0,
                };
                (W * H) as usize
            ]
        };
        let (current, found_in) = (filled(50), filled(200));
        let bounds = motion::NormRect {
            x: 0.25,
            y: 0.25,
            w: 0.5,
            h: 0.5,
        };
        let blob = |kind| motion::Blob {
            bounds,
            kind,
            ..motion::Blob::default()
        };
        let motion = Segmentation {
            blobs: vec![
                blob(motion::SegmentKind::Motion),
                blob(motion::SegmentKind::Face),
            ],
            ..Segmentation::default()
        };
        let size = Some((W, H));
        let tiles = frame_tiles(&motion, size, size, 0, (W, H), false, false);
        let _lock = gpu_test_lock();
        let (_, dev) = test_device();
        let mut pass = crate::swarm_pass::SwarmPass::new(dev.swarm.clone());
        let (current, found_in) = (
            View::from_pixels(&current, W, H),
            View::from_pixels(&found_in, W, H),
        );
        let placed = pass
            .cut_tiles(&tiles, Some(&current), Some(&found_in), false, H)
            .expect("the atlas has room");
        let reds = Vec::from_iter(placed.slots.iter().map(|slot| {
            let at = slot.tile_at().expect("a tile with pixels");
            pass.read_tile_texels(at, (1, 1))[0][1]
        }));
        assert_eq!(
            reds,
            [200, 50],
            "the face first, cut from the frame it was found in"
        );
    }

    /// As segcam 1.1 stacks one analysis, bottom to top: faces and parts, bodies, then motion. The
    /// labels keep each blob's number, and a reused face has its window already.
    #[test]
    fn one_analysis_stacks_as_in_segcam() {
        use motion::SegmentKind::{Body, EyeLeft, Face, Motion, Mouth};
        let pixels = vec![Argb::<u8>::default(); (W * H) as usize];
        let view = View::from_pixels(&pixels, W, H);
        let blob = |kind, reused_from| motion::Blob {
            bounds: crate::NormRect {
                x: 0.1,
                y: 0.1,
                w: 0.2,
                h: 0.2,
            },
            kind,
            reused_from,
            ..motion::Blob::default()
        };
        let motion = Segmentation {
            blobs: vec![
                blob(Motion, None),
                blob(Motion, None),
                blob(Face, None),
                blob(EyeLeft, None),
                blob(Mouth, None),
                blob(Body, None),
                blob(Face, Some((3, 0))),
            ],
            ..Segmentation::default()
        };
        let titles = |reused| {
            frame_tiles(
                &motion,
                Some((view.width, view.height)),
                None,
                4,
                (W, H),
                false,
                reused,
            )
            .iter()
            .map(|t| t.title.strip_prefix("LO.FI.SCI.FI ").unwrap().to_owned())
            .collect::<Vec<_>>()
        };
        let stack = [
            "face#4.3",
            "eye.L#4.4",
            "mouth#4.5",
            "body#4.6",
            "motion#4.1",
            "motion#4.2",
        ];
        assert_eq!(titles(false), stack);
        assert_eq!(
            titles(true)[4],
            "face#3.1",
            "a reused face stays with the faces"
        );
    }

    /// A render that may be exported doesn't draw without faces: it waits for the models.
    #[test]
    fn non_live_render_waits_for_face_models() {
        let _lock = lock_with_models();
        let frames = crossing();
        let mut state = IncrementalRenderer {
            simulate_models_loading: true,
            ..renderer()
        };
        assert!(face_detection_calls_in(&mut state, &mut Frames(&frames[..1]), 1, 0) > 0);
    }

    /// A slot context on the device the tests share, which a renderer drawing there opens its
    /// drawers from ([`renderer_in`]), and its context.
    fn test_device() -> (&'static gpu::SlotContext, Arc<gpu::GpuContext>) {
        let slot_context = gpu::test_slot_context();
        (slot_context, gpu::wait_for_context(slot_context))
    }

    /// [`test_device`] on a device of its own, for a test that makes the device report errors.
    fn unshared_device() -> (&'static gpu::SlotContext, Arc<gpu::GpuContext>) {
        let slot_context = gpu::unshared_slot_context();
        (slot_context, gpu::wait_for_context(slot_context))
    }

    /// A renderer that opens its drawers from `slot_context`.
    fn renderer_in(slot_context: &'static gpu::SlotContext) -> IncrementalRenderer {
        IncrementalRenderer {
            test_slot_context: Some(slot_context),
            ..renderer()
        }
    }

    /// An instance drawing every swarm render on `dev`, built from `slot_context`.
    fn on_device(
        slot_context: &'static gpu::SlotContext,
        dev: &Arc<gpu::GpuContext>,
    ) -> IncrementalRenderer {
        let mut on_gpu = renderer_in(slot_context);
        on_gpu.use_drawer(gpu::Drawer::new(dev.clone()).expect("a drawer on a working device"));
        on_gpu
    }

    fn drawn(state: &IncrementalRenderer) -> u64 {
        state.drawer().map_or(0, |d| d.drawn)
    }

    /// Whether `b` is as near `a`, the CPU's picture, as SPEC F8 holds an 8-bit
    /// swarm drawn on the GPU to: every channel within 6 levels, and of 10,000
    /// pixels at most 300 off at all and 30 off by over a level (at least 4 of
    /// each, for small canvases).
    fn within_gpu_bound(a: &[Argb<u8>], b: &[Argb<u8>]) -> bool {
        let apart = |(p, q): (&Argb<u8>, &Argb<u8>)| {
            let channels = [
                (p.alpha, q.alpha),
                (p.red, q.red),
                (p.green, q.green),
                (p.blue, q.blue),
            ];
            channels.iter().map(|&(x, y)| x.abs_diff(y)).max()
        };
        let levels: Vec<u8> = a.iter().zip(b).filter_map(apart).collect();
        let over = |level: u8| levels.iter().filter(|&&l| l > level).count();
        let cap = |in_10_000: usize| (levels.len() * in_10_000 / 10_000).max(4);
        over(6) == 0 && over(1) <= cap(30) && over(0) <= cap(300)
    }

    /// Tests for a device lost between renders, as when a driver resets, and for the slot's
    /// next device. The tests lose the device with `destroy()`. wgpu handles that
    /// differently from a real loss, so the tests show this code's states, not what a
    /// driver does.
    mod loss {
        use super::*;

        /// What a loss drops of faces found on the GPU.
        mod drops {
            use super::*;

            /// A small analysed frame copy on `context`'s device.
            fn copy_on(context: &gpu::GpuContext) -> Arc<crate::analysed_frame::FrameCopy> {
                let (device, queue) = (context.swarm.device(), context.swarm.queue());
                let copy = crate::face_inputs::tests::frame_copy(device, queue, &[0; 16], (2, 2));
                Arc::new(copy)
            }

            /// Leaves `state` holding faces found in a copy, as of frame `frame`.
            fn hold_faces_in_copy(
                state: &mut IncrementalRenderer,
                copy: Arc<crate::analysed_frame::FrameCopy>,
                frame: i64,
            ) {
                let pixels = [Argb::<u8>::default(); 4];
                let view = View::from_pixels(&pixels, 2, 2);
                let faces = &mut state.analyser.live_faces;
                faces.answer_in_copy(ALL_PARTS, vec![motion::Blob::default()], copy, true);
                faces.exchange(AnalysedImage::Pixels(&view), ALL_PARTS, 1, frame, 0);
            }

            /// A loss drops faces held in a copy on the lost device, so no later cut reads it.
            #[test]
            fn held_faces() {
                let _lock = gpu_test_lock();
                let context = gpu::test_context();
                let mut state = IncrementalRenderer::default();
                hold_faces_in_copy(&mut state, copy_on(&context), 0);
                assert!(state.analyser.live_faces.found_in_copy().is_some());
                state.device_lost();
                let held = state.analyser.live_faces.found_in_copy();
                assert!(held.is_none(), "a copy on the lost device is held");
            }

            /// A loss drops the answer of a detection made in a copy on the lost device.
            #[test]
            fn pending_answer() {
                let _lock = gpu_test_lock();
                let context = gpu::test_context();
                let mut state = IncrementalRenderer::default();
                let blobs = vec![motion::Blob::default()];
                let faces = &mut state.analyser.live_faces;
                faces.answer_in_copy(ALL_PARTS, blobs, copy_on(&context), true);
                state.device_lost();
                let waiting = state.analyser.live_faces.answer_waiting();
                assert!(!waiting, "an answer from the lost device waits");
            }

            /// A loss drops a replaced copy not yet back in the pool, since it is on the lost
            /// device.
            #[test]
            fn released_copy() {
                let _lock = gpu_test_lock();
                let context = gpu::test_context();
                let mut state = IncrementalRenderer::default();
                for frame in 0..2 {
                    hold_faces_in_copy(&mut state, copy_on(&context), frame);
                }
                state.device_lost();
                let released = state.analyser.live_faces.take_released_copies().next();
                assert!(
                    released.is_none(),
                    "a copy on the lost device waits for the pool"
                );
            }
        }

        /// The renders of `crossing()` across a loss after frame 6. They are frame 7 right
        /// after the loss, frame 8 on the next device, and the CPU's render of each.
        struct Loss {
            after_loss: Result<Vec<Argb<u8>>, RenderError>,
            before_reopen: Result<Vec<Argb<u8>>, RenderError>,
            on_next: Vec<Argb<u8>>,
            cpu: Vec<Argb<u8>>,
            state: IncrementalRenderer,
            first: Arc<gpu::GpuContext>,
            next: Arc<gpu::GpuContext>,
        }

        fn render_across_loss() -> Loss {
            let slot_context = gpu::unshared_slot_context();
            let first = gpu::wait_for_context(slot_context);
            let frames = crossing();
            let mut cpu = renderer();
            let mut state = IncrementalRenderer {
                test_slot_context: Some(slot_context),
                test_next_device_wait: Some(Duration::ZERO),
                ..Default::default()
            };
            for n in 0..7 {
                render(&mut cpu, &frames, n);
                render(&mut state, &frames, n);
            }
            assert!(drawn(&state) > 0, "drawing on the GPU before the loss");
            first.device.destroy();
            render(&mut cpu, &frames, 7);
            let after_loss = try_render(&mut state, &frames, 7);
            let before_reopen = try_render(&mut state, &frames, 7);
            let next = gpu::wait_for_context(slot_context);
            let on_next = render(&mut state, &frames, 8);
            Loss {
                after_loss,
                before_reopen,
                on_next,
                cpu: render(&mut cpu, &frames, 8),
                state,
                first,
                next,
            }
        }

        #[test]
        fn render_fails_with_device_lost() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            assert!(
                matches!(loss.after_loss, Err(RenderError::DeviceLost)),
                "{:?}",
                loss.after_loss.map(|_| "a picture")
            );
        }

        /// A render that lost its device while the face models failed on it, then the same
        /// render on the next device.
        #[test]
        fn loss_drops_failed_face_answer() {
            const N: usize = 8;
            let _lock = lock_with_models();
            let slot_context = gpu::unshared_slot_context();
            let first = gpu::wait_for_context(slot_context);
            let frames = crossing();
            let mut state = IncrementalRenderer {
                test_slot_context: Some(slot_context),
                test_next_device_wait: Some(Duration::ZERO),
                ..Default::default()
            };
            let mut source = Frames(&frames[..N]);
            face_detection_calls_in(&mut state, &mut source, N, N as i64 - 1);

            first.device.destroy();
            crate::faces::FAILED_FINDS.set(1);
            let clip = &frames[..=N];
            let s = with_faces(ALL_PARTS);
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            let lost = state.render_frame(&s, &mut Frames(clip), clip.len(), N as i64, view);
            assert_eq!(
                crate::faces::FAILED_FINDS.take(),
                0,
                "no face was looked for"
            );
            assert!(matches!(lost, Err(RenderError::DeviceLost)), "{lost:?}");

            drop(first);
            gpu::wait_for_context(slot_context);
            let calls = face_detection_calls_in(&mut state, &mut Frames(clip), N + 1, N as i64);
            assert_eq!(calls, 1, "the failed answer was kept");
        }

        #[test]
        fn lost_device_refuses_drawer() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            assert!(
                gpu::Drawer::new(loss.first.clone()).is_none(),
                "a drawer on it"
            );
        }

        /// Until the slot has the next device, renders fail rather than draw on
        /// the CPU.
        #[test]
        fn render_fails_while_reopening() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            assert!(
                matches!(loss.before_reopen, Err(RenderError::DeviceOpening)),
                "{:?}",
                loss.before_reopen.map(|_| "a picture")
            );
        }

        #[test]
        fn slot_replaces_lost_device() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            assert!(
                !Arc::ptr_eq(&loss.first, &loss.next),
                "the slot kept the lost device"
            );
        }

        #[test]
        fn report_names_next_device() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            let next = &loss.next.info;
            assert_eq!(
                loss.state.report().draw,
                Some(format!("GPU ({}, {})", next.name, next.backend))
            );
        }

        #[test]
        fn report_drops_old_fault() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            let fault = loss.state.report().gpu_fault;
            assert!(fault.is_none(), "the old fault still shows: {fault:?}");
        }

        /// When a reopen fails, the instance waits for the slot's retry, and renders fail.
        #[test]
        fn render_fails_after_failed_reopen() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use vfx_core::device::{DeviceSlot, NoDevice};
            let _lock = gpu_test_lock();
            static OPENS: AtomicUsize = AtomicUsize::new(0);
            let slot: &'static DeviceSlot =
                Box::leak(Box::new(DeviceSlot::new(|request| {
                    match OPENS.fetch_add(1, Ordering::SeqCst) {
                        0 => vfx_core::device::open(request),
                        _ => Err(NoDevice::NoAdapter(request.clone())),
                    }
                })));
            let slot_context = gpu::test_slot_context_on(slot);
            let first = gpu::wait_for_context(slot_context);
            let frames = crossing();
            let mut state = IncrementalRenderer {
                test_slot_context: Some(slot_context),
                test_next_device_wait: Some(Duration::ZERO),
                ..Default::default()
            };
            for n in 0..7 {
                render(&mut state, &frames, n);
            }
            first.device.destroy();
            drop(first);
            assert!(
                try_render(&mut state, &frames, 7).is_err(),
                "drew on a lost device"
            );
            assert!(slot.wait().is_err(), "the reopen opened a device");
            let after_failed_reopen = try_render(&mut state, &frames, 8);
            assert!(
                matches!(after_failed_reopen, Err(RenderError::DeviceOpening)),
                "{:?}",
                after_failed_reopen.map(|_| "a picture")
            );
        }

        /// Makes two instances that draw on a slot's device, each kept as the effect keeps it.
        fn two_instances() -> [gpu::ContextUser; 2] {
            let slot_context = gpu::unshared_slot_context();
            gpu::wait_for_context(slot_context);
            let frames = crossing();
            let instance = || {
                let renderer = IncrementalRenderer {
                    test_slot_context: Some(slot_context),
                    test_next_device_wait: Some(Duration::from_secs(30)),
                    ..Default::default()
                };
                slot_context.user_with(renderer, IncrementalRenderer::release_device, || {})
            };
            let instances = [instance(), instance()];
            for instance in &instances {
                let mut renderer = instance.lock();
                for n in 0..7 {
                    render(&mut renderer, &frames, n);
                }
                assert!(drawn(&renderer) > 0, "drawing on the GPU before the loss");
            }
            instances
        }

        /// Loses the device both instances draw on while neither renders. Returns whether
        /// everything on it was released within 10 s.
        fn lose_unrendered(slot_context: &'static gpu::SlotContext) -> bool {
            let context = gpu::wait_for_context(slot_context);
            let held = Arc::downgrade(&context);
            context.device.destroy();
            let _ = vfx_core::poll_device(&context.device, wgpu::PollType::wait_indefinitely());
            drop(context);
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while held.strong_count() > 0 && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            held.strong_count() == 0
        }

        /// Once the slot's loss thread has run, nothing keeps the lost device, even though
        /// no instance rendered.
        #[test]
        fn idle_instances_release_device() {
            let _lock = gpu_test_lock();
            let instances = two_instances();
            let slot_context = instances[0].lock().test_slot_context.unwrap();
            assert!(
                lose_unrendered(slot_context),
                "the lost device is still held"
            );
        }

        /// An instance idle through the loss draws its whole trail on the next device.
        #[test]
        fn idle_instance_recovers() {
            let _lock = gpu_test_lock();
            let [_busy, idle] = two_instances();
            let slot_context = idle.lock().test_slot_context.unwrap();
            assert!(
                lose_unrendered(slot_context),
                "the lost device is still held"
            );
            let frames = crossing();
            let mut on_next = idle.lock();
            let after = render(&mut on_next, &frames, 7);
            assert_eq!(drawn(&on_next), 1, "not drawn on the next device");
            let fresh = render(&mut renderer(), &frames, 7);
            assert!(
                within_gpu_bound(&fresh, &after),
                "the trail on the next device"
            );
        }

        /// Removes the D3D12 device ten times, with two instances on the hardware adapter and
        /// one of them idle. Each time the busy instance's render meets the removal, the slot
        /// must be back on the same adapter within 5 s, though the idle instance doesn't
        /// render. The busy instance must then draw there.
        #[test]
        #[cfg(windows)]
        #[ignore = "needs a hardware adapter"]
        fn removals_reopen_same_adapter() {
            let _lock = gpu_test_lock();
            let [busy, _idle] = two_instances();
            let slot_context = busy.lock().test_slot_context.unwrap();
            let adapter = gpu::wait_for_context(slot_context).info.name.clone();
            let frames = crossing();
            for removal in 0..10 {
                let context = gpu::wait_for_context(slot_context);
                let lost = Arc::downgrade(&context);
                let removed = std::time::Instant::now();
                vfx_host::remove_d3d12_device(&context.device).expect("a D3D12 device");
                drop(context);
                // wgpu reports a removal only when work meets it, which is the busy
                // instance's next draw.
                let met = try_render(&mut busy.lock(), &frames, 7);
                assert!(
                    met.is_err(),
                    "removal {removal}: drew on the removed device"
                );
                let next = loop {
                    match slot_context.try_wait() {
                        Ok(next) if lost.strong_count() == 0 => break next,
                        _ if removed.elapsed() < Duration::from_secs(60) => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        Err(why) => panic!("removal {removal}: no device in 60 s: {why}"),
                        Ok(_) => panic!("removal {removal}: the lost context held for 60 s"),
                    }
                };
                let back_in = removed.elapsed();
                eprintln!(
                    "removal {removal}: back on {} in {back_in:?}",
                    next.info.name
                );
                assert_eq!(
                    next.info.name, adapter,
                    "removal {removal}: another adapter"
                );
                assert!(
                    back_in < Duration::from_secs(5),
                    "removal {removal}: {back_in:?}"
                );
                drop(next);
                let mut renderer = busy.lock();
                let drawn_before = drawn(&renderer);
                render(&mut renderer, &frames, 7);
                assert!(
                    drawn(&renderer) > drawn_before,
                    "removal {removal}: no GPU draw"
                );
            }
        }

        /// A render that isn't live waits for the next device, so the one after a loss draws.
        #[test]
        fn editor_render_waits_for_device() {
            let _lock = gpu_test_lock();
            let slot_context = gpu::unshared_slot_context();
            let first = gpu::wait_for_context(slot_context);
            let frames = crossing();
            let mut state = IncrementalRenderer {
                test_slot_context: Some(slot_context),
                test_next_device_wait: Some(Duration::from_secs(30)),
                ..Default::default()
            };
            for n in 0..7 {
                render(&mut state, &frames, n);
            }
            first.device.destroy();
            drop(first);
            assert!(
                try_render(&mut state, &frames, 7).is_err(),
                "drew on a lost device"
            );
            let again = try_render(&mut state, &frames, 7);
            assert!(again.is_ok(), "{:?}", again.map(|_| "a picture"));
            assert_eq!(drawn(&state), 1, "not drawn on the next device");
        }

        /// The trail's records are in RAM, so the next device draws all of it.
        #[test]
        fn next_device_draws_whole_trail() {
            let _lock = gpu_test_lock();
            let loss = render_across_loss();
            assert!(
                within_gpu_bound(&loss.cpu, &loss.on_next),
                "the picture after the reopen"
            );
        }
    }

    /// Renders once on an instance whose slot fails every open, and returns the instance
    /// with the render's result.
    fn render_without_adapter() -> (IncrementalRenderer, Result<Vec<Argb<u8>>, RenderError>) {
        let slot: &'static vfx_core::device::DeviceSlot =
            Box::leak(Box::new(vfx_core::device::DeviceSlot::new(|_| {
                Err(vfx_core::device::NoDevice::NoAdapter(
                    vfx_core::device::DeviceRequest::default(),
                ))
            })));
        let mut failed = IncrementalRenderer {
            test_slot_context: Some(Box::leak(Box::new(gpu::slot_context(slot)))),
            ..Default::default()
        };
        assert!(slot.wait().is_err());
        let frames = crossing();
        let rendered = try_render(&mut failed, &frames, frames.len() - 1);
        (failed, rendered)
    }

    mod failed_open {
        use super::*;

        #[test]
        fn swarm_returns_device_opening() {
            let (_, rendered) = render_without_adapter();
            assert!(matches!(rendered, Err(RenderError::DeviceOpening)));
        }

        #[test]
        fn gpu_fault_names_missing_adapter() {
            let (failed, _) = render_without_adapter();
            let fault = failed.report().gpu_fault.unwrap_or_default();
            assert!(fault.contains("no GPU adapter"), "{fault:?}");
        }
    }

    /// A source whose [`FrameSource::with_frame`] is costly, and which holds frames in other bytes
    /// than it shows, as a host does: reversed rows, counting the frames it converts.
    struct ConvertingFrames<'a> {
        frames: &'a [Vec<Argb<u8>>],
        converted: Vec<usize>,
    }

    impl FrameSource for ConvertingFrames<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            self.converted.push(index);
            f(self
                .frames
                .get(index)
                .map(|p| Image::U8(View::from_pixels(p, W, H))));
        }

        fn with_frame_if_wanted(
            &mut self,
            index: usize,
            wanted: &mut dyn FnMut(&[&[u8]]) -> bool,
            f: &mut dyn FnMut(Option<Image<'_>>),
        ) {
            if let Some(pixels) = self.frames.get(index) {
                let mut rows = View::from_pixels(pixels, W, H).byte_rows();
                rows.reverse();
                if !wanted(&rows) {
                    return;
                }
            }
            self.with_frame(index, f);
        }
    }

    fn render_converting(
        state: &mut IncrementalRenderer,
        frames: &[Vec<Argb<u8>>],
        n: usize,
    ) -> (Vec<Argb<u8>>, Vec<usize>) {
        let (pixels, converted) = try_render_converting(state, frames, n);
        (
            pixels.unwrap_or_else(|e| panic!("frame {n}: {e}")),
            converted,
        )
    }

    /// Like [`render_converting`], but it returns the render's error.
    fn try_render_converting(
        state: &mut IncrementalRenderer,
        frames: &[Vec<Argb<u8>>],
        n: usize,
    ) -> (Result<Vec<Argb<u8>>, RenderError>, Vec<usize>) {
        let s = swarm_settings();
        let start = n.saturating_sub(crate::previous_frames_needed(&s) as usize);
        let clip = &frames[start..=n];
        let mut pixels = vec![Argb::default(); (W * H) as usize];
        let mut source = ConvertingFrames {
            frames: clip,
            converted: Vec::new(),
        };
        let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
        let rendered = state.render_frame(&s, &mut source, clip.len(), n as i64, out);
        let converted = source.converted.iter().map(|i| i + start).collect();
        (rendered.map(|()| pixels), converted)
    }

    /// [`ConvertingFrames`] under a fetch budget, recording the earlier
    /// frames it hands out.
    struct Budgeted<'a> {
        frames: ConvertingFrames<'a>,
        budget: usize,
        earlier: BTreeSet<usize>,
    }

    impl Budgeted<'_> {
        fn record_earlier(&mut self, index: usize) {
            if index + 1 != self.frames.frames.len() {
                self.earlier.insert(index);
            }
        }
    }

    impl FrameSource for Budgeted<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            self.record_earlier(index);
            self.frames.with_frame(index, f);
        }

        fn with_frame_if_wanted(
            &mut self,
            index: usize,
            wanted: &mut dyn FnMut(&[&[u8]]) -> bool,
            f: &mut dyn FnMut(Option<Image<'_>>),
        ) {
            self.record_earlier(index);
            self.frames.with_frame_if_wanted(index, wanted, f);
        }

        fn fetch_budget(&self) -> Option<usize> {
            Some(self.budget)
        }
    }

    struct BudgetedRender {
        pixels: Vec<Argb<u8>>,
        /// Indices of the earlier frames handed out.
        earlier: BTreeSet<usize>,
        /// Indices of the frames converted, the current one included.
        converted: Vec<usize>,
    }

    /// A render of frame `n` under `s` and a fetch budget of `budget`.
    fn render_budgeted(
        state: &mut IncrementalRenderer,
        s: &RenderSettings,
        frames: &[Vec<Argb<u8>>],
        n: usize,
        budget: usize,
    ) -> BudgetedRender {
        let start = n.saturating_sub(crate::previous_frames_needed(s) as usize);
        let clip = &frames[start..=n];
        let mut pixels = vec![Argb::default(); (W * H) as usize];
        let mut source = Budgeted {
            frames: ConvertingFrames {
                frames: clip,
                converted: Vec::new(),
            },
            budget,
            earlier: BTreeSet::new(),
        };
        let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
        state
            .render_frame(s, &mut source, clip.len(), n as i64, out)
            .unwrap();
        BudgetedRender {
            pixels,
            earlier: source.earlier,
            converted: source.frames.converted,
        }
    }

    /// The most renders it may take to read every earlier frame under `s` and
    /// a budget of `budget`.
    fn catch_up_renders(s: &RenderSettings, budget: usize) -> usize {
        (crate::previous_frames_needed(s) as usize).div_ceil(budget) + 1
    }

    fn invert_red(frames: &mut [Vec<Argb<u8>>]) {
        for pixels in frames {
            for p in pixels.iter_mut() {
                p.red = 255 - p.red;
            }
        }
    }

    /// Frames that never change, fixed or not as the host says.
    struct Steps<'a> {
        frames: &'a [Vec<Argb<u8>>],
        fixed: bool,
        budget: Option<usize>,
        exported: bool,
    }

    impl FrameSource for Steps<'_> {
        fn may_be_exported(&self) -> bool {
            self.exported
        }

        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            f(Some(Image::U8(View::from_pixels(
                &self.frames[index],
                W,
                H,
            ))))
        }

        fn fixed(&self) -> bool {
            self.fixed
        }

        fn fetch_budget(&self) -> Option<usize> {
            self.budget
        }
    }

    /// Of single steps through a clip, one of them not taken as a stream, then
    /// a step over a frame, the renders that differ from a fresh render.
    fn differing_renders_after_step_over(budget: Option<usize>) -> Vec<usize> {
        let s = RenderSettings {
            background_frames: 16,
            trail_frames: 12,
            ..swarm_settings()
        };
        let frames: Vec<_> = (0..60).map(|f| crossing()[f % 14].clone()).collect();
        let needed = crate::previous_frames_needed(&s) as usize;
        let render = |state: &mut IncrementalRenderer, n: usize, fixed: bool, budget| {
            let clip = &frames[n.saturating_sub(needed)..=n];
            let mut source = Steps {
                frames: clip,
                fixed,
                budget,
                exported: false,
            };
            let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
            state
                .render_frame(&s, &mut source, clip.len(), n as i64, out)
                .unwrap();
            pixels
        };
        let mut state = renderer();
        // Settled single steps, one of which the host doesn't take as a stream.
        render(&mut state, 0, false, budget);
        for n in 1..=40 {
            render(&mut state, n, n != 40, budget);
        }
        let mut differing = Vec::new();
        for n in [42, 43, 44, 45] {
            let got = render(&mut state, n, true, budget);
            if got != render(&mut renderer(), n, false, None) {
                differing.push(n);
            }
        }
        differing
    }

    /// An export past the memory limit whose renders come too far apart to be a stream, so each
    /// one checks earlier frames.
    mod slow_export {
        use super::*;

        const BUDGET: usize = 8;

        fn settings() -> RenderSettings {
            RenderSettings {
                background_frames: 2,
                trail_frames: 24,
                ..swarm_settings()
            }
        }

        /// A small square that moves on every frame, so each has a window of its own.
        fn moving_square(count: usize) -> Vec<Vec<Argb<u8>>> {
            let grey = |level| Argb {
                alpha: 255,
                red: level,
                green: level,
                blue: level,
            };
            let mut frames = vec![vec![grey(20); (W * H) as usize]; count];
            for (f, pixels) in frames.iter_mut().enumerate() {
                let (left, top) = (f * 5 % (W as usize - 12), f * 3 % (H as usize - 12));
                for row in pixels.chunks_mut(W as usize).skip(top).take(10) {
                    row[left..left + 10].fill(grey(230));
                }
            }
            frames
        }

        fn render_from(
            state: &mut IncrementalRenderer,
            frames: &[Vec<Argb<u8>>],
            n: usize,
            fixed: bool,
            budget: Option<usize>,
        ) -> Vec<Argb<u8>> {
            let s = settings();
            let needed = crate::previous_frames_needed(&s) as usize;
            let clip = &frames[n.saturating_sub(needed)..=n];
            let mut source = Steps {
                frames: clip,
                fixed,
                budget,
                exported: true,
            };
            render_source(state, &mut source, clip.len(), n)
        }

        fn render_source(
            state: &mut IncrementalRenderer,
            source: &mut dyn FrameSource,
            count: usize,
            n: usize,
        ) -> Vec<Argb<u8>> {
            let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
            state
                .render_frame(&settings(), source, count, n as i64, out)
                .unwrap();
            pixels
        }

        fn slow(
            state: &mut IncrementalRenderer,
            frames: &[Vec<Argb<u8>>],
            n: usize,
        ) -> Vec<Argb<u8>> {
            render_from(state, frames, n, false, Some(BUDGET))
        }

        fn fresh(frames: &[Vec<Argb<u8>>], n: usize) -> Vec<Argb<u8>> {
            render_from(&mut renderer(), frames, n, false, None)
        }

        /// The renders of `order` that differ from a fresh one.
        fn differing(order: impl IntoIterator<Item = usize>) -> Vec<usize> {
            let frames = moving_square(60);
            let mut state = renderer();
            order
                .into_iter()
                .filter(|&n| slow(&mut state, &frames, n) != fresh(&frames, n))
                .collect()
        }

        #[test]
        fn keeps_trail() {
            let _lock = gpu_test_lock();
            assert_eq!(differing(0..45), Vec::<usize>::new());
        }

        #[test]
        fn swapped_pairs_keep_trail() {
            let _lock = gpu_test_lock();
            let order = (0..30).chain([31, 30, 32, 34, 33, 35, 36]);
            assert_eq!(differing(order), Vec::<usize>::new());
        }

        /// From mid clip the trail fills up over the first renders.
        #[test]
        fn trail_fills_from_in_point() {
            let _lock = gpu_test_lock();
            let differing = differing(30..50);
            assert!(differing.iter().all(|&n| n < 36), "{differing:?}");
        }

        /// The slow run checks a few frames, and the stream after it reads others, where it finds the
        /// edit. Everything moving is gone, so any window is an old one.
        #[test]
        fn stream_render_drops_kept_windows() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            for n in 0..=40 {
                slow(&mut state, &frames, n);
            }
            let still = frames[0].clone();
            frames.fill(still);
            let streamed = render_from(&mut state, &frames, 41, true, Some(BUDGET));
            assert!(streamed == fresh(&frames, 41));
        }

        /// Frame 3 is no analysis's input, so forgetting it leaves the windows of frame 4.
        #[test]
        fn edit_keeps_windows_beside_skipped_frame() {
            let _lock = gpu_test_lock();
            let s = RenderSettings {
                analysis_step: AnalysisStep {
                    every: 2,
                    faces_every: 2,
                },
                ..settings()
            };
            let render = |state: &mut IncrementalRenderer, frames: &[Vec<Argb<u8>>], n: usize| {
                let mut source = Steps {
                    frames: &frames[..=n],
                    fixed: false,
                    budget: Some(BUDGET),
                    exported: true,
                };
                let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
                let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
                state
                    .render_frame(&s, &mut source, n + 1, n as i64, out)
                    .unwrap();
                pixels
            };
            let mut frames = moving_square(12);
            let mut state = renderer();
            for n in 0..=3 {
                render(&mut state, &frames, n);
            }
            frames.reverse();
            let edited = render(&mut state, &frames, 5);
            assert!(edited == render(&mut renderer(), &frames, 5));
        }

        /// The trail still fills up from the In point, and takes all reads, when everything moving
        /// goes.
        #[test]
        fn filling_trail_notices_edit() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            for n in 30..33 {
                slow(&mut state, &frames, n);
            }
            let still = frames[0].clone();
            frames.fill(still);
            assert!(slow(&mut state, &frames, 33) == fresh(&frames, 33));
        }

        /// Everything moving is gone after the edit, so any window is an old one.
        #[test]
        fn edit_drops_kept_windows() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            for n in 0..40 {
                slow(&mut state, &frames, n);
            }
            let still = frames[0].clone();
            frames.fill(still);
            assert!(slow(&mut state, &frames, 40) == fresh(&frames, 40));
        }

        /// An edit to one frame that the checks reach last. Its old window shows until then.
        #[test]
        fn edit_to_old_frame_shows_late() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            for n in 0..40 {
                slow(&mut state, &frames, n);
            }
            frames[25] = frames[0].clone();
            let matches: Vec<bool> = (40..50)
                .map(|n| slow(&mut state, &frames, n) == fresh(&frames, n))
                .collect();
            assert_eq!(matches.iter().position(|&same| same), Some(4));
            assert!(matches[4..].iter().all(|&same| same), "{matches:?}");
        }

        /// [`Steps`] that can't hand over the frame at one index.
        struct LosingSteps<'a>(Steps<'a>, usize);

        impl FrameSource for LosingSteps<'_> {
            fn may_be_exported(&self) -> bool {
                self.0.may_be_exported()
            }

            fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                match index == self.1 {
                    true => f(None),
                    false => self.0.with_frame(index, f),
                }
            }

            fn fixed(&self) -> bool {
                self.0.fixed()
            }

            fn fetch_budget(&self) -> Option<usize> {
                self.0.fetch_budget()
            }
        }

        /// The frame that a stream's render lacks comes back for the next try.
        #[test]
        fn frame_after_failed_read_has_windows() {
            let _lock = gpu_test_lock();
            let frames = moving_square(60);
            let mut state = renderer();
            for n in 0..10 {
                render_from(&mut state, &frames, n, n > 0, Some(60));
            }
            let steps = Steps {
                frames: &frames[..=10],
                fixed: true,
                budget: Some(60),
                exported: true,
            };
            render_source(&mut state, &mut LosingSteps(steps, 10), 11, 10);
            let retried = render_from(&mut state, &frames, 10, true, Some(60));
            assert!(retried == fresh(&frames, 10));
        }

        /// Renders 27 and 28, one of them, `loses`, without a frame it reads. After an edit to an
        /// old frame, render 29 has to start over, as a new instance does.
        fn assert_lost_frame_ends_run(loses: usize) {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            let needed = crate::previous_frames_needed(&settings()) as usize;
            for n in [27_usize, 28] {
                let clip = &frames[n.saturating_sub(needed)..=n];
                let steps = Steps {
                    frames: clip,
                    fixed: false,
                    budget: Some(BUDGET),
                    exported: true,
                };
                let lost = if n == loses {
                    clip.len() - 3
                } else {
                    usize::MAX
                };
                let mut source = LosingSteps(steps, lost);
                render_source(&mut state, &mut source, clip.len(), n);
            }
            frames[12] = frames[0].clone();
            let kept_nothing = slow(&mut renderer(), &frames, 29);
            assert!(slow(&mut state, &frames, 29) == kept_nothing);
        }

        #[test]
        fn lost_frame_starts_no_run() {
            assert_lost_frame_ends_run(27);
        }

        #[test]
        fn lost_frame_ends_run() {
            assert_lost_frame_ends_run(28);
        }

        /// Some renders come soon enough to be a stream, which checks nothing.
        #[test]
        fn stream_renders_keep_trail() {
            let _lock = gpu_test_lock();
            let frames = moving_square(60);
            let mut state = renderer();
            for n in 0..45 {
                let fixed = [3, 4].contains(&(n % 5));
                let pixels = render_from(&mut state, &frames, n, fixed, Some(BUDGET));
                assert!(pixels == fresh(&frames, n), "at {n}");
            }
        }

        /// The next export goes on where the last one ended, after an edit to a frame that its
        /// first checks don't reach.
        #[test]
        fn pause_ends_run() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut state = renderer();
            for n in 0..40 {
                slow(&mut state, &frames, n);
            }
            frames[25] = frames[0].clone();
            let (_, ended) = state.slow_run.last.as_mut().expect("a render succeeded");
            *ended -= SlowRun::MAX_GAP;
            let kept_nothing = slow(&mut renderer(), &frames, 40);
            assert!(slow(&mut state, &frames, 40) == kept_nothing);
        }

        /// After playback and a pause, the first renders show only what they read.
        #[test]
        fn starts_from_nothing_kept() {
            let _lock = gpu_test_lock();
            let mut frames = moving_square(60);
            let mut played = renderer();
            for n in 0..=30 {
                render_from(&mut played, &frames, n, n > 0, Some(BUDGET));
            }
            frames[15] = frames[0].clone();
            let mut new = renderer();
            for n in [31, 32] {
                let kept_nothing = slow(&mut new, &frames, n);
                assert!(slow(&mut played, &frames, n) == kept_nothing, "at {n}");
            }
        }
    }

    /// Overlay analyses its frame again after the edit, and cuts no tiles for it.
    #[test]
    fn overlay_analysis_drops_old_tiles() {
        let _lock = gpu_test_lock();
        let swarm = RenderSettings {
            background_frames: 2,
            ..swarm_settings()
        };
        let overlay = RenderSettings {
            mode: OutputMode::Overlay,
            ..swarm
        };
        let mut frames = crossing();
        let (last, budget) = (frames.len() - 1, frames.len());
        let mut state = renderer();
        render_budgeted(&mut state, &swarm, &frames, last, budget);
        render_budgeted(&mut state, &overlay, &frames, last, budget);
        // Nothing moves in the last frame now.
        let still = frames[last].clone();
        frames[last - 2..last].fill(still);
        render_budgeted(&mut state, &overlay, &frames, last, budget);
        let kept = render_budgeted(&mut state, &swarm, &frames, last, budget).pixels;
        let fresh = render_budgeted(&mut renderer(), &swarm, &frames, last, budget).pixels;
        assert!(kept == fresh);
    }

    /// The matte reads less of the clip than Swarm. A frame it doesn't read is edited, and the
    /// render after it, which trusts the check, shows windows made from that frame.
    #[test]
    fn matte_check_drops_unread_products() {
        let _lock = gpu_test_lock();
        let swarm = RenderSettings {
            background_frames: 1,
            ..swarm_settings()
        };
        let matte = RenderSettings {
            mode: OutputMode::Matte,
            ..swarm
        };
        let mut frames = crossing();
        let last = frames.len() - 1;
        let render = |state: &mut IncrementalRenderer,
                      s: &RenderSettings,
                      clip: &[Vec<Argb<u8>>],
                      fixed: bool| {
            let n = clip.len() - 1;
            let needed = crate::previous_frames_needed(s) as usize;
            let clip = &clip[n.saturating_sub(needed)..];
            let mut source = Steps {
                frames: clip,
                fixed,
                budget: Some(clip.len()),
                exported: true,
            };
            let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
            state
                .render_frame(s, &mut source, clip.len(), n as i64, out)
                .unwrap();
            pixels
        };
        let mut state = renderer();
        render(&mut state, &swarm, &frames[..last], false);
        // Nothing moves in frame `last - 2` now. The matte of `last - 1` reads that one, but not
        // its background.
        frames[last - 3] = frames[last - 2].clone();
        render(&mut state, &matte, &frames[..last], false);
        let trusting = render(&mut state, &swarm, &frames, true);
        assert!(trusting == render(&mut renderer(), &swarm, &frames, false));
    }

    /// Renders of a stream, after a settled pause, an edit to earlier frames
    /// and the stream's first render, until its frames match fresh renders and
    /// keep matching.
    fn stream_renders_after_edit(edit_every_frame: bool) -> usize {
        let s = RenderSettings {
            background_frames: 16,
            trail_frames: 12,
            ..swarm_settings()
        };
        let mut frames: Vec<_> = (0..80).map(|f| crossing()[f % 14].clone()).collect();
        let needed = crate::previous_frames_needed(&s) as usize;
        let render = |state: &mut IncrementalRenderer,
                      frames: &[Vec<Argb<u8>>],
                      n: usize,
                      fixed: bool,
                      budget: Option<usize>| {
            let clip = &frames[n.saturating_sub(needed)..=n];
            let mut source = Steps {
                frames: clip,
                fixed,
                budget,
                exported: false,
            };
            let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
            state
                .render_frame(&s, &mut source, clip.len(), n as i64, out)
                .unwrap();
            pixels
        };
        let mut state = renderer();
        for _ in 0..3 * catch_up_renders(&s, 4) {
            render(&mut state, &frames, 30, false, Some(4));
        }
        match edit_every_frame {
            true => invert_red(&mut frames[..30]),
            false => invert_red(&mut frames[22..=22]),
        }
        // Play starts with a render that isn't a stream, then streams.
        render(&mut state, &frames, 30, false, Some(4));
        let mut matched_from = None;
        for n in 31..70 {
            let got = render(&mut state, &frames, n, true, Some(4));
            let fresh = render(&mut renderer(), &frames, n, false, None);
            match (got == fresh, matched_from) {
                (true, None) => matched_from = Some(n - 30),
                (false, Some(_)) => matched_from = None,
                _ => {}
            }
        }
        matched_from.expect("the stream matches fresh renders by its end")
    }

    /// A validation error leaves the device usable: it is counted, not kept as a failure, so
    /// new instances still draw on it and a render that didn't cause it isn't charged with it.
    #[test]
    fn device_survives_error() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = unshared_device();
        let frames = crossing();
        dev.misuse();
        let _ = dev.device.poll(wgpu::PollType::Poll);
        assert_eq!(dev.error_count(), 1, "the error went unreported");
        assert!(dev.lost().is_none(), "an error lost the device");
        let mut on_gpu = on_device(slot_context, &dev);
        render(&mut on_gpu, &frames, 1);
        assert_eq!(drawn(&on_gpu), 1, "the render didn't draw on the GPU");
    }

    /// Frames whose read of frame `faulting` makes `dev` report a validation error, as a cut
    /// that failed on the device would.
    struct FaultingFrames<'a> {
        frames: &'a [Vec<Argb<u8>>],
        dev: &'a gpu::GpuContext,
        faulting: usize,
    }

    impl FrameSource for FaultingFrames<'_> {
        fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
            if index == self.faulting {
                self.dev.misuse();
                let _ = self.dev.device.poll(wgpu::PollType::Poll);
            }
            f(self
                .frames
                .get(index)
                .map(|p| Image::U8(View::from_pixels(p, W, H))));
        }
    }

    /// Renders frame `n` of `frames`, the first `n + 1` of them, with a fault while frame
    /// `n` is read.
    fn render_faulting(
        state: &mut IncrementalRenderer,
        dev: &gpu::GpuContext,
        frames: &[Vec<Argb<u8>>],
        n: usize,
    ) -> Result<(), RenderError> {
        let s = swarm_settings();
        let mut source = FaultingFrames {
            frames: &frames[..=n],
            dev,
            faulting: n,
        };
        let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
        let view = &mut ViewMut::from_pixels(&mut out, W, H);
        state.render_frame(&s, &mut source, n + 1, n as i64, view)
    }

    /// A render without windows fails on a fault in its cut.
    #[test]
    fn faulted_cut_fails_render() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = unshared_device();
        let frames = crossing();
        let mut state = on_device(slot_context, &dev);
        assert!(render_faulting(&mut state, &dev, &frames, 0).is_err());
        assert!(!state.atlas.cut.contains(&0), "the faulted frame stays cut");
    }

    /// A new drawer cuts a frame that the old drawer's full atlas left out.
    #[test]
    fn new_drawer_cuts_evicted_frame() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut state = on_device(slot_context, &dev);
        for n in 0..7 {
            render(&mut state, &frames, n);
        }
        // As a full atlas leaves it: frames before 8 are left out.
        state.atlas.evicted_before = Some(8);
        state.use_drawer(gpu::Drawer::new(dev.clone()).expect("a drawer on a working device"));
        render(&mut state, &frames, 7);
        assert!(state.atlas.frames.contains_key(&7), "frame 7 has no tiles");
    }

    /// The next render recuts a frame whose cut faulted.
    #[test]
    fn faulted_cut_recuts_frame() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = unshared_device();
        let frames = crossing();
        let mut state = on_device(slot_context, &dev);
        for n in 0..7 {
            render(&mut state, &frames, n);
        }
        assert!(render_faulting(&mut state, &dev, &frames, 7).is_err());
        assert!(!state.atlas.cut.contains(&7), "the faulted frame stays cut");
        render(&mut state, &frames, 7);
        assert!(state.atlas.frames.contains_key(&7), "frame 7 has no tiles");
    }

    /// A texture the GPU refuses fails one render, and the renders after it make it again.
    mod refused_texture {
        use super::*;

        /// Renders frame `n` of [`crossing`] with settings `s`.
        fn try_render(
            state: &mut IncrementalRenderer,
            s: &RenderSettings,
            n: usize,
        ) -> Result<Vec<Argb<u8>>, RenderError> {
            let frames = crossing();
            let mut out = vec![Argb::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state.render_frame(s, &mut Frames(&frames[..=n]), n + 1, n as i64, view)?;
            Ok(out)
        }

        /// Refuses each of `labels` in turn in frame 7, and compares the frames after it with a
        /// renderer the GPU refused nothing.
        fn recovers(s: &RenderSettings, labels: &[&'static str]) {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = unshared_device();
            for label in labels {
                let mut state = on_device(slot_context, &dev);
                let mut other = on_device(slot_context, &dev);
                for n in 0..7 {
                    try_render(&mut state, s, n).expect("a render");
                }
                state.drawer.as_mut().unwrap().refuse_texture(label);
                let refused = try_render(&mut state, s, 7);
                assert!(refused.is_err(), "{label} wasn't made");
                for n in 7..14 {
                    let expected = try_render(&mut other, s, n).expect("a render");
                    let drawn = try_render(&mut state, s, n);
                    let drawn = drawn.unwrap_or_else(|e| panic!("{label}, frame {n}: {e}"));
                    assert!(drawn == expected, "{label}, frame {n} differs");
                }
            }
        }

        #[test]
        fn swarm_recovers() {
            let s = RenderSettings {
                swarm_background: SwarmBackground::Source,
                ..swarm_settings()
            };
            recovers(
                &s,
                &[
                    "segcam swarm pass composed",
                    "segcam swarm pass depth_buffer",
                    "segcam swarm pass packed",
                    "segcam swarm pass frame",
                    "segcam tile cut frame",
                ],
            );
        }

        #[test]
        fn matte_recovers() {
            let s = RenderSettings {
                mode: OutputMode::Matte,
                ..swarm_settings()
            };
            recovers(&s, &["segcam motion mask", "segcam motion mask samples"]);
        }

        #[test]
        fn first_atlas_recovers() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = unshared_device();
            let mut state = on_device(slot_context, &dev);
            state.drawer.as_mut().unwrap().refuse_atlas();
            let s = swarm_settings();
            assert!(try_render(&mut state, &s, 7).is_err(), "nothing used it");
            for n in 7..14 {
                try_render(&mut state, &s, n).unwrap_or_else(|e| panic!("frame {n}: {e}"));
            }
        }

        /// A live render copies a frame it analyses for its tiles, and a frame between analyses
        /// for the backdrop. Either copy is refused.
        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn frame_copy_recovers() {
            let _lock = gpu_test_lock();
            let mut renders = texture_faces::TextureRenders::new((W, H));
            let s = RenderSettings {
                swarm_background: SwarmBackground::Source,
                analysis_step: AnalysisStep {
                    every: 2,
                    ..AnalysisStep::EVERY_FRAME
                },
                ..swarm_settings()
            };
            let frames = crossing();
            for refused in [1, 2] {
                let mut state = IncrementalRenderer::default();
                renders.restart();
                for (n, frame) in frames.iter().enumerate() {
                    if n == refused {
                        let analysed = state.analysed_frames.as_mut().expect("a texture render");
                        analysed.drop_textures();
                        analysed.refuse_next_copy();
                    }
                    let rendered = renders.try_render(&mut state, &s, Some(frame));
                    assert_eq!(rendered.is_err(), n == refused, "frame {n}: {rendered:?}");
                }
            }
        }

        /// A clip that stops after a failed render still gives its atlas to another one.
        #[test]
        fn failed_render_ends() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = unshared_device();
            let mut state = on_device(slot_context, &dev);
            let frames = crossing();
            render(&mut state, &frames, 6);
            assert!(render_faulting(&mut state, &dev, &frames, 7).is_err());
            let drawer = state.drawer.as_ref().unwrap();
            assert!(!drawer.rendering(), "the render never ended");
        }
    }

    /// Renders `crossing()` on the GPU while frame 7's readback times out. Returns frame 7's
    /// result and the GPU draws of the frames after it.
    fn render_across_timeout() -> (Result<Vec<Argb<u8>>, RenderError>, Vec<bool>, bool) {
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut on_gpu = on_device(slot_context, &dev);
        for n in 0..7 {
            render(&mut on_gpu, &frames, n);
        }
        on_gpu
            .drawer
            .as_mut()
            .expect("on the GPU")
            .time_out_next_readback();
        let timed_out = try_render(&mut on_gpu, &frames, 7);
        let after: Vec<bool> = (8..frames.len())
            .map(|n| {
                let before = drawn(&on_gpu);
                render(&mut on_gpu, &frames, n);
                drawn(&on_gpu) > before
            })
            .collect();
        (timed_out, after, dev.lost().is_none())
    }

    #[test]
    fn timeout_fails_render() {
        let _lock = gpu_test_lock();
        let (timed_out, _, _) = render_across_timeout();
        assert!(
            matches!(timed_out, Err(RenderError::Timeout)),
            "{:?}",
            timed_out.map(|_| "a picture")
        );
    }

    /// After a timeout the device stays, so the renders after it draw on the GPU.
    #[test]
    fn timeout_keeps_device() {
        let _lock = gpu_test_lock();
        let (_, after, alive) = render_across_timeout();
        assert!(alive, "the device was lost");
        assert!(
            after.iter().all(|&on_gpu| on_gpu),
            "left the GPU: {after:?}"
        );
    }

    /// A host holding only the current frame: tiles the pile stopped drawing keep no pixels.
    #[test]
    fn undrawn_tiles_release_pixels() {
        let frames = crossing();
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            background_frames: 4,
            trail_frames: 12,
            max_tiles: 2,
            ..RenderSettings::default()
        };
        let mut state = renderer();
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let before = crate::previous_frames_needed(&s) as usize;
        let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
        for (n, frame) in frames.iter().enumerate() {
            history.push_slot(before, 0).copy_from_slice(frame);
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            let count = history.len();
            state
                .render_frame(&s, &mut history, count, n as i64, view)
                .unwrap();
        }
        // The current frame's are dropped by the next render.
        let last = frames.len() as i64 - 1;
        let tiles: Vec<&Tile> = state
            .kept
            .range(..last)
            .filter_map(|(_, kept)| kept.record.tiles.as_ref())
            .flat_map(|cut| &cut.tiles)
            .collect();
        let with_pixels = tiles.iter().filter(|t| t.crop.is_some()).count();
        assert!(tiles.len() > 2, "the clip spawned too few tiles");
        assert!(with_pixels <= 2, "{with_pixels} tiles keep their pixels");
    }

    /// A clip loop must not cost the atlas it grew or the drawer's buffers.
    #[test]
    fn clear_history_keeps_drawer_and_frees_atlas() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut drawer = gpu::Drawer::new(dev.clone()).expect("a drawer on a working device");
        drawer.limit_tile_atlas(64, 64);
        let initial_texels = drawer.atlas_texels().0;
        let mut on_gpu = renderer_in(slot_context);
        on_gpu.use_drawer(drawer);
        for n in 0..frames.len() {
            render(&mut on_gpu, &frames, n);
        }
        let drawer = on_gpu.drawer().expect("a drawer");
        let (drawer_address, grown_texels) =
            (drawer as *const gpu::Drawer, drawer.atlas_texels().0);
        assert!(grown_texels > initial_texels, "the atlas never grew");

        on_gpu.clear_history();
        let drawer = on_gpu.drawer().expect("a drawer");
        assert_eq!(drawer as *const gpu::Drawer, drawer_address);
        assert_eq!(drawer.atlas_texels(), (grown_texels, grown_texels));

        let drawn_before = drawn(&on_gpu);
        let mut cpu = renderer();
        for n in 0..frames.len() {
            let (a, b) = (
                render(&mut cpu, &frames, n),
                render(&mut on_gpu, &frames, n),
            );
            assert!(within_gpu_bound(&a, &b), "frame {n} is off the CPU's");
        }
        assert_eq!(drawn(&on_gpu), drawn_before + frames.len() as u64);
        assert_eq!(
            on_gpu.drawer().expect("a drawer").atlas_texels().0,
            grown_texels
        );
    }

    /// A live render out of atlas keeps drawing on the GPU, with fewer windows.
    #[test]
    fn live_full_atlas_drops_oldest_windows_on_gpu() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut drawer = gpu::Drawer::new(dev.clone()).expect("a drawer on a working device");
        // Room for a few frames' tiles, and no more.
        drawer.limit_tile_atlas(64, 2);
        let mut state = renderer_in(slot_context);
        state.use_drawer(drawer);
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            background_frames: 4,
            trail_frames: 8,
            max_tiles: 20,
            ..RenderSettings::default()
        };
        let needed = crate::previous_frames_needed(&s) as usize;
        let mut history = vfx_core::cpu::History::<u8>::default();
        history.resize(W, H);
        let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
        for (n, frame) in frames.iter().enumerate() {
            history.push_slot(needed, 1).copy_from_slice(frame);
            let count = history.len();
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut history, count, n as i64, view)
                .unwrap();
        }
        assert!(
            state.atlas.evicted_before.is_some(),
            "the atlas never filled"
        );
        assert_eq!(drawn(&state), frames.len() as u64, "a render left the GPU");
        assert!(state.report().atlas_full);
        assert!(
            out.iter().any(|p| p.alpha == 255),
            "the newest windows are gone"
        );
    }

    /// A render that may be exported gives up its oldest windows for room too, and every
    /// frame still draws on the GPU.
    #[test]
    fn full_atlas_export_draws_every_frame() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut drawer = gpu::Drawer::new(dev.clone()).expect("a drawer on a working device");
        drawer.limit_tile_atlas(64, 2);
        let mut state = renderer_in(slot_context);
        state.use_drawer(drawer);
        let mut filled = false;
        for n in 0..frames.len() {
            render(&mut state, &frames, n);
            filled |= state.report().atlas_full;
        }
        assert!(filled, "the atlas never filled");
        assert_eq!(drawn(&state), frames.len() as u64, "a render left the GPU");
        assert!(dev.lost().is_none(), "the device was lost");
    }

    /// A held picture whose tiles wait for an atlas that grows between renders, as a browser's
    /// does.
    mod growing_atlas {
        use super::*;

        const WINDOW: [i32; 4] = [40, 30, 40, 30];

        #[test]
        fn held_pixels_stay_incomplete() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let mut state = on_device(slot_context, &dev);
            let frames = [bright(&[WINDOW])];
            let render = |state: &mut IncrementalRenderer| {
                let mut source = OnlyNewestFrame {
                    frames: &frames,
                    reads: 0,
                };
                let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
                let view = &mut ViewMut::from_pixels(&mut out, W, H);
                (state.render_frame(&bright_windows(), &mut source, 1, 0, view)).unwrap();
            };
            state.drawer.as_mut().unwrap().start_atlas_growth();
            render(&mut state);
            assert!(state.atlas.frames.is_empty(), "the full atlas took a tile");
            assert!(state.report().incomplete, "the picture settled");
            state.drawer.as_mut().unwrap().finish_atlas_growth();
            render(&mut state);
            assert!(state.atlas.frames.contains_key(&0), "the window is missing");
            assert!(!state.report().incomplete, "the picture never settles");
        }

        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn held_texture_stays_incomplete() {
            let _lock = gpu_test_lock();
            let mut renders = texture_faces::TextureRenders::new((W, H));
            let mut state = IncrementalRenderer::default();
            let s = bright_windows();
            let deadline = Instant::now() + Duration::from_secs(20);
            renders.render(&mut state, &s, Some(&bright(&[])));
            state.drawer.as_mut().unwrap().start_atlas_growth();
            renders.render(&mut state, &s, Some(&bright(&[WINDOW])));
            let analysed = |state: &IncrementalRenderer| {
                (state.kept.get(&1)).is_some_and(|kept| kept.record.tiles.is_some())
            };
            while !analysed(&state) {
                assert!(Instant::now() < deadline, "frame 1 was never analysed");
                renders.render(&mut state, &s, None);
            }
            assert!(state.report().incomplete, "the picture settled");
            state.drawer.as_mut().unwrap().finish_atlas_growth();
            while state.report().incomplete {
                assert!(Instant::now() < deadline, "the picture never settles");
                renders.render(&mut state, &s, None);
            }
            assert!(state.atlas.frames.contains_key(&1), "the window is missing");
        }
    }

    /// Frames whose tiles are all buried give up their atlas room first.
    mod hidden_frames {
        use super::*;

        /// Two tiles at most, so older frames go hidden while they are still in the trail.
        fn two_tiles() -> RenderSettings {
            RenderSettings {
                max_tiles: 2,
                ..swarm_settings()
            }
        }

        /// An instance on `dev` whose tile atlas stops at `layers` layers of 64 x 64.
        fn small_atlas(
            slot_context: &'static gpu::SlotContext,
            dev: &Arc<gpu::GpuContext>,
            layers: u32,
        ) -> IncrementalRenderer {
            let mut drawer = gpu::Drawer::new(dev.clone()).unwrap();
            drawer.limit_tile_atlas(64, layers);
            let mut state = renderer_in(slot_context);
            state.use_drawer(drawer);
            state
        }

        /// Steps back inside the trail after hidden frames gave their room up, far enough that
        /// frames buried by the later ones show again.
        #[test]
        fn step_back_redraws_freed_frames() {
            assert_draws_like_roomy_atlas((0..=13).chain([12, 11, 10]));
        }

        /// Seeks back inside the trail, where the frames after the seek hold the room.
        #[test]
        fn seek_back_frees_later_frames() {
            assert_draws_like_roomy_atlas((0..=13).chain([6, 7]));
        }

        /// Renders the frames of `order` with an atlas that must free hidden frames and with a
        /// roomy one, and asserts the pictures match and no visible frame lost its room.
        fn assert_draws_like_roomy_atlas(order: impl Iterator<Item = usize>) {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let frames = crossing();
            let s = two_tiles();
            let mut small = small_atlas(slot_context, &dev, 2);
            let mut roomy = renderer();
            let mut freed_any = false;
            for f in order {
                let a = render_budgeted(&mut small, &s, &frames, f, 2).pixels;
                let b = render_budgeted(&mut roomy, &s, &frames, f, 2).pixels;
                assert!(
                    within_gpu_bound(&a, &b),
                    "frame {f} is off the roomy atlas's"
                );
                freed_any |= !small.atlas.freed.is_empty();
            }
            assert!(freed_any, "no hidden frame gave its room up");
            assert_eq!(
                small.atlas.evicted_before, None,
                "a visible frame lost its room"
            );
        }

        /// Frames 0 to 9 with a square of 60, then 10 to 13 with one of 12.
        fn shrinking() -> Vec<Vec<Argb<u8>>> {
            let square = |n: i32| if n < 10 { 60 } else { 12 };
            let rect = |n: i32| [6 + n * 7, 4 + n % 2 * 20, square(n), square(n)];
            (0..14).map(|n| bright(&[rect(n)])).collect()
        }

        /// A small atlas is full at the end of the clip. Earlier in it the pile fits.
        #[test]
        fn seek_back_after_eviction_draws_windows() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let (frames, s) = (crossing(), swarm_settings());
            let mut small = small_atlas(slot_context, &dev, 2);
            render_budgeted(&mut small, &s, &frames, 13, frames.len());
            assert!(small.report().atlas_full, "the atlas isn't too small");
            let n = 2;
            let drawn = render_budgeted(&mut small, &s, &frames, n, frames.len()).pixels;
            let expected = render_budgeted(&mut renderer(), &s, &frames, n, frames.len()).pixels;
            assert!(within_gpu_bound(&drawn, &expected), "windows are missing");
            assert!(!small.report().atlas_full);
        }

        /// Playback that dropped a frame ran out of room. The paused frame after it, and an
        /// export, draw the windows it left out.
        #[test]
        fn exact_render_restores_evicted_windows() {
            let _lock = gpu_test_lock();
            let (slot_context, _) = test_device();
            let frames = crossing();
            let (s, n) = (swarm_settings(), frames.len() - 1);
            let mut state = renderer_in(slot_context);
            let expected = render_budgeted(&mut state, &s, &frames, n, frames.len()).pixels;
            state.source_is_live = true;
            state.atlas.evicted_before = Some(n as i64);
            state.atlas.evicted = (state.atlas.frames)
                .extract_if(..n as i64, |_, _| true)
                .map(|(f, _)| f)
                .collect();
            let drawn = render_budgeted(&mut state, &s, &frames, n, frames.len()).pixels;
            assert!(within_gpu_bound(&drawn, &expected), "windows are missing");
        }

        /// The large windows evicted in the cold render aren't among those it draws, but a step
        /// back shows them.
        #[test]
        fn step_back_draws_evicted_windows() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let frames = shrinking();
            let s = RenderSettings {
                max_tiles: 3,
                ..swarm_settings()
            };
            let mut small = small_atlas(slot_context, &dev, 4);
            for n in [13, 11, 10, 9] {
                let drawn = render_budgeted(&mut small, &s, &frames, n, frames.len()).pixels;
                if small.report().atlas_full {
                    continue;
                }
                let expected =
                    render_budgeted(&mut renderer(), &s, &frames, n, frames.len()).pixels;
                assert!(
                    within_gpu_bound(&drawn, &expected),
                    "frame {n} lost windows"
                );
            }
        }

        /// The GPU refused a growth before, and has the room by the time the windows need it.
        #[test]
        fn exact_render_forgets_refused_growth() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let (frames, s) = (crossing(), swarm_settings());
            let mut kept = small_atlas(slot_context, &dev, 64);
            render_budgeted(&mut kept, &s, &frames, 1, frames.len());
            kept.drawer
                .as_mut()
                .expect("a drawer")
                .refuse_atlas_growth();
            let drawn = render_budgeted(&mut kept, &s, &frames, 13, frames.len()).pixels;
            let expected = render_budgeted(&mut renderer(), &s, &frames, 13, frames.len()).pixels;
            assert!(within_gpu_bound(&drawn, &expected), "windows are missing");
            assert!(!kept.report().atlas_full);
        }

        /// The frames of a host that renders many at once.
        struct BesideOthers<'a>(&'a [Vec<Argb<u8>>]);

        impl FrameSource for BesideOthers<'_> {
            fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                let pixels = self.0.get(index);
                f(pixels.map(|p| Image::U8(View::from_pixels(p, W, H))));
            }

            fn many_at_once(&self) -> bool {
                true
            }
        }

        /// A cold render frees the frames that newer ones push out of the pile. A step back shows
        /// them again.
        #[test]
        fn cold_render_frees_buried_frames() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let (frames, s) = (crossing(), two_tiles());
            let render = |state: &mut IncrementalRenderer, n: usize| {
                let mut pixels = vec![Argb::default(); (W * H) as usize];
                let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
                let mut source = BesideOthers(&frames[..=n]);
                (state.render_frame(&s, &mut source, n + 1, n as i64, out)).unwrap();
                pixels
            };
            let mut state = small_atlas(slot_context, &dev, 64);
            render(&mut state, 13);
            let held = state.atlas.frames.len();
            assert!(held <= 2, "{held} frames hold tiles, 2 windows show");
            assert!(state.atlas.freed.len() > 2);
            for n in [12, 10] {
                let fresh = render(&mut renderer(), n);
                assert!(
                    within_gpu_bound(&render(&mut state, n), &fresh),
                    "frame {n}"
                );
            }
        }

        /// More renders at once than the card holds tiles for.
        #[test]
        fn concurrent_exact_renders_keep_windows() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let (frames, s) = (crossing(), swarm_settings());
            let expected = render_budgeted(&mut renderer(), &s, &frames, 13, frames.len()).pixels;
            let budget = dev.swarm.tile_budget();
            budget.gate().set_limit(budget.held() + 12 * 64 * 64 * 4);
            std::thread::scope(|scope| {
                for _ in 0..6 {
                    scope.spawn(|| {
                        let mut state = small_atlas(slot_context, &dev, 64);
                        let mut drawn = vec![Argb::default(); (W * H) as usize];
                        let out = &mut ViewMut::from_pixels(&mut drawn, W, H);
                        let start = 13 - crate::previous_frames_needed(&s) as usize;
                        let mut source = BesideOthers(&frames[start..]);
                        (state.render_frame(&s, &mut source, 14 - start, 13, out)).unwrap();
                        assert!(within_gpu_bound(&drawn, &expected));
                        assert!(!state.report().atlas_full);
                    });
                }
            });
        }

        /// A cold render cuts the whole trail before it draws. With a small atlas it matches a
        /// roomy atlas's render or reports the atlas full.
        #[test]
        fn cold_render_matches_roomy_or_reports_full() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let frames = crossing();
            let s = swarm_settings();
            let n = frames.len() - 1;
            let expected = render_budgeted(&mut renderer(), &s, &frames, n, frames.len()).pixels;
            let mut matched = Vec::new();
            for layers in 1..=8 {
                let mut small = small_atlas(slot_context, &dev, layers);
                let drawn = render_budgeted(&mut small, &s, &frames, n, frames.len()).pixels;
                let matches = within_gpu_bound(&drawn, &expected);
                let full = small.report().atlas_full;
                assert!(
                    matches || full,
                    "{layers} layers differ from the roomy atlas render, unreported"
                );
                if matches && !full {
                    matched.push(layers);
                }
            }
            assert!(!matched.is_empty(), "every atlas size reported full");
        }

        /// Renders every frame of the clip as a live source hands it over, once on `state`
        /// and once on a roomy atlas, and calls `check` with each frame's two pictures.
        fn render_live(
            state: &mut IncrementalRenderer,
            mut check: impl FnMut(&IncrementalRenderer, usize, &[Argb<u8>], &[Argb<u8>]),
        ) {
            let frames = crossing();
            let s = two_tiles();
            let mut roomy = renderer();
            let needed = crate::previous_frames_needed(&s) as usize;
            let mut history = vfx_core::cpu::History::<u8>::default();
            history.resize(W, H);
            let mut drawn = vec![Argb::<u8>::default(); (W * H) as usize];
            let mut expected = drawn.clone();
            for (n, frame) in frames.iter().enumerate() {
                history.push_slot(needed, 1).copy_from_slice(frame);
                let count = history.len();
                for (renderer, out) in [(&mut *state, &mut drawn), (&mut roomy, &mut expected)] {
                    let view = &mut ViewMut::from_pixels(out, W, H);
                    renderer
                        .render_frame(&s, &mut history, count, n as i64, view)
                        .unwrap();
                }
                check(state, n, &drawn, &expected);
            }
        }

        /// A live render at the atlas's limit gives up hidden frames' room.
        #[test]
        fn live_render_frees_hidden_frames() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let mut state = small_atlas(slot_context, &dev, 2);
            let mut freed_any = false;
            render_live(&mut state, |state, _, _, _| {
                freed_any |= !state.atlas.freed.is_empty();
            });
            assert!(freed_any, "no hidden frame gave its room up");
        }

        /// A live render at the atlas's limit draws what a roomy atlas draws.
        #[test]
        fn live_render_matches_roomy_atlas() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let mut state = small_atlas(slot_context, &dev, 2);
            render_live(&mut state, |_, n, drawn, expected| {
                assert!(
                    within_gpu_bound(drawn, expected),
                    "frame {n} differs from the roomy atlas render"
                );
            });
        }

        /// Two live instances on one device share its budget: hidden frames give room up, and
        /// the visible windows of both stay.
        #[test]
        fn live_instances_share_budget() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let mut second = small_atlas(slot_context, &dev, 64);
            let mut first = small_atlas(slot_context, &dev, 64);
            let budget = dev.swarm.tile_budget();
            let limit = budget.held() + 4 * 64 * 64 * 4;
            budget.set_limit(limit);
            let mut freed_any = false;
            for state in [&mut first, &mut second] {
                render_live(state, |state, n, drawn, expected| {
                    assert!(within_gpu_bound(drawn, expected), "frame {n} lost windows");
                    assert!(budget.held() <= limit, "{} of {limit} held", budget.held());
                    assert_eq!(state.atlas.evicted_before, None);
                    freed_any |= !state.atlas.freed.is_empty();
                });
            }
            assert!(
                freed_any,
                "the budget never made a hidden frame give its room up"
            );
        }

        /// A clip nobody plays any more holds the whole budget. Another clip in an editor still
        /// gets its windows, as an export of both needs.
        #[test]
        fn exact_render_ignores_idle_instance() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let frames = crossing();
            let (s, n) = (swarm_settings(), frames.len() - 1);
            let mut idle = small_atlas(slot_context, &dev, 64);
            let expected = render_budgeted(&mut idle, &s, &frames, n, frames.len()).pixels;
            let mut edited = small_atlas(slot_context, &dev, 64);
            let budget = dev.swarm.tile_budget();
            budget.set_limit(budget.held());
            let drawn = render_budgeted(&mut edited, &s, &frames, n, frames.len()).pixels;
            assert!(within_gpu_bound(&drawn, &expected), "windows are missing");
            assert!(!edited.report().atlas_full);
        }

        /// An exact render that needs room empties an idle instance's atlas, whose next render
        /// reads its frames again.
        #[test]
        fn emptied_idle_instance_redraws_trail() {
            let _lock = gpu_test_lock();
            let (slot_context, dev) = test_device();
            let frames = crossing();
            let (s, n) = (swarm_settings(), frames.len() - 1);
            let mut idle = small_atlas(slot_context, &dev, 64);
            let expected = render_budgeted(&mut idle, &s, &frames, n, frames.len()).pixels;
            let drawer = idle.drawer.as_mut().expect("a drawer");
            // Playback that dropped a frame was the clip's last render.
            let _ = drawer.begin_render(true);
            drawer.make_idle();
            let mut edited = small_atlas(slot_context, &dev, 64);
            let budget = dev.swarm.tile_budget();
            let limit = budget.held();
            budget.set_limit(limit);
            for state in [&mut edited, &mut idle] {
                let drawn = render_budgeted(state, &s, &frames, n, frames.len()).pixels;
                assert!(within_gpu_bound(&drawn, &expected), "windows are missing");
                state.drawer.as_mut().expect("a drawer").make_idle();
                assert!(budget.held() <= limit, "{} of {limit} held", budget.held());
            }
        }

        /// Two clips take turns under a budget for one. The first starts its trail over when it
        /// comes back, as a new instance would.
        #[test]
        #[ignore = "needs a hardware GPU adapter"]
        fn stopped_live_trail_restarts() {
            let _lock = gpu_test_lock();
            let mut renders = texture_faces::TextureRenders::new((W, H));
            let (s, frames) = (swarm_settings(), crossing());
            let mut stopped = IncrementalRenderer::default();
            renders.render(&mut stopped, &s, Some(&frames[0]));
            stopped.clear_history();
            renders.restart();
            // Small layers, so the trail makes the atlas grow.
            (stopped.drawer.as_mut().expect("a drawer")).limit_tile_atlas(64, 64);
            for frame in &frames {
                renders.render(&mut stopped, &s, Some(frame));
            }
            let shown = |state: &IncrementalRenderer| state.atlas.frames.len();
            assert!(shown(&stopped) > 1, "no trail");
            let drawer = stopped.drawer.as_mut().expect("a drawer");
            drawer.make_idle();
            drawer.empty_stopped();
            for (n, frame) in (1..=4).zip(&frames) {
                renders.render(&mut stopped, &s, Some(frame));
                assert!(shown(&stopped) <= n, "render {n} shows {}", shown(&stopped));
            }
            assert!(shown(&stopped) > 1, "no trail after the return");
            assert!(!stopped.report().atlas_full);
        }

        /// An edit to the frame whose window covers frame 0's.
        mod edited_cover {
            use super::*;

            /// Frame 0's window, which [`COVER`]'s hides.
            const COVERED: [i32; 4] = [4, 30, 20, 40];
            const COVER: [i32; 4] = [0, 22, 44, 54];
            /// Windows beside [`COVERED`]'s, each the height of an atlas layer.
            const BESIDE: [[i32; 4]; 2] = [[34, 20, 50, 58], [100, 20, 50, 58]];

            /// Renders the last of `frames` on `state` and on a new instance with a roomy
            /// atlas, and returns whether the pictures match.
            fn matches_roomy(state: &mut IncrementalRenderer, frames: &[Vec<Argb<u8>>]) -> bool {
                let (s, n) = (bright_windows(), frames.len() - 1);
                let drawn = render_budgeted(state, &s, frames, n, n).pixels;
                let expected = render_budgeted(&mut renderer(), &s, frames, n, n).pixels;
                within_gpu_bound(&drawn, &expected)
            }

            /// The edited frame needs frame 0's room in the render that uncovers frame 0.
            #[test]
            fn larger_windows_match_or_report_full() {
                let _lock = gpu_test_lock();
                let (slot_context, dev) = test_device();
                let mut state = small_atlas(slot_context, &dev, 2);
                let mut frames = [bright(&[COVERED]), bright(&[COVER]), bright(&[])];
                for n in 1..=frames.len() {
                    assert!(matches_roomy(&mut state, &frames[..n]), "before the edit");
                }
                assert!(state.atlas.frames.contains_key(&0), "frame 0 has no room");
                frames[1] = bright(&BESIDE);
                let matches = matches_roomy(&mut state, &frames);
                assert!(
                    matches || state.report().atlas_full,
                    "a window is missing, unreported"
                );
            }

            /// Frame 0 gave its room up before the edit that uncovers it.
            #[test]
            fn removed_windows_show_freed_frame() {
                let _lock = gpu_test_lock();
                let (slot_context, dev) = test_device();
                let mut state = small_atlas(slot_context, &dev, 2);
                let mut frames = [bright(&[COVERED]), bright(&[COVER]), bright(&BESIDE[1..])];
                for n in 1..=frames.len() {
                    assert!(matches_roomy(&mut state, &frames[..n]), "before the edit");
                }
                assert!(state.atlas.freed.contains(&0), "frame 0 kept its room");
                frames[1] = bright(&[]);
                assert!(matches_roomy(&mut state, &frames), "frame 0 is missing");
            }

            /// Frame 3 is drawn twice, because the edit before it uncovers frame 0.
            #[test]
            fn second_draw_keeps_slow_run() {
                let _lock = gpu_test_lock();
                let (slot_context, dev) = test_device();
                let mut state = small_atlas(slot_context, &dev, 2);
                let mut frames = [
                    bright(&[COVERED]),
                    bright(&[COVER]),
                    bright(&BESIDE[1..]),
                    bright(&BESIDE[1..]),
                ];
                let render = |state: &mut IncrementalRenderer, frames: &[Vec<Argb<u8>>]| {
                    let (s, count) = (bright_windows(), frames.len());
                    let mut source = Steps {
                        frames,
                        fixed: false,
                        budget: Some(count),
                        exported: true,
                    };
                    let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
                    let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
                    let rendered =
                        state.render_frame(&s, &mut source, count, count as i64 - 1, out);
                    rendered.unwrap();
                };
                for n in 1..frames.len() {
                    render(&mut state, &frames[..n]);
                }
                assert!(state.atlas.freed.contains(&0), "frame 0 kept its room");
                frames[1] = bright(&[]);
                render(&mut state, &frames);
                assert!(state.atlas.frames.contains_key(&0), "frame 0 is missing");
                assert_eq!(state.slow_run.renders, 4);
            }

            /// Frame 0 gave its room up, and the marks still match a roomy atlas's, before the
            /// edit that uncovers it and after.
            #[test]
            fn swarm_overlay_matches_roomy() {
                let _lock = gpu_test_lock();
                let (slot_context, dev) = test_device();
                let mut state = small_atlas(slot_context, &dev, 2);
                let s = RenderSettings {
                    swarm_overlay: true,
                    ..bright_windows()
                };
                let mut matches_roomy = |frames: &[Vec<Argb<u8>>]| {
                    let n = frames.len() - 1;
                    let drawn = render_budgeted(&mut state, &s, frames, n, n).pixels;
                    let roomy = render_budgeted(&mut renderer(), &s, frames, n, n).pixels;
                    let freed = state.atlas.freed.contains(&0);
                    (within_gpu_bound(&drawn, &roomy), freed)
                };
                let mut frames = [bright(&[COVERED]), bright(&[COVER]), bright(&BESIDE[1..])];
                assert!(matches_roomy(&frames[..1]).0);
                assert!(matches_roomy(&frames[..2]).0);
                assert_eq!(matches_roomy(&frames), (true, true), "frame 0 freed");
                frames[1] = bright(&[]);
                assert!(matches_roomy(&frames).0, "frame 0 shown again");
            }
        }
    }

    mod budget {
        use super::*;

        #[test]
        fn catches_up_from_cold() {
            let s = swarm_settings();
            let frames = crossing();
            let n = frames.len() - 1;
            let (cold, _) = render_converting(&mut renderer(), &frames, n);
            let mut state = renderer();
            // Only the first render reads past the budget, for its frame's
            // background of 4; once that is kept every render keeps to 2.
            let renders = (1..=catch_up_renders(&s, 2)).find(|&r| {
                let render = render_budgeted(&mut state, &s, &frames, n, 2);
                let limit = if r == 1 { 4 } else { 2 };
                assert!(
                    render.earlier.len() <= limit,
                    "render {r} read {} earlier frames",
                    render.earlier.len()
                );
                render.pixels == cold
            });
            assert!(
                renders.is_some_and(|r| r > 1),
                "caught up after {renders:?} renders"
            );
            let again = render_budgeted(&mut state, &s, &frames, n, 2);
            assert!(again.pixels == cold, "stays caught up");
            assert!(again.earlier.len() <= 2, "read {}", again.earlier.len());
        }

        /// A budget of 8 under a background of 16, as a 4K seek in Resolve: the first
        /// render reads the whole background and analyses its frame, since Resolve
        /// may not render a still frame again.
        #[test]
        fn seek_analyses_current_frame() {
            let s = RenderSettings {
                background_frames: 16,
                trail_frames: 12,
                ..swarm_settings()
            };
            let frames: Vec<_> = (0..80).map(|f| crossing()[f % 14].clone()).collect();
            let n = 60;
            let start = n - crate::previous_frames_needed(&s) as usize;
            let mut state = renderer();
            let render = render_budgeted(&mut state, &s, &frames, n, 8);
            let background: BTreeSet<usize> = (n - 16..n).map(|f| f - start).collect();
            assert!(
                render.earlier.is_superset(&background),
                "read {:?}",
                render.earlier
            );
            assert_eq!(render.earlier.len(), 16, "nothing past the background");
            assert!(
                state
                    .kept
                    .get(&(n as i64))
                    .is_some_and(|kept| kept.record.analysis.is_some()),
                "the seek's own frame is analysed"
            );
        }

        /// Windows found against part of a background would show in the first pictures of an
        /// export and be gone from the next.
        #[test]
        fn export_hides_windows_of_partial_backgrounds() {
            let s = RenderSettings {
                background_frames: 16,
                trail_frames: 12,
                ..swarm_settings()
            };
            let alone = RenderSettings {
                trail_frames: 1,
                ..s
            };
            let frames: Vec<_> = (0..80).map(|f| crossing()[f % 14].clone()).collect();
            let exported = |s: &RenderSettings, budget| {
                let needed = crate::previous_frames_needed(s) as usize;
                let clip = &frames[60 - needed..=60];
                let mut source = Steps {
                    frames: clip,
                    fixed: false,
                    budget: Some(budget),
                    exported: true,
                };
                let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
                let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
                renderer()
                    .render_frame(s, &mut source, clip.len(), 60, out)
                    .unwrap();
                pixels
            };
            let own_windows = exported(&alone, usize::MAX);
            assert!(own_windows != exported(&s, usize::MAX), "an empty trail");
            // Enough for the background of frame 60 and of no frame before it.
            assert!(exported(&s, 16) == own_windows, "windows of earlier frames");
        }

        /// A background over twice the budget, as Background 64 at 4K: the seek keeps
        /// a stale analysis from the newest frames and catches up once it reads the rest.
        #[test]
        fn seek_redoes_partial_analysis() {
            let s = RenderSettings {
                background_frames: 16,
                trail_frames: 12,
                ..swarm_settings()
            };
            let frames: Vec<_> = (0..80).map(|f| crossing()[f % 14].clone()).collect();
            let n = 60;
            let start = n - crate::previous_frames_needed(&s) as usize;
            let mut state = renderer();
            let seek = render_budgeted(&mut state, &s, &frames, n, 4);
            let newest: BTreeSet<usize> = (n - 8..n).map(|f| f - start).collect();
            assert_eq!(seek.earlier, newest, "the newest 8 background frames");
            let kept = &state.kept[&(n as i64)];
            assert!(kept.record.analysis.is_some(), "frame {n} analysed");
            assert!(
                kept.stale,
                "frame {n} kept as done from part of its background"
            );
            let cold = render_budgeted(&mut renderer(), &s, &frames, n, usize::MAX);
            let renders = catch_up_renders(&s, 4);
            let caught_up = (1..=renders).any(|_| {
                let render = render_budgeted(&mut state, &s, &frames, n, 4);
                assert!(render.earlier.len() <= 8, "read {}", render.earlier.len());
                render.pixels == cold.pixels
            });
            assert!(caught_up, "not caught up in {renders} renders");
            assert!(!state.kept[&(n as i64)].stale, "frame {n} still stale");
        }

        /// With a background several times the budget, an edit to every frame is
        /// caught up reading each earlier frame once.
        #[test]
        fn reads_each_frame_once_after_edit() {
            let s = RenderSettings {
                background_frames: 16,
                trail_frames: 12,
                ..swarm_settings()
            };
            let mut frames: Vec<_> = (0..40).map(|f| crossing()[f % 14].clone()).collect();
            let n = frames.len() - 1;
            let earlier = (crate::previous_frames_needed(&s) as usize).min(n);
            let mut state = renderer();
            let settled = (0..8).any(|_| {
                render_budgeted(&mut state, &s, &frames, n, usize::MAX).converted == [earlier]
            });
            assert!(settled, "renders before the edit never settled");
            invert_red(&mut frames[..n]);
            let cold = render_budgeted(&mut renderer(), &s, &frames, n, usize::MAX);
            let renders = catch_up_renders(&s, 2);
            let mut converted = vec![0; earlier];
            let caught_up = (1..=renders).any(|_| {
                let render = render_budgeted(&mut state, &s, &frames, n, 2);
                for index in render.converted.into_iter().filter(|&i| i < earlier) {
                    converted[index] += 1;
                }
                render.pixels == cold.pixels
            });
            assert!(caught_up, "not caught up in {renders} renders");
            assert!(
                converted.iter().all(|&c| c <= 1),
                "converted more than once: {converted:?}"
            );
        }

        /// An edit to earlier frames found by a budgeted check leaves the motion
        /// that used them drawn until it is redone, so the trail doesn't empty.
        #[test]
        fn draws_stale_motion_after_edit() {
            let s = swarm_settings();
            let mut frames = crossing();
            let n = frames.len() - 1;
            let mut state = renderer();
            let (before, _) = render_converting(&mut state, &frames, n);
            invert_red(&mut frames[..n]);
            let first = render_budgeted(&mut state, &s, &frames, n, 2);
            assert_eq!(first.earlier.len(), 2);
            assert!(
                first.pixels == before,
                "the first check after the edit drew what was kept"
            );
            let (cold, _) = render_converting(&mut renderer(), &frames, n);
            assert!(cold != before, "the edit changes the picture");
            let renders = catch_up_renders(&s, 2);
            let caught_up = (1..=renders).any(|_| {
                let render = render_budgeted(&mut state, &s, &frames, n, 2);
                assert!(
                    render.earlier.len() <= 2,
                    "read {} earlier frames",
                    render.earlier.len()
                );
                render.pixels == cold
            });
            assert!(caught_up, "not caught up in {renders} renders");
        }

        /// An edit to the frame a settled held frame's checks just read waits for the
        /// rotation to come back, and the frames checked before then are read again:
        /// 27 renders here, where a jump takes at most 15.
        #[test]
        fn catches_up_after_one_frame_edit() {
            let s = RenderSettings {
                background_frames: 16,
                trail_frames: 12,
                ..swarm_settings()
            };
            let mut frames: Vec<_> = (0..40).map(|f| crossing()[f % 14].clone()).collect();
            let n = frames.len() - 1;
            let start = n - (crate::previous_frames_needed(&s) as usize).min(n);
            let mut state = renderer();
            for _ in 0..2 * catch_up_renders(&s, 2) {
                render_budgeted(&mut state, &s, &frames, n, 2);
            }
            let checked = render_budgeted(&mut state, &s, &frames, n, 2).earlier;
            let just_checked = start + checked.last().expect("a settled render checks");
            invert_red(&mut frames[just_checked..=just_checked]);
            let cold = render_budgeted(&mut renderer(), &s, &frames, n, usize::MAX);
            let renders = (1..=40)
                .find(|_| render_budgeted(&mut state, &s, &frames, n, 2).pixels == cold.pixels);
            assert_eq!(renders, Some(27), "frame {just_checked} edited");
            let again = render_budgeted(&mut state, &s, &frames, n, 2);
            assert!(again.pixels == cold.pixels, "stays caught up");
        }

        /// Threshold reads no background, so a frame's change reaches no later frame.
        /// Held renders under a budget still catch up.
        #[test]
        fn threshold_catches_up() {
            let s = RenderSettings {
                detection_mode: crate::DetectionMode::Threshold,
                ..swarm_settings()
            };
            let frames = crossing();
            let n = frames.len() - 1;
            let cold = render_budgeted(&mut renderer(), &s, &frames, n, usize::MAX);
            let mut state = renderer();
            let renders = catch_up_renders(&s, 2);
            let caught_up = (0..renders)
                .any(|_| render_budgeted(&mut state, &s, &frames, n, 2).pixels == cold.pixels);
            assert!(caught_up, "not caught up in {renders} renders");
        }

        /// A frame a stream of single steps went over is read before the frames the
        /// stream checks again after a step it didn't take as a stream, so the next
        /// renders match a fresh render as they do without a budget.
        #[test]
        fn step_over_matches_unbudgeted_renders() {
            let without = differing_renders_after_step_over(None);
            assert_eq!(without, Vec::<usize>::new(), "without a budget");
            assert_eq!(differing_renders_after_step_over(Some(4)), without);
        }

        /// A stream after an edit reads its stale and unchecked frames oldest first
        /// as a held frame does, so frames aren't rebuilt from background frames not
        /// checked yet: 6 renders after an edit to every earlier frame, 8 after an
        /// edit to one, with a budget of 4 for 28 earlier frames.
        #[test]
        fn stream_after_edit_catches_up() {
            assert_eq!(
                stream_renders_after_edit(true),
                6,
                "every earlier frame edited"
            );
            assert_eq!(
                stream_renders_after_edit(false),
                8,
                "one earlier frame edited"
            );
        }

        /// Playback that dropped frames keeps no hashes of earlier frames. A held
        /// render after it still catches up within the bound.
        #[test]
        fn catches_up_after_dropped_frames() {
            let frames = crossing();
            let s = swarm_settings();
            let needed = crate::previous_frames_needed(&s) as usize;
            let n = frames.len() - 1;
            let mut state = renderer();
            render_budgeted(&mut state, &s, &frames, n - 4, usize::MAX);
            for t in n - 3..=n {
                let clip = &frames[t - needed.min(t)..=t];
                let mut source = OnlyNewestFrame {
                    frames: clip,
                    reads: 0,
                };
                let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
                let view = &mut ViewMut::from_pixels(&mut out, W, H);
                state
                    .render_frame(&s, &mut source, clip.len(), t as i64, view)
                    .unwrap();
            }
            let (cold, _) = render_converting(&mut renderer(), &frames, n);
            let renders = catch_up_renders(&s, 2);
            let caught_up = (1..=renders).find(|_| {
                let render = render_budgeted(&mut state, &s, &frames, n, 2);
                assert!(
                    render.earlier.len() <= 2,
                    "read {} earlier frames",
                    render.earlier.len()
                );
                render.pixels == cold
            });
            assert!(caught_up.is_some(), "not caught up in {renders} renders");
        }

        /// After a detection change on a frame that reuses its face source's faces, a
        /// render that leaves the source for later leaves the frame stale, so it is
        /// redone with the source's faces once the source is.
        #[test]
        fn redoes_frame_with_waiting_face_source() {
            let _lock = lock_with_models();
            let frames = crossing();
            let n = frames.len() - 1;
            let s = with_faces(ALL_PARTS);
            assert_ne!(
                face_source_frame(&s, n as i64, 0),
                n as i64,
                "frame {n} reuses faces"
            );
            let mut state = renderer();
            render_budgeted(&mut state, &s, &frames, n, usize::MAX);
            let changed = RenderSettings {
                motion: motion::MotionSettings {
                    sensitivity: s.motion.sensitivity / 2.0,
                    ..s.motion
                },
                ..s
            };
            render_budgeted(&mut state, &changed, &frames, n, 2);
            assert!(state.kept[&(n as i64)].stale, "frame {n} kept as done");
            let cold = render_budgeted(&mut renderer(), &changed, &frames, n, usize::MAX);
            let renders = catch_up_renders(&changed, 2);
            let caught_up = (0..renders).any(|_| {
                render_budgeted(&mut state, &changed, &frames, n, 2).pixels == cold.pixels
            });
            assert!(caught_up, "not caught up in {renders} renders");
            assert!(
                !state.kept[&(n as i64)].stale,
                "frame {n} still stale once caught up"
            );
        }
    }

    mod frame_hash {
        use super::*;

        /// An odd width, so rows of 8-bit pixels don't end on a whole word of the hash.
        const SIZE: (i32, i32) = (201, 130);

        fn u8_pixels() -> Vec<Argb<u8>> {
            (0..SIZE.0 * SIZE.1)
                .map(|i| {
                    let v = (i * 7919 % 256) as u8;
                    Argb {
                        alpha: 255,
                        red: v,
                        green: v.wrapping_add(1),
                        blue: v.wrapping_add(2),
                    }
                })
                .collect()
        }

        /// Hashes are compared across renders that may run on different numbers of threads.
        #[test]
        fn equals_folded_row_hashes() {
            let (w, h) = SIZE;
            let pixels = u8_pixels();
            let rows = View::from_pixels(&pixels, w, h).byte_rows();
            assert_eq!(
                frame_hash(&rows),
                fold_hash(rows.iter().map(|row| row_hash(row)))
            );

            let floats: Vec<Argb<f32>> = (0..w * h)
                .map(|i| Argb {
                    alpha: 1.0,
                    red: i as f32 / 7.0,
                    green: 0.25,
                    blue: 0.5,
                })
                .collect();
            let rows = View::from_pixels(&floats, w, h).byte_rows();
            assert_eq!(
                frame_hash(&rows),
                fold_hash(rows.iter().map(|row| row_hash(row)))
            );
        }

        #[test]
        fn changes_with_any_pixel_or_row_order() {
            let (w, h) = SIZE;
            let mut pixels = u8_pixels();
            let hash = |pixels: &[Argb<u8>]| {
                let rows = View::from_pixels(pixels, w, h).byte_rows();
                let hash = frame_hash(&rows);
                assert_eq!(hash, fold_hash(rows.iter().map(|row| row_hash(row))));
                hash
            };
            let before = hash(&pixels);
            let last = pixels.len() - 1;
            for at in [0, w as usize - 1, last / 2, last] {
                pixels[at].green ^= 1;
                assert_ne!(hash(&pixels), before, "a change at pixel {at}");
                pixels[at].green ^= 1;
            }
            assert_eq!(hash(&pixels), before);
            let (top, bottom) = pixels.split_at_mut(w as usize);
            top.swap_with_slice(&mut bottom[..w as usize]);
            assert_ne!(hash(&pixels), before, "two rows swapped");
        }

        /// A Float frame hashes as its bits. Equal bits are the same frame, whatever the values, NaN
        /// included. Equal values in other bits, 0 and -0 or NaNs with other payloads, are a changed
        /// frame: that costs the work again, and never keeps work for pixels that changed.
        #[test]
        fn float_rows_hash_by_bits() {
            let (w, h) = (5, 3);
            let mut floats = vec![
                Argb {
                    alpha: 1.0f32,
                    red: 0.0,
                    green: 0.5,
                    blue: 0.25,
                };
                (w * h) as usize
            ];
            let hash =
                |floats: &[Argb<f32>]| frame_hash(&View::from_pixels(floats, w, h).byte_rows());
            let zero = hash(&floats);
            floats[7].red = -0.0;
            assert_ne!(hash(&floats), zero, "-0 in place of 0");
            floats[7].red = f32::NAN;
            let nan = hash(&floats);
            assert_eq!(hash(&floats), nan, "the same NaN");
            floats[7].red = f32::from_bits(f32::NAN.to_bits() | 1);
            assert!(floats[7].red.is_nan());
            assert_ne!(hash(&floats), nan, "a NaN with another payload");
            floats[7].red = 0.0;
            assert_eq!(hash(&floats), zero);
        }

        /// A host's padding after each row is no part of the frame: a view's rows end at its width.
        #[test]
        fn skips_row_padding() {
            let (w, h) = (3, 4);
            let row = w as usize * size_of::<Argb<u8>>();
            let stride = row + 8;
            let packed: Vec<u8> = (0..h as usize * row)
                .map(|i| (i * 13 % 256) as u8)
                .collect();
            let expected = frame_hash(&View::<u8>::new(&packed, w, h, row).byte_rows());
            let mut padded = vec![0u8; h as usize * stride];
            for fill in [0x00, 0xff] {
                for (y, line) in padded.chunks_mut(stride).enumerate() {
                    line[..row].copy_from_slice(&packed[y * row..(y + 1) * row]);
                    line[row..].fill(fill);
                }
                let rows = View::<u8>::new(&padded, w, h, stride).byte_rows();
                assert_eq!(frame_hash(&rows), expected, "padding {fill:#x}");
            }
        }
    }

    /// Renders `crossing()` with frame 7's canvas over the drawer's readback limit. Returns
    /// frame 7's result and the GPU draws of the frames after it.
    fn render_oversized_frame() -> (Result<Vec<Argb<u8>>, RenderError>, Vec<bool>) {
        let (slot_context, dev) = test_device();
        let frames = crossing();
        let mut on_gpu = on_device(slot_context, &dev);
        for n in 0..7 {
            render(&mut on_gpu, &frames, n);
        }
        let drawer = on_gpu.drawer.as_mut().expect("on the GPU");
        drawer.set_max_buffer_bytes(1024);
        let oversized = try_render(&mut on_gpu, &frames, 7);
        let drawer = on_gpu.drawer.as_mut().expect("on the GPU");
        drawer.set_max_buffer_bytes(u64::MAX);
        let after = Vec::from_iter((8..frames.len()).map(|n| {
            let before = drawn(&on_gpu);
            render(&mut on_gpu, &frames, n);
            drawn(&on_gpu) > before
        }));
        (oversized, after)
    }

    #[test]
    fn oversized_canvas_fails_render() {
        let _lock = gpu_test_lock();
        let (oversized, _) = render_oversized_frame();
        assert!(matches!(oversized, Err(RenderError::OutOfMemory)));
    }

    /// A browser can't read a draw back, so a render with only a pixels output fails, and
    /// the host shows its input.
    #[test]
    fn browser_pixels_output_fails_render() {
        let frames = crossing();
        let mut state = renderer();
        state.test_in_browser = true;
        let failed = (0..frames.len())
            .map(|n| try_render(&mut state, &frames, n))
            .find(Result::is_err);
        assert!(matches!(failed, Some(Err(RenderError::Internal(_)))));
    }

    /// The renders after an oversized canvas draw on the GPU.
    #[test]
    fn oversized_canvas_keeps_gpu() {
        let _lock = gpu_test_lock();
        let (_, after) = render_oversized_frame();
        assert!(
            after.iter().all(|&on_gpu| on_gpu),
            "left the GPU: {after:?}"
        );
    }

    mod check {
        use super::*;

        #[test]
        fn unchanged_converts_only_drawn_frame() {
            let frames = crossing();
            let n = frames.len() - 1;
            let mut state = renderer();
            let (first, _) = render_converting(&mut state, &frames, n);
            let (same, converted) = render_converting(&mut state, &frames, n);
            assert_eq!(same, first);
            assert_eq!(converted, [n], "nothing changed");
        }

        /// A change anywhere in an earlier frame converts that frame again and none before it.
        #[test]
        fn earlier_edit_matches_cold_render() {
            let mut frames = crossing();
            let n = frames.len() - 1;
            let mut state = renderer();
            for _ in 0..2 {
                render_converting(&mut state, &frames, n);
            }

            for pixel in [0, frames[4].len() - 1, frames[4].len() / 2] {
                frames[4][pixel].alpha ^= 1;
                let (_, converted) = render_converting(&mut state, &frames, n);
                assert!(converted.contains(&4), "a change at pixel {pixel}");
                assert!(!converted.contains(&3), "frames before it are unchanged");
                let (again, converted) = render_converting(&mut state, &frames, n);
                assert_eq!(converted, [n], "the change is taken in");
                let mut fresh = renderer();
                let (cold, _) = render_converting(&mut fresh, &frames, n);
                assert_eq!(again, cold);
            }
        }

        /// [`ConvertingFrames`] with the frame at index `.1` missing.
        struct Gap<'a>(ConvertingFrames<'a>, usize);

        impl FrameSource for Gap<'_> {
            fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                if index == self.1 {
                    f(None);
                } else {
                    self.0.with_frame(index, f);
                }
            }
            fn with_frame_if_wanted(
                &mut self,
                index: usize,
                wanted: &mut dyn FnMut(&[&[u8]]) -> bool,
                f: &mut dyn FnMut(Option<Image<'_>>),
            ) {
                if index == self.1 {
                    f(None);
                } else {
                    self.0.with_frame_if_wanted(index, wanted, f);
                }
            }
        }

        /// Renders frame `n` of `frames` with frame 4 missing.
        fn render_without_frame_4(
            state: &mut IncrementalRenderer,
            frames: &[Vec<Argb<u8>>],
            n: usize,
        ) -> Vec<Argb<u8>> {
            let s = swarm_settings();
            let start = n.saturating_sub(crate::previous_frames_needed(&s) as usize);
            let clip = &frames[start..=n];
            let mut pixels = vec![Argb::<u8>::default(); (W * H) as usize];
            let converting = ConvertingFrames {
                frames: clip,
                converted: Vec::new(),
            };
            let mut source = Gap(converting, 4 - start);
            let out = &mut ViewMut::from_pixels(&mut pixels, W, H);
            state
                .render_frame(&s, &mut source, clip.len(), n as i64, out)
                .unwrap();
            pixels
        }

        #[test]
        fn missing_frame_renders_like_cold_render() {
            let frames = crossing();
            let n = frames.len() - 1;
            let mut state = renderer();
            render_converting(&mut state, &frames, n);
            let after_gap = render_without_frame_4(&mut state, &frames, n);
            let cold = render_without_frame_4(&mut renderer(), &frames, n);
            assert_eq!(after_gap, cold, "the missing frame counts as empty");
        }

        #[test]
        fn returned_frame_renders_as_before() {
            let frames = crossing();
            let n = frames.len() - 1;
            let mut state = renderer();
            let (first, _) = render_converting(&mut state, &frames, n);
            render_without_frame_4(&mut state, &frames, n);
            let (back, _) = render_converting(&mut state, &frames, n);
            assert_eq!(back, first);
        }

        fn cold_render(frames: &[Vec<Argb<u8>>], n: usize) -> Vec<Argb<u8>> {
            render_converting(&mut renderer(), frames, n).0
        }

        /// A render of [`render_across_device_loss`]: its pixels, the frames it converted, the
        /// GPU draws so far and the drawer it reports.
        struct Step {
            pixels: Vec<Argb<u8>>,
            converted: Vec<usize>,
            drawn: u64,
            draw: Option<String>,
        }

        fn step(state: &mut IncrementalRenderer, frames: &[Vec<Argb<u8>>], n: usize) -> Step {
            let (pixels, converted) = render_converting(state, frames, n);
            Step {
                pixels,
                converted,
                drawn: drawn(state),
                draw: state.report().draw,
            }
        }

        /// The renders of the last frame of `crossing()` on a first device, after its loss, and
        /// on the slot's next device.
        struct DeviceLoss {
            state: IncrementalRenderer,
            frames: Vec<Vec<Argb<u8>>>,
            n: usize,
            on_first: Step,
            /// Whether the render right after the loss failed, and what it converted.
            after_loss: (bool, Vec<usize>),
            on_second: Step,
            /// The second device's adapter and backend, as the report names them.
            second_adapter: String,
            devices_differ: bool,
        }

        fn render_across_device_loss() -> DeviceLoss {
            let slot_context = gpu::unshared_slot_context();
            let first_device = gpu::wait_for_context(slot_context);
            let frames = crossing();
            let n = frames.len() - 1;
            let mut state = IncrementalRenderer {
                test_slot_context: Some(slot_context),
                test_next_device_wait: Some(Duration::ZERO),
                ..Default::default()
            };
            render_converting(&mut state, &frames, n);
            let on_first = step(&mut state, &frames, n);
            first_device.device.destroy();
            let (failed, converted) = try_render_converting(&mut state, &frames, n);
            let after_loss = (failed.is_err(), converted);
            let second_device = gpu::wait_for_context(slot_context);
            let on_second = step(&mut state, &frames, n);
            DeviceLoss {
                state,
                frames,
                n,
                on_first,
                after_loss,
                on_second,
                second_adapter: format!(
                    "{}, {}",
                    second_device.info.name, second_device.info.backend
                ),
                devices_differ: !Arc::ptr_eq(&first_device, &second_device),
            }
        }

        /// [`render_across_device_loss`], with the render before the loss checked: it reads
        /// only the current frame and draws on the GPU within the bound of a cold render.
        fn checked_device_loss() -> DeviceLoss {
            let loss = render_across_device_loss();
            let on_first = &loss.on_first;
            assert_eq!(on_first.converted, [loss.n], "nothing changed");
            assert!(on_first.drawn > 0, "drawing on the GPU before the loss");
            let cold = cold_render(&loss.frames, loss.n);
            assert!(
                within_gpu_bound(&cold, &on_first.pixels),
                "the draw before the loss"
            );
            assert!(loss.devices_differ, "the slot kept the lost device");
            loss
        }

        #[test]
        fn loss_fails_next_render() {
            let _lock = gpu_test_lock();
            let (failed, _) = checked_device_loss().after_loss;
            assert!(failed, "the render after the loss drew");
        }

        /// The loss changed no frame, so the render after it reads only the current one.
        #[test]
        fn loss_changes_no_frame() {
            let _lock = gpu_test_lock();
            let loss = checked_device_loss();
            assert_eq!(loss.after_loss.1, [loss.n]);
        }

        mod new_device {
            use super::*;

            /// A lost device takes the trail's tiles with it, so the new device reads the
            /// trail's frames again and cuts them, and only those.
            #[test]
            fn recuts_trail() {
                let _lock = gpu_test_lock();
                let loss = checked_device_loss();
                let trail = swarm_settings().trail_frames as usize;
                let n = loss.n;
                assert_eq!(loss.on_second.converted, Vec::from_iter(n + 1 - trail..=n));
            }

            /// The whole trail draws on the new device, within the GPU bound of a cold render.
            #[test]
            fn draws_trail() {
                let _lock = gpu_test_lock();
                let loss = checked_device_loss();
                let cold = cold_render(&loss.frames, loss.n);
                let on_second = &loss.on_second;
                assert!(
                    on_second.drawn > 0,
                    "the instance never drew on the second device"
                );
                assert_eq!(
                    on_second.draw,
                    Some(format!("GPU ({})", loss.second_adapter))
                );
                assert!(within_gpu_bound(&cold, &on_second.pixels));
            }

            #[test]
            fn finds_earlier_edit() {
                let _lock = gpu_test_lock();
                let DeviceLoss {
                    mut state,
                    mut frames,
                    n,
                    ..
                } = render_across_device_loss();
                frames[4][0].alpha ^= 1;
                let (_, converted) = render_converting(&mut state, &frames, n);
                assert!(converted.contains(&4), "the change on the new device");
                assert!(!converted.contains(&3), "frames before it are unchanged");
                let (edited, converted) = render_converting(&mut state, &frames, n);
                assert_eq!(converted, [n], "the change is taken in");
                assert!(within_gpu_bound(&cold_render(&frames, n), &edited));
            }
        }
    }

    /// A live render that analyses a frame late keys the analysis as that frame's own render
    /// did, near the source's first frame too. Hosts count the frames the settings need, or
    /// every frame since the first when there are fewer. A streaming history doesn't follow
    /// this rule for a few frames after the background grows; the key then differs from that
    /// render's, but storing and looking up still agree.
    #[test]
    fn plan_at_keys_like_own_render() {
        fn plan(s: &RenderSettings, number: i64) -> RenderPlan<'_> {
            let count = (i64::from(crate::previous_frames_needed(s)) + 1).min(number + 1);
            RenderPlan::new(s, &Frames(&[]), count as usize, number, (W, H))
        }
        let motion = RenderSettings {
            mode: OutputMode::Overlay,
            background_frames: 4,
            ..RenderSettings::default()
        };
        let faces = RenderSettings {
            faces: FaceParts {
                eyes: true,
                ..FaceParts::default()
            },
            ..motion
        };
        for s in [&motion, &faces] {
            for number in 0..12 {
                for frame in (number - 2).max(0)..=number {
                    let own = plan(s, frame);
                    let late = plan(s, number).at(frame);
                    let at = format!("frame {frame} in the render of {number}");
                    assert_eq!(late.window_start, own.window_start, "{at}");
                    assert_eq!(late.to_analyse, own.to_analyse, "{at}");
                }
            }
        }
    }

    /// An analysis kept under its own render's key is what the next renders show, one and
    /// two frames later.
    #[test]
    fn newest_analysis_returns_cached_frame() {
        fn plan(s: &RenderSettings, number: i64) -> RenderPlan<'_> {
            let count = (i64::from(crate::previous_frames_needed(s)) + 1).min(number + 1);
            RenderPlan::new(s, &Frames(&[]), count as usize, number, (W, H))
        }
        let s = RenderSettings {
            mode: OutputMode::Overlay,
            background_frames: 4,
            ..RenderSettings::default()
        };
        let analysed = 10;
        let mut kept = BTreeMap::new();
        let key = analysis_key(&s, analysed, plan(&s, analysed).window_start);
        let segments = Segmentation {
            width: 1,
            height: 1,
            mask: vec![1],
            ..Segmentation::default()
        };
        let entry: &mut KeptFrame = kept.entry(analysed).or_default();
        entry.record.analysis = Some(Analysis { key, segments });
        for number in [analysed + 1, analysed + 2] {
            let (frame, motion) = newest_analysis(&kept, &plan(&s, number));
            assert_eq!(frame, analysed, "the render of {number}");
            assert_eq!(motion.mask, [1], "the render of {number}");
        }
        let (frame, motion) = newest_analysis(&kept, &plan(&s, analysed + 3));
        assert_eq!(frame, analysed + 3, "the render 3 frames on");
        assert!(
            motion.mask.is_empty(),
            "the render 3 frames on shows frame {analysed}"
        );
    }

    /// Its own grid may come back late, and the marks don't go away meanwhile.
    #[test]
    fn newest_analysis_outlasts_setting_change() {
        let before = RenderSettings {
            mode: OutputMode::Overlay,
            ..RenderSettings::default()
        };
        let mut after = before;
        after.motion.sensitivity += 5.0;
        let mut kept = BTreeMap::new();
        let entry: &mut KeptFrame = kept.entry(10).or_default();
        entry.record.analysis = Some(Analysis {
            key: analysis_key(&before, 10, 0),
            segments: Segmentation::default(),
        });
        let plan = RenderPlan::new(&after, &Frames(&[]), 12, 11, (W, H));
        assert_eq!(newest_analysis(&kept, &plan).0, 10);
    }

    /// A held frame was analysed under another setting, which then went back.
    #[test]
    fn newest_analysis_prefers_current_settings() {
        let current = RenderSettings {
            mode: OutputMode::Overlay,
            analysis_step: AnalysisStep {
                every: 2,
                ..AnalysisStep::EVERY_FRAME
            },
            ..RenderSettings::default()
        };
        let mut other = current;
        other.motion.sensitivity += 5.0;
        let mut kept = BTreeMap::new();
        for (frame, s) in [(10, &current), (11, &other)] {
            let entry: &mut KeptFrame = kept.entry(frame).or_default();
            entry.record.analysis = Some(Analysis {
                key: analysis_key(s, frame, 0),
                segments: Segmentation::default(),
            });
        }
        let plan = RenderPlan::new(&current, &Frames(&[]), 12, 11, (W, H));
        assert_eq!(newest_analysis(&kept, &plan).0, 10);
    }

    /// With an analysis every 2 frames, one 2 steps old is still shown.
    #[test]
    fn newest_analysis_counts_steps() {
        let s = RenderSettings {
            mode: OutputMode::Overlay,
            background_frames: 4,
            analysis_step: AnalysisStep {
                every: 2,
                ..AnalysisStep::EVERY_FRAME
            },
            ..RenderSettings::default()
        };
        let plan = |number: i64| {
            let count = (i64::from(crate::previous_frames_needed(&s)) + 1).min(number + 1);
            RenderPlan::new(&s, &Frames(&[]), count as usize, number, (W, H))
        };
        let analysed = 10;
        let mut kept = BTreeMap::new();
        let key = analysis_key(&s, analysed, plan(analysed).window_start);
        let segments = Segmentation {
            width: 1,
            height: 1,
            mask: vec![1],
            ..Segmentation::default()
        };
        let entry: &mut KeptFrame = kept.entry(analysed).or_default();
        entry.record.analysis = Some(Analysis { key, segments });
        assert_eq!(
            newest_analysis(&kept, &plan(15)).0,
            analysed,
            "the render of 15"
        );
        assert_eq!(newest_analysis(&kept, &plan(16)).0, 16, "the render of 16");
    }

    /// A frame that lost its atlas room is noted as shown, so it is cut again, and not drawn.
    #[test]
    fn drawn_windows_need_atlas_room() {
        let title = "LO.FI.SCI.FI motion#3.1".to_owned();
        let tile = Tile::new(&motion::Blob::default(), Some((W, H)), title, W, H, false);
        let mut pile = Pile::new(W, H, 20);
        pile.push(PileEntry {
            tile: &tile,
            frame: 3,
            index: 0,
        });
        let mut atlas = AtlasPlacements::default();
        assert!(atlas.drawn_windows(3, &pile).is_empty());
        let shown = atlas.shown.expect("the render is noted");
        assert!(shown.visible.contains(&3));
    }

    /// After a device loss a live source can't hand over the trail's frames again, so only the
    /// newest frame has windows to draw. Its marks still show.
    #[test]
    fn swarm_overlay_survives_new_drawer() {
        let _lock = gpu_test_lock();
        let (slot_context, dev) = test_device();
        let mut state = on_device(slot_context, &dev);
        let frames = crossing();
        let s = RenderSettings {
            swarm_overlay: true,
            ..swarm_settings()
        };
        for n in 0..9 {
            if n == 8 {
                state.device_lost();
                state.use_drawer(gpu::Drawer::new(dev.clone()).expect("a drawer"));
            }
            let clip = &frames[..=n];
            let mut source = OnlyNewestFrame {
                frames: clip,
                reads: 0,
            };
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            state
                .render_frame(&s, &mut source, clip.len(), n as i64, view)
                .expect("a render");
            let box_color = crate::pixel::make_pixel::<u8>(s.box_color, 1.0);
            let marked = out.contains(&box_color);
            assert!(marked || n == 0, "frame {n} has no marks");
        }
        assert_eq!(state.atlas.frames.len(), 1, "older frames have no room");
    }

    mod kept_products {
        use super::*;

        const FRAME: i64 = 4;

        /// Frame [`FRAME`] analysed under `key`, `stale` or not, with tiles cut unmirrored.
        fn kept(key: AnalysisKey, stale: bool) -> BTreeMap<i64, KeptFrame> {
            let record = FrameRecord {
                grid: None,
                analysis: Some(Analysis {
                    key,
                    segments: Segmentation::default(),
                }),
                tiles: Some(CutTiles {
                    key,
                    mirror: false,
                    tiles: Vec::new(),
                }),
            };
            let frame = KeptFrame {
                record,
                stale,
                ..KeptFrame::default()
            };
            BTreeMap::from([(FRAME, frame)])
        }

        fn key() -> AnalysisKey {
            analysis_key(&RenderSettings::default(), FRAME, 0)
        }

        #[test]
        fn other_key_finds_nothing() {
            let other = AnalysisKey {
                background_start: key().background_start - 1,
                ..key()
            };
            let frames = kept(key(), false);
            let products = KeptProducts::of(&frames, FRAME, &other, false);
            assert!(products.analysis.is_none() && products.tiles.is_none());
        }

        #[test]
        fn other_mirror_finds_no_tiles() {
            let frames = kept(key(), false);
            let products = KeptProducts::of(&frames, FRAME, &key(), true);
            assert!(
                products.analysis.is_some(),
                "the analysis doesn't depend on the mirror"
            );
            assert!(products.tiles.is_none());
        }

        #[test]
        fn stale_analysis_is_shown_not_complete() {
            let frames = kept(key(), true);
            let products = KeptProducts::of(&frames, FRAME, &key(), false);
            assert!(products.shown(OutputMode::Overlay, false));
            assert!(!products.complete(OutputMode::Overlay, false));
            assert!(products.fresh_analysis().is_none());
        }

        #[test]
        fn swarm_needs_tiles_in_atlas() {
            let frames = kept(key(), false);
            let products = KeptProducts::of(&frames, FRAME, &key(), false);
            assert!(!products.shown(OutputMode::Swarm, false));
            assert!(products.complete(OutputMode::Swarm, true));
        }

        #[test]
        fn absent_frame_shows_nothing() {
            let frames = BTreeMap::new();
            let products = KeptProducts::of(&frames, FRAME, &key(), false);
            assert!(!products.shown(OutputMode::Overlay, true));
            assert!(!products.complete(OutputMode::Swarm, true));
        }
    }

    /// Which analysis a frame between analyses shows, at 120 frames a second.
    mod displayed_analysis {
        use super::*;

        /// Hands out the frames, except `missing`.
        struct Gappy<'a> {
            frames: &'a [Vec<Argb<u8>>],
            missing: Option<usize>,
        }

        impl FrameSource for Gappy<'_> {
            fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
                let frame = self
                    .frames
                    .get(index)
                    .filter(|_| Some(index) != self.missing);
                f(frame.map(|p| Image::U8(View::from_pixels(p, W, H))))
            }
        }

        const N: usize = 13;

        fn at_120() -> RenderSettings {
            RenderSettings {
                background_frames: 4,
                analysis_step: AnalysisStep::for_frame_rate(Some(120.0)),
                ..RenderSettings::default()
            }
        }

        /// Renders frame [`N`] of [`crossing`] cold as Overlay, without frame `missing`, and
        /// returns the picture and the renderer.
        fn shown(missing: Option<usize>) -> (Vec<Argb<u8>>, IncrementalRenderer) {
            let frames = crossing();
            let mut state = renderer();
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let view = &mut ViewMut::from_pixels(&mut out, W, H);
            let mut source = Gappy {
                frames: &frames[..=N],
                missing,
            };
            state
                .render_frame(&at_120(), &mut source, N + 1, N as i64, view)
                .expect("the render draws");
            (out, state)
        }

        /// Frame [`N`] with the boxes and labels of what motion detection finds in `frame`
        /// over the analyses `background`, drawn with `state`'s drawer.
        fn overlaid(
            state: &mut IncrementalRenderer,
            background: &[usize],
            frame: usize,
        ) -> Vec<Argb<u8>> {
            let s = at_120();
            let frames = crossing();
            let grid = |f: usize| s.luma_grid(&View::from_pixels(&frames[f], W, H));
            let background: Vec<LumaGrid> = background.iter().map(|&f| grid(f)).collect();
            let blobs = motion::detect_motion(&background, &grid(frame), &s.motion).blobs;
            assert!(!blobs.is_empty(), "nothing moved");
            let motion = Segmentation {
                blobs,
                ..Segmentation::default()
            };
            let marks = Marks::new::<u8>(&s, &motion, frame as i64, (W, H)).expect("Overlay");
            let shadow = swarm::shadow_kernel(SwarmMetrics::new(H).scale);
            let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
            let drawer = state.drawer.as_mut().expect("a drawer");
            drawer
                .draw(
                    &mut ViewMut::from_pixels(&mut out, W, H),
                    Layers::<std::iter::Empty<_>>::Marks(&marks),
                    Some(&View::from_pixels(&frames[N], W, H)),
                    &s,
                    &shadow,
                )
                .expect("the marks draw");
            out
        }

        /// Between analyses, Overlay draws the last analysis's boxes over the current frame.
        #[test]
        fn frame_shows_last_analysis() {
            let (out, mut state) = shown(None);
            let want = overlaid(&mut state, &[N - 9, N - 7, N - 5, N - 3], N - 1);
            assert_eq!(out, want);
        }

        /// When the host can't hand over the last analysis's frame, the current frame is
        /// analysed instead.
        #[test]
        fn missing_analysis_uses_current_frame() {
            let (out, mut state) = shown(Some(N - 1));
            assert_eq!(out, overlaid(&mut state, &[N - 7, N - 5, N - 3], N));
            assert_ne!(out, shown(None).0);
        }
    }
}
