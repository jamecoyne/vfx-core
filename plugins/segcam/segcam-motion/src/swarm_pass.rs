//! Every output drawn with render passes, which every device has: WebGL2 has no
//! compute shaders. One instanced quad per window samples its tile and title
//! bar from texture atlases. Overlay and the mattes come from
//! [`crate::output_pass`] and go through the same targets and readback.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::task::{Context, Poll, Waker};
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use vfx_core::wgpu;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::chrome;
use crate::first_use::FirstUse;
use crate::font;
use crate::output_pass::{Backdrop, MARK_ATTRIBUTES, MarkInstance, Marks};
use crate::pixel::{Argb, Channel, View, ViewMut};
use crate::render::{OutputMode, RenderSettings, SwarmBackground};
use crate::swarm::{ShadowKernel, SwarmMetrics, Tile, TileFrame, TitleBar, window_rect};
use crate::tile_cut::{self, CutInstance, CutPass, TileCut};
use crate::tile_gate::{Entry, Pass, TileGate, TileRoom};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;

const STRAIGHT: u32 = 1;
const MIRRORED: u32 = 2;
const LIVE_WINDOWS: u32 = 4;
const MARKS: u32 = 8;
const MASKED: u32 = 16;
const HIDDEN_COLOR: u32 = 32;

#[derive(Debug)]
pub enum DrawError {
    Poll(vfx_core::PollFailure),
    Map(wgpu::BufferAsyncError),
    MappedRange(wgpu::MapRangeError),
    /// The map's callback didn't run within the timeout.
    MapTimeout,
    /// No draw with a readback of this canvas was submitted, or its buffer
    /// was given up.
    NoReadback,
    /// The queue had no staging memory for the frame.
    NoStagingMemory,
    /// A browser can't wait for a readback, so segcam draws there only into the host's
    /// texture of the canvas's size on the same device.
    NoReadbackInBrowser,
    /// The canvas is larger than the device's largest texture.
    CanvasTooLarge {
        width: u32,
        height: u32,
        limit: u32,
    },
    /// A frame given as a texture ([`DrawFrame::Texture`]) holds 8 bits, and the canvas
    /// doesn't.
    FrameTextureDepth,
}

impl fmt::Display for DrawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Poll(e) => write!(f, "{e}"),
            Self::Map(e) => write!(f, "{e}"),
            Self::MappedRange(e) => write!(f, "{e}"),
            Self::MapTimeout => write!(f, "the readback timed out"),
            Self::NoReadback => write!(f, "no draw is waiting to be read back"),
            Self::NoStagingMemory => write!(f, "no staging memory for the frame"),
            Self::NoReadbackInBrowser => write!(
                f,
                "a browser can't read a draw back; segcam draws only into the host's texture"
            ),
            Self::FrameTextureDepth => write!(f, "a frame texture draws only an 8-bit canvas"),
            Self::CanvasTooLarge {
                width,
                height,
                limit,
            } => write!(
                f,
                "a {width} x {height} canvas is over the GPU's {limit} texels a side"
            ),
        }
    }
}

impl std::error::Error for DrawError {}

/// How pixels under an opaque window are kept from being shaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Occlusion {
    /// Every window is drawn whole, oldest first.
    None,
    /// Opaque window bodies go into a depth buffer first, newest first, and
    /// the depth test rejects whatever they cover.
    Depth,
}

/// What a draw puts on the canvas.
pub enum Layers<'m, W> {
    /// The swarm's windows, visible tiles oldest first, kept from overdraw as the
    /// [`Occlusion`] says.
    Windows(W, Occlusion),
    /// Overlay or a matte.
    Marks(&'m Marks),
    /// The swarm's windows, then Overlay's boxes and labels over them.
    MarkedWindows(W, Occlusion, &'m Marks),
}

impl<'m, W> Layers<'m, W> {
    /// What an output of `mode` draws: `marks` alone, or in Swarm the `windows` with any
    /// `marks` over them.
    pub fn of_mode(mode: OutputMode, windows: W, marks: Option<&'m Marks>) -> Self {
        match marks {
            None => Self::Windows(windows, Occlusion::Depth),
            Some(marks) if mode == OutputMode::Swarm => {
                Self::MarkedWindows(windows, Occlusion::Depth, marks)
            }
            Some(marks) => Self::Marks(marks),
        }
    }
}

/// The format windows are blended in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Composite {
    /// Each blend rounds to an 8-bit level.
    Unorm8,
    HalfFloat,
    /// Needs [`wgpu::Features::FLOAT32_BLENDABLE`] on the device.
    Float,
}

impl Composite {
    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Unorm8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::HalfFloat => wgpu::TextureFormat::Rgba16Float,
            Self::Float => wgpu::TextureFormat::Rgba32Float,
        }
    }
}

/// Where one draw's time went.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawTime {
    /// Uploading the draw's tables and recording and submitting its passes.
    pub submit: Duration,
    /// Waiting for the GPU until the output is mapped.
    pub wait: Duration,
    /// Copying the mapped output into the host's rows.
    pub copy: Duration,
}

impl DrawTime {
    pub fn total(&self) -> Duration {
        self.submit + self.wait + self.copy
    }
}

/// The free cells of a line, as runs by start.
struct FreeRuns(Vec<(u32, u32)>);

impl FreeRuns {
    fn new(len: u32) -> Self {
        Self(vec![(0, len)])
    }

    /// Whether `len` cells in a row are free.
    fn fits(&self, len: u32) -> bool {
        self.0.iter().any(|&(_, n)| n >= len)
    }

    /// The start of `len` free cells in a row, which stop being free.
    fn allocate(&mut self, len: u32) -> Option<u32> {
        let i = self.0.iter().position(|&(_, n)| n >= len)?;
        let (start, n) = self.0[i];
        if n == len {
            self.0.remove(i);
        } else {
            self.0[i] = (start + len, n - len);
        }
        Some(start)
    }

    fn deallocate(&mut self, start: u32, len: u32) {
        if len == 0 {
            return;
        }
        let i = self.0.partition_point(|&(s, _)| s < start);
        self.0.insert(i, (start, len));
        if i + 1 < self.0.len() && start + len == self.0[i + 1].0 {
            self.0[i].1 += self.0.remove(i + 1).1;
        }
        if i > 0 && self.0[i - 1].0 + self.0[i - 1].1 == start {
            self.0[i - 1].1 += self.0.remove(i).1;
        }
    }

    fn is_whole(&self, len: u32) -> bool {
        self.0 == [(0, len)]
    }
}

/// The most an atlas may grow to.
#[derive(Clone, Copy, Debug)]
struct AtlasLimits {
    /// Texels along a layer's side.
    side: u32,
    layers: u32,
    bytes: u64,
}

/// The bytes the tile atlases of every instance on one device hold together, and the most
/// they may hold. An atlas takes bytes before it asks the GPU for a larger texture and gives
/// them back when the GPU refuses, the atlas shrinks or it is dropped.
pub(crate) struct AtlasBudget {
    limit: AtomicU64,
    /// Includes growths the GPU hasn't answered yet.
    held: AtomicU64,
    demands: Mutex<BTreeMap<u64, Demand>>,
    next_member: AtomicU64,
    /// The atlases of every instance on the device.
    instances: Mutex<Vec<Weak<Mutex<Atlases>>>>,
    /// Bounds the atlases of exact renders, which the limit doesn't.
    gate: Arc<TileGate>,
}

/// What one atlas asks of the budget.
struct Demand {
    held: u64,
    last_render: Instant,
    /// When it was last refused room it needed.
    refused: Option<Instant>,
}

impl Demand {
    /// How long a refusal counts. An atlas still short of room is refused again within a trail.
    const REFUSAL_LASTS: Duration = Duration::from_secs(10);
    /// How long after its last render an instance still counts as running.
    const RUNNING_FOR: Duration = Duration::from_secs(2);

    fn is_running(&self) -> bool {
        self.last_render.elapsed() < Self::RUNNING_FOR
    }

    fn wants_more(&self) -> bool {
        let refused = |at: Instant| at.elapsed() < Self::REFUSAL_LASTS;
        self.is_running() && self.refused.is_some_and(refused)
    }
}

impl AtlasBudget {
    #[cfg(test)]
    fn new(limit: u64) -> Self {
        Self::with_gate(limit, limit)
    }

    /// `exact_limit` is what the atlases hold together at most in exact renders.
    fn with_gate(limit: u64, exact_limit: u64) -> Self {
        Self {
            gate: TileGate::new(exact_limit),
            limit: AtomicU64::new(limit),
            held: AtomicU64::new(0),
            demands: Mutex::default(),
            next_member: AtomicU64::new(0),
            instances: Mutex::default(),
        }
    }

    fn register(&self, atlases: &Arc<Mutex<Atlases>>) {
        let mut instances = lock(&self.instances);
        instances.retain(|instance| instance.strong_count() > 0);
        instances.push(Arc::downgrade(atlases));
    }

    /// Empties the tile atlases of instances idle for `idle_for`, the longest idle first, until
    /// `enough` or none is left. An instance whose lock is taken isn't idle.
    pub(crate) fn empty_idle(
        &self,
        device: &wgpu::Device,
        idle_for: Duration,
        enough: impl Fn() -> bool,
    ) {
        let instances: Vec<_> = (lock(&self.instances).iter())
            .filter_map(Weak::upgrade)
            .collect();
        let mut idle: Vec<_> = (instances.iter())
            .filter_map(|instance| {
                let atlases = instance.try_lock().ok()?;
                (atlases.is_idle(idle_for)).then_some((atlases.last_render, instance))
            })
            .collect();
        idle.sort_by_key(|&(last_render, _)| last_render);
        for (_, instance) in idle {
            if enough() {
                return;
            }
            if let Ok(mut atlases) = instance.try_lock()
                && atlases.is_idle(idle_for)
                && atlases.tiles.gives_room()
            {
                atlases.tiles = atlases.tiles.emptied(device);
                atlases.tiles_lost = true;
            }
        }
    }

    /// A new atlas's key, for an atlas that holds `held` bytes.
    fn join(&self, held: u64) -> u64 {
        let member = self.next_member.fetch_add(1, Ordering::Relaxed);
        let demand = Demand {
            held,
            last_render: Instant::now(),
            refused: None,
        };
        lock(&self.demands).insert(member, demand);
        member
    }

    fn leave(&self, member: u64) {
        lock(&self.demands).remove(&member);
    }

    fn update(&self, member: u64, change: impl FnOnce(&mut Demand)) {
        if let Some(demand) = lock(&self.demands).get_mut(&member) {
            change(demand);
        }
    }

    /// Whether another running atlas was refused room.
    fn others_want_more(&self, member: u64) -> bool {
        (lock(&self.demands).iter()).any(|(&other, d)| other != member && d.wants_more())
    }

    /// The most bytes `member` may hold: what the other running atlases leave when each of them
    /// gets what it asks for or an equal part, whichever is less. An atlas that wants more asks
    /// for all, and the rest ask for what they hold. What stopped atlases hold comes off first.
    fn share(&self, member: u64) -> u64 {
        let demands = lock(&self.demands);
        let others = (demands.iter()).filter(|&(&other, _)| other != member);
        let (running, stopped): (Vec<_>, Vec<_>) = others.partition(|(_, d)| d.is_running());
        let stopped: u64 = stopped.iter().map(|(_, d)| d.held).sum();
        let mut left = (self.limit.load(Ordering::Relaxed)).saturating_sub(stopped);
        let mut asked: Vec<u64> = (running.iter())
            .map(|(_, d)| if d.wants_more() { u64::MAX } else { d.held })
            .collect();
        asked.sort_unstable();
        for (i, &bytes) in asked.iter().enumerate() {
            let equal = left / (asked.len() + 1 - i) as u64;
            if bytes >= equal {
                return equal;
            }
            left -= bytes;
        }
        left
    }

    /// Takes `bytes` if the limit leaves room for them. A take of zero bytes always
    /// succeeds, even over the limit.
    fn take(&self, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let limit = self.limit.load(Ordering::Relaxed);
        self.held
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                held.checked_add(bytes).filter(|&total| total <= limit)
            })
            .is_ok()
    }

    /// Takes `bytes` even past the limit. An atlas's first texture uses it, since every
    /// instance needs one.
    fn take_unchecked(&self, bytes: u64) {
        self.held.fetch_add(bytes, Ordering::AcqRel);
    }

    fn give_back(&self, bytes: u64) {
        self.held.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// The bytes `member`, which holds `held`, may grow to: what the others leave of its share,
    /// or the whole limit for an `exact` atlas.
    fn most_for(&self, member: u64, held: u64, exact: bool) -> u64 {
        match exact {
            true => self.limit.load(Ordering::Relaxed),
            false => self.share(member).min(held + self.room()),
        }
    }

    /// Bytes still free under the limit.
    fn room(&self) -> u64 {
        let limit = self.limit.load(Ordering::Relaxed);
        limit.saturating_sub(self.held.load(Ordering::Acquire))
    }

    pub(crate) fn held(&self) -> u64 {
        self.held.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn gate(&self) -> &TileGate {
        &self.gate
    }

    #[cfg(test)]
    pub(crate) fn set_limit(&self, bytes: u64) {
        self.limit.store(bytes, Ordering::Relaxed);
    }
}

/// The bytes a growing atlas took from its budget. Dropping it gives them back, so a growth
/// that panics doesn't keep them.
struct Reservation {
    budget: Option<Arc<AtlasBudget>>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.give_back(self.bytes);
        }
    }
}

/// A texture array filled in shelves: rows that rects of about one height
/// share. It grows wider layers or more of them as rects need.
struct Atlas {
    label: &'static str,
    format: wgpu::TextureFormat,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// A layer's width and height.
    size: (u32, u32),
    start_size: (u32, u32),
    layers: u32,
    /// Free rows, per layer.
    rows: Vec<FreeRuns>,
    shelves: Vec<Shelf>,
    pending_growth: Option<PendingGrowth>,
    limits: AtlasLimits,
    /// The device's budget this atlas's bytes count against, if any, and its key there.
    budget: Option<Arc<AtlasBudget>>,
    /// The render has to be exact, so what other atlases hold doesn't limit this one. A clip
    /// nobody plays keeps its atlas, and would leave the others in an editor without windows.
    exact: bool,
    /// It had an exact render, so its host can hand earlier frames over again, as an editor
    /// does. Resolve's playback turns live when it drops a frame.
    rereads: bool,
    /// The render may wait without a limit for the first use of a pending texture. A live one waits
    /// up to [`Self::LIVE_FIRST_USE_WAIT`], once a texture, and then leaves the tiles without room
    /// for a later render.
    waits_for_first_use: bool,
    /// An exact render's right to grow it.
    pass: Option<Pass>,
    /// The gate or the GPU refused that render a growth.
    room_refused: bool,
    member: u64,
    /// The layers a shrink keeps. New rects go below it, and the texture shrinks once the
    /// layers above are empty.
    drain_to: Option<u32>,
    /// When the GPU last refused the texture of a shrink.
    shrink_refused: Option<Instant>,
    /// The layers a longer trail is expected to fill, until it has.
    expected_layers: Option<u32>,
    /// The most rows in shelves since [`Self::reset_peak`], or 0 while the trail fills.
    peak_rows: u64,
    /// The most bytes a render copies to a larger texture while its tiles have room.
    growth_step: u64,
    /// The most bytes to ask for; it comes down as the GPU refuses.
    ceiling: u64,
    last_refusal: Option<Instant>,
    smallest_logged_refusal: u64,
}

impl Drop for Atlas {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.give_back(self.bytes(self.size, self.layers));
            budget.leave(self.member);
        }
    }
}

struct Shelf {
    layer: u32,
    y: u32,
    height: u32,
    columns: FreeRuns,
}

/// The atlas's next texture. The GPU has it once its error scopes report no error: on
/// native backends at once, in browsers some time later. It is in use once every layer is copied.
struct PendingGrowth {
    texture: wgpu::Texture,
    size: (u32, u32),
    layers: u32,
    granted: bool,
    /// The texture's first use, off the render thread. A growth that tiles need right away has none.
    first_use: FirstUse,
    /// The layers whose texels it lacks, among them those with a tile placed since their copy.
    uncopied: BTreeSet<u32>,
    /// The layers no tile was in, which wgpu would otherwise all clear in the first draw.
    uncleared: Vec<u32>,
    /// How many layers it lacked after the last step.
    left: usize,
    /// What it needs over what the atlas held when it was asked.
    reserved: Reservation,
    refusal: Pin<Box<dyn Future<Output = Option<wgpu::Error>> + Send>>,
}

fn atlas_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    size: (u32, u32),
    layers: u32,
) -> wgpu::Texture {
    use wgpu::TextureUsages as U;
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: U::TEXTURE_BINDING | U::COPY_DST | U::COPY_SRC | U::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// The layers an atlas of `size` gets for `wanted` and at most `most`: never
/// one, and for a square atlas never a multiple of six.
///
/// wgpu-hal 30's GL backend picks a texture's target from its shape
/// (`is_cube_compatible`): one layer makes a plain 2D texture, a square
/// multiple of six a cube map, and a 2D array binding draws neither. From the
/// first wgpu release with `texture_binding_view_dimension` (gfx-rs/wgpu#8014)
/// the texture states its view and this rule goes.
fn atlas_layers(size: (u32, u32), wanted: u32, most: u32) -> u32 {
    let layers = wanted.max(2);
    if size.0 != size.1 || !layers.is_multiple_of(6) {
        layers
    } else if layers < most {
        layers + 1
    } else {
        layers - 1
    }
}

fn array_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

impl Atlas {
    /// Shelf heights are multiples of this, and of an eighth of the power of two
    /// below them where there is room.
    const SHELF_STEP: u32 = 16;
    /// A full atlas doubles its layers up to this many more, so a large one
    /// doesn't hold twice what its tiles need.
    const MOST_LAYERS_ADDED: u32 = 8;
    /// How long a live render waits for a pending texture's first use. More than one takes on a
    /// healthy GPU, since the windows of a frame the host gives once are lost after it.
    const LIVE_FIRST_USE_WAIT: Duration = Duration::from_millis(100);
    const GROWTH_RETRY_AFTER: Duration = Duration::from_secs(60);
    const SHRINK_RETRY_AFTER: Duration = Duration::from_secs(5);
    /// The most bytes one render copies to a smaller texture. Tests copy a layer a render, so a
    /// move takes them several renders too.
    const SHRINK_STEP: u64 = if cfg!(test) { 1 } else { 64 << 20 };
    /// The same for a larger one. A tile without room has the rest copied at once.
    const GROWTH_STEP: u64 = 256 << 20;

    fn new(
        device: &wgpu::Device,
        label: &'static str,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        limits: AtlasLimits,
        budget: Option<Arc<AtlasBudget>>,
    ) -> Self {
        let size = (size.0.min(limits.side), size.1.min(limits.side));
        let layers = atlas_layers(size, 2, limits.layers);
        let texture = atlas_texture(device, label, format, size, layers);
        let mut atlas = Self {
            label,
            format,
            view: array_view(&texture),
            texture,
            size,
            start_size: size,
            layers,
            rows: (0..layers).map(|_| FreeRuns::new(size.1)).collect(),
            shelves: Vec::new(),
            pending_growth: None,
            limits,
            member: 0,
            budget,
            exact: false,
            rereads: false,
            waits_for_first_use: false,
            pass: None,
            room_refused: false,
            drain_to: None,
            shrink_refused: None,
            expected_layers: None,
            peak_rows: 0,
            growth_step: Self::GROWTH_STEP,
            ceiling: u64::MAX,
            last_refusal: None,
            smallest_logged_refusal: u64::MAX,
        };
        if let Some(budget) = &atlas.budget {
            let held = atlas.bytes(size, layers);
            budget.take_unchecked(held);
            atlas.member = budget.join(held);
        }
        atlas
    }

    /// Whether [`Self::emptied`] takes less memory.
    fn gives_room(&self) -> bool {
        let size = self.start_size;
        let emptied = self.bytes(size, atlas_layers(size, 2, self.limits.layers));
        self.pending_growth.is_some() || self.bytes(self.size, self.layers) > emptied
    }

    /// An empty atlas in this one's place, at the size a new one has.
    fn emptied(&self, device: &wgpu::Device) -> Self {
        let (size, budget) = (self.start_size, self.budget.clone());
        let mut atlas = Self::new(device, self.label, self.format, size, self.limits, budget);
        (atlas.exact, atlas.rereads) = (self.exact, self.rereads);
        atlas.waits_for_first_use = self.waits_for_first_use;
        atlas
    }

    fn wanted_by_others(&self) -> bool {
        (self.budget.as_ref()).is_some_and(|b| b.others_want_more(self.member))
    }

    fn bytes(&self, size: (u32, u32), layers: u32) -> u64 {
        let texel = u64::from(self.format.block_copy_size(None).unwrap_or(4));
        u64::from(size.0) * u64::from(size.1) * u64::from(layers) * texel
    }

    /// Room for `width` x `height` texels: x, y and layer. `None` when the
    /// atlas is full or the GPU hasn't answered a request to grow yet.
    fn place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Option<[u32; 3]> {
        let width = width.max(1);
        let height = height.max(1);
        let rows = height
            .next_multiple_of(Self::SHELF_STEP)
            .min(self.limits.side)
            .max(height);
        // More rects share the higher shelf, where the free rows allow one.
        let shared = rows.next_multiple_of(((1 << rows.ilog2()) / 8).max(1));
        loop {
            let at = self.place_in_shelves(width, shared);
            if let Some(at) = at.or_else(|| self.place_in_shelves(width, rows)) {
                if let Some(next) = &mut self.pending_growth {
                    next.uncopied.insert(at[2]);
                    next.uncleared.retain(|&layer| layer != at[2]);
                }
                return Some(at);
            }
            // A drain to fewer layers than the budget asks for ends when the tiles need the room.
            let share = self.layers_in_share();
            if self.drain_to.is_some_and(|kept| kept < share) {
                self.drain_to = (share < self.layers).then_some(share);
                self.pending_growth
                    .take_if(|next| next.layers < self.layers);
                self.peak_rows = u64::from(self.layers) * u64::from(self.size.1);
                continue;
            }
            if !self.grow(device, queue, width, rows) {
                return None;
            }
        }
    }

    fn place_in_shelves(&mut self, width: u32, rows: u32) -> Option<[u32; 3]> {
        // Layers past the count of a pending texture or a drain are dropped when it lands.
        let pending = self.pending_growth.as_ref().map(|next| next.layers);
        let layers = (pending.into_iter().chain(self.drain_to)).fold(self.layers, u32::min);
        // The lowest shelf up to a quarter higher takes the rect. With shelves for one
        // height each, most of a wide layer stays empty.
        let fits = |s: &&mut Shelf| {
            (rows..=rows + rows / 4).contains(&s.height)
                && s.layer < layers
                && s.columns.fits(width)
        };
        if let Some(shelf) = (self.shelves.iter_mut())
            .filter(fits)
            .min_by_key(|s| s.height)
        {
            let x = shelf.columns.allocate(width)?;
            return Some([x, shelf.y, shelf.layer]);
        }
        if width > self.size.0 {
            return None;
        }
        let (layer, y) = (0..layers)
            .find_map(|layer| Some((layer, self.rows[layer as usize].allocate(rows)?)))?;
        let mut columns = FreeRuns::new(self.size.0);
        let x = columns.allocate(width)?;
        self.shelves.push(Shelf {
            layer,
            y,
            height: rows,
            columns,
        });
        Some([x, y, layer])
    }

    /// Gives back what [`Self::place`] gave for a rect `width` wide.
    fn free(&mut self, at: [u32; 3], width: u32) {
        let held = |s: &Shelf| s.layer == at[2] && s.y == at[1];
        let Some(i) = self.shelves.iter().position(held) else {
            return;
        };
        self.shelves[i].columns.deallocate(at[0], width.max(1));
        if self.shelves[i].columns.is_whole(self.size.0) {
            let shelf = self.shelves.swap_remove(i);
            self.rows[shelf.layer as usize].deallocate(shelf.y, shelf.height);
        }
    }

    /// Widens the layers so a rect `width` wide fits. Call it before the atlas fills: wider
    /// layers hold fewer rects, so once it is full [`Self::grow`] refuses while shelves exist.
    fn widen(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32) {
        if width.next_power_of_two().min(self.limits.side) > self.size.0 {
            self.grow(device, queue, width, 1);
        }
    }

    /// The number of layers up to and including the last one with a shelf.
    fn used_layers(&self) -> u32 {
        self.shelves.iter().map(|s| s.layer + 1).max().unwrap_or(0)
    }

    /// Whether the atlas gives layers up for another running one that wants more. In an editor it
    /// doesn't, since an exact render doesn't need another one's room.
    fn yields(&self) -> bool {
        !self.exact && !self.rereads && self.wanted_by_others()
    }

    /// The most layers of the current size the atlas may keep: those in its share while it
    /// [yields](Self::yields), else all.
    fn layers_in_share(&self) -> u32 {
        let share = (self.budget.as_ref())
            .filter(|_| self.yields())
            .map_or(u64::MAX, |b| b.share(self.member));
        u32::try_from(share / self.bytes(self.size, 1)).unwrap_or(u32::MAX)
    }

    fn note_refusal(&self) {
        if let Some(budget) = &self.budget {
            budget.update(self.member, |d| d.refused = Some(Instant::now()));
        }
    }

    fn reset_peak(&mut self) {
        self.peak_rows = 0;
    }

    fn note_peak(&mut self) {
        let rows = self.shelves.iter().map(|s| u64::from(s.height)).sum();
        self.peak_rows = self.peak_rows.max(rows);
    }

    /// The layers the peak needs and a quarter more, if that frees at least a quarter of the atlas.
    fn peak_layers(&self) -> Option<u32> {
        let rows = self.peak_rows + self.peak_rows / 4;
        let needed = rows.div_ceil(u64::from(self.size.1)) as u32 + 1;
        let frees = u64::from(needed) * 4 <= u64::from(self.layers) * 3;
        (self.peak_rows > 0 && frees).then_some(needed)
    }

    fn drain_to_peak(&mut self) {
        self.drain_to = self.peak_layers().or(self.drain_to);
    }

    /// Expects each frame of a trail of `frames` to take the rows that `filled` frames take now,
    /// and half more, since every texture it has to make later is a slow render.
    fn expect_trail(&mut self, filled: u32, frames: u32) {
        let rows: u64 = self.shelves.iter().map(|s| u64::from(s.height)).sum();
        let rows = rows * u64::from(frames) / u64::from(filled.max(1));
        let layers = (rows + rows / 2).div_ceil(u64::from(self.size.1)) as u32;
        self.drain_to = None;
        self.expected_layers = Some(layers);
    }

    /// Whether the whole layers left could fill before a larger texture has every copy.
    fn nearly_full(&self) -> bool {
        let free = (self.rows.iter()).filter(|rows| rows.is_whole(self.size.1));
        let copies = self
            .bytes(self.size, self.layers)
            .div_ceil(self.growth_step);
        let margin = u64::from(self.layers / 8) + copies + 1;
        (free.count() as u64) < margin.min(u64::from(self.layers / 2).max(1))
    }

    /// Resizes the atlas ahead of need, a few layers a render. Call it once a render, before
    /// the render places tiles.
    ///
    /// A live atlas grows when it is nearly full. It drains to what it needs, and at most its
    /// share, only while another one on the device wants more. Any atlas shrinks once a drain's
    /// layers are empty.
    fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(budget) = &self.budget {
            budget.update(self.member, |d| d.last_render = Instant::now());
        }
        if self.pending_growth.is_none() {
            let drain = if self.rereads {
                self.drain_to
            } else {
                self.peak_layers().filter(|_| self.yields())
            };
            let wanted = drain.unwrap_or(self.layers).min(self.layers_in_share());
            let kept = atlas_layers(self.size, wanted, self.layers);
            self.drain_to = (kept < self.layers).then_some(kept);
            let started = match self.drain_to {
                Some(kept) => self.start_shrink(device, kept),
                None => self.start_planned_growth(device),
            };
            if !started {
                return;
            }
            if let Some(next) = &mut self.pending_growth {
                next.first_use = FirstUse::start(&next.texture);
            }
        }
        let shrinks = (self.pending_growth.as_ref()).is_some_and(|next| next.layers < self.layers);
        let step = if shrinks {
            Self::SHRINK_STEP
        } else {
            self.growth_step
        };
        self.clear_pending(device, queue, step);
        let _ = self.move_to_pending(device, queue, step, true);
    }

    /// Asks for the texture of a drain to `kept` layers once the layers above are empty.
    fn start_shrink(&mut self, device: &wgpu::Device, kept: u32) -> bool {
        let resting = |at: Instant| at.elapsed() < Self::SHRINK_RETRY_AFTER;
        if self.used_layers() > kept || self.shrink_refused.is_some_and(resting) {
            return false;
        }
        self.request_texture(device, self.size, kept, 0);
        true
    }

    /// In a live host, asks for the layers the trail is expected to fill once the atlas is nearly
    /// full, or for a step more than it has. It asks for nothing if the budget leaves less than an
    /// eighth: the tiles ask when they need the room.
    fn start_planned_growth(&mut self, device: &wgpu::Device) -> bool {
        self.expected_layers
            .take_if(|&mut wanted| wanted <= self.layers);
        let wanted = self.expected_layers.unwrap_or(0).max(self.next_step());
        let least = self.layers + self.layers.div_ceil(8);
        !self.rereads
            && self.nearly_full()
            && self.most_layers(self.size) >= least
            && self.request_layers(device, self.size, 0, wanted)
    }

    /// The layers to grow to. A live host takes larger steps, so few of its renders copy the atlas.
    fn next_step(&self) -> u32 {
        let quarter = self.layers.div_ceil(4);
        let doubled = self.layers.min(Self::MOST_LAYERS_ADDED);
        self.layers
            + match (self.exact, self.rereads) {
                (true, _) => quarter.min(Self::MOST_LAYERS_ADDED),
                (false, true) => doubled,
                (false, false) => quarter.max(doubled),
            }
    }

    /// Asks the GPU for the texture that replaces this one, `reserved` bytes larger.
    fn request_texture(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        layers: u32,
        reserved: u64,
    ) {
        let reserved = Reservation {
            budget: self.budget.clone(),
            bytes: reserved,
        };
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = atlas_texture(device, self.label, self.format, size, layers);
        let out_of_memory = out_of_memory.pop();
        let validation = validation.pop();
        let uncopied: BTreeSet<u32> = self.shelves.iter().map(|s| s.layer).collect();
        let uncleared = (0..layers).filter(|l| !uncopied.contains(l)).collect();
        self.pending_growth = Some(PendingGrowth {
            texture,
            size,
            layers,
            granted: false,
            first_use: FirstUse::default(),
            left: uncopied.len(),
            uncopied,
            uncleared,
            reserved,
            refusal: Box::pin(async move { out_of_memory.await.or(validation.await) }),
        });
    }

    /// The bytes the budget or the gate leaves this atlas, with those it holds.
    fn budgeted(&self) -> u64 {
        match (&self.pass, &self.budget) {
            (Some(pass), _) => pass.most_bytes(),
            (None, Some(budget)) => {
                let held = self.bytes(self.size, self.layers);
                budget.most_for(self.member, held, self.exact)
            }
            (None, None) => u64::MAX,
        }
    }

    /// The most layers of `size` the limits, the GPU's last refusal and the budget leave.
    fn most_layers(&self, size: (u32, u32)) -> u32 {
        let bytes = (self.limits.bytes.min(self.ceiling)).min(self.budgeted());
        u64::from(self.limits.layers).min(bytes / self.bytes(size, 1)) as u32
    }

    /// Asks for a texture of `wanted` layers, or as many as the limits and the budget leave.
    /// `false` when that is no growth or would drop a layer in use. Fewer than `needed` layers
    /// count as a refusal.
    fn request_layers(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        needed: u32,
        wanted: u32,
    ) -> bool {
        let held = self.bytes(self.size, self.layers);
        if let Some(budget) = self.budget.as_ref().filter(|_| !self.exact) {
            let missing = (u64::from(needed) * self.bytes(size, 1)).saturating_sub(held);
            budget.empty_idle(device, Atlases::IDLE_AFTER, || budget.room() >= missing);
        }
        if u64::from(needed) * self.bytes(size, 1) > self.budgeted() {
            self.note_refusal();
            self.room_refused = true;
        }
        let most = self.most_layers(size);
        let layers = atlas_layers(size, wanted.min(most), most);
        if layers > most
            || layers < self.used_layers()
            || (layers <= self.layers && size == self.size)
        {
            return false;
        }
        // Another instance may have taken the room since it was read.
        let reserved = self.bytes(size, layers).saturating_sub(held);
        if let Some(budget) = &self.budget {
            if self.exact {
                let enough = || budget.room() >= reserved;
                budget.empty_idle(device, Atlases::IDLE_AFTER, enough);
                if let Some(pass) = &mut self.pass {
                    let granted = pass.take(reserved, &budget.held) || {
                        // Every idle atlas goes before a render that runs beside others is refused.
                        let room = pass.room_for(reserved);
                        budget.empty_idle(device, Duration::ZERO, || budget.held() <= room);
                        pass.take(reserved, &budget.held)
                    };
                    if !granted {
                        self.room_refused = true;
                        return false;
                    }
                } else {
                    budget.take_unchecked(reserved);
                }
            } else if !budget.take(reserved) {
                self.note_refusal();
                return false;
            }
        }
        self.request_texture(device, size, layers, reserved);
        true
    }

    /// Grows the layers to fit `width` x `rows`, dropping empty ones the limits
    /// leave no room for, or adds layers when they already fit. `false` at the
    /// limit, after a refusal, or while the GPU's answer is pending or, in a
    /// live render, the texture's first use is overdue. Any other growth under way is
    /// finished at once, since a tile waits for it.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, rows: u32) -> bool {
        loop {
            if self.pending_growth.is_none() {
                let retry = |last: Instant| last.elapsed() >= Self::GROWTH_RETRY_AFTER;
                if self.last_refusal.is_some_and(retry) {
                    self.last_refusal = None;
                    self.ceiling = u64::MAX;
                }
                let side = self.limits.side;
                if width > side || rows > side {
                    return false;
                }
                // The height grows to the rows asked, unrounded, so the
                // tallest windows fill a layer.
                let size = (
                    self.size.0.max(width.next_power_of_two().min(side)),
                    self.size.1.max(rows),
                );
                let (needed, wanted) = if size == self.size {
                    (self.layers + 1, self.next_step())
                } else {
                    (self.layers, self.layers)
                };
                if !self.request_layers(device, size, needed, wanted) {
                    self.room_refused |= self.last_refusal.is_some();
                    return false;
                }
            }
            match self.move_to_pending(device, queue, u64::MAX, false) {
                Poll::Pending => return false,
                Poll::Ready(true) => return true,
                Poll::Ready(false) => continue,
            }
        }
    }

    /// Clears up to `step` bytes of the pending texture's empty layers.
    fn clear_pending(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, step: u64) {
        let layer_bytes = self.bytes(self.size, 1);
        let Some(next) = self.pending_growth.as_mut().filter(|next| next.granted) else {
            return;
        };
        let count = usize::try_from(step.div_ceil(layer_bytes)).unwrap_or(usize::MAX);
        let mut encoder = device.create_command_encoder(&Default::default());
        for layer in next.uncleared.drain(..count.min(next.uncleared.len())) {
            let view = next.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("segcam clear atlas layer"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Copies up to `step` bytes of layers to the pending texture, and moves the atlas to it
    /// once it has them all, with `cleared` only once its empty layers are cleared too. Only
    /// without `cleared` it waits for the texture's first use, as long as the render may.
    /// `Ready(false)` when the GPU refused the texture.
    fn move_to_pending(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        step: u64,
        cleared: bool,
    ) -> Poll<bool> {
        let layer_bytes = self.bytes(self.size, 1);
        let next = (self.pending_growth.as_mut()).expect("the caller requested a texture");
        let mut refusal = None;
        if !next.granted {
            let over = if cleared {
                next.first_use.is_over()
            } else if self.waits_for_first_use {
                next.first_use.wait();
                true
            } else {
                next.first_use.wait_timeout(Self::LIVE_FIRST_USE_WAIT)
            };
            if !over {
                return Poll::Pending;
            }
            let answer = (next.refusal.as_mut()).poll(&mut Context::from_waker(Waker::noop()));
            let Poll::Ready(answer) = answer else {
                return Poll::Pending;
            };
            next.granted = answer.is_none();
            refusal = answer;
        }
        if next.granted {
            // The layers that got tiles since the last step come on top, so each step gets on.
            let step = usize::try_from(step.div_ceil(layer_bytes)).unwrap_or(usize::MAX);
            next.left = next.left.min(next.uncopied.len()).saturating_sub(step);
            let count = next.uncopied.len().saturating_sub(next.left);
            let layers: Vec<u32> = next.uncopied.iter().copied().take(count).collect();
            let mut encoder = device.create_command_encoder(&Default::default());
            for run in layers.chunk_by(|a, b| a + 1 == *b) {
                let origin = wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: run[0],
                };
                let at = |texture| wgpu::TexelCopyTextureInfo {
                    origin,
                    ..wgpu::Texture::as_image_copy(texture)
                };
                encoder.copy_texture_to_texture(
                    at(&self.texture),
                    at(&next.texture),
                    wgpu::Extent3d {
                        width: self.size.0,
                        height: self.size.1,
                        depth_or_array_layers: run.len() as u32,
                    },
                );
            }
            queue.submit(Some(encoder.finish()));
            next.uncopied.retain(|layer| !layers.contains(layer));
            if !next.uncopied.is_empty() || cleared && !next.uncleared.is_empty() {
                return Poll::Pending;
            }
        }
        let mut next = self.pending_growth.take().expect("polled above");
        let (held, asked) = (
            self.bytes(self.size, self.layers),
            self.bytes(next.size, next.layers),
        );
        let shrinks = next.size == self.size && next.layers < self.layers;
        if let Some(e) = refusal {
            next.texture.destroy();
            if shrinks {
                self.shrink_refused = Some(Instant::now());
                return Poll::Ready(false);
            }
            // Half the step next. Under an eighth of the atlas it isn't
            // worth a copy. A refusal at or below the held size stops
            // growth until the retry.
            let step = asked.saturating_sub(held) / 2;
            self.ceiling = if asked <= held {
                0
            } else {
                held + if step < held / 8 { 0 } else { step }
            };
            self.last_refusal = Some(Instant::now());
            if asked < self.smallest_logged_refusal {
                self.smallest_logged_refusal = asked;
                eprintln!(
                    "segcam Motion: the GPU refused {} of {} MB, it holds {} MB ({e})",
                    self.label,
                    asked >> 20,
                    held >> 20
                );
            }
            return Poll::Ready(false);
        }
        let kept = self.layers.min(next.layers);
        self.rows.truncate(kept as usize);
        for rows in &mut self.rows {
            rows.deallocate(self.size.1, next.size.1 - self.size.1);
        }
        for shelf in &mut self.shelves {
            shelf
                .columns
                .deallocate(self.size.0, next.size.0 - self.size.0);
        }
        self.rows
            .extend((kept..next.layers).map(|_| FreeRuns::new(next.size.1)));
        self.view = array_view(&next.texture);
        // A browser otherwise holds the old texture until its garbage
        // collector runs.
        std::mem::replace(&mut self.texture, next.texture).destroy();
        (self.size, self.layers) = (next.size, next.layers);
        // The reserved bytes are the atlas's now. A smaller atlas gives back the rest.
        next.reserved.bytes = held.saturating_sub(asked);
        if shrinks {
            (self.drain_to, self.shrink_refused) = (None, None);
        }
        if let Some(budget) = &self.budget {
            budget.update(self.member, |d| (d.held, d.refused) = (asked, None));
        }
        Poll::Ready(true)
    }

    /// Texels in shelves, of the texels the atlas has.
    fn usage(&self) -> (u64, u64) {
        let width = u64::from(self.size.0);
        let rows: u64 = self.shelves.iter().map(|s| u64::from(s.height)).sum();
        let held = width * u64::from(self.size.1) * u64::from(self.layers);
        (rows * width, held)
    }
}

/// The two atlases a drawer keeps: tile pixels and title bars.
struct Atlases {
    tiles: Atlas,
    bars: Atlas,
    /// From the start of a render until its draw is submitted.
    rendering: bool,
    last_render: Instant,
    /// Another instance's render emptied the tile atlas since this one's last render.
    tiles_lost: bool,
}

impl Atlases {
    /// Replaces each atlas that grew and is empty by now with one of the starting size, if another
    /// instance was refused room. An exact render keeps its atlas, which the gate counts.
    fn give_up_unused(&mut self, device: &wgpu::Device) {
        if self.tiles.exact || !self.tiles.wanted_by_others() {
            return;
        }
        for atlas in [&mut self.tiles, &mut self.bars] {
            if atlas.shelves.is_empty() && atlas.gives_room() {
                *atlas = atlas.emptied(device);
            }
        }
    }

    /// How long after its last render an instance in an editor counts as idle, so clips that
    /// play together don't empty each other's atlases.
    const IDLE_AFTER: Duration = Duration::from_secs(10);

    /// How long after its last render an instance in a live host counts as stopped: its clip isn't
    /// playing, it is bypassed, or its picture holds still. A live host can't hand earlier frames
    /// over again, so its trail starts over once another instance needed the room.
    const STOPPED_AFTER: Duration = Duration::from_secs(3);

    /// Whether another instance may empty the tile atlas, `idle_for` after its last render. In an
    /// editor it isn't idle before [`Self::IDLE_AFTER`] once that render was live. In a live host
    /// it is after [`Self::STOPPED_AFTER`].
    fn is_idle(&self, idle_for: Duration) -> bool {
        let idle_for = match (self.tiles.exact, self.tiles.rereads) {
            (true, _) => idle_for,
            (false, true) => idle_for.max(Self::IDLE_AFTER),
            (false, false) => Self::STOPPED_AFTER,
        };
        let in_use = self.rendering || self.tiles.pass.is_some();
        !in_use && self.last_render.elapsed() >= idle_for
    }
}

/// What the gate counts for a render of the instance with `atlases`.
struct InstanceRoom<'a> {
    shared: &'a SwarmPipelines,
    atlases: &'a Mutex<Atlases>,
}

impl TileRoom for InstanceRoom<'_> {
    fn held(&self) -> u64 {
        self.shared.tile_budget.held()
    }

    fn own(&self) -> u64 {
        let tiles = &lock(self.atlases).tiles;
        tiles.bytes(tiles.size, tiles.layers)
    }

    fn empty_idle(&self, bytes: u64) {
        let budget = &self.shared.tile_budget;
        // Its own atlas stays.
        lock(self.atlases).rendering = true;
        budget.empty_idle(&self.shared.device, Duration::ZERO, || {
            budget.held() <= bytes
        });
        lock(self.atlases).rendering = false;
    }
}

/// Where a tile's pixels and title bar sit in the atlases: x, y and layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    /// `None` where the tile had no frame to be cut from.
    tile_at: Option<[u32; 3]>,
    tile_width: u32,
    bar_at: [u32; 3],
    bar_width: i32,
}

#[cfg(test)]
impl Slot {
    /// Where the tile's pixels sit, if it has any.
    pub(crate) fn tile_at(&self) -> Option<[u32; 3]> {
        self.tile_at
    }
}

/// One frame's tiles in the atlases; dropping it frees the room.
pub struct AtlasAllocation {
    atlases: Arc<Mutex<Atlases>>,
    pub slots: Vec<Slot>,
}

impl Drop for AtlasAllocation {
    fn drop(&mut self) {
        let mut atlases = self.atlases.lock().unwrap_or_else(|e| e.into_inner());
        for slot in &self.slots {
            if let Some(at) = slot.tile_at {
                atlases.tiles.free(at, slot.tile_width);
            }
            atlases.bars.free(slot.bar_at, slot.bar_width as u32);
        }
    }
}

/// Must match `Globals` in swarm_pass.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Globals {
    canvas: [i32; 2],
    frame_size: [i32; 2],
    flags: u32,
    depth: u32,
    window_count: u32,
    title_height: i32,
    bar_height: i32,
    corner_min_offset: i32,
    corner_size: i32,
    reach: i32,
    scale: f32,
    radius: f32,
    inner_coverage: f32,
    sigma: f32,
    offset_y: f32,
    opacity: f32,
    edge_shade: f32,
    _padding: u32,
    mask_size: [i32; 2],
    /// WebGL2 binds uniforms in steps of 16 bytes.
    _tail: [u32; 2],
}

/// Must match `WindowInstance` in swarm_pass.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WindowInstance {
    window: [i32; 4],
    clipped: [i32; 4],
    tile: [i32; 4],
    bar: [i32; 4],
    order: u32,
}

/// The pipelines that blend windows into a target of one format.
struct Compose {
    format: wgpu::TextureFormat,
    backdrop: wgpu::RenderPipeline,
    body: wgpu::RenderPipeline,
    window: wgpu::RenderPipeline,
}

/// The pipelines that draw Overlay or a matte into a target of one format.
struct MarkCompose {
    format: wgpu::TextureFormat,
    backdrop: wgpu::RenderPipeline,
    /// Gives the windows' rounded corners depth, so they cover older marks.
    corners: wgpu::RenderPipeline,
    marks: wgpu::RenderPipeline,
}

const WINDOW_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Sint32x4, 1 => Sint32x4, 2 => Sint32x4, 3 => Sint32x4, 4 => Uint32
];

/// The pipeline that writes the composite out in one format and layout.
struct Output {
    format: wgpu::TextureFormat,
    entry: &'static str,
    pipeline: wgpu::RenderPipeline,
}

/// What every drawer on one device shares: the shader, the layouts and the
/// pipelines made so far.
pub struct SwarmPipelines {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    draw_layout: wgpu::BindGroupLayout,
    composed_layout: wgpu::BindGroupLayout,
    compose: Mutex<Vec<Arc<Compose>>>,
    marks: Mutex<Vec<Arc<MarkCompose>>>,
    outputs: Mutex<Vec<Arc<Output>>>,
    cut: TileCut,
    /// [`font::atlas`], which Overlay's labels read.
    glyphs: wgpu::TextureView,
    /// The luma grid pass on this device, which live sources whose frames are textures use.
    grid: std::sync::OnceLock<Arc<crate::grid_pass::GridPass>>,
    /// What the tile atlases of every instance on this device may hold together.
    tile_budget: Arc<AtlasBudget>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The canvas depth as the shaders number it: 0 for 8 bit, 1 for 16, 2 for
/// float.
fn depth_index<C: Channel>() -> u32 {
    match size_of::<C>() {
        1 => 0,
        2 => 1,
        _ => 2,
    }
}

/// What a canvas of `depth` is blended in on `device` unless told otherwise:
/// 8-bit canvases in 8 bits, the others in 32-bit float where the device
/// blends it and in half float where it doesn't.
fn own_composite(device: &wgpu::Device, depth: u32) -> Composite {
    let float_blend = wgpu::Features::FLOAT32_BLENDABLE;
    match depth {
        0 => Composite::Unorm8,
        _ if device.features().contains(float_blend) => Composite::Float,
        _ => Composite::HalfFloat,
    }
}

/// What Overlay and the mattes are drawn in at `depth`: the host's 8 bits, or 32-bit
/// float, which holds 16-bit and float pixels exactly. Nothing is blended, so the device
/// doesn't need float blending.
fn marks_composite(depth: u32) -> Composite {
    match depth {
        0 => Composite::Unorm8,
        _ => Composite::Float,
    }
}

/// [`font::atlas`] as an `R8Unorm` texture.
fn glyph_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: font::ATLAS_WIDTH as u32,
        height: font::GLYPH_HEIGHT as u32,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("segcam glyph atlas"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &font::atlas(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width),
            rows_per_image: None,
        },
        size,
    );
    texture.create_view(&Default::default())
}

/// The format and fragment entry point that write a canvas of `depth` as the
/// host stores it.
fn host_output(depth: u32) -> (wgpu::TextureFormat, &'static str) {
    use wgpu::TextureFormat as F;
    match depth {
        0 => (F::Rgba8Unorm, "fs_pack"),
        1 => (F::Rgba16Uint, "fs_pack_16"),
        _ => (F::Rgba32Float, "fs_pack"),
    }
}

impl SwarmPipelines {
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The luma grid pass on this device.
    pub(crate) fn grid_pass(&self) -> Arc<crate::grid_pass::GridPass> {
        let pass = self
            .grid
            .get_or_init(|| crate::grid_pass::GridPass::new(&self.device, &self.queue));
        pass.clone()
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Arc<Self> {
        let source = concat!(
            include_str!("swarm_pass.wgsl"),
            include_str!("output_pass.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("segcam swarm pass"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        use wgpu::TextureSampleType::{Float, Uint};
        use wgpu::TextureViewDimension::{D2, D2Array};
        let texture = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let unfiltered = Float { filterable: false };
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("segcam swarm pass"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(1, unfiltered, D2Array),
                texture(2, unfiltered, D2Array),
                texture(3, unfiltered, D2),
                texture(4, unfiltered, D2),
                texture(5, Uint, D2),
                texture(6, unfiltered, D2),
                texture(7, unfiltered, D2),
                texture(8, unfiltered, D2),
            ],
        });
        let composed_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("segcam swarm pass composed"),
            entries: &[texture(0, unfiltered, D2)],
        });
        #[cfg(not(target_arch = "wasm32"))]
        let card = vfx_core::device::memory(device);
        // A page doesn't render many frames at once, so nothing enters the gate.
        #[cfg(target_arch = "wasm32")]
        let card = None;
        Arc::new(Self {
            device: device.clone(),
            queue: queue.clone(),
            module,
            draw_layout,
            composed_layout,
            compose: Mutex::new(Vec::new()),
            marks: Mutex::new(Vec::new()),
            outputs: Mutex::new(Vec::new()),
            cut: TileCut::new(device),
            glyphs: glyph_atlas(device, queue),
            grid: std::sync::OnceLock::new(),
            tile_budget: Arc::new(AtlasBudget::with_gate(
                SwarmPass::TILE_BUDGET_BYTES,
                SwarmPass::gate_limit(card),
            )),
        })
    }

    #[cfg(test)]
    pub(crate) fn tile_budget(&self) -> &AtlasBudget {
        &self.tile_budget
    }

    /// Builds the pipelines of a draw with a readback at depth `C` in that
    /// depth's own composite, which the first such draw otherwise does.
    pub fn prepare<C: Channel>(&self) {
        let depth = depth_index::<C>();
        self.compose(own_composite(&self.device, depth).format());
        self.mark_compose(marks_composite(depth).format());
        let (format, entry) = host_output(depth);
        self.output(format, entry);
    }

    /// Builds the pipelines that copy a composite into an RGBA8 or RGBA32F
    /// host frame, which the first draw into such a frame otherwise does.
    pub fn prepare_frame_outputs(&self) {
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba32Float,
        ] {
            self.output(format, "fs_frame");
        }
    }

    /// A pipeline drawing one instance a row of `instances`, or none without them.
    fn pipeline(
        &self,
        (vertex, fragment): (&str, &str),
        instances: Option<(&[wgpu::VertexAttribute], usize)>,
        format: wgpu::TextureFormat,
        blend: Option<wgpu::BlendState>,
        depth_buffer: Option<(wgpu::CompareFunction, bool)>,
        write_mask: wgpu::ColorWrites,
    ) -> wgpu::RenderPipeline {
        // An output reads the composite, which the compose pipelines draw
        // into and so can't have bound.
        let groups: &[Option<&wgpu::BindGroupLayout>] = match depth_buffer {
            Some(_) => &[Some(&self.draw_layout)],
            None => &[Some(&self.draw_layout), Some(&self.composed_layout)],
        };
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("segcam swarm pass"),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
        let buffers = instances.map(|(attributes, stride)| wgpu::VertexBufferLayout {
            array_stride: stride as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes,
        });
        let buffers = [buffers];
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: if buffers[0].is_some() { &buffers } else { &[] },
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth_buffer.map(|(compare, write)| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    fn compose(&self, format: wgpu::TextureFormat) -> Arc<Compose> {
        let mut made = lock(&self.compose);
        if let Some(compose) = made.iter().find(|c| c.format == format) {
            return compose.clone();
        }
        const ALL: wgpu::ColorWrites = wgpu::ColorWrites::ALL;
        use wgpu::CompareFunction::{Always, Less};
        let over = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let windows = Some((&WINDOW_ATTRIBUTES[..], size_of::<WindowInstance>()));
        let compose = Arc::new(Compose {
            format,
            backdrop: self.pipeline(
                ("vs_fullscreen", "fs_backdrop"),
                None,
                format,
                None,
                Some((Always, false)),
                ALL,
            ),
            body: self.pipeline(
                ("vs_body", "fs_body"),
                windows,
                format,
                None,
                Some((Less, true)),
                ALL,
            ),
            window: self.pipeline(
                ("vs_window", "fs_window"),
                windows,
                format,
                over,
                Some((Less, false)),
                ALL,
            ),
        });
        made.push(compose.clone());
        compose
    }

    /// The marks draw in the order given and replace what is under them. They share the
    /// windows' render pass, and its depth buffer rejects what newer windows cover.
    fn mark_compose(&self, format: wgpu::TextureFormat) -> Arc<MarkCompose> {
        let mut made = lock(&self.marks);
        if let Some(compose) = made.iter().find(|c| c.format == format) {
            return compose.clone();
        }
        use wgpu::ColorWrites;
        let untested = Some((wgpu::CompareFunction::Always, false));
        let uncovered = Some((wgpu::CompareFunction::Less, false));
        let windows = Some((&WINDOW_ATTRIBUTES[..], size_of::<WindowInstance>()));
        let marks = Some((&MARK_ATTRIBUTES[..], size_of::<MarkInstance>()));
        let compose = Arc::new(MarkCompose {
            format,
            backdrop: self.pipeline(
                ("vs_fullscreen", "fs_marks_backdrop"),
                None,
                format,
                None,
                untested,
                ColorWrites::ALL,
            ),
            corners: self.pipeline(
                ("vs_corners", "fs_corners"),
                windows,
                format,
                None,
                Some((wgpu::CompareFunction::Less, true)),
                ColorWrites::empty(),
            ),
            marks: self.pipeline(
                ("vs_mark", "fs_mark"),
                marks,
                format,
                None,
                uncovered,
                ColorWrites::ALL,
            ),
        });
        made.push(compose.clone());
        compose
    }

    fn output(&self, format: wgpu::TextureFormat, entry: &'static str) -> Arc<Output> {
        let mut made = lock(&self.outputs);
        let same = |o: &&Arc<Output>| o.format == format && o.entry == entry;
        if let Some(output) = made.iter().find(same) {
            return output.clone();
        }
        let output = Arc::new(Output {
            format,
            entry,
            pipeline: self.pipeline(
                ("vs_fullscreen", entry),
                None,
                format,
                None,
                None,
                wgpu::ColorWrites::ALL,
            ),
        });
        made.push(output.clone());
        output
    }
}

/// The textures one canvas size and composite format draws through.
struct Targets {
    size: (u32, u32),
    format: wgpu::TextureFormat,
    composed: wgpu::TextureView,
    depth_buffer: wgpu::TextureView,
    composed_bind: wgpu::BindGroup,
    readback: Option<Readback>,
}

/// The canvas as the host stores it, and the buffer it is read back through.
pub struct Readback {
    size: (u32, u32),
    format: wgpu::TextureFormat,
    packed: wgpu::TextureView,
    texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    padded_row: u32,
}

impl Readback {
    /// Copies the mapped buffer into `out` and unmaps it. An error where
    /// `out` isn't the canvas it was made for.
    pub fn copy_into<C: Channel>(&self, out: &mut ViewMut<C>) -> Result<(), DrawError> {
        let same_canvas = self.size == (out.width as u32, out.height as u32)
            && self.format == host_output(depth_index::<C>()).0;
        if !same_canvas {
            return Err(DrawError::NoReadback);
        }
        let mapped = self.buffer.slice(..).get_mapped_range();
        let copied = mapped.map_err(DrawError::MappedRange).map(|mapped| {
            let mapped: &[u8] = &mapped;
            let row = out.width as usize * size_of::<Argb<C>>();
            let threads =
                vfx_plugin::vfx_host::worker_threads().clamp(1, out.height.max(1) as usize);
            let bands = Mutex::new(out.bands(threads));
            vfx_plugin::vfx_host::on_workers(threads, || {
                while let Some(mut band) = bands.lock().ok().and_then(|mut bands| bands.pop()) {
                    for y in band.rows() {
                        let at = y as usize * self.padded_row as usize;
                        let bytes: &mut [u8] = bytemuck::cast_slice_mut(band.row_mut(y));
                        bytes.copy_from_slice(&mapped[at..at + row]);
                    }
                }
            });
        });
        self.buffer.unmap();
        copied
    }
}

/// The frame a draw reads for the source backdrop, live windows and the marks' backdrop.
pub enum DrawFrame<'a, C> {
    None,
    /// Rows in RAM, staged into the frame texture.
    Rows(&'a View<'a, C>),
    /// An RGBA8 texture on this device holding the frame's ARGB bytes, of this width and
    /// height. An 8-bit canvas only.
    Texture(&'a wgpu::TextureView, (i32, i32)),
}

impl<C> Clone for DrawFrame<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for DrawFrame<'_, C> {}

impl<'a, C> From<Option<&'a View<'a, C>>> for DrawFrame<'a, C> {
    fn from(frame: Option<&'a View<'a, C>>) -> Self {
        frame.map_or(Self::None, Self::Rows)
    }
}

impl<C> DrawFrame<'_, C> {
    fn size(&self) -> Option<(i32, i32)> {
        match self {
            Self::None => None,
            Self::Rows(view) => Some((view.width, view.height)),
            Self::Texture(_, size) => Some(*size),
        }
    }
}

/// Where a tile cut reads its frame: rows in RAM, uploaded crop by crop at 8 bits, or an
/// RGBA8 texture holding the frame's ARGB bytes.
enum CutSource<'a, C> {
    Rows(&'a View<'a, C>),
    Texture(&'a wgpu::TextureView),
}

impl<C> Clone for CutSource<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for CutSource<'_, C> {}

/// The crops a tile cut reads from a frame in RAM: RGBA8 texels holding the frame's ARGB
/// bytes, at the crops' places in a texture of the frame's size.
struct CutFrame {
    size: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Scratch for one crop's 8 bit rows, reused from crop to crop.
    texels: Vec<u8>,
}

/// The frame as a texture, for the source backdrop and live windows.
struct FrameTexture {
    size: (u32, u32),
    depth: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// The frame's rows on their way into the texture, `padded_row` bytes
    /// apart. Made by the first draw that reads the whole frame.
    staging: Option<wgpu::Buffer>,
    padded_row: u32,
}

impl FrameTexture {
    /// Records the copy of the staged rows into the texture.
    fn copy_staged(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(staging) = &self.staging else {
            return;
        };
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: None,
                },
            },
            self.texture.as_image_copy(),
            self.texture.size(),
        );
    }
}

/// What one draw's compose pass records.
enum Content {
    Windows(Occlusion),
    Marks(Backdrop),
}

/// A texture of the motion matte, with its size.
struct MaskTexture {
    size: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// One draw's uploads, ready for its passes.
struct Draw {
    content: Content,
    bind: wgpu::BindGroup,
    instances: wgpu::Buffer,
    count: u32,
    /// How many boxes, chips and glyphs follow the windows in `instances`.
    marks_over_windows: u32,
    source_backdrop: bool,
    /// Whether the frame's rows were staged for this draw.
    reads_frame: bool,
    clear: wgpu::Color,
}

/// Draws every output with render passes only. Per effect instance: it holds the
/// atlases and the textures of the last canvas.
pub struct SwarmPass {
    shared: Arc<SwarmPipelines>,
    /// What to blend in where the canvas depth's own choice isn't wanted.
    composite: Option<Composite>,
    globals: wgpu::Buffer,
    /// The tile atlas's layer size, for the tile cut.
    cut_layer_size: wgpu::Buffer,
    atlases: Arc<Mutex<Atlases>>,
    /// The shadow's corner table, with the scale it was made for.
    corner: Option<(f64, wgpu::TextureView)>,
    cut_frame: Option<CutFrame>,
    frame: Option<FrameTexture>,
    /// The motion mask of the last Motion matte, and where the canvas samples it.
    mask: Option<MaskTexture>,
    mask_samples: Option<MaskTexture>,
    /// Bound where a draw doesn't read a frame of that kind, or doesn't read a mask.
    no_frame: wgpu::TextureView,
    no_frame_16: wgpu::TextureView,
    no_samples: wgpu::TextureView,
    targets: Option<Targets>,
    /// Windows oldest first, then the same newest first.
    instances: Option<(wgpu::Buffer, u64)>,
    /// The trail's length and the canvas in the last draw of windows.
    last_trail: Option<(u32, (i32, i32))>,
    /// Draws left until the atlases shrink to what they used since the trail got shorter or
    /// the canvas smaller.
    draws_until_drain: Option<u32>,
    /// The atlas that last had no room for a cut has asked the GPU for a larger texture.
    growth_awaited: bool,
    /// How many frames of the trail have tiles since the canvas or the output mode changed.
    filled_trail: u32,
    /// The longest filled trail the atlases had room for at their size.
    fitting_trail: u32,
    /// The tile atlas's layers in the last draw of windows.
    last_layers: u32,
    /// How long a draw waits for the GPU before it fails.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    readback_timeout: Duration,
    /// Makes the next readback time out, for tests.
    #[cfg(test)]
    time_out_next_readback: bool,
    /// The label of the canvas texture that comes back refused the next time it's made.
    #[cfg(test)]
    refused_texture: std::cell::Cell<Option<&'static str>>,
}

impl SwarmPass {
    /// The most bytes the tile atlases of every live instance on a device hold together, and the
    /// most one instance holds in a render that isn't live. Less in a browser, where a phone may
    /// end the page rather than refuse an allocation.
    const TILE_BUDGET_BYTES: u64 = if cfg!(target_arch = "wasm32") {
        256 << 20
    } else {
        2 << 30
    };
    /// The most bytes one instance's title bar atlas holds. Less in a browser.
    const BAR_ATLAS_BYTES: u64 = if cfg!(target_arch = "wasm32") {
        256 << 20
    } else {
        2 << 30
    };

    pub fn new(shared: Arc<SwarmPipelines>) -> Self {
        let device = &shared.device;
        let placeholder = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("segcam swarm pass no frame"),
                    size: wgpu::Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let device_limits = device.limits();
        let limits = AtlasLimits {
            side: device_limits.max_texture_dimension_2d,
            layers: device_limits.max_texture_array_layers,
            bytes: Self::BAR_ATLAS_BYTES,
        };
        use wgpu::TextureFormat as F;
        // The tile atlases of every instance on the device share one budget in place of a cap
        // each.
        let tile_limits = AtlasLimits {
            side: limits.side.min(Self::ATLAS_SIDE),
            bytes: u64::MAX,
            ..limits
        };
        let tiles = Atlas::new(
            device,
            "segcam tile atlas",
            F::Rgba8Unorm,
            (1024, 1024),
            tile_limits,
            Some(shared.tile_budget.clone()),
        );
        let bars = Atlas::new(
            device,
            "segcam title bar atlas",
            F::Rgba8Unorm,
            (1024, 256),
            limits,
            None,
        );
        let atlases = Arc::new(Mutex::new(Atlases {
            tiles,
            bars,
            rendering: false,
            last_render: Instant::now(),
            tiles_lost: false,
        }));
        shared.tile_budget.register(&atlases);
        Self {
            globals: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("segcam swarm pass globals"),
                size: size_of::<Globals>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            cut_layer_size: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("segcam tile cut layer size"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            atlases,
            no_frame: placeholder(F::Rgba8Unorm),
            no_frame_16: placeholder(F::Rgba16Uint),
            no_samples: placeholder(F::Rg32Float),
            composite: None,
            corner: None,
            cut_frame: None,
            frame: None,
            mask: None,
            mask_samples: None,
            targets: None,
            instances: None,
            last_trail: None,
            draws_until_drain: None,
            growth_awaited: false,
            filled_trail: 0,
            fitting_trail: 0,
            last_layers: 0,
            readback_timeout: Duration::from_secs(10),
            #[cfg(test)]
            time_out_next_readback: false,
            #[cfg(test)]
            refused_texture: Default::default(),
            shared,
        }
    }

    /// What the tile atlases of the renders inside the gate hold at most, on a card with `card`
    /// bytes: all but a reserve for the host and the face models. At least what one atlas may hold.
    fn gate_limit(card: Option<u64>) -> u64 {
        const RESERVE: u64 = 5 << 30;
        (card.unwrap_or(0).saturating_sub(RESERVE)).max(Self::TILE_BUDGET_BYTES)
    }

    /// Waits until the card has room for an exact render. The room is the instance's until
    /// [`Self::leave_gate`].
    pub(crate) fn enter_gate(&mut self, entry: Entry) {
        self.leave_gate();
        let room = InstanceRoom {
            shared: &self.shared,
            atlases: &self.atlases,
        };
        let pass = self.shared.tile_budget.gate.enter(entry, &room);
        let tiles = &mut lock(&self.atlases).tiles;
        (tiles.pass, tiles.room_refused) = (Some(pass), false);
    }

    /// Whether the render was refused room it might get if it runs alone.
    pub(crate) fn room_refused(&self) -> bool {
        lock(&self.atlases).tiles.room_refused
    }

    pub(crate) fn leave_gate(&mut self) {
        let mut atlases = lock(&self.atlases);
        let held = atlases
            .tiles
            .bytes(atlases.tiles.size, atlases.tiles.layers);
        let pass = atlases.tiles.pass.take();
        atlases.rendering = false;
        atlases.last_render = Instant::now();
        drop(atlases);
        if let Some(pass) = pass {
            pass.note_need(held);
        }
    }

    /// Drops every tile and waits to be the only render, for one that found no room.
    pub(crate) fn start_over_alone(&mut self, entry: Entry) {
        self.leave_gate();
        let mut atlases = lock(&self.atlases);
        atlases.tiles = atlases.tiles.emptied(&self.shared.device);
        drop(atlases);
        self.enter_gate(Entry {
            alone: true,
            ..entry
        });
    }

    /// The GPU memory the tile and title bar atlases hold, with the textures they move to.
    pub(crate) fn atlas_bytes(&self) -> u64 {
        let atlases = lock(&self.atlases);
        [&atlases.tiles, &atlases.bars]
            .map(|atlas| {
                let next = atlas.pending_growth.as_ref();
                atlas.bytes(atlas.size, atlas.layers)
                    + next.map_or(0, |next| atlas.bytes(next.size, next.layers))
            })
            .iter()
            .sum()
    }

    /// Starts a render. One that has to be `exact` isn't limited by what other instances'
    /// atlases hold, except in a browser, which may end the page over memory. Returns whether
    /// the tiles cut in earlier renders are gone, because another instance needed their room.
    #[must_use]
    pub fn begin_render(&mut self, exact: bool) -> bool {
        let mut atlases = lock(&self.atlases);
        atlases.tiles.exact = exact && !cfg!(target_arch = "wasm32");
        atlases.tiles.rereads |= atlases.tiles.exact;
        atlases.bars.rereads = atlases.tiles.rereads;
        atlases.tiles.waits_for_first_use = exact;
        atlases.bars.waits_for_first_use = exact;
        if exact {
            // The GPU may have the room by now.
            (atlases.tiles.last_refusal, atlases.tiles.ceiling) = (None, u64::MAX);
        }
        atlases.rendering = true;
        std::mem::take(&mut atlases.tiles_lost)
    }

    /// Ends the render [`Self::begin_render`] started. A submit does it too, so only a render that
    /// failed before its submit has to.
    pub(crate) fn end_render(&self) {
        let mut atlases = lock(&self.atlases);
        atlases.rendering = false;
        atlases.last_render = Instant::now();
    }

    /// Drops the textures and buffers the next draw makes again: those for the canvas, the frame,
    /// the masks, the shadow's corner and the instances.
    pub(crate) fn drop_canvas_textures(&mut self) {
        self.targets = None;
        self.frame = None;
        self.cut_frame = None;
        (self.mask, self.mask_samples) = (None, None);
        self.corner = None;
        self.instances = None;
    }

    /// Drops the canvas's textures and makes the next one labelled `label` come back refused.
    #[cfg(test)]
    pub(crate) fn refuse_texture(&mut self, label: &'static str) {
        self.drop_canvas_textures();
        self.refused_texture.set(Some(label));
    }

    #[cfg(test)]
    pub(crate) fn rendering(&self) -> bool {
        lock(&self.atlases).rendering
    }

    /// Puts a texture the GPU refused in the tile atlas's place.
    #[cfg(test)]
    pub(crate) fn refuse_atlas(&mut self) {
        let tiles = &mut lock(&self.atlases).tiles;
        // No texture may have more layers than the limit.
        let layers = tiles.limits.layers + 1;
        let device = &self.shared.device;
        tiles.texture = atlas_texture(device, tiles.label, tiles.format, tiles.size, layers);
        tiles.view = array_view(&tiles.texture);
    }

    /// Makes the instance idle, as one that last rendered a while ago is.
    #[cfg(test)]
    pub(crate) fn make_idle(&mut self) {
        let last_render = Instant::now().checked_sub(Atlases::IDLE_AFTER);
        let mut atlases = lock(&self.atlases);
        atlases.last_render = last_render.expect("the PC was on for 10 s");
        atlases.rendering = false;
    }

    /// Leaves the tile atlas as the GPU's refusal of a growth does.
    #[cfg(test)]
    pub(crate) fn refuse_growth(&mut self) {
        let tiles = &mut lock(&self.atlases).tiles;
        tiles.ceiling = tiles.bytes(tiles.size, tiles.layers);
        tiles.last_refusal = Some(Instant::now());
    }

    pub fn set_readback_timeout(&mut self, timeout: Duration) {
        self.readback_timeout = timeout;
    }

    /// Makes the next readback time out, as a hung GPU's would.
    #[cfg(test)]
    pub fn time_out_next_readback(&mut self) {
        self.time_out_next_readback = true;
    }

    /// Replaces the tile atlas with one of `side` texels square that grows to
    /// `layers` layers and no further. Before anything is uploaded.
    #[cfg(test)]
    pub(crate) fn limit_tile_atlas(&mut self, side: u32, layers: u32) {
        let limits = AtlasLimits {
            side,
            layers,
            bytes: u64::MAX,
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (device, budget) = (&self.shared.device, self.shared.tile_budget.clone());
        lock(&self.atlases).tiles = Atlas::new(
            device,
            "segcam tile atlas",
            format,
            (side, side),
            limits,
            Some(budget),
        );
    }

    /// Fills the tile atlas and starts growing it. The growth waits for
    /// [`Self::finish_growth`], as a browser's waits for the GPU process.
    #[cfg(test)]
    pub(crate) fn start_growth(&mut self) {
        let mut atlases = lock(&self.atlases);
        let tiles = &mut atlases.tiles;
        let (size, layers) = (tiles.size, tiles.layers * 2);
        let reserved = Reservation {
            budget: tiles.budget.clone(),
            bytes: tiles.bytes(size, layers) - tiles.bytes(size, tiles.layers),
        };
        self.shared.tile_budget.take_unchecked(reserved.bytes);
        tiles.rows.fill_with(|| FreeRuns(Vec::new()));
        let device = &self.shared.device;
        tiles.pending_growth = Some(PendingGrowth {
            texture: atlas_texture(device, tiles.label, tiles.format, size, layers),
            size,
            layers,
            granted: false,
            first_use: FirstUse::default(),
            uncopied: BTreeSet::new(),
            uncleared: Vec::new(),
            left: 0,
            reserved,
            refusal: Box::pin(std::future::pending()),
        });
    }

    /// Lets the growth of [`Self::start_growth`] succeed.
    #[cfg(test)]
    pub(crate) fn finish_growth(&mut self) {
        let mut atlases = lock(&self.atlases);
        let pending = atlases.tiles.pending_growth.as_mut();
        pending.expect("a growth was started").refusal = Box::pin(std::future::ready(None));
    }

    /// Blends in `composite`, or with `None` in what the canvas depth takes
    /// by itself on this device.
    pub fn set_composite(&mut self, composite: Option<Composite>) {
        self.composite = composite;
    }

    fn composite_at(&self, depth: u32) -> Composite {
        self.composite
            .unwrap_or(own_composite(&self.shared.device, depth))
    }

    /// Puts a frame's tiles in the atlases: their pixels cut from `frame`, or from `faces`
    /// where [`Tile::cut_from`] says so, and their title bars for a canvas `canvas_height`
    /// high. Each source frame is the size the tiles' crops were made for. `None` if an
    /// atlas is full, or is waiting for the GPU's answer on growing.
    pub fn cut_tiles<C: Channel>(
        &mut self,
        tiles: &[Tile],
        frame: Option<&View<C>>,
        faces: Option<&View<C>>,
        mirrored: bool,
        canvas_height: i32,
    ) -> Option<AtlasAllocation> {
        let frame = frame.map(CutSource::Rows);
        let faces = faces.map(CutSource::Rows);
        self.cut(tiles, frame, faces, mirrored, canvas_height)
    }

    /// [`Self::cut_tiles`] from `frame` and `faces`, RGBA8 textures on this device holding a
    /// frame's ARGB bytes.
    pub fn cut_tiles_from_texture(
        &mut self,
        tiles: &[Tile],
        frame: &wgpu::TextureView,
        faces: Option<&wgpu::TextureView>,
        mirrored: bool,
        canvas_height: i32,
    ) -> Option<AtlasAllocation> {
        let frame = Some(CutSource::<u8>::Texture(frame));
        let faces = faces.map(CutSource::<u8>::Texture);
        self.cut(tiles, frame, faces, mirrored, canvas_height)
    }

    fn cut<C: Channel>(
        &mut self,
        tiles: &[Tile],
        frame: Option<CutSource<'_, C>>,
        faces: Option<CutSource<'_, C>>,
        mirrored: bool,
        canvas_height: i32,
    ) -> Option<AtlasAllocation> {
        let shared = self.shared.clone();
        let (device, queue) = (&shared.device, &shared.queue);
        let m = SwarmMetrics::new(canvas_height);
        let bar_height = chrome::TITLE_BAR_HEIGHT as u32;
        let source = |tile: &Tile| match tile.cut_from {
            TileFrame::Analysed => frame,
            TileFrame::Faces => faces,
        };
        let held = self.atlases.clone();
        let mut atlases = lock(&held);
        let mut slots = Vec::with_capacity(tiles.len());
        let mut placed_all = true;
        for tile in tiles {
            let rect = tile.clipped_rect;
            let (w, h) = (rect.w as u32, rect.h as u32);
            let has_pixels = tile.crop.is_some() && source(tile).is_some();
            let tile_at = has_pixels
                .then(|| atlases.tiles.place(device, queue, w, h))
                .flatten();
            let bar = TitleBar::new(tile, &m);
            let bar_at = atlases
                .bars
                .place(device, queue, bar.width as u32, bar_height);
            let (Some(bar_at), true) = (bar_at, tile_at.is_some() == has_pixels) else {
                if let Some(at) = tile_at {
                    atlases.tiles.free(at, w);
                }
                if let Some(at) = bar_at {
                    atlases.bars.free(at, bar.width as u32);
                }
                // The tile's atlas decides: a growth of the title bars' brings it no room.
                let full = match tile_at.is_some() == has_pixels {
                    true => &atlases.bars,
                    false => &atlases.tiles,
                };
                self.growth_awaited = full.pending_growth.as_ref().is_some_and(|g| !g.granted);
                placed_all = false;
                break;
            };
            let texels: Vec<[u8; 4]> = bar
                .pixels
                .iter()
                .map(|c| [c.r, c.g, c.b, 1.0].map(u8::from_unit))
                .collect();
            let size = (bar.width as u32, bar_height);
            let texels = bytemuck::cast_slice(&texels);
            write_layer(queue, &atlases.bars.texture, bar_at, size, texels);
            slots.push(Slot {
                tile_at,
                tile_width: w,
                bar_at,
                bar_width: bar.width,
            });
        }
        if placed_all {
            let size = atlases.tiles.size;
            queue.write_buffer(
                &self.cut_layer_size,
                0,
                bytemuck::bytes_of(&[size.0, size.1, 0, 0]),
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            for (cut_from, source) in [(TileFrame::Analysed, frame), (TileFrame::Faces, faces)] {
                let Some(source) = source else { continue };
                let cuts: Vec<(u32, CutInstance)> = tiles
                    .iter()
                    .zip(&slots)
                    .filter(|(tile, _)| tile.cut_from == cut_from)
                    .filter_map(|(tile, slot)| Some((tile, tile.crop?, slot.tile_at?)))
                    .map(|(tile, crop, [x, y, layer])| {
                        (layer, CutInstance::new(tile, crop, [x, y], mirrored))
                    })
                    .collect();
                if cuts.is_empty() {
                    continue;
                }
                // The first cut is submitted before the second source's crops overwrite the
                // cut's texture, which sources in RAM share. Texture sources don't need it.
                if cut_from == TileFrame::Faces {
                    queue.submit(Some(
                        std::mem::replace(
                            &mut encoder,
                            device.create_command_encoder(&Default::default()),
                        )
                        .finish(),
                    ));
                }
                let frame = match source {
                    CutSource::Rows(view) => {
                        let rows = self.cut_frame((view.width as u32, view.height as u32));
                        for (_, cut) in &cuts {
                            let [x, y, w, h] = cut.crop;
                            let crop = crate::render::PixelRect::new(x, y, w, h);
                            tile_cut::write_crop(
                                queue,
                                &rows.texture,
                                view,
                                crop,
                                &mut rows.texels,
                            );
                        }
                        &self.cut_frame.as_ref().expect("made above").view
                    }
                    CutSource::Texture(view) => view,
                };
                CutPass {
                    cut: &shared.cut,
                    layer_size: &self.cut_layer_size,
                    atlas: &atlases.tiles.texture,
                    frame,
                }
                .record(device, queue, &mut encoder, cuts);
            }
            queue.submit(Some(encoder.finish()));
        }
        drop(atlases);
        // Made after the lock is released: dropping an allocation takes the
        // lock to free its rows.
        let allocation = AtlasAllocation {
            atlases: self.atlases.clone(),
            slots,
        };
        placed_all.then_some(allocation)
    }

    /// The tile atlas's texels at `at`, `size` of them, read back.
    #[cfg(test)]
    pub(crate) fn read_tile_texels(&self, at: [u32; 3], size: (u32, u32)) -> Vec<[u8; 4]> {
        let (device, queue) = (&self.shared.device, &self.shared.queue);
        let row = size.0 * 4;
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segcam tile texels"),
            size: u64::from(padded * size.1),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let atlases = lock(&self.atlases);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &atlases.tiles.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
        );
        drop(atlases);
        queue.submit(Some(encoder.finish()));
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |mapped| mapped.expect("mapped"));
        vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely())
            .expect("the device waits");
        let mapped = buffer.slice(..).get_mapped_range().expect("mapped");
        let mut texels = Vec::with_capacity((size.0 * size.1) as usize);
        for y in 0..size.1 as usize {
            let line = &mapped[y * padded as usize..][..row as usize];
            texels.extend(line.as_chunks::<4>().0.iter().copied());
        }
        texels
    }

    /// The longest side of a tile atlas layer, unless the canvas is longer: a window may cover it.
    const ATLAS_SIDE: u32 = 8192;

    /// Widens the tile atlas so a tile as wide as the canvas fits, and shrinks the atlases
    /// where they have layers to give back.
    pub fn fit_tile_atlas(&mut self, (canvas_width, canvas_height): (u32, u32)) {
        let shared = self.shared.clone();
        let limit = shared.device.limits().max_texture_dimension_2d;
        let side = canvas_width.max(canvas_height).min(limit);
        let mut atlases = lock(&self.atlases);
        if side > Self::ATLAS_SIDE {
            atlases.tiles.limits.side = side;
        }
        atlases.tiles.resize(&shared.device, &shared.queue);
        atlases.bars.resize(&shared.device, &shared.queue);
        (atlases.tiles).widen(&shared.device, &shared.queue, canvas_width);
    }

    /// How many draws an editor's atlases keep their layers after a shorter trail.
    const DRAWS_BEFORE_DRAIN: u32 = if cfg!(test) { 120 } else { 3600 };

    /// Notes a draw of windows with a trail of `trail_frames` on `canvas`. In a live host a longer
    /// trail grows the atlases ahead of its tiles, and the atlases note what a filled trail uses,
    /// for when another instance needs room. In an editor a shorter trail or a smaller canvas has
    /// them drain to what they use for two trails and at least [`Self::DRAWS_BEFORE_DRAIN`].
    fn note_trail(&mut self, trail_frames: i32, canvas: (i32, i32)) {
        let frames = trail_frames.max(1) as u32;
        let (last_frames, last_canvas) = self.last_trail.unwrap_or((frames, canvas));
        self.last_trail = Some((frames, canvas));
        let texels =
            |frames, (w, h): (i32, i32)| u64::from(frames) * w.max(0) as u64 * h.max(0) as u64;
        let mut atlases = lock(&self.atlases);
        let Atlases { tiles, bars, .. } = &mut *atlases;
        if canvas != last_canvas {
            (self.filled_trail, self.fitting_trail) = (0, 0);
        }
        // Another instance took layers, so what fitted before may not fit now.
        if std::mem::replace(&mut self.last_layers, tiles.layers) > tiles.layers {
            self.fitting_trail = 0;
        }
        // An exact render cut the whole trail before this draw. A live one brings a frame a draw.
        self.filled_trail = match tiles.exact {
            true => frames,
            false => (self.filled_trail + 1).min(frames),
        };
        self.fitting_trail = self.fitting_trail.max(self.filled_trail);
        let longer = frames > last_frames && canvas == last_canvas;
        let smaller = texels(frames, canvas) < texels(last_frames, last_canvas);
        if smaller || longer {
            let returns = smaller || frames < self.fitting_trail;
            let wait = (2 * frames).max(Self::DRAWS_BEFORE_DRAIN);
            self.draws_until_drain = (returns && tiles.rereads).then_some(wait);
            for atlas in [&mut *tiles, &mut *bars] {
                atlas.reset_peak();
                if canvas == last_canvas && frames > self.fitting_trail {
                    atlas.expect_trail(self.filled_trail, frames);
                } else {
                    atlas.expected_layers = None;
                }
            }
        }
        if !tiles.rereads {
            /// Fewer frames say little about the rest.
            const FRAMES_TO_PROJECT: u32 = 8;
            let (filled, fills) = (self.filled_trail, self.filled_trail < frames);
            for atlas in [&mut *tiles, &mut *bars] {
                if !fills {
                    atlas.note_peak();
                    continue;
                }
                atlas.reset_peak();
                if filled >= FRAMES_TO_PROJECT
                    && frames > self.fitting_trail
                    && atlas.expected_layers.is_none()
                    && atlas.nearly_full()
                {
                    atlas.expect_trail(filled, frames);
                }
            }
            return;
        }
        let Some(draws) = &mut self.draws_until_drain else {
            return;
        };
        tiles.note_peak();
        bars.note_peak();
        *draws -= 1;
        if *draws == 0 {
            self.draws_until_drain = None;
            self.fitting_trail = frames;
            tiles.drain_to_peak();
            bars.drain_to_peak();
        }
    }

    /// Notes a draw without windows. The atlases go once their tiles have, if another instance was
    /// refused room.
    fn note_draw_without_windows(&mut self) {
        self.filled_trail = 0;
        lock(&self.atlases).give_up_unused(&self.shared.device);
    }

    /// Whether the last cut without room waits for a larger texture: for the GPU to answer the
    /// request (browsers), or for the texture's overdue first use (live renders on macOS).
    pub fn atlas_growing(&self) -> bool {
        self.growth_awaited
    }

    /// Texels in use and texels held, for the tile atlas and the bar atlas.
    pub fn atlas_usage(&self) -> [(u64, u64); 2] {
        let atlases = lock(&self.atlases);
        [atlases.tiles.usage(), atlases.bars.usage()]
    }

    /// Draws `layers` into `out` and waits for the readback. `frame` is the current frame,
    /// for the backdrop, live windows and the marks that show it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn draw<'t, C: Channel>(
        &mut self,
        out: &mut ViewMut<C>,
        layers: Layers<'_, impl IntoIterator<Item = (&'t Tile, Slot)>>,
        frame: Option<&View<C>>,
        s: &RenderSettings,
        shadow: &ShadowKernel,
    ) -> Result<DrawTime, DrawError> {
        let started = Instant::now();
        let size = (out.width, out.height);
        let submitted = self.submit(size, layers, frame, s, shadow)?;
        let submit = started.elapsed();

        let mapped = self.wait_for_readback(submitted);
        #[cfg(test)]
        let mapped = match std::mem::take(&mut self.time_out_next_readback) {
            true => mapped.and(Err(DrawError::MapTimeout)),
            false => mapped,
        };
        if mapped.is_err() {
            // The map may still be pending on the buffer: the next draw
            // takes a new one.
            self.targets = None;
        }
        mapped?;
        let wait = started.elapsed() - submit;

        self.copy_mapped(out)?;
        let copy = started.elapsed() - submit - wait;
        Ok(DrawTime { submit, wait, copy })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_for_readback(&self, submitted: wgpu::SubmissionIndex) -> Result<(), DrawError> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.readback()
            .ok_or(DrawError::NoReadback)?
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let wait = wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: Some(self.readback_timeout),
        };
        vfx_core::poll_device(&self.shared.device, wait).map_err(DrawError::Poll)?;
        // Another drawer's poll may be the one that calls back, a moment
        // later.
        match rx.recv_timeout(self.readback_timeout) {
            Ok(mapped) => mapped.map_err(DrawError::Map),
            Err(_) => Err(DrawError::MapTimeout),
        }
    }

    /// The buffer the last [`Self::submit`] copies its output into.
    pub fn readback(&self) -> Option<&wgpu::Buffer> {
        Some(&self.targets.as_ref()?.readback.as_ref()?.buffer)
    }

    /// Copies the mapped [`Self::readback`] into `out` and unmaps it. An
    /// error where `out` isn't the canvas of the last submit.
    pub fn copy_mapped<C: Channel>(&self, out: &mut ViewMut<C>) -> Result<(), DrawError> {
        let targets = self.targets.as_ref().ok_or(DrawError::NoReadback)?;
        let readback = targets.readback.as_ref().ok_or(DrawError::NoReadback)?;
        readback.copy_into(out)
    }

    /// Submits the draw of `layers` over a canvas of `(w, h)` at depth `C`,
    /// with its output copied into [`Self::readback`].
    pub fn submit<'t, C: Channel>(
        &mut self,
        (w, h): (i32, i32),
        layers: Layers<'_, impl IntoIterator<Item = (&'t Tile, Slot)>>,
        frame: Option<&View<C>>,
        s: &RenderSettings,
        shadow: &ShadowKernel,
    ) -> Result<wgpu::SubmissionIndex, DrawError> {
        let depth = depth_index::<C>();
        let shared = self.shared.clone();
        let (format, entry) = host_output(depth);
        let output = shared.output(format, entry);
        let draw = self.prepare_draw((w, h), layers, frame.into(), s, shadow)?;
        let composite = self.composite_format(depth, &draw.content);
        let size = (w as u32, h as u32);
        self.ensure_targets(size, composite);
        self.ensure_readback(format);
        let targets = self.targets.as_ref().expect("ensure_targets made them");
        let readback = targets.readback.as_ref().expect("ensure_readback made it");

        let mut encoder = shared.device.create_command_encoder(&Default::default());
        if let Some(frame) = self.frame.as_ref().filter(|_| draw.reads_frame) {
            frame.copy_staged(&mut encoder);
        }
        compose(
            &mut encoder,
            &shared,
            composite,
            &targets.composed,
            targets,
            &draw,
        );
        write_output(&mut encoder, &output, &readback.packed, targets, &draw);
        encoder.copy_texture_to_buffer(
            readback.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(readback.padded_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
        );
        let submitted = shared.queue.submit(Some(encoder.finish()));
        self.end_render();
        Ok(submitted)
    }

    /// Submits the draw of `layers` at depth `C` into `target`, a frame on
    /// this device the size of the canvas, with no readback: red, green,
    /// blue and alpha in the frame's own format.
    ///
    /// One pass where the frame has the composite's format and alpha is
    /// premultiplied. Otherwise the composite is written to it by a second
    /// pass, since a pass can't read the frame it draws into.
    pub fn submit_into<'t, C: Channel>(
        &mut self,
        target: &vfx_core::Frame,
        layers: Layers<'_, impl IntoIterator<Item = (&'t Tile, Slot)>>,
        frame: DrawFrame<'_, C>,
        s: &RenderSettings,
        shadow: &ShadowKernel,
    ) -> Result<wgpu::SubmissionIndex, DrawError> {
        let depth = depth_index::<C>();
        let shared = self.shared.clone();
        let size = (target.width, target.height);
        let draw = self.prepare_draw((size.0 as i32, size.1 as i32), layers, frame, s, shadow)?;
        let composite = self.composite_format(depth, &draw.content);
        self.ensure_targets(size, composite);
        let targets = self.targets.as_ref().expect("ensure_targets made them");

        let mut encoder = shared.device.create_command_encoder(&Default::default());
        if let Some(frame) = self.frame.as_ref().filter(|_| draw.reads_frame) {
            frame.copy_staged(&mut encoder);
        }
        if target.format == composite && !s.straight_alpha {
            compose(
                &mut encoder,
                &shared,
                composite,
                &target.view,
                targets,
                &draw,
            );
        } else {
            let output = shared.output(target.format, "fs_frame");
            compose(
                &mut encoder,
                &shared,
                composite,
                &targets.composed,
                targets,
                &draw,
            );
            write_output(&mut encoder, &output, &target.view, targets, &draw);
        }
        let submitted = shared.queue.submit(Some(encoder.finish()));
        self.end_render();
        Ok(submitted)
    }

    /// The format a draw of `content` at `depth` is composed in.
    fn composite_format(&self, depth: u32, content: &Content) -> wgpu::TextureFormat {
        match content {
            Content::Windows(_) => self.composite_at(depth).format(),
            Content::Marks(_) => marks_composite(depth).format(),
        }
    }

    /// Uploads what a draw of `layers` over a canvas of `(w, h)` reads.
    fn prepare_draw<'t, C: Channel>(
        &mut self,
        (w, h): (i32, i32),
        layers: Layers<'_, impl IntoIterator<Item = (&'t Tile, Slot)>>,
        frame: DrawFrame<'_, C>,
        s: &RenderSettings,
        shadow: &ShadowKernel,
    ) -> Result<Draw, DrawError> {
        let limit = self.shared.device.limits().max_texture_dimension_2d;
        let (width, height) = (w as u32, h as u32);
        if width > limit || height > limit {
            return Err(DrawError::CanvasTooLarge {
                width,
                height,
                limit,
            });
        }
        match &layers {
            Layers::Marks(_) => self.note_draw_without_windows(),
            _ => self.note_trail(s.trail_frames, (w, h)),
        }
        let depth = depth_index::<C>();
        let m = SwarmMetrics::new(h);
        let frame = match frame {
            DrawFrame::Rows(view) if view.is_empty() => DrawFrame::None,
            frame => frame,
        };
        let has_frame = frame.size().is_some();
        if matches!(frame, DrawFrame::Texture(..)) && depth != 0 {
            return Err(DrawError::FrameTextureDepth);
        }
        let mut flags = if s.straight_alpha { STRAIGHT } else { 0 };
        if s.mirror {
            flags |= MIRRORED;
        }
        if s.hidden_color {
            flags |= HIDDEN_COLOR;
        }
        let marks_over_windows = match &layers {
            Layers::MarkedWindows(_, _, marks) => &marks.instances[..],
            _ => &[],
        };
        let (content, mut instance_bytes, count, source_backdrop, reads_frame) = match layers {
            Layers::Windows(windows, occlusion) | Layers::MarkedWindows(windows, occlusion, _) => {
                let mut instances = window_instances(windows, m.title_height);
                let count = instances.len() as u32;
                instances.extend_from_within(..);
                instances[count as usize..].reverse();
                let source_backdrop = s.swarm_background == SwarmBackground::Source && has_frame;
                let live = s.live_windows && has_frame;
                if live {
                    flags |= LIVE_WINDOWS;
                }
                let bytes = bytemuck::cast_slice(&instances).to_vec();
                let content = Content::Windows(occlusion);
                (
                    content,
                    bytes,
                    count,
                    source_backdrop,
                    source_backdrop || live,
                )
            }
            // Without the frame, Overlay and the mattes leave the canvas transparent.
            Layers::Marks(marks) => {
                flags |= MARKS;
                let (backdrop, instances) = match has_frame {
                    true => (marks.backdrop, &marks.instances[..]),
                    false => (Backdrop::Clear, &[][..]),
                };
                if backdrop == Backdrop::Masked {
                    flags |= MASKED;
                }
                self.upload_mask(marks);
                let bytes = bytemuck::cast_slice(instances).to_vec();
                let count = instances.len() as u32;
                let reads_frame = has_frame;
                let source_backdrop = backdrop != Backdrop::Clear;
                (
                    Content::Marks(backdrop),
                    bytes,
                    count,
                    source_backdrop,
                    reads_frame,
                )
            }
        };
        instance_bytes.extend_from_slice(bytemuck::cast_slice(marks_over_windows));
        let instance_buffer = self.instance_buffer(instance_bytes.len() as u64);
        let queue = &self.shared.queue;
        queue.write_buffer(&instance_buffer, 0, &instance_bytes);
        // Only rows are staged; a frame texture is bound as it is.
        let (staged, frame_texture) = match frame {
            DrawFrame::Rows(view) if reads_frame => {
                self.stage_frame(view)?;
                (true, None)
            }
            DrawFrame::Texture(view, _) if reads_frame => (false, Some(view)),
            _ => (false, None),
        };
        let radius = f64::from(chrome::CORNER_RADIUS) * m.scale;
        let mask_size = match (&content, &self.mask) {
            (Content::Marks(Backdrop::Masked), Some(mask)) => mask.size,
            _ => (1, 1),
        };
        let mask_size = [mask_size.0 as i32, mask_size.1 as i32];
        let globals = Globals {
            canvas: [w, h],
            frame_size: frame.size().map_or([1, 1], |(w, h)| [w, h]),
            flags,
            depth,
            window_count: count,
            title_height: m.title_height,
            bar_height: chrome::TITLE_BAR_HEIGHT,
            corner_min_offset: shadow.corner_min_offset,
            corner_size: shadow.corner_size,
            reach: shadow.reach,
            scale: m.scale as f32,
            radius: radius as f32,
            inner_coverage: (radius + 0.5).clamp(0.0, 1.0) as f32,
            sigma: shadow.sigma as f32,
            offset_y: shadow.offset_y as f32,
            opacity: chrome::SHADOW_OPACITY as f32,
            edge_shade: chrome::BAR_EDGE_SHADE,
            _padding: 0,
            mask_size,
            _tail: [0; 2],
        };
        self.shared
            .queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        let masked = matches!(content, Content::Marks(Backdrop::Masked));
        Ok(Draw {
            bind: self.draw_bind(shadow, m.scale, depth, masked, frame_texture),
            content,
            instances: instance_buffer,
            count,
            marks_over_windows: marks_over_windows.len() as u32,
            source_backdrop,
            reads_frame: staged,
            clear: match s.swarm_background {
                SwarmBackground::Black if flags & MARKS == 0 => wgpu::Color::BLACK,
                _ => wgpu::Color::TRANSPARENT,
            },
        })
    }

    /// Writes `marks`' mask and its sample positions into their textures, each made again
    /// when its size changes.
    fn upload_mask(&mut self, marks: &Marks) {
        let Some(grid) = &marks.mask else {
            return;
        };
        let size = (grid.width, grid.height);
        let samples_size = (grid.samples_width, 2);
        let made =
            |texture: &Option<MaskTexture>, size| texture.as_ref().is_some_and(|t| t.size == size);
        if !made(&self.mask, size) {
            self.mask =
                Some(self.mask_texture("segcam motion mask", size, wgpu::TextureFormat::R8Unorm));
        }
        if !made(&self.mask_samples, samples_size) {
            let format = wgpu::TextureFormat::Rg32Float;
            self.mask_samples =
                Some(self.mask_texture("segcam motion mask samples", samples_size, format));
        }
        let queue = &self.shared.queue;
        let mask = self.mask.as_ref().expect("made above");
        write_layer(queue, &mask.texture, [0; 3], size, &grid.texels);
        let samples = self.mask_samples.as_ref().expect("made above");
        let texels = bytemuck::cast_slice(&grid.samples);
        write_layer(queue, &samples.texture, [0; 3], samples_size, texels);
    }

    fn mask_texture(
        &self,
        label: &str,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> MaskTexture {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let texture = self.canvas_texture(label, size, format, usage);
        MaskTexture {
            size,
            view: texture.create_view(&Default::default()),
            texture,
        }
    }

    /// A vertex buffer of at least `bytes`.
    fn instance_buffer(&mut self, bytes: u64) -> wgpu::Buffer {
        match &self.instances {
            Some((buffer, size)) if *size >= bytes => buffer.clone(),
            _ => {
                let size = bytes.max(64 << 10);
                let buffer = self.shared.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("segcam swarm pass windows"),
                    size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.instances = Some((buffer.clone(), size));
                buffer
            }
        }
    }

    /// Writes `frame`'s rows into the queue's staging memory, for the copy
    /// [`FrameTexture::copy_staged`] records.
    fn stage_frame<C: Channel>(&mut self, frame: &View<C>) -> Result<(), DrawError> {
        let row = frame.width as usize * size_of::<Argb<C>>();
        let shared = self.shared.clone();
        let texture = self.frame_texture::<C>((frame.width as u32, frame.height as u32));
        let bytes = u64::from(texture.padded_row) * u64::from(texture.size.1);
        let staging = texture.staging.get_or_insert_with(|| {
            shared.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("segcam swarm pass frame rows"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let bytes = wgpu::BufferSize::new(bytes).ok_or(DrawError::NoStagingMemory)?;
        let mut staged = shared
            .queue
            .write_buffer_with(staging, 0, bytes)
            .ok_or(DrawError::NoStagingMemory)?;
        let texture = self.frame.as_ref().expect("made above");
        for y in 0..frame.height {
            let at = y as usize * texture.padded_row as usize;
            staged
                .slice(at..at + row)
                .copy_from_slice(bytemuck::cast_slice(frame.row(y)));
        }
        Ok(())
    }

    /// The bind group of a draw at `depth` with `shadow`, made for `scale`, reading the mask
    /// texture when `masked`.
    fn draw_bind(
        &mut self,
        shadow: &ShadowKernel,
        scale: f64,
        depth: u32,
        masked: bool,
        frame_texture: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let device = &self.shared.device;
        if !matches!(&self.corner, Some((made_for, _)) if *made_for == scale) {
            let side = shadow.corner_size as u32;
            let extent = wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("segcam swarm pass shadow corner"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.shared.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&shadow.corner_table),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: None,
                },
                extent,
            );
            self.corner = Some((scale, texture.create_view(&Default::default())));
        }
        let corner = &self.corner.as_ref().expect("made above").1;
        let frame = self.frame.as_ref();
        let float_frame = frame.filter(|f| f.depth != 1 && f.depth == depth);
        let frame_16 = frame.filter(|f| f.depth == 1 && depth == 1);
        let atlases = lock(&self.atlases);
        let views = [
            &atlases.tiles.view,
            &atlases.bars.view,
            corner,
            frame_texture.unwrap_or(float_frame.map_or(&self.no_frame, |f| &f.view)),
            frame_16.map_or(&self.no_frame_16, |f| &f.view),
            match &self.mask {
                Some(mask) if masked => &mask.view,
                _ => &self.no_frame,
            },
            &self.shared.glyphs,
            match &self.mask_samples {
                Some(samples) if masked => &samples.view,
                _ => &self.no_samples,
            },
        ];
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: self.globals.as_entire_binding(),
        }];
        entries.extend(
            (1..)
                .zip(views)
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("segcam swarm pass"),
            layout: &self.shared.draw_layout,
            entries: &entries,
        })
    }

    /// The tile cut's texture for a frame of `size` in RAM, made again when the size
    /// changes.
    fn cut_frame(&mut self, size: (u32, u32)) -> &mut CutFrame {
        if !matches!(&self.cut_frame, Some(f) if f.size == size) {
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let texture = self.canvas_texture("segcam tile cut frame", size, format, usage);
            self.cut_frame = Some(CutFrame {
                size,
                view: texture.create_view(&Default::default()),
                texture,
                texels: Vec::new(),
            });
        }
        self.cut_frame.as_mut().expect("made above")
    }

    /// The frame texture for a frame of `size` at depth `C`, made again when either changes.
    fn frame_texture<C: Channel>(&mut self, size: (u32, u32)) -> &mut FrameTexture {
        let depth = depth_index::<C>();
        if !matches!(&self.frame, Some(f) if f.size == size && f.depth == depth) {
            use wgpu::TextureFormat as F;
            let format = [F::Rgba8Unorm, F::Rgba16Uint, F::Rgba32Float][depth as usize];
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let texture = self.canvas_texture("segcam swarm pass frame", size, format, usage);
            let row = size.0 * size_of::<Argb<C>>() as u32;
            self.frame = Some(FrameTexture {
                size,
                depth,
                view: texture.create_view(&Default::default()),
                texture,
                staging: None,
                padded_row: row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            });
        }
        self.frame.as_mut().expect("made above")
    }

    fn canvas_texture(
        &self,
        label: &str,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        #[cfg(not(test))]
        let mip_level_count = 1;
        // Without a mip level the texture is invalid, as one the GPU refused is.
        #[cfg(test)]
        let mip_level_count = {
            let refused = self.refused_texture.get() == Some(label);
            if refused {
                self.refused_texture.take();
            }
            u32::from(!refused)
        };
        self.shared.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn ensure_targets(&mut self, size: (u32, u32), format: wgpu::TextureFormat) {
        if matches!(&self.targets, Some(t) if t.size == size && t.format == format) {
            return;
        }
        use wgpu::TextureUsages as U;
        let composed = self
            .canvas_texture(
                "segcam swarm pass composed",
                size,
                format,
                U::RENDER_ATTACHMENT | U::TEXTURE_BINDING,
            )
            .create_view(&Default::default());
        let depth_buffer = self
            .canvas_texture(
                "segcam swarm pass depth_buffer",
                size,
                DEPTH_FORMAT,
                U::RENDER_ATTACHMENT,
            )
            .create_view(&Default::default());
        let device = &self.shared.device;
        self.targets = Some(Targets {
            size,
            format,
            composed_bind: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("segcam swarm pass composed"),
                layout: &self.shared.composed_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&composed),
                }],
            }),
            composed,
            depth_buffer,
            readback: None,
        });
    }

    /// The readback of the targets [`Self::ensure_targets`] made, in `format`.
    fn ensure_readback(&mut self, format: wgpu::TextureFormat) {
        let targets = self.targets.as_ref().expect("the caller made them");
        if matches!(&targets.readback, Some(r) if r.format == format) {
            return;
        }
        let size = targets.size;
        use wgpu::TextureUsages as U;
        let texture = self.canvas_texture(
            "segcam swarm pass packed",
            size,
            format,
            U::RENDER_ATTACHMENT | U::COPY_SRC,
        );
        let texel = format.block_copy_size(None).unwrap_or(4);
        let padded_row = (size.0 * texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.shared.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segcam swarm pass readback"),
            size: u64::from(padded_row) * u64::from(size.1),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let targets = self.targets.as_mut().expect("the caller made them");
        targets.readback = Some(Readback {
            size,
            format,
            packed: texture.create_view(&Default::default()),
            texture,
            buffer,
            padded_row,
        });
    }
}

fn write_layer(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    at: [u32; 3],
    (width, height): (u32, u32),
    texels: &[u8],
) {
    let texel = texture.format().block_copy_size(None).unwrap_or(4);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: at[0],
                y: at[1],
                z: at[2],
            },
            aspect: wgpu::TextureAspect::All,
        },
        texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * texel),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// The instances of `windows`, oldest first, on a canvas whose title bars are
/// `title_height` high.
fn window_instances<'t>(
    windows: impl IntoIterator<Item = (&'t Tile, Slot)>,
    title_height: i32,
) -> Vec<WindowInstance> {
    (0..)
        .zip(windows)
        .map(|(order, (tile, slot))| {
            let window = window_rect(tile.content_rect, title_height);
            let clipped = tile.clipped_rect;
            let [x, y, layer] = slot.tile_at.unwrap_or_default().map(|v| v as i32);
            let [bar_x, bar_y, bar_layer] = slot.bar_at.map(|v| v as i32);
            WindowInstance {
                window: [window.x, window.y, window.w, window.h],
                clipped: [clipped.x, clipped.y, clipped.w, clipped.h],
                tile: [x, y, layer, i32::from(slot.tile_at.is_some())],
                bar: [bar_x, bar_y, bar_layer, slot.bar_width],
                order,
            }
        })
        .collect()
}

/// Records the pass that composes `draw` into `color`, a target in `format`.
fn compose(
    encoder: &mut wgpu::CommandEncoder,
    shared: &SwarmPipelines,
    format: wgpu::TextureFormat,
    color: &wgpu::TextureView,
    targets: &Targets,
    draw: &Draw,
) {
    let mut pass = compose_pass(encoder, color, targets, draw);
    pass.set_bind_group(0, &draw.bind, &[]);
    match draw.content {
        Content::Windows(occlusion) => {
            compose_windows(&mut pass, &shared.compose(format), draw, occlusion);
            if draw.marks_over_windows > 0 {
                let marks = shared.mark_compose(format);
                let windows = u64::from(draw.count) * size_of::<WindowInstance>() as u64;
                if draw.count > 0 {
                    pass.set_pipeline(&marks.corners);
                    pass.set_vertex_buffer(0, draw.instances.slice(..windows));
                    pass.draw(0..24, 0..draw.count);
                }
                pass.set_pipeline(&marks.marks);
                pass.set_vertex_buffer(0, draw.instances.slice(2 * windows..));
                pass.draw(0..6, 0..draw.marks_over_windows);
            }
        }
        Content::Marks(backdrop) => {
            let compose = shared.mark_compose(format);
            if backdrop != Backdrop::Clear {
                pass.set_pipeline(&compose.backdrop);
                pass.draw(0..3, 0..1);
            }
            if draw.count > 0 {
                pass.set_pipeline(&compose.marks);
                pass.set_vertex_buffer(0, draw.instances.slice(..));
                pass.draw(0..6, 0..draw.count);
            }
        }
    }
}

fn compose_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    targets: &Targets,
    draw: &Draw,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("segcam swarm pass windows"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(draw.clear),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &targets.depth_buffer,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Records the backdrop and the windows of `draw`.
fn compose_windows(
    pass: &mut wgpu::RenderPass<'_>,
    compose: &Compose,
    draw: &Draw,
    occlusion: Occlusion,
) {
    if draw.source_backdrop {
        pass.set_pipeline(&compose.backdrop);
        pass.draw(0..3, 0..1);
    }
    if draw.count == 0 {
        return;
    }
    let oldest_first = u64::from(draw.count) * size_of::<WindowInstance>() as u64;
    if occlusion == Occlusion::Depth {
        pass.set_pipeline(&compose.body);
        pass.set_vertex_buffer(0, draw.instances.slice(oldest_first..2 * oldest_first));
        pass.draw(0..12, 0..draw.count);
    }
    pass.set_pipeline(&compose.window);
    pass.set_vertex_buffer(0, draw.instances.slice(..oldest_first));
    pass.draw(0..6, 0..draw.count);
}

/// Records the pass that writes the composite into `color` with `output`.
fn write_output(
    encoder: &mut wgpu::CommandEncoder,
    output: &Output,
    color: &wgpu::TextureView,
    targets: &Targets,
    draw: &Draw,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("segcam swarm pass output"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&output.pipeline);
    pass.set_bind_group(0, &draw.bind, &[]);
    pass.set_bind_group(1, &targets.composed_bind, &[]);
    pass.draw(0..3, 0..1);
}

/// The scenes the trial's tests and its web page draw and compare.
#[doc(hidden)]
pub mod scene {
    use crate::motion::{Blob, NormRect};
    use crate::pixel::{Argb, Channel};
    use crate::render::{OutputMode, Pile, PileEntry, RenderSettings, SwarmBackground};
    use crate::swarm::{TITLE_PREFIX, Tile};

    /// A textured gradient that drifts with `n`.
    pub fn frame_pixels<C: Channel>(w: i32, h: i32, n: i32) -> Vec<Argb<C>> {
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = (x + 3 * n) as f32 / w as f32;
                let v = y as f32 / h as f32;
                pixels.push(Argb {
                    alpha: C::from_unit(1.0),
                    red: C::from_unit(0.15 + 0.7 * u.fract()),
                    green: C::from_unit(0.2 + 0.6 * v),
                    blue: C::from_unit(0.3 + 0.5 * ((x * 7 + y * 3 + n) % 11) as f32 / 11.0),
                });
            }
        }
        pixels
    }

    /// Tiles of `per_frame` segments crossing the canvas over `frames`
    /// frames, oldest first: the trails a show stacks. They are laid out to
    /// be cut from a frame the canvas's size.
    pub fn trail_tiles(
        (w, h): (i32, i32),
        frames: i32,
        per_frame: i32,
        mirrored: bool,
    ) -> Vec<Tile> {
        let mut tiles = Vec::new();
        for n in 0..frames {
            for k in 0..per_frame {
                let t = f64::from(n) / 40.0 + f64::from(k) * 1.7;
                let size = 0.06 + 0.24 * f64::from((k * 5) % 7) / 6.0;
                let blob = Blob {
                    bounds: NormRect {
                        x: 0.5 + 0.45 * (t * (1.0 + 0.13 * f64::from(k))).sin() - size / 2.0,
                        y: 0.5 + 0.4 * (t * 0.7 + f64::from(k)).cos() - size / 2.0,
                        w: size,
                        h: size * 1.2,
                    },
                    ..Blob::default()
                };
                let title = format!("{TITLE_PREFIX}{}", tiles.len());
                tiles.push(Tile::new(&blob, Some((w, h)), title, w, h, mirrored));
            }
        }
        tiles
    }

    /// The pile's visible tiles, oldest first, with their index in `tiles`.
    pub fn visible(tiles: &[Tile], (w, h): (i32, i32), max_tiles: i32) -> Vec<(usize, &Tile)> {
        let mut pile = Pile::new(w, h, max_tiles);
        for (index, tile) in tiles.iter().enumerate() {
            pile.push(PileEntry {
                tile,
                frame: 0,
                index,
            });
        }
        pile.visible_entries().map(|e| (e.index, e.tile)).collect()
    }

    /// How far two pictures are apart, in 8-bit levels.
    #[derive(Debug, Default)]
    pub struct Difference {
        pub max: f32,
        pub over_half: usize,
        pub over_one: usize,
        pub pixels: usize,
    }

    pub fn difference<C: Channel>(a: &[Argb<C>], b: &[Argb<C>]) -> Difference {
        let mut d = Difference {
            pixels: a.len(),
            ..Difference::default()
        };
        for (p, q) in a.iter().zip(b) {
            let channels = [
                (p.alpha, q.alpha),
                (p.red, q.red),
                (p.green, q.green),
                (p.blue, q.blue),
            ];
            let levels = channels
                .iter()
                .map(|(x, y)| (x.to_unit() - y.to_unit()).abs() * 255.0)
                .fold(0.0, f32::max);
            d.max = d.max.max(levels);
            d.over_half += usize::from(levels > 0.5);
            d.over_one += usize::from(levels > 1.001);
        }
        d
    }

    /// The swarm settings `tests/gpu.rs` runs through the effect.
    pub fn cases() -> Vec<(&'static str, RenderSettings)> {
        let swarm = RenderSettings {
            mode: OutputMode::Swarm,
            max_tiles: 30,
            ..RenderSettings::default()
        };
        vec![
            ("clear", swarm),
            (
                "black mirror",
                RenderSettings {
                    swarm_background: SwarmBackground::Black,
                    mirror: true,
                    ..swarm
                },
            ),
            (
                "source live straight",
                RenderSettings {
                    swarm_background: SwarmBackground::Source,
                    live_windows: true,
                    straight_alpha: true,
                    ..swarm
                },
            ),
            (
                "clear straight",
                RenderSettings {
                    straight_alpha: true,
                    ..swarm
                },
            ),
            (
                "source mirror",
                RenderSettings {
                    swarm_background: SwarmBackground::Source,
                    mirror: true,
                    ..swarm
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::scene::{cases, difference, frame_pixels, trail_tiles, visible};
    use super::*;
    use crate::gpu;
    use crate::render::{OutputMode, PixelRect, intersect};
    use crate::swarm::shadow_kernel;

    /// A device on the adapter whose name contains `SWARM_PASS_ADAPTER`, on
    /// the backend `SWARM_PASS_BACKEND` names (unless set, the platform's: Metal
    /// on macOS, D3D12 on Windows, Vulkan elsewhere), with 32-bit float
    /// blending where the adapter has it.
    fn open(limits: wgpu::Limits) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
        let platform = if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else if cfg!(windows) {
            wgpu::Backends::DX12
        } else {
            wgpu::Backends::VULKAN
        };
        let backends = match std::env::var("SWARM_PASS_BACKEND").as_deref() {
            Ok("gl") => wgpu::Backends::GL,
            Ok("vulkan") => wgpu::Backends::VULKAN,
            Ok("metal") => wgpu::Backends::METAL,
            Ok("dx12") => wgpu::Backends::DX12,
            _ => platform,
        };
        let wanted = std::env::var("SWARM_PASS_ADAPTER")
            .unwrap_or_default()
            .to_lowercase();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::from_build_config().with_env(),
            backend_options: wgpu::BackendOptions::from_env_or_default(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let names: Vec<_> = adapters.iter().map(|a| a.get_info().name).collect();
        let adapter = adapters
            .into_iter()
            .find(|a| a.get_info().name.to_lowercase().contains(&wanted))
            .unwrap_or_else(|| panic!("no adapter named {wanted:?} among {names:?}"));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("segcam swarm pass test"),
            required_features: adapter.features() & wgpu::Features::FLOAT32_BLENDABLE,
            required_limits: limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("the adapter opens a device");
        let info = adapter.get_info();
        println!("adapter: {} on {:?}", info.name, info.backend);
        let float_blend = device
            .features()
            .contains(wgpu::Features::FLOAT32_BLENDABLE);
        println!("32 bit float blending: {float_blend}");
        (adapter, device, queue)
    }

    /// The composites to try at a canvas depth of `bits`: its own, half float
    /// for 8 bit, and 32-bit float where the device blends it.
    fn composites(device: &wgpu::Device, bits: usize) -> Vec<Option<Composite>> {
        let mut all = vec![None];
        if bits == 8 {
            all.push(Some(Composite::HalfFloat));
        }
        if device
            .features()
            .contains(wgpu::Features::FLOAT32_BLENDABLE)
        {
            all.push(Some(Composite::Float));
        }
        all
    }

    /// Cuts `tiles`, laid out for a `(w, h)` canvas, from the scene's first frame.
    fn cut_tiles(
        pass: &mut SwarmPass,
        tiles: &[Tile],
        (w, h): (i32, i32),
    ) -> Option<AtlasAllocation> {
        let pixels = frame_pixels::<u8>(w, h, 0);
        pass.cut_tiles(
            tiles,
            Some(&View::from_pixels(&pixels, w, h)),
            None,
            false,
            h,
        )
    }

    /// Draws every case at depth `C` with each occlusion and composite the device has.
    fn draw_cases<C: Channel>(device: &wgpu::Device, queue: &wgpu::Queue) {
        let (w, h) = (320, 180);
        let overlay = RenderSettings::default();
        let boxes = Marks::new::<C>(&overlay, &marked_segmentation(), 7, (w, h)).expect("marks");
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let pixels = frame_pixels::<C>(w, h, 12);
        let frame = View::from_pixels(&pixels, w, h);
        for (_, s) in cases() {
            let tiles = trail_tiles((w, h), 12, 3, s.mirror);
            let windows = visible(&tiles, (w, h), s.max_tiles);
            let mut pass = SwarmPass::new(SwarmPipelines::new(device, queue));
            let placed = cut_tiles(&mut pass, &tiles, (w, h)).expect("the atlas holds the tiles");
            for composite in composites(device, 8 * size_of::<C>()) {
                pass.set_composite(composite);
                for occlusion in [Occlusion::None, Occlusion::Depth] {
                    let mut drawn = vec![Argb::<C>::default(); (w * h) as usize];
                    let shown = || windows.iter().map(|&(i, tile)| (tile, placed.slots[i]));
                    for layers in [
                        Layers::Windows(shown(), occlusion),
                        Layers::MarkedWindows(shown(), occlusion, &boxes),
                    ] {
                        pass.draw(
                            &mut ViewMut::from_pixels(&mut drawn, w, h),
                            layers,
                            Some(&frame),
                            &s,
                            &shadow,
                        )
                        .expect("the draw comes back");
                    }
                }
            }
        }
        let motion = marked_segmentation();
        for mode in [OutputMode::Overlay, OutputMode::Matte, OutputMode::BoxMatte] {
            let s = RenderSettings {
                mode,
                mirror: true,
                ..RenderSettings::default()
            };
            let marks = Marks::new::<C>(&s, &motion, 7, (w, h)).expect("marks");
            let mut pass = SwarmPass::new(SwarmPipelines::new(device, queue));
            let mut drawn = vec![Argb::<C>::default(); (w * h) as usize];
            pass.draw(
                &mut ViewMut::from_pixels(&mut drawn, w, h),
                Layers::<std::iter::Empty<_>>::Marks(&marks),
                Some(&frame),
                &s,
                &shadow,
            )
            .expect("the draw comes back");
        }
    }

    /// Two overlapping windows, for boxes of these bounds, and the canvas pixels that Swarm
    /// overlay changes over them.
    fn overlaid_windows(
        bounds: [crate::motion::NormRect; 2],
        (w, h): (i32, i32),
    ) -> (Vec<Tile>, impl Fn(i32, i32) -> bool) {
        let context = gpu::test_context();
        let motion = crate::motion::Segmentation {
            blobs: bounds
                .map(|bounds| crate::motion::Blob {
                    bounds,
                    ..Default::default()
                })
                .to_vec(),
            ..Default::default()
        };
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            swarm_overlay: true,
            ..RenderSettings::default()
        };
        let tiles = crate::render::frame_tiles(&motion, Some((w, h)), None, 5, (w, h), false, true);
        let mut pass = SwarmPass::new(context.swarm.clone());
        let placed = cut_tiles(&mut pass, &tiles, (w, h)).expect("the atlas holds the tiles");
        let entries: Vec<_> = (tiles.iter().enumerate())
            .map(|(index, tile)| crate::render::PileEntry {
                tile,
                frame: 5,
                index,
            })
            .collect();
        let marks = Marks::over_swarm::<u8>(&s, &motion, 5, 5, &entries, (w, h)).expect("marks");
        let mut draw = |marks| {
            let mut drawn = vec![Argb::<u8>::default(); (w * h) as usize];
            let windows = tiles.iter().zip(placed.slots.iter().copied());
            pass.draw(
                &mut ViewMut::from_pixels(&mut drawn, w, h),
                Layers::of_mode(OutputMode::Swarm, windows, marks),
                None,
                &s,
                &shadow_kernel(SwarmMetrics::new(h).scale),
            )
            .expect("the draw comes back");
            drawn
        };
        let (plain, marked) = (draw(None), draw(Some(&marks)));
        let changed = move |x: i32, y: i32| {
            let at = (y * w + x) as usize;
            plain[at] != marked[at]
        };
        (tiles, changed)
    }

    /// The marks of a window go under the windows over it.
    #[test]
    fn window_covers_older_marks() {
        let _lock = gpu::gpu_test_lock();
        let bounds = [(0.1, 0.3), (0.3, 0.4)].map(|(x, y)| crate::motion::NormRect {
            x,
            y,
            w: 0.4,
            h: 0.4,
        });
        let (_, changed) = overlaid_windows(bounds, (320, 180));
        assert!(changed(32, 100), "the lower window's left edge");
        assert!(changed(96, 100), "the upper window's left edge");
        assert!(!changed(159, 100), "the lower window's covered edge");
    }

    /// The bottom edge of a lower window's box runs through the upper window's rounded corners.
    #[test]
    fn rounded_corner_covers_older_marks() {
        let _lock = gpu::gpu_test_lock();
        let (w, h) = (1920, 1080);
        let rect = |x, y, w, h| crate::motion::NormRect { x, y, w, h };
        // The lower box ends 5 pixels above the upper one's bottom, and is wider on both sides.
        let upper = rect(0.4, 0.4, 0.2, 0.2);
        let lower = rect(0.3, 0.3, 0.4, 0.3 - 5.0 / 1080.0);
        let (tiles, changed) = overlaid_windows([lower, upper], (w, h));
        let window = tiles[1].content_rect;
        let (left, right) = (window.x, window.x + window.w - 1);
        let bottom = window.y + window.h;
        let row = (bottom - 9..bottom - 4)
            .find(|&row| changed(left - 3, row) && changed(right + 3, row))
            .expect("the lower box's edge beside the corners");
        // Inside the arc, and clear of the upper box's own edges.
        for x in 5..chrome::CORNER_RADIUS {
            assert!(!changed(left + x, row), "{x} pixels into the left corner");
            assert!(!changed(right - x, row), "{x} pixels into the right corner");
        }
    }

    /// Two boxes and a mask with soft edges between them.
    fn marked_segmentation() -> crate::motion::Segmentation {
        use crate::motion::{Blob, NormRect, SegmentKind};
        let blob = |x, y| Blob {
            bounds: NormRect {
                x,
                y,
                w: 0.3,
                h: 0.4,
            },
            cell_count: 12,
            kind: SegmentKind::Motion,
            reused_from: None,
            window_waits: false,
            detected_bounds: None,
            landmarks: None,
        };
        let (width, height) = (16, 9);
        let mask = Vec::from_fn((width * height) as usize, |i| u8::from(i % 3 == 0));
        crate::motion::Segmentation {
            blobs: vec![blob(0.1, 0.0), blob(0.5, 0.5)],
            mask,
            width,
            height,
        }
    }

    #[test]
    #[ignore = "SWARM_PASS_ADAPTER picks the GPU; set SWARM_PASS_BACKEND=gl"]
    fn draw_under_webgl2_limits() {
        let _lock = gpu::gpu_test_lock();
        let (adapter, device, queue) = open(wgpu::Limits::downlevel_webgl2_defaults());
        println!("{:?}", adapter.get_downlevel_capabilities().flags);
        use wgpu::TextureFormat as F;
        for format in [
            F::Rgba8Unorm,
            F::Rgba16Float,
            F::Rgba16Uint,
            F::Rgba32Float,
            F::R32Float,
            F::R8Unorm,
            F::Rg32Float,
            DEPTH_FORMAT,
        ] {
            let features = adapter.get_texture_format_features(format);
            println!(
                "{format:?}: {:?}, {:?}",
                features.allowed_usages, features.flags
            );
        }
        draw_cases::<u8>(&device, &queue);
        draw_cases::<u16>(&device, &queue);
        draw_cases::<f32>(&device, &queue);
        assert_marks_from_texture_like_rows(&device, &queue);
        crate::face_inputs::tests::assert_detector_inputs_equal((&device, &queue));
    }

    fn milliseconds(d: Duration) -> f64 {
        d.as_secs_f64() * 1000.0
    }

    /// Median and worst of `times`, in milliseconds.
    fn median_and_worst(times: &mut [Duration]) -> (f64, f64) {
        times.sort();
        (
            milliseconds(times[times.len() / 2]),
            milliseconds(times[times.len() - 1]),
        )
    }

    /// Fragments each way of drawing `windows` shades, per canvas pixel:
    /// every window whole, then with the depth buffer.
    fn overdraw(windows: &[(usize, &Tile)], (w, h): (i32, i32), shadow: &ShadowKernel) -> [f64; 2] {
        let m = SwarmMetrics::new(h);
        let canvas = PixelRect::new(0, 0, w, h);
        let radius = f64::from(chrome::CORNER_RADIUS) * m.scale;
        let between = |len: i32| {
            let first = (radius - 0.5).ceil() as i32;
            let end = (f64::from(len) - radius - 0.5).floor() as i32 + 1;
            (first, end.max(first))
        };
        // The newest window whose body covers each pixel, counted from 1.
        let mut newest_body = vec![0u16; (w * h) as usize];
        let mut whole = 0u64;
        for (order, (_, tile)) in (1..).zip(windows) {
            let window = window_rect(tile.content_rect, m.title_height);
            whole += u64::from(intersect(shadow.shadow_rect(window), canvas).w as u32)
                * u64::from(intersect(shadow.shadow_rect(window), canvas).h as u32);
            let (x, across) = (between(window.w), between(window.h));
            for band in [
                PixelRect::new(window.x + x.0, window.y, x.1 - x.0, window.h),
                PixelRect::new(window.x, window.y + across.0, window.w, across.1 - across.0),
            ] {
                let band = intersect(band, canvas);
                for y in band.y..band.y + band.h {
                    let row = (y * w) as usize;
                    newest_body[row + band.x as usize..row + (band.x + band.w) as usize]
                        .fill(order);
                }
            }
        }
        let mut with_depth = newest_body.iter().filter(|&&order| order != 0).count() as u64;
        for (order, (_, tile)) in (1..).zip(windows) {
            let window = window_rect(tile.content_rect, m.title_height);
            let reached = intersect(shadow.shadow_rect(window), canvas);
            for y in reached.y..reached.y + reached.h {
                let row = (y * w) as usize;
                let reached = &newest_body[row + reached.x as usize..][..reached.w as usize];
                with_depth += reached.iter().filter(|&&body| body < order).count() as u64;
            }
        }
        let pixels = f64::from(w * h);
        [whole as f64 / pixels, with_depth as f64 / pixels]
    }

    /// Times `draws` draws of one 1080p scene at depth `C` on `device` and
    /// prints a row for each way of drawing it.
    fn time_draws<C: Channel>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_tiles: i32,
        per_frame: i32,
        reads_frame: bool,
        draws: usize,
    ) {
        let (w, h) = (1920, 1080);
        let bits = 8 * size_of::<C>();
        let mut s = RenderSettings {
            mode: OutputMode::Swarm,
            max_tiles,
            trail_frames: 120,
            ..RenderSettings::default()
        };
        if reads_frame {
            s.swarm_background = SwarmBackground::Source;
            s.live_windows = true;
        }
        let frame_pixels = frame_pixels::<C>(w, h, 120);
        let frame = reads_frame.then(|| View::from_pixels(&frame_pixels, w, h));
        let reads = if reads_frame { ", frame read" } else { "" };
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let tiles = trail_tiles((w, h), 120, per_frame, false);
        let windows = visible(&tiles, (w, h), max_tiles);
        let shown: Vec<Tile> = windows.iter().map(|(_, tile)| (*tile).clone()).collect();
        let count = shown.len();
        let [whole, with_depth] = overdraw(&windows, (w, h), &shadow);
        let mut out = vec![Argb::<C>::default(); (w * h) as usize];
        let warm_up = 20;

        let shared = SwarmPipelines::new(device, queue);
        shared.prepare::<C>();
        let mut pass = SwarmPass::new(shared);
        let placed = cut_tiles(&mut pass, &shown, (w, h)).expect("the atlas holds the tiles");
        let composites = composites(device, bits);
        let variants = [(Occlusion::None, whole), (Occlusion::Depth, with_depth)]
            .into_iter()
            .flat_map(|o| composites.iter().map(move |&c| (o, c)));
        for ((occlusion, shaded), composite) in variants {
            pass.set_composite(composite);
            let composite = pass.composite_at(depth_index::<C>());
            let mut times = Vec::new();
            for _ in 0..warm_up + draws {
                let time = pass
                    .draw(
                        &mut ViewMut::from_pixels(&mut out, w, h),
                        Layers::Windows(shown.iter().zip(placed.slots.iter().copied()), occlusion),
                        frame.as_ref(),
                        &s,
                        &shadow,
                    )
                    .expect("the draw comes back");
                times.push(time);
            }
            let times = &times[warm_up..];
            let part = |f: fn(&DrawTime) -> Duration| {
                median_and_worst(&mut times.iter().map(f).collect::<Vec<_>>()).0
            };
            let (median, worst) =
                median_and_worst(&mut times.iter().map(DrawTime::total).collect::<Vec<_>>());
            println!(
                "| {bits} bit | {count} | render pass, {occlusion:?}, {composite:?}{reads} | {median:.2} ms \
                 | {worst:.2} ms | {:.2} ms | {:.2} ms | {:.2} ms | {shaded:.1} |",
                part(|t| t.submit),
                part(|t| t.wait),
                part(|t| t.copy),
            );
        }
        let [(tile_texels, tile_room), (bar_texels, bar_room)] = pass.atlas_usage();
        println!(
            "atlas for {count} windows: tiles {tile_texels} of {tile_room} texels, title bars \
             {bar_texels} of {bar_room} texels"
        );
    }

    #[test]
    #[ignore = "a timed run on the PC's slot; SWARM_PASS_ADAPTER picks the GPU"]
    fn bench_draw() {
        let _lock = gpu::gpu_test_lock();
        let (_, device, queue) = open(wgpu::Limits::default());
        println!(
            "| depth | windows | path | median | worst | submit | wait | copy | fragments per \
             pixel |"
        );
        // From no windows to the 591 stacked ones.
        let scenes = [
            (1, 0),
            (1, 1),
            (8, 1),
            (20, 1),
            (40, 1),
            (60, 1),
            (100, 1),
            (60, 3),
            (100, 3),
            (1000, 9),
        ];
        for (max_tiles, per_frame) in scenes {
            time_draws::<u8>(&device, &queue, max_tiles, per_frame, false, 300);
        }
        time_draws::<u8>(&device, &queue, 60, 3, true, 300);
        for (max_tiles, per_frame) in scenes {
            time_draws::<u16>(&device, &queue, max_tiles, per_frame, false, 300);
            time_draws::<f32>(&device, &queue, max_tiles, per_frame, false, 300);
        }
    }

    /// The texels of `frame`, RGBA8 or RGBA32F, as red, green, blue and alpha
    /// units.
    fn read_frame(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &vfx_core::Frame,
    ) -> Vec<[f32; 4]> {
        let texel = frame.format.block_copy_size(None).expect("a colour format");
        let row = (frame.width * texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(frame.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            frame.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            frame.texture.size(),
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device answers");
        let mapped = buffer.slice(..).get_mapped_range().expect("it mapped");
        let used = (frame.width * texel) as usize;
        let mut texels = Vec::with_capacity((frame.width * frame.height) as usize);
        for row in mapped.chunks(row as usize) {
            if frame.format == wgpu::TextureFormat::Rgba32Float {
                let units: &[[f32; 4]] = bytemuck::cast_slice(&row[..used]);
                texels.extend_from_slice(units);
            } else {
                let bytes: &[[u8; 4]] = bytemuck::cast_slice(&row[..used]);
                texels.extend(bytes.iter().map(|t| t.map(u8::to_unit)));
            }
        }
        texels
    }

    /// Holds [`SwarmPass::submit_into`] a frame of `format` to
    /// [`SwarmPass::draw`] for each swarm case at depth `C`, within
    /// `tolerance` units a channel.
    fn compare_into_frame<C: Channel>(
        gpu: &vfx_core::Gpu,
        format: wgpu::TextureFormat,
        composite: Option<Composite>,
        tolerance: f32,
    ) {
        let (w, h) = (640, 360);
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let target = vfx_core::Frame::new(gpu, w as u32, h as u32, format);
        for (name, s) in cases() {
            let tiles = trail_tiles((w, h), 12, 3, s.mirror);
            let windows = visible(&tiles, (w, h), s.max_tiles);
            let pixels = frame_pixels::<C>(w, h, 12);
            let frame = View::from_pixels(&pixels, w, h);
            let mut pass = SwarmPass::new(SwarmPipelines::new(&gpu.device, &gpu.queue));
            pass.set_composite(composite);
            let placed = cut_tiles(&mut pass, &tiles, (w, h)).expect("the atlas holds the tiles");
            let slots = || windows.iter().map(|&(i, tile)| (tile, placed.slots[i]));
            let mut read_back = vec![Argb::<C>::default(); (w * h) as usize];
            pass.draw(
                &mut ViewMut::from_pixels(&mut read_back, w, h),
                Layers::Windows(slots(), Occlusion::Depth),
                Some(&frame),
                &s,
                &shadow,
            )
            .expect("the draw comes back");
            pass.submit_into(
                &target,
                Layers::Windows(slots(), Occlusion::Depth),
                DrawFrame::Rows(&frame),
                &s,
                &shadow,
            )
            .expect("the draw is accepted");
            let in_frame = read_frame(&gpu.device, &gpu.queue, &target);
            let apart = read_back
                .iter()
                .zip(&in_frame)
                .flat_map(|(p, t)| {
                    let units = [p.red, p.green, p.blue, p.alpha].map(C::to_unit);
                    std::array::from_fn::<f32, 4, _>(|i| (units[i] - t[i]).abs())
                })
                .fold(0.0, f32::max);
            let bits = 8 * size_of::<C>();
            assert!(
                apart <= tolerance,
                "{bits} bit {name} into {format:?}, composite {composite:?}: {apart} units apart"
            );
        }
    }

    /// Pixels of the Source backdrop that no window or shadow covers match the float frame,
    /// with a tile cut from that frame before the draw. The frame has steps finer than
    /// 8 bits and values above 1.0.
    #[test]
    fn source_backdrop_matches_float_frame() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (w, h) = (320, 180);
        let pixels = Vec::from_fn((w * h) as usize, |i| Argb::<f32> {
            alpha: 1.0,
            red: 0.25 + i as f32 / 262_144.0,
            green: 1.0 + (i as i32 % w) as f32 / 64.0,
            blue: 4.0,
        });
        let frame = View::from_pixels(&pixels, w, h);
        let blob = crate::motion::Blob {
            bounds: crate::motion::NormRect {
                x: 0.05,
                y: 0.2,
                w: 0.2,
                h: 0.3,
            },
            ..Default::default()
        };
        let tile = Tile::new(&blob, Some((w, h)), String::new(), w, h, false);
        let mut pass = SwarmPass::new(context.swarm.clone());
        let placed = pass
            .cut_tiles(std::slice::from_ref(&tile), Some(&frame), None, false, h)
            .expect("the atlas has room");
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            swarm_background: crate::render::SwarmBackground::Source,
            ..RenderSettings::default()
        };
        let mut drawn = vec![Argb::<f32>::default(); (w * h) as usize];
        pass.draw(
            &mut ViewMut::from_pixels(&mut drawn, w, h),
            Layers::Windows([(&tile, placed.slots[0])], Occlusion::Depth),
            Some(&frame),
            &s,
            &shadow_kernel(SwarmMetrics::new(h).scale),
        )
        .expect("the draw comes back");

        let exact = own_composite(context.swarm.device(), 2) == Composite::Float;
        let window_changed = (drawn.iter().zip(&pixels)).any(|(d, p)| d.blue != p.blue);
        assert!(window_changed, "no window was drawn");
        for y in 0..h {
            for x in w / 2..w {
                let at = (y * w + x) as usize;
                let (d, p) = (drawn[at], pixels[at]);
                let channels = [(d.red, p.red), (d.green, p.green), (d.blue, p.blue)];
                for (drawn, sent) in channels {
                    let kept = match exact {
                        true => drawn.to_bits() == sent.to_bits(),
                        // A half float composite keeps 11 bits of a value.
                        false => (drawn - sent).abs() <= sent / 2048.0,
                    };
                    assert!(kept, "({x}, {y}): {sent} came out as {drawn}");
                }
            }
        }
    }

    /// A frame in RAM and the same frame as a texture, with a host texture to draw each into.
    struct FramePair {
        pixels: Vec<Argb<u8>>,
        texture: wgpu::TextureView,
        from_rows: vfx_core::Frame,
        from_texture: vfx_core::Frame,
    }

    impl FramePair {
        const SIZE: (i32, i32) = (320, 180);

        fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
            let (w, h) = Self::SIZE;
            let pixels = frame_pixels::<u8>(w, h, 12);
            let texture = frame_texture(device, queue, &pixels, (w, h));
            let gpu = vfx_core::Gpu::from_parts(device.clone(), queue.clone());
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let target = || vfx_core::Frame::new(&gpu, w as u32, h as u32, format);
            Self {
                from_rows: target(),
                from_texture: target(),
                pixels,
                texture,
            }
        }

        fn rows(&self) -> View<'_, u8> {
            View::from_pixels(&self.pixels, Self::SIZE.0, Self::SIZE.1)
        }

        /// Draws `layers` into `from_rows` from the rows and into `from_texture` from the
        /// texture, and returns whether the two pictures are equal.
        fn draws_alike<'m, 't, W: IntoIterator<Item = (&'t Tile, Slot)>>(
            &self,
            pass: &mut SwarmPass,
            layers: impl Fn() -> Layers<'m, W>,
            s: &RenderSettings,
        ) -> bool {
            let shadow = shadow_kernel(SwarmMetrics::new(Self::SIZE.1).scale);
            let rows = self.rows();
            pass.submit_into(
                &self.from_rows,
                layers(),
                DrawFrame::Rows(&rows),
                s,
                &shadow,
            )
            .expect("the draw is accepted");
            let texture = DrawFrame::<u8>::Texture(&self.texture, Self::SIZE);
            pass.submit_into(&self.from_texture, layers(), texture, s, &shadow)
                .expect("the draw is accepted");
            let (device, queue) = (&pass.shared.device, &pass.shared.queue);
            read_frame(device, queue, &self.from_rows)
                == read_frame(device, queue, &self.from_texture)
        }
    }

    /// A frame given as an RGBA8 texture of its ARGB bytes draws the same windows as its rows,
    /// the source backdrop and live windows included.
    #[test]
    fn frame_texture_draws_windows_like_rows() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let pair = FramePair::new(context.swarm.device(), context.swarm.queue());
        let size = FramePair::SIZE;
        for (name, mut s) in cases() {
            s.swarm_background = SwarmBackground::Source;
            s.live_windows = true;
            let tiles = trail_tiles(size, 12, 3, s.mirror);
            let windows = visible(&tiles, size, s.max_tiles);
            let mut pass = SwarmPass::new(context.swarm.clone());
            let placed = cut_tiles(&mut pass, &tiles, size).expect("the atlas holds the tiles");
            let slots = || windows.iter().map(|&(i, tile)| (tile, placed.slots[i]));
            let layers = || Layers::Windows(slots(), Occlusion::Depth);
            assert!(pair.draws_alike(&mut pass, layers, &s), "{name}");
        }
    }

    #[test]
    fn frame_texture_draws_marks_like_rows() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        assert_marks_from_texture_like_rows(context.swarm.device(), context.swarm.queue());
    }

    /// Overlay and both mattes drawn from a frame texture equal the same marks drawn from
    /// the frame's rows.
    fn assert_marks_from_texture_like_rows(device: &wgpu::Device, queue: &wgpu::Queue) {
        let pair = FramePair::new(device, queue);
        let motion = marked_segmentation();
        for mode in [OutputMode::Overlay, OutputMode::Matte, OutputMode::BoxMatte] {
            let s = RenderSettings {
                mode,
                mirror: true,
                ..RenderSettings::default()
            };
            let marks = Marks::new::<u8>(&s, &motion, 7, FramePair::SIZE).expect("marks");
            let layers = || Layers::<std::iter::Empty<_>>::Marks(&marks);
            let mut pass = SwarmPass::new(SwarmPipelines::new(device, queue));
            assert!(pair.draws_alike(&mut pass, layers, &s), "{mode:?}");
        }
    }

    /// An RGBA8 texture holding `pixels`' ARGB bytes, the form [`DrawFrame::Texture`] takes.
    fn frame_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pixels: &[Argb<u8>],
        (w, h): (i32, i32),
    ) -> wgpu::TextureView {
        let size = wgpu::Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w as u32 * 4),
            rows_per_image: None,
        };
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(pixels),
            layout,
            size,
        );
        texture.create_view(&Default::default())
    }

    /// Draws windows of a black picture at `rects` over a `(w, h)` frame of grey `shade`, on
    /// the process's test device, with the source as the backdrop.
    fn draw_windows(rects: &[PixelRect], (w, h): (i32, i32), shade: u8) -> Vec<Argb<u8>> {
        let context = gpu::test_context();
        let mut pass = SwarmPass::new(context.swarm.clone());
        let tiles: Vec<Tile> = rects
            .iter()
            .map(|&rect| Tile {
                content_rect: rect,
                clipped_rect: rect,
                crop: Some(rect),
                cut_from: TileFrame::Analysed,
                title: "LO.FI.SCI.FI motion#412.1".into(),
                hidden: false,
            })
            .collect();
        let opaque = |v: u8| Argb {
            alpha: 255,
            red: v,
            green: v,
            blue: v,
        };
        let black = vec![opaque(0); (w * h) as usize];
        let backdrop = vec![opaque(shade); (w * h) as usize];
        let placed = pass
            .cut_tiles(
                &tiles,
                Some(&View::from_pixels(&black, w, h)),
                None,
                false,
                h,
            )
            .expect("the atlas holds the tiles");
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            swarm_background: SwarmBackground::Source,
            ..RenderSettings::default()
        };
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let mut drawn = vec![Argb::<u8>::default(); (w * h) as usize];
        pass.draw(
            &mut ViewMut::from_pixels(&mut drawn, w, h),
            Layers::Windows(
                tiles.iter().zip(placed.slots.iter().copied()),
                Occlusion::Depth,
            ),
            Some(&View::from_pixels(&backdrop, w, h)),
            &s,
            &shadow,
        )
        .expect("the draw comes back");
        drawn
    }

    /// The title bar at 1x has segcam's baked rows: the bar's middle, the hairline on top,
    /// and a rounded corner that shows the backdrop.
    #[test]
    fn title_bar_matches_baked_rows() {
        let _lock = gpu::gpu_test_lock();
        let w = 720;
        let rects = [
            PixelRect::new(60, 100, 240, 120),
            PixelRect::new(380, 100, 300, 120),
        ];
        let drawn = draw_windows(&rects, (w, 1080), 0x80);
        let at = |x: i32, y: i32| drawn[(y * w + x) as usize];
        assert_eq!(at(60 + 120, 100 - 14).red, 0x28, "bar middle");
        assert_eq!(at(60 + 120, 100 - 28).red, 0x4e, "hairline");
        let (corner, outside) = (at(60, 72).red, at(59, 72).red);
        assert!(
            corner.abs_diff(outside) <= 2,
            "corner {corner}, beside {outside}"
        );
        assert_eq!(at(61, 160).green, 0, "content");
    }

    /// At 2x on white, the darkness below a window is its shadow.
    #[test]
    fn window_shadow_falls_below() {
        let _lock = gpu::gpu_test_lock();
        let w = 760;
        let drawn = draw_windows(&[PixelRect::new(140, 356, 480, 240)], (w, 2160), 255);
        let at = |x: i32, y: i32| drawn[(y * w + x) as usize];
        assert!(at(380, 300 + 296 + 10).red < 200, "shadow below");
        assert_eq!(at(380, 300 + 296 + 200).red, 255, "far from the window");
    }

    #[test]
    #[ignore = "SWARM_PASS_ADAPTER and SWARM_PASS_BACKEND pick the GPU"]
    fn submit_into_matches_draw() {
        let _lock = gpu::gpu_test_lock();
        let (_, device, queue) = open(wgpu::Limits::default());
        let gpu = vfx_core::Gpu::from_parts(device, queue);
        use wgpu::TextureFormat::{Rgba8Unorm, Rgba32Float};
        // The same values in the frame's format.
        let exact = 1e-6;
        // One side rounds to its 8 or 16 bits and the other keeps the
        // composite's value.
        let (level_8, level_16) = (0.6 / 255.0, 0.6 / 32768.0);
        compare_into_frame::<u8>(&gpu, Rgba8Unorm, None, exact);
        compare_into_frame::<u8>(&gpu, Rgba8Unorm, Some(Composite::HalfFloat), exact);
        compare_into_frame::<u8>(&gpu, Rgba32Float, None, exact);
        compare_into_frame::<u16>(&gpu, Rgba8Unorm, None, level_8);
        compare_into_frame::<u16>(&gpu, Rgba32Float, None, level_16);
        compare_into_frame::<f32>(&gpu, Rgba8Unorm, None, level_8);
        compare_into_frame::<f32>(&gpu, Rgba32Float, None, exact);
    }

    #[test]
    #[ignore = "SWARM_PASS_ADAPTER and SWARM_PASS_BACKEND pick the GPU"]
    fn canvas_over_texture_limit_is_refused() {
        let _lock = gpu::gpu_test_lock();
        let (_, device, queue) = open(wgpu::Limits {
            max_texture_dimension_2d: 2048,
            ..wgpu::Limits::default()
        });
        let (w, h) = (2560, 1440);
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let s = cases().remove(0).1;
        let tiles = trail_tiles((w, h), 2, 3, false);
        let mut pass = SwarmPass::new(SwarmPipelines::new(&device, &queue));
        let placed = cut_tiles(&mut pass, &tiles, (w, h)).expect("these tiles are under the limit");
        let mut out = vec![Argb::<u8>::default(); (w * h) as usize];
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let drawn = pass.draw(
            &mut ViewMut::from_pixels(&mut out, w, h),
            Layers::Windows(
                tiles.iter().zip(placed.slots.iter().copied()),
                Occlusion::Depth,
            ),
            None,
            &s,
            &shadow,
        );
        let refused = DrawError::CanvasTooLarge {
            width: 2560,
            height: 1440,
            limit: 2048,
        };
        assert_eq!(
            drawn.err().map(|e| e.to_string()),
            Some(refused.to_string())
        );
        let error = pollster::block_on(validation.pop());
        assert!(error.is_none(), "the device saw {error:?}");
    }

    /// Times `draws` draws of one 1080p scene into an RGBA8 frame on `gpu`,
    /// from the submit until the GPU is done, and prints a row per path.
    fn time_draws_into_frame(gpu: &vfx_core::Gpu, max_tiles: i32, per_frame: i32, draws: usize) {
        let (w, h) = (1920, 1080);
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let tiles = trail_tiles((w, h), 120, per_frame, false);
        let windows = visible(&tiles, (w, h), max_tiles);
        let shown: Vec<Tile> = windows.iter().map(|(_, tile)| (*tile).clone()).collect();
        let count = shown.len();
        let target = vfx_core::Frame::new(gpu, w as u32, h as u32, wgpu::TextureFormat::Rgba8Unorm);
        let settings = |straight_alpha| RenderSettings {
            mode: OutputMode::Swarm,
            max_tiles,
            trail_frames: 120,
            straight_alpha,
            ..RenderSettings::default()
        };
        let warm_up = 20;
        let wait = || {
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the device answers");
        };
        let row = |path: &str, times: &mut [Duration]| {
            let (median, worst) = median_and_worst(&mut times[warm_up..]);
            println!("| {count} | {path} | {median:.2} ms | {worst:.2} ms |");
        };

        let shared = SwarmPipelines::new(&gpu.device, &gpu.queue);
        let mut pass = SwarmPass::new(shared);
        let placed = cut_tiles(&mut pass, &shown, (w, h)).expect("the atlas holds the tiles");
        for (path, composite, straight_alpha) in [
            ("render pass, straight into the frame", None, false),
            (
                "render pass, 8 bit composite, then a pass into the frame",
                None,
                true,
            ),
            (
                "render pass, half float composite, then a pass into the frame",
                Some(Composite::HalfFloat),
                false,
            ),
        ] {
            pass.set_composite(composite);
            let s = settings(straight_alpha);
            let mut times = Vec::new();
            for _ in 0..warm_up + draws {
                let started = Instant::now();
                pass.submit_into::<u8>(
                    &target,
                    Layers::Windows(
                        shown.iter().zip(placed.slots.iter().copied()),
                        Occlusion::Depth,
                    ),
                    DrawFrame::None,
                    &s,
                    &shadow,
                )
                .expect("the draw is accepted");
                wait();
                times.push(started.elapsed());
            }
            row(path, &mut times);
        }
    }

    /// The tile atlas is full and may not grow while the title bars' atlas does, so a cut without
    /// room has nothing to wait for.
    #[test]
    fn bar_growth_brings_tiles_no_room() {
        let context = gpu::test_context();
        let mut pass = SwarmPass::new(context.swarm.clone());
        let size = (320, 180);
        let tiles = trail_tiles(size, 1, 1, false);
        pass.start_growth();
        assert!(cut_tiles(&mut pass, &tiles, size).is_none());
        assert!(pass.atlas_growing());
        let mut atlases = lock(&pass.atlases);
        atlases.bars.pending_growth = atlases.tiles.pending_growth.take();
        drop(atlases);
        pass.refuse_growth();
        assert!(cut_tiles(&mut pass, &tiles, size).is_none());
        assert!(!pass.atlas_growing());
    }

    #[test]
    #[ignore = "a timed run on the PC's slot; SWARM_PASS_ADAPTER picks the GPU"]
    fn bench_draw_into_frame() {
        let _lock = gpu::gpu_test_lock();
        let (_, device, queue) = open(wgpu::Limits::default());
        let gpu = vfx_core::Gpu::from_parts(device, queue);
        println!("| windows | path | median | worst |");
        for (max_tiles, per_frame) in [(60, 3), (1000, 9)] {
            time_draws_into_frame(&gpu, max_tiles, per_frame, 300);
        }
    }

    #[test]
    #[ignore = "SWARM_PASS_ADAPTER picks the GPU; set SWARM_PASS_BACKEND=gl"]
    fn square_atlas_draws_at_cube_layer_counts() {
        let _lock = gpu::gpu_test_lock();
        let (_, device, queue) = open(wgpu::Limits::default());
        let shared = SwarmPipelines::new(&device, &queue);
        let (w, h) = (640, 360);
        let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
        let s = RenderSettings {
            mode: OutputMode::Swarm,
            max_tiles: 1000,
            ..RenderSettings::default()
        };
        let tiles = trail_tiles((w, h), 120, 3, false);
        let pixels = frame_pixels::<u8>(w, h, 120);
        let frame = View::from_pixels(&pixels, w, h);
        let draw = |pass: &mut SwarmPass, slots: &[Slot], windows: &[(usize, &Tile)]| {
            let mut drawn = vec![Argb::<u8>::default(); (w * h) as usize];
            pass.draw(
                &mut ViewMut::from_pixels(&mut drawn, w, h),
                Layers::Windows(
                    windows.iter().map(|&(i, tile)| (tile, slots[i])),
                    Occlusion::Depth,
                ),
                Some(&frame),
                &s,
                &shadow,
            )
            .expect("the draw comes back");
            drawn
        };
        for most_layers in [6, 12, 24] {
            let mut pass = SwarmPass::new(shared.clone());
            pass.limit_tile_atlas(256, most_layers);
            let mut held = Vec::new();
            for frame in tiles.chunks(3) {
                let Some(placed) = cut_tiles(&mut pass, frame, (w, h)) else {
                    break;
                };
                held.push(placed);
            }
            let slots: Vec<Slot> = held.iter().flat_map(|p| p.slots.clone()).collect();
            let layers = lock(&pass.atlases).tiles.layers;
            let placed = &tiles[..slots.len()];
            let windows = visible(placed, (w, h), s.max_tiles);
            // The same windows from an atlas with room for them all.
            let mut roomy = SwarmPass::new(shared.clone());
            let all = cut_tiles(&mut roomy, placed, (w, h)).expect("the atlas holds the tiles");
            let expected = draw(&mut roomy, &all.slots, &windows);
            let drawn = draw(&mut pass, &slots, &windows);
            let d = difference(&expected, &drawn);
            println!(
                "at most {most_layers} layers: {layers} layers, {} windows, {d:?}",
                windows.len()
            );
            assert!(
                d.over_one * 100 <= d.pixels,
                "{layers} layers of a square atlas draw a wrong picture: {d:?}"
            );
            assert!(
                !layers.is_multiple_of(6),
                "a square atlas of {layers} layers is a cube map array on GL"
            );
        }
    }

    fn test_atlas(size: (u32, u32), limits: AtlasLimits) -> (wgpu::Device, wgpu::Queue, Atlas) {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        let atlas = Atlas::new(
            &device,
            "test",
            wgpu::TextureFormat::Rgba8Unorm,
            size,
            limits,
            None,
        );
        (device, queue, atlas)
    }

    mod widen {
        use super::*;

        const LIMITS: AtlasLimits = AtlasLimits {
            side: 4096,
            layers: 256,
            bytes: 8 * 1024 * 1024 * 4,
        };

        #[test]
        fn fits_canvas_wide_rect() {
            let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
            atlas.widen(&device, &queue, 2000);
            assert_eq!(atlas.size.0, 2048);
            let size = atlas.size;
            assert!(atlas.place(&device, &queue, 2000, 64).is_some());
            assert_eq!(atlas.size, size);
        }

        #[test]
        fn full_atlas_keeps_shelves() {
            let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
            let placed = std::iter::from_fn(|| atlas.place(&device, &queue, 1024, 1024)).count();
            assert_eq!(placed, 8);
            atlas.widen(&device, &queue, 2000);
            assert_eq!(atlas.size.0, 1024);
            assert_eq!(atlas.shelves.len(), 8);
        }
    }

    #[test]
    fn free_runs_coalesce() {
        let mut runs = FreeRuns::new(100);
        let taken = [30, 30, 40].map(|len| runs.allocate(len));
        assert_eq!(taken, [Some(0), Some(30), Some(60)]);
        assert_eq!(runs.allocate(1), None);
        runs.deallocate(0, 30);
        runs.deallocate(60, 40);
        assert_eq!(runs.allocate(50), None, "the free runs are apart");
        runs.deallocate(30, 30);
        assert!(runs.is_whole(100));
    }

    #[test]
    fn place_no_overlap() {
        let limits = AtlasLimits {
            side: 2048,
            layers: 2,
            bytes: u64::MAX,
        };
        let (device, queue, mut atlas) = test_atlas((2048, 2048), limits);
        let rects: Vec<_> = [(1500, 300), (600, 290), (500, 300), (2048, 1700)]
            .into_iter()
            .map(|(w, h)| {
                let at = atlas.place(&device, &queue, w, h);
                (at.expect("two layers hold these"), w, h)
            })
            .collect();
        for (i, &([x, y, layer], w, h)) in rects.iter().enumerate() {
            assert!(x + w <= 2048 && y + h <= 2048, "rect {i}");
            for &([x2, y2, layer2], w2, h2) in &rects[..i] {
                let apart =
                    layer != layer2 || x + w <= x2 || x2 + w2 <= x || y + h <= y2 || y2 + h2 <= y;
                assert!(apart, "rect {i} overlaps an earlier one");
            }
        }
        assert_eq!(
            atlas.place(&device, &queue, 2048, 2048),
            None,
            "neither layer has 2048 rows left"
        );
    }

    /// An editor's atlas under a browser's limits with one 1024 x 1024 tile in each of
    /// `layers` layers, the last `freed` of them freed.
    fn filled_atlas(layers: u32, freed: u32) -> (wgpu::Device, wgpu::Queue, Atlas) {
        let limits = AtlasLimits {
            side: 8192,
            layers: 256,
            bytes: 256 << 20,
        };
        let (device, queue, mut atlas) = test_atlas((1024, 1024), limits);
        atlas.rereads = true;
        let placed: Vec<_> = (0..layers)
            .map(|_| {
                atlas
                    .place(&device, &queue, 1024, 1024)
                    .expect("under the cap")
            })
            .collect();
        for &at in &placed[(layers - freed) as usize..] {
            atlas.free(at, 1024);
        }
        (device, queue, atlas)
    }

    #[test]
    fn place_skips_dropped_layers() {
        let (device, queue, mut atlas) = filled_atlas(41, 21);
        let (size, layers) = ((1024, 2048), 32);
        atlas.pending_growth = Some(PendingGrowth {
            texture: atlas_texture(&device, "test", atlas.format, size, layers),
            size,
            layers,
            granted: false,
            first_use: FirstUse::default(),
            uncopied: BTreeSet::new(),
            uncleared: Vec::new(),
            left: 0,
            reserved: Reservation {
                budget: None,
                bytes: 0,
            },
            refusal: Box::pin(std::future::pending()),
        });
        let placed: Vec<_> = (0..15)
            .map_while(|_| atlas.place(&device, &queue, 1024, 1024))
            .collect();
        assert_eq!(placed.len(), 12, "layers 20 to 31 are free and kept");
        atlas
            .pending_growth
            .as_mut()
            .expect("still pending")
            .refusal = Box::pin(std::future::ready(None));
        let below = atlas.place(&device, &queue, 1024, 1024);
        assert_eq!((atlas.size, atlas.layers), (size, layers));
        assert_eq!(below, Some([0, 1024, 0]), "the grown layers take it");
        for &at in &placed {
            assert!(at[2] < layers, "{at:?} is in a dropped layer");
            atlas.free(at, 1024);
        }
    }

    /// Two instances' tile atlases on one device, under one budget.
    mod atlas_budget {
        use super::*;

        const LAYER: u64 = 1024 * 1024 * 4;

        fn budgeted_atlas(device: &wgpu::Device, budget: &Arc<AtlasBudget>) -> Atlas {
            let limits = AtlasLimits {
                side: 1024,
                layers: 256,
                bytes: u64::MAX,
            };
            let format = wgpu::TextureFormat::Rgba8Unorm;
            Atlas::new(
                device,
                "test",
                format,
                (1024, 1024),
                limits,
                Some(budget.clone()),
            )
        }

        /// Places whole layer tiles in `atlas` until it can't grow, and returns where.
        fn fill(device: &wgpu::Device, queue: &wgpu::Queue, atlas: &mut Atlas) -> Vec<[u32; 3]> {
            std::iter::from_fn(|| atlas.place(device, queue, 1024, 1024)).collect()
        }

        /// An idle instance gives its room once. After that emptying it again gains nothing.
        #[test]
        fn empty_idle_skips_emptied_atlas() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(4 * LAYER));
            let mut tiles = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut tiles);
            (tiles.exact, tiles.rereads) = (true, true);
            let idle = Arc::new(Mutex::new(Atlases {
                bars: budgeted_atlas(&device, &budget),
                tiles,
                rendering: false,
                last_render: Instant::now(),
                tiles_lost: false,
            }));
            budget.register(&idle);
            for emptied in [true, false] {
                lock(&idle).tiles_lost = false;
                budget.empty_idle(&device, Duration::ZERO, || false);
                assert_eq!(lock(&idle).tiles_lost, emptied);
            }
        }

        /// A live instance fills the budget and last rendered `stopped_for` ago. Returns whether a
        /// second one takes its room, and how many layers that one fills.
        fn beside_stopped(stopped_for: Duration) -> (bool, usize) {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut tiles = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut tiles);
            budget.update(tiles.member, |d| d.last_render = ago(stopped_for));
            let first = Arc::new(Mutex::new(Atlases {
                bars: budgeted_atlas(&device, &Arc::new(AtlasBudget::new(LAYER))),
                tiles,
                rendering: false,
                last_render: ago(stopped_for),
                tiles_lost: false,
            }));
            budget.register(&first);
            let mut second = budgeted_atlas(&device, &budget);
            let placed = fill(&device, &queue, &mut second).len();
            (lock(&first).tiles_lost, placed)
        }

        #[test]
        fn stopped_live_atlas_gives_room() {
            let (lost, placed) = beside_stopped(Atlases::STOPPED_AFTER);
            assert!(lost);
            assert!(placed >= 16, "{placed} layers");
        }

        #[test]
        fn running_live_atlas_keeps_room() {
            let (lost, _) = beside_stopped(Duration::ZERO);
            assert!(!lost);
        }

        #[test]
        fn growth_stops_at_limit() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(10 * LAYER));
            let mut atlas = budgeted_atlas(&device, &budget);
            let placed = fill(&device, &queue, &mut atlas);
            assert_eq!(placed.len() as u64 * LAYER, budget.held());
            assert!(budget.held() <= 10 * LAYER, "{} held", budget.held());
            assert!(
                budget.held() > 6 * LAYER,
                "stopped short at {}",
                budget.held()
            );
        }

        #[test]
        fn empty_take_succeeds_over_limit() {
            let budget = AtlasBudget::new(LAYER);
            budget.take_unchecked(2 * LAYER);
            assert!(budget.take(0));
            assert!(!budget.take(1));
        }

        #[test]
        fn second_atlas_fills_remaining_budget() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(10 * LAYER));
            let mut first = budgeted_atlas(&device, &budget);
            let mut second = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut first);
            let held_by_first = first.bytes(first.size, first.layers);
            let placed = fill(&device, &queue, &mut second);
            assert!(budget.held() <= 10 * LAYER, "{} held", budget.held());
            assert_eq!(placed.len() as u64 * LAYER, 10 * LAYER - held_by_first);
        }

        /// Frees the tiles of `placed` one by one from the oldest, as a trail does, with a new
        /// tile for each where there is room.
        fn turn_over(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            atlas: &mut Atlas,
            placed: &mut Vec<[u32; 3]>,
        ) {
            for at in std::mem::take(placed) {
                atlas.resize(device, queue);
                atlas.free(at, 1024);
                placed.extend(atlas.place(device, queue, 1024, 1024));
            }
            for _ in 0..20 {
                atlas.resize(device, queue);
            }
        }

        #[test]
        fn refused_atlas_gets_equal_share() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut first = budgeted_atlas(&device, &budget);
            let mut on_first = fill(&device, &queue, &mut first);
            let mut second = budgeted_atlas(&device, &budget);
            let mut on_second = fill(&device, &queue, &mut second);
            assert!(on_second.len() < 5, "the first left {}", on_second.len());
            turn_over(&device, &queue, &mut first, &mut on_first);
            on_second.extend(fill(&device, &queue, &mut second));
            assert_eq!((on_first.len(), on_second.len()), (10, 10));
            assert!(budget.held() <= 20 * LAYER, "{} held", budget.held());
        }

        #[test]
        fn small_atlas_yields_room() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let _small = budgeted_atlas(&device, &budget);
            let mut large = budgeted_atlas(&device, &budget);
            let mut placed = fill(&device, &queue, &mut large);
            turn_over(&device, &queue, &mut large, &mut placed);
            assert!(placed.len() >= 17, "{} layers", placed.len());
        }

        #[test]
        fn share_splits_room_between_refused() {
            let budget = AtlasBudget::new(1200);
            let [_, a, b] = [200, 900, 100].map(|held| budget.join(held));
            assert_eq!(budget.share(a), 900);
            budget.update(b, |d| d.refused = Some(Instant::now()));
            assert_eq!(budget.share(a), 500);
            assert_eq!(budget.share(b), 500);
            budget.leave(b);
            assert_eq!(budget.share(a), 1000);
        }

        fn ago(time: Duration) -> Instant {
            let then = Instant::now().checked_sub(time);
            then.expect("the PC was on for a while")
        }

        /// A second atlas was refused room beside a full one. Returns the layers the first one
        /// has before and after its next renders, with the second one's demand changed.
        fn layers_beside_refused(change: impl FnOnce(&mut Demand)) -> (u32, u32) {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut first = budgeted_atlas(&device, &budget);
            let mut on_first = fill(&device, &queue, &mut first);
            let before = first.layers;
            let mut second = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut second);
            budget.update(second.member, change);
            turn_over(&device, &queue, &mut first, &mut on_first);
            (before, first.layers)
        }

        #[test]
        fn running_atlas_drains_beside_refused() {
            let (before, after) = layers_beside_refused(|_| {});
            assert!(after < before, "{before} to {after}");
        }

        /// The first atlas holds the whole budget, but its filled trail needed four layers.
        #[test]
        fn live_atlas_drains_to_need_beside_refused() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut first = budgeted_atlas(&device, &budget);
            let placed = fill(&device, &queue, &mut first);
            for &at in &placed[4..] {
                first.free(at, 1024);
            }
            first.note_peak();
            for _ in 0..30 {
                first.resize(&device, &queue);
            }
            assert_eq!(first.layers as usize, placed.len(), "nobody wanted them");
            let mut second = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut second);
            for _ in 0..30 {
                first.resize(&device, &queue);
            }
            assert_eq!(first.layers, 7);
        }

        #[test]
        fn stopped_atlas_loses_claim() {
            let (before, after) =
                layers_beside_refused(|d| d.last_render = ago(Demand::RUNNING_FOR));
            assert_eq!(before, after);
        }

        #[test]
        fn old_refusal_loses_claim() {
            let (before, after) =
                layers_beside_refused(|d| d.refused = Some(ago(Demand::REFUSAL_LASTS)));
            assert_eq!(before, after);
        }

        /// The atlases of an instance whose tile atlas filled a budget, beside a second one that
        /// was refused room. Returns whether the first gives its atlas up.
        fn gives_up(tiles_left: bool, refused: bool) -> bool {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut tiles = budgeted_atlas(&device, &budget);
            let placed = fill(&device, &queue, &mut tiles);
            for &at in &placed[usize::from(tiles_left)..] {
                tiles.free(at, 1024);
            }
            let mut atlases = Atlases {
                tiles,
                bars: budgeted_atlas(&device, &budget),
                rendering: true,
                last_render: Instant::now(),
                tiles_lost: false,
            };
            let mut second = budgeted_atlas(&device, &budget);
            if refused {
                fill(&device, &queue, &mut second);
            }
            let held = budget.held();
            atlases.give_up_unused(&device);
            budget.held() < held
        }

        #[test]
        fn refusal_takes_unused_atlas() {
            assert!(gives_up(false, true));
        }

        #[test]
        fn unused_atlas_stays_unless_wanted() {
            assert!(!gives_up(false, false));
        }

        #[test]
        fn atlas_with_tiles_stays() {
            assert!(!gives_up(true, true));
        }

        /// Three clips in an editor went over the budget, and playback of one drops a frame.
        #[test]
        fn dropped_frame_keeps_editor_layers() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(20 * LAYER));
            let mut clips = [0; 3].map(|_| {
                let mut atlas = budgeted_atlas(&device, &budget);
                (atlas.exact, atlas.rereads) = (true, true);
                let placed = Vec::from_fn(12, |_| {
                    (atlas.place(&device, &queue, 1024, 1024)).expect("an exact atlas grows")
                });
                (atlas, placed)
            });
            let (playing, placed) = &mut clips[2];
            let layers = playing.layers;
            playing.exact = false;
            turn_over(&device, &queue, playing, placed);
            assert_eq!((playing.layers, placed.len()), (layers, 12));
        }

        #[test]
        fn drop_returns_room() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(10 * LAYER));
            let mut first = budgeted_atlas(&device, &budget);
            fill(&device, &queue, &mut first);
            drop(first);
            assert_eq!(budget.held(), 0);
            let mut second = budgeted_atlas(&device, &budget);
            assert!(fill(&device, &queue, &mut second).len() > 6);
        }

        /// The copy into a texture of another format is a validation error, which panics on a
        /// device without an error handler.
        #[test]
        fn panicked_growth_returns_room() {
            let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
            let budget = Arc::new(AtlasBudget::new(10 * LAYER));
            let mut atlas = budgeted_atlas(&device, &budget);
            let (size, layers) = (atlas.size, 4);
            let format = wgpu::TextureFormat::R8Unorm;
            budget.take_unchecked(2 * LAYER);
            atlas.pending_growth = Some(PendingGrowth {
                texture: atlas_texture(&device, "test", format, size, layers),
                size,
                layers,
                granted: false,
                first_use: FirstUse::default(),
                uncopied: (0..2).collect(),
                uncleared: Vec::new(),
                left: 2,
                reserved: Reservation {
                    budget: Some(budget.clone()),
                    bytes: 2 * LAYER,
                },
                refusal: Box::pin(std::future::ready(None)),
            });
            let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fill(&device, &queue, &mut atlas)
            }));
            assert!(filled.is_err(), "the copy succeeded");
            drop(atlas);
            assert_eq!(budget.held(), 0);
        }
    }

    mod shrink {
        use super::*;

        const LIMITS: AtlasLimits = AtlasLimits {
            side: 1024,
            layers: 256,
            bytes: u64::MAX,
        };

        /// An atlas with a tile in each of its first `count` layers, and where they are.
        fn filled(count: usize) -> (wgpu::Device, wgpu::Queue, Atlas, Vec<[u32; 3]>) {
            let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
            atlas.rereads = true;
            let placed = Vec::from_fn(count, |_| {
                (atlas.place(&device, &queue, 1024, 1024)).expect("under the limits")
            });
            (device, queue, atlas, placed)
        }

        /// A live atlas gets a tile the size of a layer in each of 200 renders and copies four
        /// layers a render. Every tile finds room.
        #[test]
        fn live_atlas_grows_ahead() {
            let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
            atlas.growth_step = 4 * atlas.bytes(atlas.size, 1);
            let (mut textures, mut layers) = (0, atlas.layers);
            for n in 0..200 {
                atlas.resize(&device, &queue);
                assert!(
                    atlas.place(&device, &queue, 1024, 1024).is_some(),
                    "tile {n}"
                );
                textures += u32::from(atlas.layers != layers);
                layers = atlas.layers;
            }
            assert!(textures <= 14, "{textures} textures for 200 layers");
        }

        /// One render fills the atlas while a planned growth has most of its layers to copy.
        #[test]
        fn burst_finishes_planned_growth() {
            let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
            atlas.growth_step = 1;
            while atlas.pending_growth.is_none() || atlas.layers < 16 {
                atlas.resize(&device, &queue);
                assert!(atlas.place(&device, &queue, 1024, 1024).is_some());
            }
            let next = atlas.pending_growth.as_ref().expect("a planned growth");
            assert!(next.uncopied.len() > 1, "the copies are done");
            let layers = atlas.layers;
            for n in 0..3 * layers {
                let placed = atlas.place(&device, &queue, 1024, 1024);
                assert!(placed.is_some(), "tile {n} of the burst");
            }
        }

        /// The pending texture's first use still runs when the tiles need its room.
        mod during_first_use {
            use std::sync::atomic::AtomicBool;
            use std::sync::mpsc::Sender;

            use super::*;

            /// Starts a first use of `atlas`'s pending texture. It ends once the sender is dropped,
            /// or after 5 s, and then sets the flag.
            fn start_first_use(atlas: &mut Atlas) -> (Sender<()>, Arc<AtomicBool>) {
                let (end, ends) = std::sync::mpsc::channel::<()>();
                let over = Arc::new(AtomicBool::new(false));
                let sets = over.clone();
                let next = atlas.pending_growth.as_mut().expect("a pending texture");
                next.first_use = FirstUse::spawn(move || {
                    let _ = ends.recv_timeout(Duration::from_secs(5));
                    sets.store(true, Ordering::SeqCst);
                });
                (end, over)
            }

            /// An atlas without a free layer, whose larger texture is pending.
            fn full_atlas() -> (wgpu::Device, wgpu::Queue, Atlas) {
                let (device, queue, mut atlas) = test_atlas((1024, 1024), LIMITS);
                for _ in 0..atlas.layers {
                    let placed = atlas.place(&device, &queue, 1024, 1024);
                    assert!(placed.is_some());
                }
                let layers = 2 * atlas.layers;
                atlas.request_texture(&device, (1024, 1024), layers, 0);
                (device, queue, atlas)
            }

            #[test]
            fn live_tile_waits_briefly() {
                let (device, queue, mut atlas) = full_atlas();
                let (end, over) = start_first_use(&mut atlas);
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(10));
                    drop(end);
                });
                assert!(atlas.place(&device, &queue, 1024, 1024).is_some());
                assert!(
                    over.load(Ordering::SeqCst),
                    "the texture was used too early"
                );
            }

            /// Later renders don't wait for it again, and get room once it is over.
            #[test]
            fn overdue_costs_one_wait() {
                let (device, queue, mut atlas) = full_atlas();
                let (end, over) = start_first_use(&mut atlas);
                let mut place_timed = || {
                    let started = Instant::now();
                    let placed = atlas.place(&device, &queue, 1024, 1024);
                    assert!(placed.is_none());
                    started.elapsed()
                };
                assert!(place_timed() >= Atlas::LIVE_FIRST_USE_WAIT);
                let later: Duration = (0..10).map(|_| place_timed()).sum();
                assert!(later < Atlas::LIVE_FIRST_USE_WAIT, "waited {later:?} more");
                assert!(!over.load(Ordering::SeqCst), "waited without a limit");
                assert!(atlas.pending_growth.as_ref().is_some_and(|g| !g.granted));
                drop(end);
                let deadline = Instant::now() + Duration::from_secs(10);
                while atlas.place(&device, &queue, 1024, 1024).is_none() {
                    assert!(Instant::now() < deadline, "the growth never ended");
                    std::thread::yield_now();
                }
            }

            #[test]
            fn exact_tile_waits() {
                let (device, queue, mut atlas) = full_atlas();
                atlas.waits_for_first_use = true;
                let (end, over) = start_first_use(&mut atlas);
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(50));
                    drop(end);
                });
                assert!(atlas.place(&device, &queue, 1024, 1024).is_some());
                assert!(
                    over.load(Ordering::SeqCst),
                    "the texture was used too early"
                );
            }

            #[test]
            fn cancelled_shrink_returns_at_once() {
                let (device, queue, mut atlas, placed) = filled(30);
                atlas.free(placed[29], 1024);
                atlas.drain_to = Some(29);
                atlas.request_texture(&device, (1024, 1024), 29, 0);
                let (_end, over) = start_first_use(&mut atlas);
                assert!(atlas.place(&device, &queue, 1024, 1024).is_some());
                assert!(atlas.pending_growth.is_none(), "the shrink goes on");
                assert!(!over.load(Ordering::SeqCst), "the render waited");
            }
        }

        #[test]
        fn shrink_waits_for_upper_layers() {
            let (device, queue, mut atlas, placed) = filled(30);
            let grown = atlas.layers;
            atlas.peak_rows = 8 * 1024;
            atlas.drain_to_peak();
            atlas.resize(&device, &queue);
            assert_eq!(atlas.layers, grown, "the upper layers hold tiles");
            for &at in &placed[4..] {
                atlas.free(at, 1024);
            }
            for _ in 0..11 {
                atlas.resize(&device, &queue);
            }
            assert_eq!(atlas.layers, 11);
        }

        #[test]
        fn drain_places_in_kept_layers() {
            let (device, queue, mut atlas, placed) = filled(30);
            atlas.free(placed[2], 1024);
            atlas.free(placed[29], 1024);
            atlas.drain_to = Some(8);
            assert_eq!(atlas.place(&device, &queue, 1024, 1024), Some(placed[2]));
        }

        #[test]
        fn full_kept_layers_end_drain() {
            let (device, queue, mut atlas, placed) = filled(30);
            atlas.free(placed[29], 1024);
            atlas.drain_to = Some(8);
            assert_eq!(atlas.place(&device, &queue, 1024, 1024), Some(placed[29]));
            assert_eq!(atlas.drain_to, None);
        }

        #[test]
        fn refused_shrink_rests() {
            let (device, queue, mut atlas, placed) = filled(30);
            for &at in &placed[4..] {
                atlas.free(at, 1024);
            }
            let layers = atlas.layers;
            atlas.drain_to = Some(8);
            atlas.request_texture(&device, (1024, 1024), 8, 0);
            let source = Box::from("no memory");
            let refusal = std::future::ready(Some(wgpu::Error::OutOfMemory { source }));
            atlas.pending_growth.as_mut().expect("requested").refusal = Box::pin(refusal);
            for _ in 0..3 {
                atlas.resize(&device, &queue);
                assert!(atlas.pending_growth.is_none(), "asked again right away");
                assert_eq!((atlas.layers, atlas.drain_to), (layers, Some(8)));
            }
        }

        /// A trail that goes from 60 to 120 frames one frame a draw.
        #[test]
        fn gradual_trail_grows_in_steps() {
            let (device, queue, mut atlas, _) = filled(50);
            let (mut textures, mut layers) = (0, atlas.layers);
            for frames in 60..120 {
                atlas.expect_trail(frames, frames + 1);
                for _ in 0..3 {
                    atlas.resize(&device, &queue);
                    textures += u32::from(atlas.layers != layers);
                    layers = atlas.layers;
                }
                let placed = atlas.place(&device, &queue, 1024, 1024);
                assert!(placed.is_some());
                textures += u32::from(atlas.layers != layers);
                layers = atlas.layers;
            }
            assert!(textures <= 9, "{textures} textures for 60 more layers");
        }

        #[test]
        fn small_saving_keeps_layers() {
            let (_, _, mut atlas, _) = filled(30);
            atlas.peak_rows = 24 * 1024;
            atlas.drain_to_peak();
            assert_eq!(atlas.drain_to, None);
        }
    }

    /// A live swarm of one large window a frame.
    mod trail_change {
        use super::*;

        const CANVAS: (i32, i32) = (640, 360);

        struct Swarm {
            pass: SwarmPass,
            trail: std::collections::VecDeque<(Tile, AtlasAllocation)>,
            frame: i32,
        }

        impl Swarm {
            fn new(shared: &Arc<SwarmPipelines>) -> Self {
                Self {
                    pass: SwarmPass::new(shared.clone()),
                    trail: Default::default(),
                    frame: 0,
                }
            }

            /// A swarm whose renders are exact.
            fn editor(shared: &Arc<SwarmPipelines>) -> Self {
                let mut swarm = Self::new(shared);
                let _ = swarm.pass.begin_render(true);
                swarm
            }

            /// Draws `draws` frames with a trail of `trail_frames` and returns the last one.
            fn play(&mut self, draws: i32, trail_frames: i32) -> Vec<Argb<u8>> {
                let (w, h) = CANVAS;
                let s = RenderSettings {
                    trail_frames,
                    ..RenderSettings::default()
                };
                let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
                let mut out = vec![Argb::<u8>::default(); (w * h) as usize];
                for _ in 0..draws {
                    let n = self.frame % 90;
                    self.frame += 1;
                    self.pass.fit_tile_atlas((w as u32, h as u32));
                    let pixels = scene::frame_pixels::<u8>(w, h, n);
                    let rect = PixelRect::new(3 * n, 20 + n, 300, 160);
                    let tile = Tile {
                        content_rect: rect,
                        clipped_rect: rect,
                        crop: Some(rect),
                        cut_from: TileFrame::Analysed,
                        title: String::new(),
                        hidden: false,
                    };
                    self.trail.truncate(trail_frames as usize - 1);
                    let view = View::from_pixels(&pixels, w, h);
                    let tiles = std::slice::from_ref(&tile);
                    let placed = self.pass.cut_tiles(tiles, Some(&view), None, false, h);
                    self.trail.push_front((tile, placed.expect("room")));
                    let windows = self.trail.iter().rev();
                    let windows = windows.map(|(tile, placed)| (tile, placed.slots[0]));
                    let mut view = ViewMut::from_pixels(&mut out, w, h);
                    let layers = Layers::Windows(windows, Occlusion::Depth);
                    (self.pass.draw(&mut view, layers, None, &s, &shadow)).expect("a draw");
                }
                out
            }

            fn texels_held(&self) -> [u64; 2] {
                self.pass.atlas_usage().map(|(_, held)| held)
            }
        }

        #[test]
        fn shorter_trail_keeps_live_layers() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            swarm.play(130, 120);
            let long = swarm.texels_held();
            swarm.play(200, 24);
            assert_eq!(swarm.texels_held(), long);
        }

        #[test]
        fn shorter_trail_returns_editor_layers() {
            let context = gpu::test_context();
            let mut swarm = Swarm::editor(&context.swarm);
            swarm.play(60, 24);
            let start = swarm.texels_held();
            let held = [0; 3].map(|_| {
                swarm.play(130, 120);
                assert!(swarm.texels_held()[0] > start[0], "the atlas never grew");
                swarm.play(200, 24);
                swarm.texels_held()
            });
            let one_layer = [1024 * 1024, 1024 * 256];
            assert!(
                held[0][0] <= start[0] + one_layer[0] && held[0][1] <= start[1] + one_layer[1],
                "{held:?} held, {start:?} at the start"
            );
            assert_eq!(held, [held[0]; 3]);
        }

        #[test]
        fn restored_trail_keeps_atlas() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            swarm.play(130, 120);
            let texture = |swarm: &Swarm| lock(&swarm.pass.atlases).tiles.texture.clone();
            let before = texture(&swarm);
            for _ in 0..3 {
                swarm.play(100, 24);
                swarm.play(130, 120);
                assert_eq!(texture(&swarm), before);
            }
        }

        #[test]
        fn partly_restored_trail_returns_layers() {
            let context = gpu::test_context();
            let mut swarm = Swarm::editor(&context.swarm);
            swarm.play(130, 120);
            let long = swarm.texels_held()[0];
            swarm.play(30, 12);
            swarm.play(200, 24);
            assert!(swarm.texels_held()[0] < long);
        }

        /// An editor's instance whose first draw, at Trail 60, has the whole trail.
        fn opened_editor(shared: &Arc<SwarmPipelines>) -> Swarm {
            let mut swarm = Swarm::editor(shared);
            swarm.play(60, 60);
            (swarm.pass.last_trail, swarm.pass.filled_trail) = (None, 0);
            swarm.pass.fitting_trail = 0;
            swarm.play(1, 60);
            swarm
        }

        #[test]
        fn longer_editor_trail_expects_nothing() {
            let context = gpu::test_context();
            let mut swarm = opened_editor(&context.swarm);
            swarm.play(1, 61);
            assert!(!expects_growth(&swarm));
        }

        #[test]
        fn partly_raised_editor_trail_still_drains() {
            let context = gpu::test_context();
            let mut swarm = opened_editor(&context.swarm);
            swarm.play(1, 12);
            swarm.play(1, 24);
            assert!(swarm.pass.draws_until_drain.is_some());
        }

        fn expects_growth(swarm: &Swarm) -> bool {
            let atlases = lock(&swarm.pass.atlases);
            atlases.tiles.expected_layers.is_some() || atlases.tiles.pending_growth.is_some()
        }

        /// Trail goes to 120 and back before 120 frames were drawn, so the atlas never had room
        /// for them.
        #[test]
        fn unfilled_trail_expects_growth() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            swarm.play(60, 24);
            swarm.play(3, 120);
            swarm.play(10, 24);
            assert!(!expects_growth(&swarm));
            swarm.play(1, 120);
            assert!(expects_growth(&swarm));
        }

        /// One frame brings more windows than are free while the larger texture gets its first use.
        #[test]
        fn burst_during_growth_keeps_windows() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            let growing = |swarm: &Swarm| lock(&swarm.pass.atlases).tiles.pending_growth.is_some();
            for _ in 0..120 {
                if growing(&swarm) {
                    break;
                }
                swarm.play(1, 120);
            }
            assert!(growing(&swarm), "no planned growth in 120 frames");
            let layers = lock(&swarm.pass.atlases).tiles.layers as usize;
            let (w, h) = CANVAS;
            let rect = PixelRect::new(0, 0, w, h);
            let tile = Tile {
                content_rect: rect,
                clipped_rect: rect,
                crop: Some(rect),
                cut_from: TileFrame::Analysed,
                title: String::new(),
                hidden: false,
            };
            let pixels = scene::frame_pixels::<u8>(w, h, 0);
            let view = View::from_pixels(&pixels, w, h);
            let burst = vec![tile; 4 * layers];
            let deadline = Instant::now() + Duration::from_secs(10);
            let placed = loop {
                let placed = (swarm.pass).cut_tiles(&burst, Some(&view), None, false, h);
                match placed {
                    Some(placed) => break placed,
                    // Only an overdue first use on macOS leaves a live cut without room.
                    None => assert!(swarm.pass.atlas_growing(), "no room for all"),
                }
                assert!(Instant::now() < deadline, "the growth never ended");
                std::thread::sleep(Duration::from_millis(1));
            };
            assert_eq!(placed.slots.len(), burst.len());
        }

        /// The swarm comes back from Overlay with the same trail, which starts over.
        #[test]
        fn returned_swarm_keeps_atlas() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            swarm.play(130, 120);
            let texture = |swarm: &Swarm| lock(&swarm.pass.atlases).tiles.texture.clone();
            let before = texture(&swarm);
            swarm.trail.clear();
            for _ in 0..200 {
                swarm.pass.note_draw_without_windows();
            }
            swarm.play(130, 120);
            assert_eq!(texture(&swarm), before);
        }

        #[test]
        fn overshot_trail_expects_growth() {
            let context = gpu::test_context();
            let mut swarm = Swarm::new(&context.swarm);
            swarm.play(60, 24);
            swarm.play(3, 120);
            swarm.play(1, 100);
            assert!(expects_growth(&swarm));
        }

        /// Every frame while the atlas moves to a larger texture and to a smaller one, against
        /// an atlas that grows only when a tile needs it and never shrinks.
        #[test]
        fn move_leaves_pictures_unchanged() {
            let context = gpu::test_context();
            let mut moving = Swarm::editor(&context.swarm);
            let mut still = Swarm::editor(&context.swarm);
            let mut moves = 0;
            for (draws, trail_frames) in [(30, 12), (90, 60), (180, 12), (90, 60)] {
                for n in 0..draws {
                    still.pass.last_trail = None;
                    let expected = still.play(1, trail_frames);
                    assert_eq!(moving.play(1, trail_frames), expected, "draw {n}");
                    let atlases = lock(&moving.pass.atlases);
                    moves += usize::from(atlases.tiles.pending_growth.is_some());
                }
            }
            assert!(moves > 0, "no draw met a move under way");
            assert!(moving.texels_held()[0] <= 2 * still.texels_held()[0]);
        }
    }

    #[test]
    fn atlas_layers_avoid_gl_shapes() {
        assert_eq!(atlas_layers((256, 256), 1, 8), 2);
        for (wanted, layers) in [(6, 7), (12, 13), (24, 25), (8, 8)] {
            assert_eq!(atlas_layers((256, 256), wanted, 256), layers);
        }
        assert_eq!(atlas_layers((256, 256), 6, 6), 5);
        assert_eq!(atlas_layers((1024, 256), 6, 256), 6);
    }

    #[test]
    fn free_returns_all_rows() {
        let limits = AtlasLimits {
            side: 1024,
            layers: 4,
            bytes: u64::MAX,
        };
        let (device, queue, mut atlas) = test_atlas((1024, 1024), limits);
        let sizes = [(200, 200), (1000, 40), (800, 200), (1024, 1024), (30, 500)];
        let placed = sizes.map(|(w, h)| (atlas.place(&device, &queue, w, h), w));
        for (at, width) in placed {
            atlas.free(at.expect("four layers hold these"), width);
        }
        assert!(atlas.shelves.is_empty());
        assert!(atlas.rows.iter().all(|rows| rows.is_whole(1024)));
    }

    #[test]
    fn gate_limit_by_card() {
        let limit = |gib: u64| SwarmPass::gate_limit(Some(gib << 30)) >> 30;
        assert_eq!([4, 6, 8, 12, 24].map(limit), [2, 2, 3, 7, 19]);
        // An integrated GPU reports the memory it may share, here half of 32 GiB.
        assert_eq!(limit(16), 11);
        assert_eq!(
            SwarmPass::gate_limit(None) >> 30,
            2,
            "a card that doesn't tell"
        );
    }

    /// The windows of a trail differ in height. The atlas holds at most twice their texels.
    #[test]
    fn mixed_heights_share_shelves() {
        let limits = AtlasLimits {
            side: 4096,
            layers: 256,
            bytes: u64::MAX,
        };
        let (device, queue, mut atlas) = test_atlas((4096, 1024), limits);
        atlas.exact = true;
        let mut texels = 0;
        for n in 0..480 {
            let (w, h) = (80 + n * 73 % 420, 60 + n * 37 % 440);
            atlas.place(&device, &queue, w, h).expect("room");
            texels += u64::from(w) * u64::from(h);
        }
        let held = atlas.bytes(atlas.size, atlas.layers) / 4;
        assert!(held <= texels * 2, "{held} texels for {texels}");
    }

    /// A trail's churn: each frame's tiles go in and the oldest frame's come
    /// out, for 20,000 frames.
    #[test]
    fn atlas_bounded_under_churn() {
        let limits = AtlasLimits {
            side: 2048,
            layers: 256,
            bytes: u64::MAX,
        };
        let (device, queue, mut atlas) = test_atlas((2048, 2048), limits);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |below: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(below)) as u32
        };
        let mut trail = std::collections::VecDeque::new();
        let mut held = 0u64;
        let (mut most_held, mut most_layers) = (0u64, 0);
        for frame in 0..20_000 {
            if trail.len() == 120 {
                let oldest: Vec<([u32; 3], u32, u32)> = trail.pop_front().expect("120 frames");
                for (at, w, h) in oldest {
                    atlas.free(at, w);
                    held -= u64::from(w) * u64::from(h);
                }
            }
            // Tile sizes drift as a scene's segments do.
            let largest = 80 + 500 * ((frame / 700) % 3);
            let tiles = (0..1 + next(8))
                .map(|_| {
                    let (w, h) = (20 + next(largest), 20 + next(largest));
                    let at = atlas.place(&device, &queue, w, h);
                    held += u64::from(w) * u64::from(h);
                    (at.expect("256 layers hold a 120 frame trail"), w, h)
                })
                .collect();
            trail.push_back(tiles);
            most_held = most_held.max(held);
            most_layers = most_layers.max(atlas.layers);
        }
        let layer = 2048 * 2048;
        assert!(
            u64::from(most_layers) * layer <= most_held * 4,
            "{most_layers} layers for at most {most_held} texels held"
        );
    }

    mod grow {
        use super::*;

        #[test]
        #[ignore = "SWARM_PASS_ADAPTER and SWARM_PASS_BACKEND pick the GPU"]
        fn preserves_tiles() {
            let _lock = gpu::gpu_test_lock();
            let (_, device, queue) = open(wgpu::Limits::default());
            let (w, h) = (1920, 1080);
            let shadow = shadow_kernel(SwarmMetrics::new(h).scale);
            let s = RenderSettings {
                mode: OutputMode::Swarm,
                max_tiles: 1000,
                trail_frames: 120,
                ..RenderSettings::default()
            };
            let tiles = trail_tiles((w, h), 120, 9, false);
            let windows = visible(&tiles, (w, h), s.max_tiles);
            let shared = SwarmPipelines::new(&device, &queue);
            let draw = |pass: &mut SwarmPass, slots: &[Slot]| {
                let mut drawn = vec![Argb::<u8>::default(); (w * h) as usize];
                pass.draw(
                    &mut ViewMut::from_pixels(&mut drawn, w, h),
                    Layers::Windows(
                        windows.iter().map(|&(i, tile)| (tile, slots[i])),
                        Occlusion::Depth,
                    ),
                    None,
                    &s,
                    &shadow,
                )
                .expect("the draw comes back");
                drawn
            };

            // Every growth step copies layers that tiles are already in.
            let mut grown = SwarmPass::new(shared.clone());
            let frames: Vec<_> = tiles
                .chunks(9)
                .map(|frame| cut_tiles(&mut grown, frame, (w, h)).expect("the atlas grows"))
                .collect();
            let layers = lock(&grown.atlases).tiles.layers;
            assert!(layers >= 16, "the atlas grew to {layers} layers");
            let slots: Vec<Slot> = frames.iter().flat_map(|f| f.slots.clone()).collect();
            let from_grown = draw(&mut grown, &slots);

            // Here the tiles go into an atlas that is already large enough.
            let mut large = SwarmPass::new(shared);
            drop(cut_tiles(&mut large, &tiles, (w, h)).expect("the atlas grows"));
            let placed = cut_tiles(&mut large, &tiles, (w, h)).expect("the atlas has room");
            assert_eq!(lock(&large.atlases).tiles.layers, layers);
            let from_large = draw(&mut large, &placed.slots);
            assert!(from_grown == from_large, "a tile changed as the atlas grew");
        }

        #[test]
        fn widens_in_place() {
            let limits = AtlasLimits {
                side: 1024,
                layers: 8,
                bytes: u64::MAX,
            };
            let (device, queue, mut atlas) = test_atlas((256, 256), limits);
            let first = atlas.place(&device, &queue, 200, 200);
            let wide = atlas.place(&device, &queue, 1000, 40);
            assert!(wide.is_some());
            assert_eq!((atlas.size, atlas.layers), ((1024, 256), 2));
            let beside = atlas.place(&device, &queue, 800, 200);
            assert_eq!((first, beside), (Some([0, 0, 0]), Some([200, 0, 0])));
        }

        #[test]
        fn stops_at_limits() {
            let limits = AtlasLimits {
                side: 1024,
                layers: 8,
                bytes: 1024 * 1024 * 4 * 7,
            };
            let (device, queue, mut atlas) = test_atlas((256, 256), limits);
            let mut placed = 0;
            while atlas.place(&device, &queue, 1024, 1024).is_some() {
                placed += 1;
            }
            assert_eq!((atlas.size, atlas.layers), ((1024, 1024), 7));
            assert_eq!(placed, 7, "the byte limit allows seven of eight layers");
            let past_side = atlas.place(&device, &queue, 1025, 16);
            assert_eq!(past_side, None);
        }

        #[test]
        fn drops_empty_layers() {
            // 41 layers of 1024 x 1024 are 164 MB; 41 of 1024 x 2000 would go
            // over the 256 MB cap, 32 fit.
            let (device, queue, mut atlas) = filled_atlas(41, 21);
            assert_eq!((atlas.layers, atlas.used_layers()), (41, 20));
            let tall = atlas.place(&device, &queue, 1024, 2000);
            assert_eq!(tall, Some([0, 0, 20]));
            assert_eq!((atlas.size, atlas.layers), ((1024, 2000), 32));
            assert_eq!(atlas.rows.len(), 32);
            let below = atlas.place(&device, &queue, 1024, 960);
            assert_eq!(below, Some([0, 1024, 0]), "the kept layers gained rows");
        }

        #[test]
        fn height_matches_rows() {
            let limits = AtlasLimits {
                side: 8192,
                layers: 256,
                bytes: 256 << 20,
            };
            let (device, queue, mut atlas) = test_atlas((1024, 1024), limits);
            let mut placed = 0;
            while atlas.place(&device, &queue, 1024, 1056).is_some() {
                placed += 1;
            }
            assert_eq!((atlas.size, atlas.layers), ((1024, 1056), 62));
            assert_eq!(placed, 62, "one full height window a layer");
        }

        #[test]
        fn stops_after_small_refusal() {
            // Taller than the device's 8192 texels, so wgpu refuses the texture.
            let limits = AtlasLimits {
                side: 16384,
                layers: 256,
                bytes: 256 << 20,
            };
            let (device, queue, mut atlas) = test_atlas((1024, 8192), limits);
            let placed: Vec<_> = (0..8)
                .map(|_| {
                    atlas
                        .place(&device, &queue, 1024, 8192)
                        .expect("8 layers fit")
                })
                .collect();
            for at in placed {
                atlas.free(at, 1024);
            }
            assert_eq!(atlas.layers, 8);
            assert_eq!(atlas.place(&device, &queue, 1024, 16000), None);
            let four_layers = atlas.bytes((1024, 16000), 4);
            assert_eq!(
                atlas.smallest_logged_refusal, four_layers,
                "refused once at 4 layers, not again at 3 or 2"
            );
            assert_eq!(atlas.place(&device, &queue, 1024, 16000), None);
            assert_eq!(atlas.smallest_logged_refusal, four_layers);
            assert_eq!(atlas.layers, 8);
        }

        #[test]
        fn keeps_used_layers() {
            let (device, queue, mut atlas) = filled_atlas(41, 0);
            assert_eq!(atlas.place(&device, &queue, 1024, 2000), None);
            assert_eq!((atlas.size, atlas.layers), ((1024, 1024), 41));
        }

        #[test]
        fn retries_after_refusal() {
            let limits = AtlasLimits {
                side: 64,
                layers: 8,
                bytes: u64::MAX,
            };
            let (device, queue, mut atlas) = test_atlas((64, 64), limits);
            let place = |atlas: &mut Atlas| atlas.place(&device, &queue, 64, 64);
            assert!(place(&mut atlas).is_some() && place(&mut atlas).is_some());
            // As the GPU's refusal of a larger texture leaves it.
            atlas.ceiling = atlas.bytes(atlas.size, atlas.layers);
            atlas.last_refusal = Some(Instant::now());
            assert_eq!(place(&mut atlas), None, "asked again at once");
            assert_eq!(atlas.layers, 2);
            let due = Instant::now().checked_sub(Atlas::GROWTH_RETRY_AFTER);
            atlas.last_refusal = Some(due.expect("uptime over GROWTH_RETRY_AFTER"));
            assert!(place(&mut atlas).is_some(), "stayed capped");
            assert_eq!(atlas.layers, 4);
        }
    }
}
