//! Bounds the tile memory of the renders that have to be exact, by what the card holds.
//!
//! Such a render can't leave windows out, and a host may start one on every core. A render
//! enters with the bytes it expects and waits while the others leave too little, holding
//! nothing itself.

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use vfx_core::background::StopToken;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

/// What the gate knows of a render before it starts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    /// The canvas's width and height.
    pub(crate) canvas: (u32, u32),
    /// The bytes its other textures and buffers take.
    pub(crate) other_bytes: u64,
    /// It waits until no other render is inside, and no other enters while it is.
    pub(crate) alone: bool,
}

pub(crate) struct TileGate {
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    /// The most bytes the atlases hold together with what the renders inside reserved.
    limit: u64,
    /// The renders at the gate, in the order they came.
    waiting: VecDeque<u64>,
    next_number: u64,
    inside: usize,
    /// The render inside entered to be alone.
    alone_inside: bool,
    /// What the renders inside may still take.
    reserved: u64,
    /// What the renders of each canvas took lately.
    needs: BTreeMap<(u32, u32), u64>,
    last_exit: Instant,
}

/// The atlases the gate counts and, for room, empties.
pub(crate) trait TileRoom {
    /// The bytes all atlases hold.
    fn held(&self) -> u64;
    /// The bytes the entering render's atlas holds.
    fn own(&self) -> u64;
    /// Empties the atlases of other instances that aren't inside, the one idle longest first,
    /// until all atlases hold at most `bytes`.
    fn empty_idle(&self, bytes: u64);
}

impl TileGate {
    /// The gate opens after this long without a render that ends. One inside may wait for
    /// one at the gate, as with an effect under another in After Effects. A render that enters
    /// too early is refused room and starts over.
    const LONGEST_STALL: Duration = Duration::from_secs(10);
    /// What a render is expected to take before one of its canvas has ended.
    const FIRST_NEED: u64 = 1 << 30;

    pub(crate) fn new(limit: u64) -> Arc<Self> {
        let state = State {
            limit,
            waiting: VecDeque::new(),
            next_number: 0,
            inside: 0,
            alone_inside: false,
            reserved: 0,
            needs: BTreeMap::new(),
            last_exit: Instant::now(),
        };
        Arc::new(Self {
            state: Mutex::new(state),
            changed: Condvar::new(),
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn set_limit(&self, bytes: u64) {
        self.state().limit = bytes;
    }

    pub(crate) fn limit(&self) -> u64 {
        self.state().limit
    }

    /// Waits for room for a render. One inside another render on this thread doesn't wait.
    pub(crate) fn enter(self: &Arc<Self>, entry: Entry, atlases: &impl TileRoom) -> Pass {
        #[cfg(not(target_arch = "wasm32"))]
        let stops = {
            let token = StopToken::new();
            move || token.stopped()
        };
        #[cfg(target_arch = "wasm32")]
        let stops = || true;
        let came = Instant::now();
        let mut state = self.state();
        let number = state.next_number;
        state.next_number += 1;
        state.waiting.push_back(number);
        // Idle atlases are emptied once for each render that ended since.
        let mut emptied_at = None;
        let need = loop {
            let expected = state.needs.get(&entry.canvas).copied();
            let expected = expected.unwrap_or(Self::FIRST_NEED);
            let need = expected.saturating_sub(atlases.own());
            let first = state.waiting.front() == Some(&number);
            let shut = state.alone_inside || entry.alone && state.inside > 0;
            if first && !shut {
                let promised = state.reserved + need + entry.other_bytes;
                let fits = atlases.held() + promised <= state.limit;
                if (!fits || entry.alone) && emptied_at != Some(state.last_exit) {
                    emptied_at = Some(state.last_exit);
                    let room = match entry.alone {
                        true => 0,
                        false => state.limit.saturating_sub(promised),
                    };
                    // An atlas that goes may lock the gate.
                    drop(state);
                    atlases.empty_idle(room);
                    state = self.state();
                    continue;
                }
                if fits || state.inside == 0 {
                    break need;
                }
            }
            let stalled = came.max(state.last_exit).elapsed() >= Self::LONGEST_STALL;
            if is_nested() || stalled || stops() {
                break need;
            }
            let tick = Duration::from_millis(100);
            state = match self.changed.wait_timeout(state, tick) {
                Ok((state, _)) => state,
                Err(e) => e.into_inner().0,
            };
        };
        state.waiting.retain(|&n| n != number);
        state.inside += 1;
        state.alone_inside |= entry.alone;
        state.reserved += need + entry.other_bytes;
        drop(state);
        self.changed.notify_all();
        Pass {
            gate: self.clone(),
            entry,
            left: need,
        }
    }
}

/// A render's right to hold tiles, until it drops.
pub(crate) struct Pass {
    gate: Arc<TileGate>,
    entry: Entry,
    /// What its atlas may take without asking.
    left: u64,
}

impl Pass {
    /// The most the render's atlas may hold. The one that starts over alone takes what the GPU
    /// gives.
    pub(crate) fn most_bytes(&self) -> u64 {
        match self.entry.alone {
            true => u64::MAX,
            false => self.gate.limit(),
        }
    }

    /// Whether the render's atlas may grow by `bytes`, which it then adds to `held`, the bytes
    /// of all atlases. It may go past what it expected while there is room, while no other render
    /// is inside, or if it starts over alone, which it does once.
    pub(crate) fn take(&mut self, bytes: u64, held: &AtomicU64) -> bool {
        let mut state = self.gate.state();
        let from_left = bytes.min(self.left);
        let more = bytes - from_left;
        let all = held.load(Ordering::Acquire) + state.reserved + more;
        if more > 0 && !self.entry.alone && state.inside > 1 && all > state.limit {
            return false;
        }
        state.reserved -= from_left;
        self.left -= from_left;
        // Before the lock goes, so another render doesn't count on the same room.
        held.fetch_add(bytes, Ordering::AcqRel);
        true
    }

    /// The most all atlases may hold before the render takes `bytes`.
    pub(crate) fn room_for(&self, bytes: u64) -> u64 {
        let state = self.gate.state();
        let more = bytes.saturating_sub(self.left);
        state.limit.saturating_sub(state.reserved + more)
    }

    /// Notes that the render's atlas held `bytes` at its end, for the next ones of its canvas.
    pub(crate) fn note_need(&self, bytes: u64) {
        let mut state = self.gate.state();
        let need = state.needs.entry(self.entry.canvas).or_default();
        *need = bytes.max(*need / 8 * 7);
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        let mut state = self.gate.state();
        state.inside -= 1;
        state.alone_inside &= !self.entry.alone;
        state.reserved -= self.left + self.entry.other_bytes;
        state.last_exit = Instant::now();
        drop(state);
        self.gate.changed.notify_all();
    }
}

thread_local! {
    static RENDERS_ON_THREAD: Cell<u32> = const { Cell::new(0) };
}

fn is_nested() -> bool {
    RENDERS_ON_THREAD.get() > 1
}

/// Counts a render on this thread until it drops. A host may render an effect's input, with
/// this effect on it too, while the effect reads it.
pub(crate) struct OnThread(());

impl OnThread {
    pub(crate) fn new() -> Self {
        RENDERS_ON_THREAD.set(RENDERS_ON_THREAD.get() + 1);
        Self(())
    }
}

impl Drop for OnThread {
    fn drop(&mut self) {
        RENDERS_ON_THREAD.set(RENDERS_ON_THREAD.get() - 1);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, channel};

    use super::*;

    fn entry(alone: bool) -> Entry {
        Entry {
            canvas: (16, 9),
            other_bytes: 0,
            alone,
        }
    }

    #[derive(Default)]
    struct Held {
        idle: AtomicU64,
        used: AtomicU64,
    }

    impl TileRoom for Held {
        fn held(&self) -> u64 {
            self.idle.load(Ordering::SeqCst) + self.used.load(Ordering::SeqCst)
        }
        fn own(&self) -> u64 {
            0
        }
        fn empty_idle(&self, bytes: u64) {
            let used = self.used.load(Ordering::SeqCst);
            (self.idle).fetch_min(bytes.saturating_sub(used), Ordering::SeqCst);
        }
    }

    /// A gate for `limit` bytes where a render is expected to take 10.
    fn gate(limit: u64) -> Arc<TileGate> {
        let gate = TileGate::new(limit);
        gate.enter(entry(false), &Held::default()).note_need(10);
        gate
    }

    /// Enters on another thread and sends the pass.
    fn enter_later(gate: &Arc<TileGate>, alone: bool) -> Receiver<Pass> {
        let (send, passes) = channel();
        let gate = gate.clone();
        std::thread::spawn(move || send.send(gate.enter(entry(alone), &Held::default())));
        passes
    }

    fn still_waits(passes: &Receiver<Pass>) -> bool {
        passes.recv_timeout(Duration::from_millis(150)).is_err()
    }

    fn enters(passes: &Receiver<Pass>) -> Pass {
        passes
            .recv_timeout(Duration::from_secs(10))
            .expect("a pass")
    }

    #[test]
    fn waits_while_full() {
        let gate = gate(25);
        let first = gate.enter(entry(false), &Held::default());
        let _second = gate.enter(entry(false), &Held::default());
        let third = enter_later(&gate, false);
        assert!(still_waits(&third));
        drop(first);
        enters(&third);
    }

    #[test]
    fn single_render_exceeds_limit() {
        let gate = gate(5);
        let mut pass = gate.enter(entry(false), &Held::default());
        assert!(pass.take(100, &AtomicU64::new(0)));
    }

    #[test]
    fn take_past_reservation_needs_room() {
        let gate = gate(25);
        let mut pass = gate.enter(entry(false), &Held::default());
        let _other = gate.enter(entry(false), &Held::default());
        let held = AtomicU64::new(0);
        assert!(pass.take(15, &held));
        assert!(!pass.take(1, &held));
    }

    /// After a stall, or under another render of its own thread, it isn't alone inside.
    #[test]
    fn alone_beside_others_takes_room() {
        let gate = gate(25);
        let _outer = (OnThread::new(), gate.enter(entry(false), &Held::default()));
        let _on_thread = OnThread::new();
        let mut alone = gate.enter(entry(true), &Held::default());
        assert!(alone.take(100, &AtomicU64::new(0)));
    }

    /// Both used up what they expected. The room that is left goes to one of them.
    #[test]
    fn two_renders_share_no_room() {
        let gate = gate(25);
        let mut first = gate.enter(entry(false), &Held::default());
        let mut second = gate.enter(entry(false), &Held::default());
        let held = AtomicU64::new(0);
        assert!(first.take(10, &held) && second.take(10, &held));
        assert!(first.take(4, &held));
        assert!(!second.take(4, &held));
        assert_eq!(held.load(Ordering::Acquire), 24);
    }

    #[test]
    fn alone_waits_for_all() {
        let gate = gate(100);
        let first = gate.enter(entry(false), &Held::default());
        let alone = enter_later(&gate, true);
        assert!(still_waits(&alone));
        let next = enter_later(&gate, false);
        assert!(
            still_waits(&next),
            "passed the render that waits to be alone"
        );
        drop(first);
        drop(enters(&alone));
        enters(&next);
    }

    #[test]
    fn none_joins_render_that_is_alone() {
        let gate = gate(100);
        let alone = gate.enter(entry(true), &Held::default());
        let next = enter_later(&gate, false);
        assert!(still_waits(&next));
        drop(alone);
        enters(&next);
    }

    #[test]
    fn idle_atlases_give_room() {
        let gate = gate(25);
        let _first = gate.enter(entry(false), &Held::default());
        let atlases = Held::default();
        atlases.idle.store(20, Ordering::SeqCst);
        let _second = gate.enter(entry(false), &atlases);
        assert_eq!(atlases.held(), 5);
    }

    /// Its pass is dropped as another render at the gate empties it.
    #[test]
    fn emptied_atlas_may_drop_pass() {
        struct WithPass(Mutex<Option<Pass>>);
        impl TileRoom for WithPass {
            fn held(&self) -> u64 {
                self.0.lock().unwrap().as_ref().map_or(0, |_| 100)
            }
            fn own(&self) -> u64 {
                0
            }
            fn empty_idle(&self, _: u64) {
                self.0.lock().unwrap().take();
            }
        }
        let gate = gate(25);
        let first = gate.enter(entry(false), &Held::default());
        gate.enter(entry(false), &WithPass(Mutex::new(Some(first))));
    }

    #[test]
    fn nested_render_passes() {
        let gate = gate(5);
        let _outer = (OnThread::new(), gate.enter(entry(false), &Held::default()));
        let _inner = (OnThread::new(), gate.enter(entry(false), &Held::default()));
    }
}
