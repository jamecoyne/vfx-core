//! CPU effects kept between renders, with the work they kept of earlier frames.
//!
//! After Effects renders several frames at once, each on any thread. One effect
//! serves every render of an input in turn: a second one would have to read
//! every earlier frame itself, which takes longer than the wait.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::{Deref, DerefMut};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ae::aegp::LayerFlags;
use ae::aegp::suites::{Layer as LayerSuite, PFInterface};
use after_effects as ae;
use vfx_core::ParamValues;

/// Everything a kept effect's work depends on besides the frame number. Two
/// renders with equal keys read the same pixels for the same frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InputKey {
    /// After Effects' receipt for the input layer over all time. It changes
    /// with anything upstream that changes one of the layer's frames.
    layer: [i32; 4],
    /// The receipt for the effect's own parameters at the render's frame. It
    /// keeps two instances on the same footage apart.
    params: [i32; 4],
    /// A hash of the parameters' values. A render that starts slightly before
    /// its frame's time can read others than the receipt stands for.
    values: u64,
    /// The time of frame 0, the length of a frame, and the units a second.
    frame_times: (i32, i32, u32),
    downsample: [ae::RationalScale; 2],
    quality: ae::Quality,
    /// The field and the channels After Effects asked for.
    request: (i32, i32),
}

impl InputKey {
    /// `None` when the render needs a new effect:
    /// - on an adjustment layer, whose receipt leaves out the layers below it;
    /// - while a parameter is animated, which can change every frame's
    ///   analysis, so nothing is saved by waiting for a kept effect;
    /// - on a layer that plays backwards, whose frames have no numbers;
    /// - when After Effects returns an error.
    pub(crate) fn new(
        in_data: &ae::InData,
        request: &ae::sys::PF_RenderRequest,
        values: &ParamValues,
    ) -> Option<Self> {
        let (now, step, scale) = (
            in_data.current_time(),
            in_data.time_step(),
            in_data.time_scale(),
        );
        if step <= 0 {
            return None;
        }
        let layer = PFInterface::new().ok()?.effect_layer(in_data.effect_ref());
        let flags = LayerSuite::new().ok()?.layer_flags(layer.ok()?).ok()?;
        if flags.contains(LayerFlags::ADJUSTMENT_LAYER) {
            return None;
        }
        let suite = ae::pf::suites::ParamUtils::new().ok()?;
        let receipt = |param, start, duration| {
            let state = suite.current_state(in_data.effect_ref(), param, start, duration);
            state.ok().map(|state| state.reservedAL)
        };
        let params_at = |value| {
            let own_params = ae::PARAM_INDEX_CHECK_ALL_EXCEPT_LAYER_PARAMS;
            let time = |value| Some(ae::Time { value, scale });
            receipt(own_params, time(value), time(step))
        };
        let params = params_at(now)?;
        if params_at((now - step).max(0))? != params {
            return None;
        }
        Some(Self {
            layer: receipt(crate::EFFECT_LAYER_PARAM_INDEX, None, None)?,
            params,
            values: values_hash(values),
            frame_times: (now % step, step, scale),
            downsample: [in_data.downsample_x(), in_data.downsample_y()],
            quality: in_data.quality(),
            request: (request.field, request.channel_mask),
        })
    }
}

impl InputKey {
    /// The key of a render in Premiere Pro, which doesn't have receipts. It tells
    /// clips apart, but edits upstream only while renders [stream](Stream).
    pub(crate) fn premiere(in_data: &ae::InData, values: &ParamValues) -> Option<Self> {
        let (effect, step) = (in_data.effect_ref(), in_data.time_step());
        let clip = ae::pf::suites::Utility::new().ok()?;
        // Older hosts lack it. The frames then come as the current one does or
        // not at all.
        let _ = clip.effect_wants_checked_out_frames_to_match_render_pixel_format(effect);
        if step <= 0 {
            return None;
        }
        Some(Self {
            layer: [
                clip.filter_instance_id(effect).ok()?,
                clip.containing_timeline_id(effect).ok()?,
                clip.clip_start(effect).ok()?,
                clip.track_item_start(effect).ok()?,
            ],
            params: [0; 4],
            values: values_hash(values),
            frame_times: (in_data.current_time() % step, step, in_data.time_scale()),
            downsample: [in_data.downsample_x(), in_data.downsample_y()],
            quality: in_data.quality(),
            request: (in_data.field() as i32, 0),
        })
    }
}

fn values_hash(values: &ParamValues) -> u64 {
    let mut hasher = DefaultHasher::new();
    format!("{values:?}").hash(&mut hasher);
    hasher.finish()
}

/// The renders of a kept effect in a host that doesn't tell when an earlier
/// frame changed. While they follow each other closely nobody can have edited
/// one, so the work on them stays good.
#[derive(Default)]
pub(crate) struct Stream {
    frames: BTreeSet<i64>,
    last_render: Option<Instant>,
}

impl Stream {
    /// How far apart the frames of renders on several threads come.
    const REACH: i64 = 16;
    const LONGEST_GAP: Duration = Duration::from_secs(1);

    /// Whether a render of `frame` at `now` goes on with the stream. A frame
    /// asked for again starts over, since an edit is why a host asks again.
    pub(crate) fn continues(&self, frame: i64, now: Instant) -> bool {
        let (Some(last_render), Some(&newest)) = (self.last_render, self.frames.last()) else {
            return true;
        };
        now.saturating_duration_since(last_render) < Self::LONGEST_GAP
            && (newest - Self::REACH..=newest + Self::REACH).contains(&frame)
            && !self.frames.contains(&frame)
    }

    pub(crate) fn note(&mut self, frame: i64, now: Instant) {
        self.frames.insert(frame);
        self.last_render = Some(now);
        let newest = self.frames.last().copied().unwrap_or(frame);
        self.frames.retain(|&f| f >= newest - Self::REACH);
    }
}

/// The frames a kept effect read as a render's current one.
///
/// After Effects can hand out other pixels for a frame as the current one than
/// as an earlier one. A new effect reads it as an earlier one, so work kept from
/// the first read has to be compared before a later frame uses it.
#[derive(Default)]
pub(crate) struct CurrentReads {
    /// The hashes of the pixels not compared yet, by frame number.
    hashes: BTreeMap<i64, u64>,
}

impl CurrentReads {
    /// Compares the frames that a render of `frame` depends on, the
    /// `frame_count - 1` before it, with what `read` returns: the hash of the
    /// frame that many back, read as an earlier one. Returns whether all match.
    pub(crate) fn confirm<Error>(
        &mut self,
        frame: i64,
        frame_count: usize,
        mut read: impl FnMut(usize) -> Result<u64, Error>,
    ) -> Result<bool, Error> {
        let earlier = frame - frame_count as i64 + 1..frame;
        while let Some((&number, &hash)) = self.hashes.range(earlier.clone()).next() {
            if read((frame - number) as usize)? != hash {
                return Ok(false);
            }
            self.hashes.remove(&number);
        }
        Ok(true)
    }

    pub(crate) fn note(&mut self, frame: i64, hash: u64) {
        self.hashes.insert(frame, hash);
    }
}

struct Slot<K, E> {
    key: K,
    /// `None` while a render has the effect.
    effect: Option<E>,
    /// The GPU memory the effect held when it was last put back.
    bytes: u64,
    /// When the effect was put back.
    idle_since: Instant,
}

struct Slots<K, E> {
    slots: Vec<Slot<K, E>>,
    /// The key and frame of each render waiting for an effect.
    waiting: Vec<(K, i64)>,
    /// The keys whose renders each make their own effect, and since when.
    refused: Vec<(K, Instant)>,
    /// The thread that drops the effects that stay idle, and whether it is
    /// still to look for more.
    expiry: Option<JoinHandle<()>>,
    expiring: bool,
}

impl<K: PartialEq, E> Slots<K, E> {
    fn slot(&mut self, key: &K) -> Option<&mut Slot<K, E>> {
        self.slots.iter_mut().find(|slot| slot.key == *key)
    }

    fn is_refused(&self, key: &K) -> bool {
        self.refused.iter().any(|(k, _)| k == key)
    }

    /// Whether a render of `frame` has to wait: a render has the effect of
    /// `key`, or one of an earlier frame is waiting for it too. In frame order
    /// the effect reads each frame once.
    fn must_wait(&mut self, key: &K, frame: i64) -> bool {
        if self.is_refused(key) {
            return false;
        }
        self.slot(key).is_some_and(|slot| slot.effect.is_none())
            || self.waiting.iter().any(|(k, f)| k == key && *f < frame)
    }
}

/// One effect for each key, which renders borrow.
pub(crate) struct KeptEffects<K, E> {
    slots: Mutex<Slots<K, E>>,
    returned: Condvar,
}

impl<K: Copy + PartialEq, E> KeptEffects<K, E> {
    /// The most keys with an effect. The one idle longest goes first.
    const CAPACITY: usize = 8;
    /// The most GPU memory the effects hold while one of them is idle.
    const BYTES: u64 = 2 << 30;
    /// How long an effect stays idle, and a key refused.
    const LIFETIME: Duration = Duration::from_secs(10);
    /// How long a render waits before it makes an effect of its own. The
    /// render that has the effect calls into After Effects, which could be
    /// waiting for this one.
    const WAIT: Duration = Duration::from_secs(30);

    pub(crate) const fn new() -> Self {
        let slots = Slots {
            slots: Vec::new(),
            waiting: Vec::new(),
            refused: Vec::new(),
            expiry: None,
            expiring: false,
        };
        Self {
            slots: Mutex::new(slots),
            returned: Condvar::new(),
        }
    }

    fn slots(&self) -> MutexGuard<'_, Slots<K, E>> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lends the effect of `key` to a render of `frame`, or one from `make`
    /// for a new or refused key and after a wait of `wait`.
    fn lend<Error>(
        &self,
        key: K,
        frame: i64,
        wait: Duration,
        make: impl FnOnce() -> Result<E, Error>,
    ) -> Result<Lent<'_, K, E>, Error> {
        let mut slots = self.slots();
        (slots.refused).retain(|(_, since)| since.elapsed() < Self::LIFETIME);
        slots.waiting.push((key, frame));
        let (mut slots, timeout) = (self.returned)
            .wait_timeout_while(slots, wait, |slots| slots.must_wait(&key, frame))
            .unwrap_or_else(|e| e.into_inner());
        if let Some(index) = slots.waiting.iter().position(|w| *w == (key, frame)) {
            slots.waiting.swap_remove(index);
        }
        let mut lent = Lent {
            effects: self,
            key,
            effect: None,
            has_slot: !timeout.timed_out() && !slots.is_refused(&key),
        };
        let mut dropped = None;
        if lent.has_slot {
            match slots.slot(&key) {
                Some(slot) => lent.effect = slot.effect.take(),
                None => {
                    dropped = (slots.slots.len() >= Self::CAPACITY)
                        .then(|| slots.take_oldest(&key))
                        .flatten();
                    slots.slots.push(Slot {
                        key,
                        effect: None,
                        bytes: 0,
                        idle_since: Instant::now(),
                    });
                }
            }
        }
        drop(slots);
        drop(dropped);
        if lent.effect.is_none() {
            lent.effect = Some(make()?);
        }
        Ok(lent)
    }

    /// Drops the effects idle for [`Self::LIFETIME`] at `now`. Returns whether
    /// to look again, which ends the expiry thread when false.
    fn expire(&self, now: Instant) -> bool {
        let expired: Vec<_> = (self.slots().slots)
            .extract_if(.., |slot| {
                let idle = now.saturating_duration_since(slot.idle_since);
                slot.effect.is_some() && idle >= Self::LIFETIME
            })
            .collect();
        // Outside the lock, since freeing GPU memory takes a while. The thread
        // ends after it, so `shut_down` waits for it.
        drop(expired);
        let mut slots = self.slots();
        slots.expiring &= !slots.slots.is_empty();
        slots.expiring
    }

    /// Drops every idle effect and waits for the expiry thread to end.
    pub(crate) fn shut_down(&self) {
        let expiry = {
            let mut slots = self.slots();
            slots.expiring = false;
            slots.expiry.take()
        };
        if let Some(thread) = expiry {
            thread.thread().unpark();
            // It only fails if an effect panicked as it dropped.
            let _ = thread.join();
        }
        self.clear();
    }

    /// Drops every idle effect. Returns whether there were any.
    pub(crate) fn clear(&self) -> bool {
        let mut slots = self.slots();
        let idle: Vec<_> = (slots.slots)
            .extract_if(.., |slot| slot.effect.is_some())
            .collect();
        drop(slots);
        !idle.is_empty()
    }
}

impl<K: PartialEq, E> Slots<K, E> {
    /// Takes out the slot idle longest, but not that of `key`.
    fn take_oldest(&mut self, key: &K) -> Option<Slot<K, E>> {
        let oldest = (self.slots.iter().enumerate())
            .filter(|(_, slot)| slot.effect.is_some() && slot.key != *key)
            .min_by_key(|(_, slot)| slot.idle_since)
            .map(|(index, _)| index)?;
        Some(self.slots.swap_remove(oldest))
    }
}

impl<K: Copy + PartialEq + Send, E: Send> KeptEffects<K, E> {
    /// The effect of `key` for a render of `frame`, or one from `make`. Waits
    /// while another render has it, up to [`Self::WAIT`].
    pub(crate) fn take<Error>(
        &'static self,
        key: K,
        frame: i64,
        make: impl FnOnce() -> Result<E, Error>,
    ) -> Result<Lent<'static, K, E>, Error> {
        self.lend(key, frame, Self::WAIT, make)
    }

    /// Starts the thread that drops the effects idle for [`Self::LIFETIME`],
    /// if none runs.
    fn start_expiring(&'static self) {
        let mut slots = self.slots();
        if slots.expiring {
            return;
        }
        let expire = || {
            while self.expire(Instant::now()) {
                std::thread::park_timeout(Duration::from_secs(1));
            }
        };
        let thread = std::thread::Builder::new().name("vfx-ae kept effects".into());
        slots.expiry = thread.spawn(expire).ok();
        let started = slots.expiry.is_some();
        slots.expiring = started;
        drop(slots);
        if !started {
            self.clear();
        }
    }
}

/// An effect lent to one render, which [`Lent::keep`] puts back. Dropping it
/// drops the effect, since a failed render can leave it half updated.
pub(crate) struct Lent<'a, K: Copy + PartialEq, E> {
    effects: &'a KeptEffects<K, E>,
    key: K,
    effect: Option<E>,
    /// Whether the effect goes back to its key's slot. One made for a refused
    /// key or after a wait that timed out doesn't.
    has_slot: bool,
}

impl<K: Copy + PartialEq, E> Lent<'_, K, E> {
    /// Drops the effect. For [`KeptEffects::LIFETIME`] the renders of its key
    /// share none and don't wait for each other.
    pub(crate) fn refuse_key(self) {
        let mut slots = self.effects.slots();
        slots.refused.push((self.key, Instant::now()));
    }

    fn put_back(mut self, bytes: u64) {
        if !self.has_slot {
            return;
        }
        let mut slots = self.effects.slots();
        if let Some(slot) = slots.slot(&self.key) {
            slot.effect = self.effect.take();
            slot.bytes = bytes;
            slot.idle_since = Instant::now();
        }
        let mut dropped = Vec::new();
        while slots.slots.iter().map(|slot| slot.bytes).sum::<u64>() > KeptEffects::<K, E>::BYTES
            && let Some(oldest) = slots.take_oldest(&self.key)
        {
            dropped.push(oldest);
        }
        drop(slots);
    }
}

impl<K: Copy + PartialEq + Send, E: Send> Lent<'static, K, E> {
    /// Keeps the effect, which holds `bytes` of GPU memory, for later renders.
    pub(crate) fn keep(self, bytes: u64) {
        let effects = self.effects;
        self.put_back(bytes);
        effects.start_expiring();
    }
}

impl<K: Copy + PartialEq, E> Deref for Lent<'_, K, E> {
    type Target = E;

    fn deref(&self) -> &E {
        self.effect.as_ref().expect("held until put_back or drop")
    }
}

impl<K: Copy + PartialEq, E> DerefMut for Lent<'_, K, E> {
    fn deref_mut(&mut self) -> &mut E {
        self.effect.as_mut().expect("held until put_back or drop")
    }
}

impl<K: Copy + PartialEq, E> Drop for Lent<'_, K, E> {
    fn drop(&mut self) {
        // The effect goes first, so its memory is free for the next render.
        self.effect = None;
        if self.has_slot {
            // A slot without an effect was not put back.
            let mut slots = self.effects.slots();
            slots
                .slots
                .retain(|slot| slot.key != self.key || slot.effect.is_some());
            drop(slots);
            self.effects.returned.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    type Effects = KeptEffects<char, u32>;

    mod stream {
        use super::*;

        fn stream(frames: &[i64], now: Instant) -> Stream {
            let mut stream = Stream::default();
            frames.iter().for_each(|&frame| stream.note(frame, now));
            stream
        }

        #[test]
        fn continues_out_of_order() {
            let now = Instant::now();
            let stream = stream(&[10, 13, 11], now);
            assert!(stream.continues(12, now));
            assert!(stream.continues(14, now));
        }

        #[test]
        fn ends_at_repeated_frame() {
            let now = Instant::now();
            assert!(!stream(&[10, 11], now).continues(10, now));
        }

        #[test]
        fn ends_at_jump() {
            let now = Instant::now();
            let stream = stream(&[100], now);
            assert!(!stream.continues(117, now));
            assert!(!stream.continues(83, now));
        }

        #[test]
        fn ends_at_pause() {
            let now = Instant::now();
            assert!(!stream(&[10], now).continues(11, now + Stream::LONGEST_GAP));
        }
    }

    mod confirm {
        use super::*;

        /// Confirms a render of `frame` that reaches 9 frames back, where an
        /// earlier read of frame n hashes to n. Returns the frames it read.
        fn confirm(reads: &mut CurrentReads, frame: i64) -> (bool, Vec<i64>) {
            let mut frames = Vec::new();
            let read = |back| {
                frames.push(frame - back as i64);
                Ok::<_, !>(frame as u64 - back as u64)
            };
            let Ok(consistent) = reads.confirm(frame, 10, read);
            (consistent, frames)
        }

        #[test]
        fn reads_each_frame_once() {
            let mut reads = CurrentReads::default();
            reads.note(20, 20);
            assert_eq!(confirm(&mut reads, 21), (true, vec![20]));
            assert_eq!(confirm(&mut reads, 22), (true, vec![]));
        }

        #[test]
        fn finds_mismatch_out_of_order() {
            let mut reads = CurrentReads::default();
            reads.note(22, 0);
            assert_eq!(confirm(&mut reads, 20), (true, vec![]));
            reads.note(20, 20);
            assert_eq!(confirm(&mut reads, 21), (true, vec![20]));
            reads.note(21, 21);
            assert_eq!(confirm(&mut reads, 23), (false, vec![21, 22]));
        }

        #[test]
        fn keeps_frames_out_of_reach() {
            let mut reads = CurrentReads::default();
            reads.note(20, 0);
            assert_eq!(confirm(&mut reads, 30), (true, vec![]));
            assert_eq!(confirm(&mut reads, 29), (false, vec![20]));
        }
    }

    fn lend(effects: &Effects, key: char, frame: i64, new: u32) -> Lent<'_, char, u32> {
        let make = || Ok::<_, !>(new);
        effects.lend(key, frame, Duration::ZERO, make).unwrap()
    }

    #[test]
    fn shut_down_ends_expiry_thread() {
        static EFFECTS: Effects = Effects::new();
        let make = || Ok::<_, !>(1);
        EFFECTS.take('a', 10, make).unwrap().keep(0);
        assert!(EFFECTS.slots().expiry.is_some());
        EFFECTS.shut_down();
        assert!(EFFECTS.slots().expiry.is_none());
        assert_eq!(*lend(&EFFECTS, 'a', 10, 2), 2);
    }

    #[test]
    fn put_back_keeps_effect_of_key() {
        let effects = Effects::new();
        lend(&effects, 'a', 10, 1).put_back(0);
        assert_eq!(*lend(&effects, 'b', 10, 2), 2);
        assert_eq!(*lend(&effects, 'a', 10, 3), 1);
    }

    #[test]
    fn drop_discards_effect() {
        let effects = Effects::new();
        drop(lend(&effects, 'a', 10, 1));
        assert_eq!(*lend(&effects, 'a', 10, 2), 2);
    }

    #[test]
    fn refused_key_lends_new_effects() {
        let effects = Effects::new();
        lend(&effects, 'a', 10, 1).refuse_key();
        let first = lend(&effects, 'a', 11, 2);
        let second = lend(&effects, 'a', 12, 3);
        assert_eq!((*first, *second), (2, 3));
        first.put_back(0);
        assert_eq!(*lend(&effects, 'a', 13, 4), 4);
    }

    #[test]
    fn timed_out_wait_makes_unkept_effect() {
        let effects = Effects::new();
        let first = lend(&effects, 'a', 10, 1);
        let second = lend(&effects, 'a', 11, 2);
        assert_eq!(*second, 2);
        first.put_back(0);
        second.put_back(0);
        assert_eq!(*lend(&effects, 'a', 12, 3), 1);
    }

    #[test]
    fn waiting_renders_go_in_frame_order() {
        let effects = Effects::new();
        let first = lend(&effects, 'a', 10, 1);
        let (sender, order) = mpsc::channel();
        std::thread::scope(|scope| {
            for (waiting, frame) in [13, 11, 12].into_iter().enumerate() {
                let (effects, sender) = (&effects, sender.clone());
                scope.spawn(move || {
                    let make = || Ok::<_, !>(2);
                    let lent = effects.lend('a', frame, Duration::from_secs(60), make);
                    sender.send(frame).unwrap();
                    lent.unwrap().put_back(0);
                });
                while effects.slots().waiting.len() <= waiting {
                    std::thread::yield_now();
                }
            }
            first.put_back(0);
        });
        assert_eq!(order.try_iter().collect::<Vec<_>>(), [11, 12, 13]);
    }

    #[test]
    fn new_key_past_capacity_drops_oldest() {
        let effects = Effects::new();
        for key in ('a'..).take(Effects::CAPACITY + 1) {
            lend(&effects, key, 0, 1).put_back(0);
        }
        assert_eq!(effects.slots().slots.len(), Effects::CAPACITY);
        assert_eq!(*lend(&effects, 'a', 0, 2), 2);
    }

    #[test]
    fn put_back_past_byte_limit_drops_oldest() {
        let effects = Effects::new();
        for key in ['a', 'b', 'c'] {
            lend(&effects, key, 0, 1).put_back(Effects::BYTES / 2);
        }
        assert_eq!(*lend(&effects, 'a', 0, 2), 2);
        assert_eq!(*lend(&effects, 'b', 0, 2), 1);
    }

    #[test]
    fn effect_past_byte_limit_stays_alone() {
        let effects = Effects::new();
        lend(&effects, 'a', 0, 1).put_back(1);
        lend(&effects, 'b', 0, 1).put_back(Effects::BYTES + 1);
        assert_eq!(effects.slots().slots.len(), 1);
        assert_eq!(*lend(&effects, 'b', 0, 2), 1);
    }

    #[test]
    fn expire_drops_idle_effects() {
        let effects = Effects::new();
        lend(&effects, 'a', 10, 1).put_back(0);
        let now = Instant::now();
        effects.expire(now);
        assert_eq!(effects.slots().slots.len(), 1);
        effects.expire(now + Effects::LIFETIME);
        assert!(effects.slots().slots.is_empty());
    }
}
