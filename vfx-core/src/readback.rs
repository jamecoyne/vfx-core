//! Reads small GPU results back through a ring of mapped buffers. A live caller gets the
//! newest finished result without waiting.

use std::sync::mpsc::{self, Receiver, TryRecvError};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crate::{PollFailure, poll_device};

/// The number of slots in a [`ReadbackRing`]: the result being made and the two before
/// it.
const SLOTS: usize = 3;

/// How many submissions a result may be behind the newest before
/// [`ReadbackRing::newest_finished`] drops it.
const MAX_AGE: u64 = 2;

/// Why a readback failed.
#[derive(Debug, thiserror::Error)]
pub enum ReadbackError {
    /// [`ReadbackRing::wait`] found no submitted result newer than the last
    /// one returned.
    #[error("nothing submitted to wait for")]
    NoSubmission,
    /// The GPU didn't finish within the timeout, as seen by the poll or by the map's
    /// callback.
    #[error("the GPU didn't finish the readback in time")]
    Timeout,
    /// The device is lost. Every later call on the ring returns this. The caller drops
    /// the ring and makes a new one on the next device.
    #[error("device lost during readback")]
    DeviceLost,
    /// A poll failed for another reason, such as a submission that belongs to another
    /// device.
    #[error("couldn't poll for the readback: {0}")]
    Poll(wgpu::PollError),
    #[error("couldn't read the mapped buffer: {0}")]
    MappedRange(wgpu::MapRangeError),
}

impl From<PollFailure> for ReadbackError {
    fn from(failure: PollFailure) -> Self {
        match failure {
            PollFailure::DeviceLost => Self::DeviceLost,
            PollFailure::Other(wgpu::PollError::Timeout) => Self::Timeout,
            PollFailure::Other(err) => Self::Poll(err),
        }
    }
}

/// Receives the result of a [`map_read`].
pub(crate) type MapOutcome = Receiver<Result<(), wgpu::BufferAsyncError>>;

/// Starts mapping all of `buffer` for reading. Call it after the submit that fills the
/// buffer, because a buffer with a map pending can't be the destination of a copy.
pub(crate) fn map_read(buffer: &wgpu::Buffer) -> MapOutcome {
    let (sender, outcome) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    outcome
}

/// A result read back, with the index [`ReadbackRing::submit`] returned and the payload
/// its submit gave.
#[derive(Debug)]
pub struct Finished<R, P = ()> {
    pub index: u64,
    pub value: R,
    pub payload: P,
}

/// A slot's mapped buffer and the caller's state for it. The next submit into the slot
/// reuses both.
struct Kept<T> {
    buffer: wgpu::Buffer,
    target: T,
}

enum Slot<T, P> {
    /// `Some` holds the last buffer and target so the next submit can reuse them.
    Free(Option<Kept<T>>),
    InFlight {
        index: u64,
        kept: Kept<T>,
        /// What [`ReadbackRing::wait`] waits for. Browsers can't wait.
        #[cfg_attr(target_arch = "wasm32", expect(dead_code))]
        submission: wgpu::SubmissionIndex,
        mapped: MapOutcome,
        /// The submission's payload, `None` once the result is too old to be returned.
        payload: Option<P>,
    },
    Mapped {
        index: u64,
        kept: Kept<T>,
        payload: Option<P>,
    },
}

impl<T, P> Slot<T, P> {
    fn index(&self) -> Option<u64> {
        match self {
            Self::InFlight { index, .. } | Self::Mapped { index, .. } => Some(*index),
            Self::Free(_) => None,
        }
    }

    fn has_payload(&self) -> bool {
        match self {
            Self::InFlight { payload, .. } | Self::Mapped { payload, .. } => payload.is_some(),
            Self::Free(_) => false,
        }
    }

    fn payload_mut(&mut self) -> Option<&mut Option<P>> {
        match self {
            Self::InFlight { payload, .. } | Self::Mapped { payload, .. } => Some(payload),
            Self::Free(_) => None,
        }
    }
}

/// A ring of [`SLOTS`] buffers that the caller's commands copy results into. Each slot
/// also keeps a `T` for the caller across submissions, such as the texture the result is
/// drawn into.
///
/// The caller gives each submission a `P` from [`Self::submit_with`]'s `record`. The ring
/// owns it until it hands it back:
/// - with the submission's result, from [`Self::newest_finished`] or [`Self::wait`];
/// - from [`Self::take_expired`], once that result can't be returned: it is too old,
///   older than a result returned, forgotten, or its read failed.
///
/// Expired payloads wait in the ring until taken. A caller whose payloads hold resources
/// drains [`Self::take_expired`] after each `submit_with`, `newest_finished`, `wait` and
/// `forget_submitted`. A zero sized payload is dropped instead of waiting. When the device
/// is lost, the ring drops every payload it holds, also those waiting to be taken.
pub struct ReadbackRing<T, P = ()> {
    device: wgpu::Device,
    slots: [Slot<T, P>; SLOTS],
    /// The index the next [`Self::submit`] returns.
    next_index: u64,
    /// The index of the newest result returned. No older result is returned after it.
    returned: Option<u64>,
    /// Set once a loss is seen. Every later call returns [`ReadbackError::DeviceLost`].
    lost: bool,
    /// Payloads of submissions whose results can't be returned, for [`Self::take_expired`].
    expired: Vec<P>,
}

impl<T> ReadbackRing<T> {
    /// Submits the commands `record` returns and starts reading the slot's buffer back.
    /// The commands fill that buffer of `size` bytes. `record` gets the slot's kept
    /// target, if any, and returns the one to keep.
    ///
    /// Returns the result's index, or `None` without calling `record` when every slot holds
    /// a result that may still be returned. A skipped submit still takes an index.
    pub fn submit(
        &mut self,
        queue: &wgpu::Queue,
        size: u64,
        record: impl FnOnce(Option<T>, &wgpu::Buffer) -> (T, wgpu::CommandBuffer),
    ) -> Result<Option<u64>, ReadbackError> {
        self.submit_with(queue, size, |kept, buffer| {
            let (target, commands) = record(kept, buffer);
            (target, commands, ())
        })
    }
}

impl<T, P> ReadbackRing<T, P> {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            device,
            slots: std::array::from_fn(|_| Slot::Free(None)),
            next_index: 0,
            returned: None,
            lost: false,
            expired: Vec::new(),
        }
    }

    /// Like [`Self::submit`], and `record` also returns this submission's payload. `record`
    /// runs only when a slot is free. The payload comes back with the result, or from
    /// [`Self::take_expired`].
    pub fn submit_with(
        &mut self,
        queue: &wgpu::Queue,
        size: u64,
        record: impl FnOnce(Option<T>, &wgpu::Buffer) -> (T, wgpu::CommandBuffer, P),
    ) -> Result<Option<u64>, ReadbackError> {
        self.receive_maps()?;
        let index = self.next_index;
        self.next_index += 1;
        self.expire();
        // A mapped result that can't be returned holds its slot until it is freed.
        self.release_older(oldest_within_age(self.next_index, self.returned));
        let Some(slot) = self.slots.iter_mut().find(|s| matches!(s, Slot::Free(_))) else {
            return Ok(None);
        };
        let Slot::Free(kept) = slot else {
            unreachable!()
        };
        let (buffer, target) = match kept.take() {
            Some(kept) if kept.buffer.size() == size => (kept.buffer, Some(kept.target)),
            kept => (
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vfx readback ring"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                kept.map(|kept| kept.target),
            ),
        };
        let (target, commands, payload) = record(target, &buffer);
        let submission = queue.submit(Some(commands));
        let mapped = map_read(&buffer);
        *slot = Slot::InFlight {
            index,
            kept: Kept { buffer, target },
            submission,
            mapped,
            payload: Some(payload),
        };
        Ok(Some(index))
    }

    /// Returns `read` of the newest result whose readback has finished, if it's at most
    /// [`MAX_AGE`] submissions old and newer than any result returned before. Otherwise
    /// returns `None`. Never blocks. Older finished results are freed, and their payloads go
    /// to [`Self::take_expired`].
    pub fn newest_finished<R>(
        &mut self,
        read: impl FnOnce(&T, &[u8]) -> R,
    ) -> Result<Option<Finished<R, P>>, ReadbackError> {
        self.receive_maps()?;
        let polled = poll_device(&self.device, wgpu::PollType::Poll);
        self.note_loss(polled)?;
        self.receive_maps()?;
        let finished = self.slots.iter().filter_map(|slot| match slot {
            Slot::Mapped { index, .. } => Some(*index),
            _ => None,
        });
        match newest_within_age(finished, self.next_index, self.returned) {
            Some(index) => self.take(index, read).map(Some),
            None => {
                self.release_older(self.next_index);
                self.expire();
                Ok(None)
            }
        }
    }

    /// Whether result `index` may still be returned: it was submitted, and is neither
    /// returned nor past returning.
    pub fn pending(&self, index: u64) -> bool {
        self.slot_with_index(index).is_some_and(Slot::has_payload)
    }

    /// Takes the payloads of submissions whose results can't be returned.
    pub fn take_expired(&mut self) -> impl Iterator<Item = P> + '_ {
        self.expired.drain(..)
    }

    /// Lets every submission go: no result submitted so far is returned, and their payloads
    /// go to [`Self::take_expired`]. Their slots take new submissions once their maps have
    /// called back.
    pub fn forget_submitted(&mut self) {
        self.returned = self.next_index.checked_sub(1).max(self.returned);
        self.expire();
    }

    /// Moves the payloads of submissions past returning to `expired`. A
    /// slot still mapping keeps its buffer until its callback, without the payload.
    fn expire(&mut self) {
        let oldest = oldest_within_age(self.next_index, self.returned);
        for slot in &mut self.slots {
            if slot.index().is_some_and(|index| index < oldest)
                && let Some(payload) = slot.payload_mut().and_then(Option::take)
            {
                keep_expired(&mut self.expired, payload);
            }
        }
    }

    /// Waits up to `timeout` for the newest submitted result not yet returned, and returns
    /// `read` of it. Older results are freed, and their payloads go to [`Self::take_expired`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait<R>(
        &mut self,
        timeout: Duration,
        read: impl FnOnce(&T, &[u8]) -> R,
    ) -> Result<Finished<R, P>, ReadbackError> {
        self.receive_maps()?;
        self.expire();
        // A slot without its payload holds a result too old to be returned.
        let index = self
            .slots
            .iter()
            .filter(|slot| slot.has_payload())
            .filter_map(Slot::index)
            .filter(|&index| self.returned.is_none_or(|returned| index > returned))
            .max()
            .ok_or(ReadbackError::NoSubmission)?;
        self.wait_for(index, timeout, read)
    }

    /// Waits up to `timeout` for result `index`, one [`Self::submit`] returned, and returns
    /// `read` of it. Older results are freed, and their payloads go to [`Self::take_expired`].
    /// Returns [`ReadbackError::NoSubmission`] when that result was returned already or
    /// can't be returned.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_for<R>(
        &mut self,
        index: u64,
        timeout: Duration,
        read: impl FnOnce(&T, &[u8]) -> R,
    ) -> Result<Finished<R, P>, ReadbackError> {
        let deadline = Instant::now() + timeout;
        self.receive_maps()?;
        self.expire();
        if !self.slot_with_index(index).is_some_and(Slot::has_payload) {
            return Err(ReadbackError::NoSubmission);
        }
        // The maps of the older results call back too, and `take` frees those results.
        // Only the deadline ends the wait: a poll that returns before it, timed out or not,
        // polls again on the time left.
        loop {
            match self.slot_with_index(index) {
                Some(Slot::Mapped { .. }) => return self.take(index, read),
                Some(Slot::InFlight { submission, .. }) => {
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let wait = wgpu::PollType::Wait {
                        submission_index: Some(submission.clone()),
                        timeout: Some(remaining),
                    };
                    match poll_device(&self.device, wait) {
                        Err(PollFailure::Other(wgpu::PollError::Timeout)) => {}
                        polled => {
                            self.note_loss(polled)?;
                            // Another poll of this device may hold the callback for a moment.
                            std::thread::yield_now();
                        }
                    }
                }
                _ => return Err(ReadbackError::NoSubmission),
            }
            self.receive_maps()?;
        }
        match self.slot_with_index(index) {
            Some(Slot::Mapped { .. }) => self.take(index, read),
            _ => Err(ReadbackError::Timeout),
        }
    }

    fn slot_with_index(&self, index: u64) -> Option<&Slot<T, P>> {
        self.slots.iter().find(|slot| slot.index() == Some(index))
    }

    /// Moves the slots whose map has called back to mapped. A map of the ring's buffers
    /// fails only when the device is lost.
    fn receive_maps(&mut self) -> Result<(), ReadbackError> {
        for slot in &mut self.slots {
            let Slot::InFlight { index, mapped, .. } = slot else {
                continue;
            };
            let index = *index;
            match mapped.try_recv() {
                Ok(Ok(())) => {
                    let Slot::InFlight { kept, payload, .. } =
                        std::mem::replace(slot, Slot::Free(None))
                    else {
                        unreachable!()
                    };
                    *slot = Slot::Mapped {
                        index,
                        kept,
                        payload,
                    };
                }
                Ok(Err(_)) | Err(TryRecvError::Disconnected) => self.lost = true,
                Err(TryRecvError::Empty) => {}
            }
        }
        if self.lost {
            self.lose();
            return Err(ReadbackError::DeviceLost);
        }
        Ok(())
    }

    /// Frees every slot and drops every payload, for a lost device.
    fn lose(&mut self) {
        self.lost = true;
        self.slots = std::array::from_fn(|_| Slot::Free(None));
        self.expired.clear();
    }

    /// Returns a poll's result, and remembers if it reported a loss.
    fn note_loss<S>(&mut self, polled: Result<S, PollFailure>) -> Result<S, ReadbackError> {
        polled.map_err(|failure| {
            let err = ReadbackError::from(failure);
            if matches!(err, ReadbackError::DeviceLost) {
                self.lose();
            }
            err
        })
    }

    /// Reads the mapped result `index` and takes its payload, then frees its slot and every
    /// older mapped slot. A failed read expires the payload.
    fn take<R>(
        &mut self,
        index: u64,
        read: impl FnOnce(&T, &[u8]) -> R,
    ) -> Result<Finished<R, P>, ReadbackError> {
        let (value, payload) = match self.slots.iter_mut().find(|s| s.index() == Some(index)) {
            Some(Slot::Mapped { kept, payload, .. }) => {
                let value = (kept.buffer.slice(..).get_mapped_range())
                    .map(|bytes| read(&kept.target, &bytes));
                (value, payload.take())
            }
            _ => unreachable!("take is called with a mapped index"),
        };
        self.returned = self.returned.max(Some(index));
        self.release_older(index + 1);
        self.expire();
        let payload = payload.expect("a result newer than any returned keeps its payload");
        let value = match value {
            Ok(value) => value,
            Err(err) => {
                keep_expired(&mut self.expired, payload);
                return Err(ReadbackError::MappedRange(err));
            }
        };
        Ok(Finished {
            index,
            value,
            payload,
        })
    }

    /// Unmaps and frees the mapped slots older than `index`. Their payloads expire.
    fn release_older(&mut self, index: u64) {
        for slot in &mut self.slots {
            if matches!(slot, Slot::Mapped { index: i, .. } if *i < index) {
                let Slot::Mapped { kept, payload, .. } = std::mem::replace(slot, Slot::Free(None))
                else {
                    unreachable!()
                };
                kept.buffer.unmap();
                if let Some(payload) = payload {
                    keep_expired(&mut self.expired, payload);
                }
                *slot = Slot::Free(Some(kept));
            }
        }
    }
}

/// Keeps `payload` for [`ReadbackRing::take_expired`], unless it is zero sized.
fn keep_expired<P>(expired: &mut Vec<P>, payload: P) {
    if size_of::<P>() > 0 {
        expired.push(payload);
    }
}

/// Returns the newest of the `finished` indices that is at most [`MAX_AGE`] behind the
/// newest submitted one (`next_index - 1`) and newer than `returned`.
fn newest_within_age(
    finished: impl Iterator<Item = u64>,
    next_index: u64,
    returned: Option<u64>,
) -> Option<u64> {
    let oldest = oldest_within_age(next_index, returned);
    finished.filter(|&index| index >= oldest).max()
}

/// The oldest index [`newest_within_age`] still picks.
fn oldest_within_age(next_index: u64, returned: Option<u64>) -> u64 {
    let oldest = next_index.saturating_sub(MAX_AGE + 1);
    returned.map_or(oldest, |returned| oldest.max(returned + 1))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use crate::Gpu;
    use crate::device::DeviceRequest;

    const TIMEOUT: Duration = Duration::from_secs(30);

    /// The device every test shares, on `WGPU_BACKEND`'s backends and
    /// `WGPU_ADAPTER_NAME`'s adapter. The tests share one because making a D3D12 device
    /// while another thread releases one can crash the driver.
    fn gpu() -> &'static Gpu {
        static GPU: LazyLock<Gpu> = LazyLock::new(|| {
            crate::device::open(&DeviceRequest::from_env()).expect("no GPU device")
        });
        &GPU
    }

    /// Source buffers that hold the words 0, 1, ... Result `n` copies buffer `n`.
    fn sources(gpu: &Gpu, count: u32) -> Vec<wgpu::Buffer> {
        (0..count)
            .map(|n| {
                let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 4,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.queue.write_buffer(&buffer, 0, &n.to_le_bytes());
                buffer
            })
            .collect()
    }

    fn ring(gpu: &Gpu) -> ReadbackRing<()> {
        ReadbackRing::new(gpu.device.clone())
    }

    fn submit(gpu: &Gpu, ring: &mut ReadbackRing<()>, source: &wgpu::Buffer) -> Option<u64> {
        ring.submit(&gpu.queue, 4, |_, buffer| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(source, 0, buffer, 0, 4);
            ((), encoder.finish())
        })
        .unwrap()
    }

    fn word(_: &(), bytes: &[u8]) -> u32 {
        u32::from_le_bytes(bytes.try_into().unwrap())
    }

    /// Polls the device until `done` holds. Another test's poll can hold a callback after
    /// the queue is idle, so this loops.
    fn poll_until<P>(
        gpu: &Gpu,
        ring: &mut ReadbackRing<(), P>,
        mut done: impl FnMut(&ReadbackRing<(), P>) -> bool,
    ) {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            ring.receive_maps().unwrap();
            if done(ring) {
                return;
            }
            assert!(Instant::now() < deadline, "maps didn't call back");
            std::thread::yield_now();
        }
    }

    /// Holds back the ring's view of result `index`'s map. Returns a sender that reports it
    /// mapped, and the map's real outcome.
    fn hold_map<P>(
        ring: &mut ReadbackRing<(), P>,
        index: u64,
    ) -> (mpsc::Sender<Result<(), wgpu::BufferAsyncError>>, MapOutcome) {
        let (sender, held) = mpsc::channel();
        let slot = ring.slots.iter_mut().find(|s| s.index() == Some(index));
        let Some(Slot::InFlight { mapped, .. }) = slot else {
            unreachable!("the result was just submitted")
        };
        (sender, std::mem::replace(mapped, held))
    }

    /// Waits until every map in flight has called back.
    fn wait_mapped(gpu: &Gpu, ring: &mut ReadbackRing<()>) {
        let in_flight = |s: &Slot<(), ()>| matches!(s, Slot::InFlight { .. });
        poll_until(gpu, ring, |ring| !ring.slots.iter().any(in_flight));
    }

    mod newest_finished {
        use super::*;

        mod returns {
            use super::*;

            #[test]
            fn newest_result() {
                let gpu = gpu();
                let sources = sources(gpu, 3);
                let mut ring = ring(gpu);
                for source in &sources {
                    submit(gpu, &mut ring, source);
                }
                wait_mapped(gpu, &mut ring);
                let finished = ring.newest_finished(word).unwrap().unwrap();
                assert_eq!((finished.index, finished.value), (2, 2));
            }

            #[test]
            fn each_result_once() {
                let gpu = gpu();
                let sources = sources(gpu, 1);
                let mut ring = ring(gpu);
                submit(gpu, &mut ring, &sources[0]);
                wait_mapped(gpu, &mut ring);
                assert!(ring.newest_finished(word).unwrap().is_some());
                assert!(ring.newest_finished(word).unwrap().is_none());
            }
        }

        #[test]
        fn read_frees_slots() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            for _ in 0..3 {
                submit(gpu, &mut ring, &sources[0]);
            }
            wait_mapped(gpu, &mut ring);
            ring.newest_finished(word).unwrap();
            let indices: Vec<_> = (0..3)
                .map(|_| submit(gpu, &mut ring, &sources[0]))
                .collect();
            assert_eq!(indices, [Some(3), Some(4), Some(5)]);
        }

        #[test]
        fn drops_results_past_max_age() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            // Three results whose maps are held, then three skipped submits, so the newest
            // result is 3 behind.
            let mut held = Vec::new();
            for index in 0..3 {
                submit(gpu, &mut ring, &sources[0]);
                held.push(hold_map(&mut ring, index));
            }
            for _ in 3..6 {
                assert_eq!(submit(gpu, &mut ring, &sources[0]), None);
            }
            for (send_mapped, _) in held {
                send_mapped.send(Ok(())).unwrap();
            }
            assert!(ring.newest_finished(word).unwrap().is_none());
            assert!(ring.slots.iter().all(|s| matches!(s, Slot::Free(_))));
        }

        #[test]
        fn skips_map_after_wait() {
            let gpu = gpu();
            let sources = sources(gpu, 2);
            let mut ring = ring(gpu);
            submit(gpu, &mut ring, &sources[0]);
            submit(gpu, &mut ring, &sources[1]);
            // Result 0's map calls back only after `wait` returned result 1.
            let (late, pending) = mpsc::channel();
            let Slot::InFlight { mapped, .. } = &mut ring.slots[0] else {
                unreachable!("the first submit takes the first slot")
            };
            *mapped = pending;
            assert_eq!(ring.wait(TIMEOUT, word).unwrap().index, 1);
            late.send(Ok(())).unwrap();
            assert!(ring.newest_finished(word).unwrap().is_none());
        }
    }

    mod submit {
        use super::*;

        #[test]
        fn gives_none_when_slots_busy() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            let mut held = Vec::new();
            for index in 0..3 {
                assert_eq!(submit(gpu, &mut ring, &sources[0]), Some(index));
                held.push(hold_map(&mut ring, index));
            }
            assert_eq!(submit(gpu, &mut ring, &sources[0]), None);
        }

        /// After `forget_submitted`, the forgotten results' slots take new submissions once
        /// their maps called back, with no `newest_finished` between.
        #[test]
        fn reuses_forgotten_slots() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            for _ in 0..3 {
                submit(gpu, &mut ring, &sources[0]);
            }
            ring.forget_submitted();
            wait_mapped(gpu, &mut ring);
            assert_eq!(submit(gpu, &mut ring, &sources[0]), Some(3));
            assert_eq!(ring.wait(TIMEOUT, word).unwrap().index, 3);
        }

        #[test]
        fn passes_kept_target() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ReadbackRing::new(gpu.device.clone());
            let mut kept_targets = Vec::new();
            for _ in 0..2 {
                ring.submit(&gpu.queue, 4, |kept: Option<u32>, buffer| {
                    kept_targets.push(kept);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    encoder.copy_buffer_to_buffer(&sources[0], 0, buffer, 0, 4);
                    (7, encoder.finish())
                })
                .unwrap();
                ring.wait(TIMEOUT, |_, _| ()).unwrap();
            }
            assert_eq!(kept_targets, [None, Some(7)]);
        }
    }

    mod payload {
        use super::*;

        fn submit_numbered(
            gpu: &Gpu,
            ring: &mut ReadbackRing<(), u32>,
            source: &wgpu::Buffer,
            number: u32,
        ) -> Option<u64> {
            ring.submit_with(&gpu.queue, 4, |_, buffer| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(source, 0, buffer, 0, 4);
                ((), encoder.finish(), number)
            })
            .unwrap()
        }

        /// Two results of one held frame each hand back their own index and payload, the
        /// second after the first was returned.
        #[test]
        fn results_return_own_payload() {
            let gpu = gpu();
            let sources = sources(gpu, 2);
            let mut ring = ReadbackRing::new(gpu.device.clone());
            submit_numbered(gpu, &mut ring, &sources[0], 10);
            let second = submit_numbered(gpu, &mut ring, &sources[1], 10).unwrap();
            let (send_mapped, real_map) = hold_map(&mut ring, second);
            let mut second_mapped = false;
            poll_until(gpu, &mut ring, |ring| {
                second_mapped |= real_map.try_recv().is_ok();
                let first_mapped = matches!(ring.slot_with_index(0), Some(Slot::Mapped { .. }));
                first_mapped && second_mapped
            });
            let first = ring.newest_finished(word).unwrap().unwrap();
            assert_eq!((first.index, first.payload), (0, 10));
            send_mapped.send(Ok(())).unwrap();
            let next = ring.newest_finished(word).unwrap().unwrap();
            assert_eq!((next.index, next.payload), (1, 10));
        }

        /// Results past the age limit hand their payloads to `take_expired`.
        #[test]
        fn old_results_expire() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ReadbackRing::new(gpu.device.clone());
            // Three results whose maps are held, then three skipped submits, so every result is
            // too old.
            let mut held = Vec::new();
            for number in 0..3 {
                let index = submit_numbered(gpu, &mut ring, &sources[0], number).unwrap();
                held.push(hold_map(&mut ring, index));
            }
            for number in 3..6 {
                assert_eq!(submit_numbered(gpu, &mut ring, &sources[0], number), None);
            }
            for (send_mapped, _) in held {
                send_mapped.send(Ok(())).unwrap();
            }
            assert!(ring.newest_finished(word).unwrap().is_none());
            let expired: Vec<u32> = ring.take_expired().collect();
            assert_eq!(expired, [0, 1, 2]);
        }

        /// A forgotten submission returns no result, and its payload is taken back.
        #[test]
        fn forgotten_results_expire() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ReadbackRing::new(gpu.device.clone());
            submit_numbered(gpu, &mut ring, &sources[0], 7);
            ring.forget_submitted();
            assert_eq!(ring.take_expired().collect::<Vec<_>>(), [7]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            assert!(ring.newest_finished(word).unwrap().is_none());
        }

        #[test]
        fn zero_sized_never_waits() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            submit(gpu, &mut ring, &sources[0]);
            ring.forget_submitted();
            assert!(ring.expired.is_empty());
        }

        #[test]
        fn loss_drops_expired() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ReadbackRing::new(gpu.device.clone());
            submit_numbered(gpu, &mut ring, &sources[0], 7);
            ring.forget_submitted();
            let lost = submit_numbered(gpu, &mut ring, &sources[0], 8).unwrap();
            let (send_mapped, _) = hold_map(&mut ring, lost);
            send_mapped.send(Err(wgpu::BufferAsyncError)).unwrap();
            assert!(ring.newest_finished(word).is_err());
            assert_eq!(ring.take_expired().count(), 0);
        }
    }

    mod wait {
        use super::*;

        #[test]
        fn returns_newest_result() {
            let gpu = gpu();
            let sources = sources(gpu, 2);
            let mut ring = ring(gpu);
            submit(gpu, &mut ring, &sources[0]);
            submit(gpu, &mut ring, &sources[1]);
            let finished = ring.wait(TIMEOUT, word).unwrap();
            assert_eq!((finished.index, finished.value), (1, 1));
        }

        /// A wait for a named result returns that one, though a newer one is on its way.
        #[test]
        fn for_index_returns_that_result() {
            let gpu = gpu();
            let sources = sources(gpu, 2);
            let mut ring = ring(gpu);
            let first = submit(gpu, &mut ring, &sources[0]).expect("a free slot");
            submit(gpu, &mut ring, &sources[1]);
            let finished = ring.wait_for(first, TIMEOUT, word).unwrap();
            assert_eq!((finished.index, finished.value), (0, 0));
        }

        /// A wait for a result already returned fails at once.
        #[test]
        fn for_returned_index_fails() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            let index = submit(gpu, &mut ring, &sources[0]).expect("a free slot");
            ring.wait_for(index, TIMEOUT, word).unwrap();
            let err = ring.wait_for(index, TIMEOUT, word).unwrap_err();
            assert!(matches!(err, ReadbackError::NoSubmission), "{err}");
        }

        #[test]
        fn fails_without_submit() {
            let err = ring(gpu()).wait(TIMEOUT, word).unwrap_err();
            assert!(matches!(err, ReadbackError::NoSubmission), "{err}");
        }

        #[test]
        fn times_out_on_pending_map() {
            let gpu = gpu();
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            submit(gpu, &mut ring, &sources[0]);
            // A map that never calls back.
            let (_sender, pending) = mpsc::channel();
            let Slot::InFlight { mapped, .. } = &mut ring.slots[0] else {
                unreachable!("the first submit takes the first slot")
            };
            *mapped = pending;
            let err = ring.wait(Duration::from_millis(50), word).unwrap_err();
            assert!(matches!(err, ReadbackError::Timeout), "{err}");
        }
    }

    mod device_loss {
        use super::*;

        /// A ring whose one map in flight has failed, as maps do on a lost
        /// device.
        fn failed_map(gpu: &Gpu) -> ReadbackRing<()> {
            let sources = sources(gpu, 1);
            let mut ring = ring(gpu);
            submit(gpu, &mut ring, &sources[0]);
            let (sender, failed) = mpsc::channel();
            sender.send(Err(wgpu::BufferAsyncError)).unwrap();
            let Slot::InFlight { mapped, .. } = &mut ring.slots[0] else {
                unreachable!("the first submit takes the first slot")
            };
            *mapped = failed;
            ring
        }

        #[test]
        fn newest_finished_reports_loss() {
            let err = failed_map(gpu()).newest_finished(word).unwrap_err();
            assert!(matches!(err, ReadbackError::DeviceLost), "{err}");
        }

        /// A wait for a named result on a lost device fails without waiting out its timeout.
        #[test]
        fn wait_for_reports_loss() {
            let mut ring = failed_map(gpu());
            let started = Instant::now();
            let err = ring.wait_for(0, TIMEOUT, word).unwrap_err();
            assert!(matches!(err, ReadbackError::DeviceLost), "{err}");
            let elapsed = started.elapsed();
            assert!(
                elapsed < Duration::from_secs(1),
                "fails at once, took {elapsed:?}"
            );
        }

        #[test]
        fn wait_reports_loss() {
            let err = failed_map(gpu()).wait(TIMEOUT, word).unwrap_err();
            assert!(matches!(err, ReadbackError::DeviceLost), "{err}");
        }

        #[test]
        fn submit_after_loss_fails() {
            let gpu = gpu();
            let mut ring = failed_map(gpu);
            let _ = ring.newest_finished(word);
            let err = ring
                .submit(&gpu.queue, 4, |_, _| {
                    unreachable!("a lost ring records nothing")
                })
                .unwrap_err();
            assert!(matches!(err, ReadbackError::DeviceLost), "{err}");
        }
    }
}
