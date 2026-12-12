//! Decides whether a live host renders the frame it rendered last again or shows its kept
//! output. It relies on a [live](crate::cpu::FrameSource::live) source repeating a frame number
//! only while its picture stands still or its values changed.

use std::time::Duration;

use web_time::Instant;

/// How long after its first incomplete render a picture that stands still keeps rendering
/// again. After it, repeats show the kept output, incomplete or not.
pub const MAX_INCOMPLETE_TIME: Duration = Duration::from_secs(40);

/// A gap of more than this many frame intervals is a pause and doesn't change the frame
/// interval.
const PAUSE_INTERVALS: u32 = 4;

/// The longest first gap of a source with no stated rate that counts as its frame interval.
/// A longer one, as between two dropped stills, is a pause.
const MAX_FRAME_INTERVAL: Duration = Duration::from_secs(1);

/// What a host does with a call, decided by [`RepeatRule::call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// A new frame or changed values: render.
    Render,
    /// The frame and values last rendered, whose picture was incomplete and stands still:
    /// render again.
    RenderAgain,
    /// The frame and values last rendered: show the kept output.
    ShowKept,
}

/// The source's pace and the last render's report.
#[derive(Clone, Debug, Default)]
pub struct RepeatRule {
    /// When the source's newest frame first came.
    frame_arrived: Option<Instant>,
    /// The time between the source's last two frames.
    frame_interval: Option<Duration>,
    /// When the effect first reported the picture last rendered incomplete, `None` once a
    /// render of it reported it complete.
    incomplete_since: Option<Instant>,
}

impl RepeatRule {
    /// Forgets the source's pace and the last report, for a new source.
    pub fn restart(&mut self) {
        *self = Self::default();
    }

    /// Records a new frame from the source at `now`. A gap of more than [`PAUSE_INTERVALS`]
    /// intervals is a pause and leaves the interval as it was.
    pub fn frame_came(&mut self, now: Instant, frame_rate: Option<f64>) {
        let pace = self.frame_interval.or(stated_interval(frame_rate));
        let gap = self
            .frame_arrived
            .map(|at| now.saturating_duration_since(at));
        self.frame_interval = match (gap, pace) {
            (Some(gap), Some(pace)) if gap > pace.saturating_mul(PAUSE_INTERVALS) => {
                self.frame_interval
            }
            (Some(gap), None) if gap > MAX_FRAME_INTERVAL => None,
            _ => gap,
        };
        self.frame_arrived = Some(now);
    }

    /// How long ago the source's newest frame came, `None` before its first.
    pub fn frame_age(&self, now: Instant) -> Option<Duration> {
        Some(now.saturating_duration_since(self.frame_arrived?))
    }

    /// Whether no frame has come for more than twice the frame interval: the interval measured
    /// between the last two frames, else `frame_rate`'s. True when neither is known, as for a
    /// still image or a stream's first frame.
    pub fn source_holds(&self, now: Instant, frame_rate: Option<f64>) -> bool {
        let Some(age) = self.frame_age(now) else {
            return true;
        };
        match self.frame_interval.or(stated_interval(frame_rate)) {
            Some(interval) => age > interval.saturating_mul(2),
            None => true,
        }
    }

    /// Decides a call. `unchanged` says it has the frame, values and output of the last render.
    /// A call that is not unchanged forgets the last report. `bound` is how long after the first
    /// incomplete report an unchanged call may render again, and `source_holds` whether the
    /// source has stopped bringing frames, from [`Self::source_holds`].
    pub fn call(
        &mut self,
        now: Instant,
        unchanged: bool,
        source_holds: bool,
        bound: Duration,
    ) -> Call {
        if !unchanged {
            self.incomplete_since = None;
            return Call::Render;
        }
        match self.incomplete_within(now, bound) && source_holds {
            true => Call::RenderAgain,
            false => Call::ShowKept,
        }
    }

    /// Whether the last render's picture was reported incomplete less than `bound` ago.
    fn incomplete_within(&self, now: Instant, bound: Duration) -> bool {
        self.incomplete_since
            .is_some_and(|since| now.saturating_duration_since(since) < bound)
    }

    /// Records a finished render's report. A render of [`Call::RenderAgain`] keeps the time of
    /// the first incomplete render.
    pub fn rendered(&mut self, now: Instant, incomplete: bool, call: Call) {
        if !incomplete {
            self.incomplete_since = None;
        } else if call != Call::RenderAgain {
            self.incomplete_since = Some(now);
        }
    }
}

/// The frame interval of `frame_rate`, or `None` for a rate with no interval a `Duration`
/// holds.
fn stated_interval(frame_rate: Option<f64>) -> Option<Duration> {
    let rate = frame_rate.filter(|rate| *rate > 0.0)?;
    Duration::try_from_secs_f64(rate.recip()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(33);

    mod source_holds {
        use super::*;

        #[test]
        fn accepts_before_first_frame() {
            assert!(RepeatRule::default().source_holds(Instant::now(), Some(30.0)));
        }

        fn paced(start: Instant) -> RepeatRule {
            let mut rule = RepeatRule::default();
            rule.frame_came(start, None);
            rule.frame_came(start + FRAME, None);
            rule
        }

        #[test]
        fn rejects_within_two_intervals() {
            let start = Instant::now();
            assert!(!paced(start).source_holds(start + FRAME * 2, None));
        }

        #[test]
        fn accepts_after_two_intervals() {
            let start = Instant::now();
            assert!(paced(start).source_holds(start + FRAME * 4, None));
        }

        #[test]
        fn pause_keeps_interval() {
            let start = Instant::now();
            let mut rule = paced(start);
            let resumed = start + FRAME + Duration::from_secs(5);
            rule.frame_came(resumed, None);
            assert!(!rule.source_holds(resumed + FRAME, None));
        }

        #[test]
        fn long_first_gap_uses_rate() {
            let start = Instant::now();
            let mut rule = RepeatRule::default();
            rule.frame_came(start, None);
            rule.frame_came(start + Duration::from_secs(2), None);
            let now = start + Duration::from_secs(2) + FRAME;
            assert!(!rule.source_holds(now, Some(10.0)));
        }
    }

    mod call {
        use super::*;

        /// A rule whose last render, at `start`, reported its picture incomplete.
        fn incomplete_at(start: Instant) -> RepeatRule {
            let mut rule = RepeatRule::default();
            rule.rendered(start, true, Call::Render);
            rule
        }

        #[test]
        fn changed_call_renders() {
            let start = Instant::now();
            let call = incomplete_at(start).call(start, false, true, MAX_INCOMPLETE_TIME);
            assert_eq!(call, Call::Render);
        }

        #[test]
        fn complete_repeat_shows_kept() {
            let start = Instant::now();
            let mut rule = RepeatRule::default();
            rule.rendered(start, false, Call::Render);
            assert_eq!(
                rule.call(start, true, true, MAX_INCOMPLETE_TIME),
                Call::ShowKept
            );
        }

        #[test]
        fn incomplete_still_picture_renders() {
            let start = Instant::now();
            let call = incomplete_at(start).call(start, true, true, MAX_INCOMPLETE_TIME);
            assert_eq!(call, Call::RenderAgain);
        }

        /// A repeat before the source counts as standing still shows the kept output and keeps
        /// the report, so a later repeat once it stands still renders.
        #[test]
        fn early_repeat_keeps_report() {
            let start = Instant::now();
            let mut rule = incomplete_at(start);
            assert_eq!(
                rule.call(start, true, false, MAX_INCOMPLETE_TIME),
                Call::ShowKept
            );
            let later = rule.call(start + FRAME * 3, true, true, MAX_INCOMPLETE_TIME);
            assert_eq!(later, Call::RenderAgain);
        }

        #[test]
        fn past_bound_shows_kept() {
            let start = Instant::now();
            let mut rule = incomplete_at(start);
            rule.rendered(start + FRAME * 10, true, Call::RenderAgain);
            let call = rule.call(start + FRAME * 11, true, true, FRAME * 11);
            assert_eq!(call, Call::ShowKept);
        }
    }
}
