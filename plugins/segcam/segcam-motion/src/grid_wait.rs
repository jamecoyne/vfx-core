//! Bounded wait for a live render's own grid. A wait that times out or overruns the bound
//! suspends waiting for [`PAUSE`].

use std::time::{Duration, Instant};

/// The longest a render waits for its frame's grid: one frame at 60 Hz. A render whose grid
/// isn't back by then draws the newest analysis that is, and renders stop waiting for [`PAUSE`].
const BOUND: Duration = Duration::from_millis(16);

/// How long renders don't wait after a wait timed out or overran the bound.
const PAUSE: Duration = Duration::from_secs(1);

/// The environment variable the FFGL harness sets to test both paths: `off` for no waits, a
/// bound in milliseconds (`1000`), or a bound and a pause (`1000,500`). A bound of 0 is off.
const SETTINGS_VAR: &str = "SEGCAM_GRID_WAIT";

/// How the waits went, over the renderer's life.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitCounts {
    /// Renders that waited for their grid.
    pub waits: u64,
    /// Waits whose grid didn't come back within the bound.
    pub timeouts: u64,
    /// Waits whose grid came back, later than the bound.
    pub overruns: u64,
    /// Renders with a grid of their own that didn't wait during a pause.
    pub paused: u64,
    /// Renders that analyse their frame but couldn't start its grid, every readback slot
    /// busy.
    pub ring_full: u64,
}

/// Decides each render's wait and counts how they went.
pub(crate) struct GridWait {
    /// `None` when waits are off.
    bound: Option<Duration>,
    pause: Duration,
    paused_until: Option<Instant>,
    counts: WaitCounts,
}

impl Default for GridWait {
    /// Reads [`SETTINGS_VAR`] when the process makes its first renderer.
    fn default() -> Self {
        static SETTINGS: std::sync::LazyLock<(Option<Duration>, Duration)> =
            std::sync::LazyLock::new(|| settings(std::env::var(SETTINGS_VAR).ok().as_deref()));
        let (bound, pause) = *SETTINGS;
        Self::new(bound, pause)
    }
}

impl GridWait {
    fn new(bound: Option<Duration>, pause: Duration) -> Self {
        Self {
            bound,
            pause,
            paused_until: None,
            counts: WaitCounts::default(),
        }
    }

    /// How long a render with a grid of its own waits for it at `now`; `None` while waits
    /// are off or paused. A paused render counts in [`WaitCounts::paused`].
    pub(crate) fn bound(&mut self, now: Instant) -> Option<Duration> {
        let bound = self.bound?;
        if self.paused_until.is_some_and(|until| now < until) {
            self.counts.paused += 1;
            return None;
        }
        Some(bound)
    }

    /// Records a wait of `waited` that ended at `now`, with the grid back or not. A wait that
    /// timed out or took longer than the bound pauses the waits.
    pub(crate) fn record(&mut self, waited: Duration, back: bool, now: Instant) {
        self.counts.waits += 1;
        if !back {
            self.counts.timeouts += 1;
        }
        let overran = back && self.bound.is_some_and(|bound| waited > bound);
        if overran {
            self.counts.overruns += 1;
        }
        if !back || overran {
            self.paused_until = Some(now + self.pause);
        }
    }

    /// Counts a render that analyses its frame but couldn't start its grid.
    pub(crate) fn ring_full(&mut self) {
        self.counts.ring_full += 1;
    }

    pub(crate) fn counts(&self) -> WaitCounts {
        self.counts
    }
}

/// The bound, `None` for no waits, and the pause that `value` of [`SETTINGS_VAR`] sets. An
/// unset or unparsable value gives [`BOUND`] and [`PAUSE`].
fn settings(value: Option<&str>) -> (Option<Duration>, Duration) {
    let default = (Some(BOUND), PAUSE);
    let Some(value) = value.map(str::trim) else {
        return default;
    };
    if value == "off" {
        return (None, PAUSE);
    }
    let ms = |s: &str| {
        let ms = s.trim().parse::<f64>().ok()?;
        Duration::try_from_secs_f64(ms / 1e3).ok()
    };
    let mut parts = value.split(',');
    let bound = parts.next().and_then(ms);
    let pause = parts.next().map(ms);
    let (bound, pause) = match (bound, pause) {
        (Some(bound), None) => (bound, PAUSE),
        (Some(bound), Some(Some(pause))) => (bound, pause),
        _ => {
            eprintln!(
                "segcam Motion: {SETTINGS_VAR}={value} is unparsable; using the default bound \
                 and pause"
            );
            return default;
        }
    };
    (Some(bound).filter(|bound| !bound.is_zero()), pause)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// When a wait pauses the waits.
    mod pause {
        use super::*;

        #[test]
        fn starts_on_timeout() {
            let mut wait = GridWait::new(Some(BOUND), PAUSE);
            let start = Instant::now();
            wait.record(BOUND, false, start);
            let bound = wait.bound(start + PAUSE / 2);
            assert_eq!(bound, None, "no wait during the pause");
            assert_eq!(wait.counts().timeouts, 1);
            assert_eq!(wait.counts().paused, 1);
        }

        /// A grid that came back after the bound pauses waits too.
        #[test]
        fn starts_on_overrun() {
            let mut wait = GridWait::new(Some(BOUND), PAUSE);
            let start = Instant::now();
            wait.record(BOUND * 3, true, start);
            let bound = wait.bound(start + PAUSE / 2);
            assert_eq!(bound, None, "no wait during the pause");
            assert_eq!(wait.counts().timeouts, 0);
            assert_eq!(wait.counts().overruns, 1);
        }

        #[test]
        fn bound_resumes_after_pause() {
            let mut wait = GridWait::new(Some(BOUND), PAUSE);
            let start = Instant::now();
            wait.record(BOUND, false, start);
            let bound = wait.bound(start + PAUSE);
            assert_eq!(bound, Some(BOUND), "waits again once the pause is over");
        }

        #[test]
        fn none_when_grid_returns_in_time() {
            let mut wait = GridWait::new(Some(BOUND), PAUSE);
            let start = Instant::now();
            for n in 0..100 {
                let now = start + Duration::from_millis(16) * n;
                assert_eq!(wait.bound(now), Some(BOUND), "render {n} waits");
                wait.record(Duration::from_micros(300), true, now);
            }
            let expected = WaitCounts {
                waits: 100,
                ..WaitCounts::default()
            };
            assert_eq!(wait.counts(), expected);
        }
    }

    mod settings {
        use super::super::*;

        #[test]
        fn unset_gives_built_values() {
            assert_eq!(settings(None), (Some(BOUND), PAUSE));
        }

        #[test]
        fn off_turns_waits_off() {
            assert_eq!(settings(Some("off")).0, None);
        }

        #[test]
        fn zero_bound_turns_waits_off() {
            assert_eq!(settings(Some("0")).0, None);
        }

        #[test]
        fn bound_and_pause_parse() {
            let expected = (Some(Duration::from_millis(2)), Duration::from_millis(500));
            assert_eq!(settings(Some("2,500")), expected);
        }

        #[test]
        fn unparsable_gives_built_values() {
            for value in ["soon", "-4", "nan", "inf", "1e30", "4,-1"] {
                let parsed = settings(Some(value));
                assert_eq!(parsed, (Some(BOUND), PAUSE), "{value} gives the defaults");
            }
        }
    }
}
