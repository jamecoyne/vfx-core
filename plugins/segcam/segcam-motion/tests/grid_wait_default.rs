//! The grid wait at its default bound, end to end. A render either draws with its own frame's
//! analysis, or takes the fallback: a timed out wait, then no waits for the pause, or no grid
//! while every readback slot is busy. The texture path runs only on a hardware adapter,
//! outside macOS.
#![cfg(not(any(target_arch = "wasm32", target_os = "macos")))]

mod motion_only;
mod texture_bar;

use segcam_motion::WaitCounts;
use vfx_core::CpuEffect;

#[test]
#[ignore = "needs a hardware GPU adapter"]
fn renders_wait_or_fall_back() {
    // SAFETY: this is the only test in its binary, and nothing reads the environment on
    // another thread before the effect reads the wait's settings.
    unsafe { std::env::remove_var("SEGCAM_GRID_WAIT") };
    let renders = 120;
    let mut last = WaitCounts::default();
    // Whether the last wait timed out or overran the bound, which starts a pause.
    let mut pause_started = false;
    texture_bar::render_overlay(renders, |f, effect| {
        assert!(
            effect.drew_into_texture(),
            "frame {f} drew on the texture path"
        );
        let counts = effect.grid_waits();
        if counts.ring_full == last.ring_full + 1 {
            // A grid timed out is still in flight, so a busy GPU can fill the ring.
            assert_eq!(
                counts.waits, last.waits,
                "frame {f} had no grid, so didn't wait"
            );
        } else if counts.paused == last.paused + 1 {
            assert!(pause_started, "frame {f} skipped the wait only in a pause");
            assert_eq!(
                counts.waits, last.waits,
                "frame {f} skipped the wait, so didn't wait"
            );
        } else {
            assert_eq!(counts.waits, last.waits + 1, "frame {f} waited once");
            let timed_out = counts.timeouts == last.timeouts + 1;
            let overran = counts.overruns == last.overruns + 1;
            let incomplete = effect.report().incomplete;
            assert!(timed_out || !incomplete, "frame {f} drew its own analysis");
            pause_started = timed_out || overran;
        }
        last = counts;
    });
    let counted = last.waits + last.paused + last.ring_full;
    assert_eq!(
        counted, renders,
        "every render waited, was paused or had no grid"
    );
}
