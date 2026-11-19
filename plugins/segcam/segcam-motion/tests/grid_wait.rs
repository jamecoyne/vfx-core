//! A live render from a frame texture waits for its own frame's grid, so Overlay draws each
//! frame with its own analysis. The texture path runs only on a hardware adapter, outside macOS.
#![cfg(not(any(target_arch = "wasm32", target_os = "macos")))]

mod motion_only;
mod texture_bar;

use segcam_motion::WaitCounts;
use vfx_core::CpuEffect;

#[test]
#[ignore = "needs a hardware GPU adapter"]
fn overlay_draws_own_analysis() {
    // SAFETY: this is the only test in its binary, and nothing reads the environment on
    // another thread before the effect reads the wait's settings.
    unsafe { std::env::set_var("SEGCAM_GRID_WAIT", "1000") };
    texture_bar::render_overlay(20, |f, effect| {
        assert!(
            effect.drew_into_texture(),
            "frame {f} drew on the texture path"
        );
        let expected = WaitCounts {
            waits: f + 1,
            ..WaitCounts::default()
        };
        assert_eq!(
            effect.grid_waits(),
            expected,
            "frame {f} waited once, in time"
        );
        assert!(
            !effect.report().incomplete,
            "frame {f} drew its own analysis"
        );
    });
}
