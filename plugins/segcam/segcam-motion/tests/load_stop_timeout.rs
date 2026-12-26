//! A stop that times out during the face models' first load. A file of its own, so the process starts
//! with the models not loaded.
#![cfg(not(any(target_os = "macos", target_arch = "wasm32")))]

use std::time::Duration;

use segcam_motion::faces;
use vfx_core::background;

#[test]
fn wait_outlasts_cancelled_load() {
    faces::start();
    let stopped = background::stop(Duration::ZERO);
    assert!(!stopped, "the load ended before the stop's limit");
    faces::wait();
    assert!(faces::runs_on().is_some(), "waited for the cancelled load");
}
