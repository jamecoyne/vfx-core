//! A stop during the face models' first load. A file of its own, so the process starts with the
//! models not loaded.
#![cfg(not(any(target_os = "macos", target_arch = "wasm32")))]

use std::time::Duration;

use segcam_motion::faces;
use vfx_core::background;

#[test]
fn wait_reloads_stopped_models() {
    faces::start();
    let stopped = background::stop(Duration::from_secs(60));
    assert!(stopped, "the load outlived the stop");
    assert_eq!(faces::runs_on(), None, "the load finished before the stop");
    faces::wait();
    assert!(faces::runs_on().is_some(), "no models after the stop");
}
