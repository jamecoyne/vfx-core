//! The face model load on ONNX Runtime and the D3D12 device lock. A file of its own, so the
//! process starts with the models not loaded.
#![cfg(not(any(target_os = "macos", target_arch = "wasm32")))]

use std::time::{Duration, Instant};

use segcam_motion::faces;

/// Taking the lock succeeds once the device is picked, before the load ends.
#[test]
fn device_lock_frees_during_load() {
    faces::start();
    let started = Instant::now();
    while segcam_face::runtime::chosen_device().is_none() {
        assert!(!faces::ready(), "the load ended without picking a device");
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "no device picked"
        );
        std::thread::yield_now();
    }
    let device_lock = vfx_core::d3d12_device_lock();
    assert!(
        !faces::ready(),
        "the lock came free only once the load ended"
    );
    drop(device_lock);
    // ONNX Runtime can crash when the process exits during a load.
    faces::wait();
}
