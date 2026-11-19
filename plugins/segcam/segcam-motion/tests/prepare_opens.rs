//! `prepare` in a process of its own, where nothing has opened segcam's device yet.

use segcam_motion::SegcamMotion;
use vfx_core::CpuEffect;

#[test]
fn prepare_opens_slot_device() {
    assert!(
        segcam_motion::gpu::prepared_device().is_none(),
        "built before prepare"
    );
    SegcamMotion::default().prepare();
    assert!(
        segcam_motion::gpu::prepared_device().is_some(),
        "an adapter: CI has lavapipe, WARP or Metal"
    );
}
