//! `prepare` called twice in a process of its own.

use segcam_motion::SegcamMotion;
use vfx_core::CpuEffect;

#[test]
fn prepare_twice_builds_once() {
    let effect = SegcamMotion::default();
    effect.prepare();
    let first =
        segcam_motion::gpu::prepared_device().expect("an adapter: CI has lavapipe, WARP or Metal");
    let builds = segcam_motion::gpu::builds();
    effect.prepare();
    assert_eq!(
        segcam_motion::gpu::builds(),
        builds,
        "a second prepare built again"
    );
    assert_eq!(segcam_motion::gpu::prepared_device(), Some(first));
}
