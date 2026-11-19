//! A live host's renders while the face models load, against renders with faces off, and the
//! faces arriving once they are up. In a file of its own so its process starts with the models
//! not loaded. Reads a portrait like `faces.rs`, so it is ignored like them.
#![cfg(not(target_arch = "wasm32"))]

mod motion_only;
mod portrait;

use std::time::{Duration, Instant};

use portrait::{H, W, drifting, portrait};
use segcam_motion::{Argb, SegcamMotion, ViewMut};
use segcam_motion::{faces, gpu};
use vfx_core::cpu::{History, ImageMut};
use vfx_core::{Context, CpuEffect, FrameIn, FrameOut, ParamValue, ParamValues};

const TRAIL: i64 = 4;
const LIMIT: Duration = Duration::from_secs(180);

fn params(output: i32, parts: &[&str]) -> ParamValues {
    let mut values = motion_only::motion_only(SegcamMotion::default().params());
    values.set("output", ParamValue::Int(output)).unwrap();
    values.set("background", ParamValue::Int(4)).unwrap();
    values.set("trail", ParamValue::Int(TRAIL as i32)).unwrap();
    for name in parts {
        values.set(name, ParamValue::Bool(true)).unwrap();
    }
    values
}

fn render(
    effect: &mut SegcamMotion,
    history: &mut History<u8>,
    params: &ParamValues,
) -> Vec<Argb<u8>> {
    let ctx = Context {
        frame: history.frame_number(),
        ..Context::at(0.0)
    };
    let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
    let view = ViewMut::from_pixels(&mut out, W, H);
    let count = history.len();
    effect
        .render(
            history,
            count,
            FrameIn::Pixels,
            FrameOut::Pixels(ImageMut::U8(view)),
            params,
            &ctx,
        )
        .unwrap();
    out
}

/// Whether both effects drew their last render on the same path. During the load both
/// have the same windows, but one can draw on the CPU while the device opens and the
/// other on the GPU, which differ within the GPU's bound (`tests/gpu.rs`).
fn same_path(a: &SegcamMotion, b: &SegcamMotion) -> bool {
    a.report().draw == b.report().draw
}

#[test]
#[ignore = "needs SEGCAM_FACE_PORTRAIT, a P6 PPM of a face"]
fn faces_appear_only_after_models_load() {
    let p = portrait();
    let clip = drifting(&p);
    let all = ["face", "eyes", "mouth", "body"];
    let swarm = params(3, &all);
    let without = params(3, &[]);

    let mut history = History::<u8>::default();
    history.resize(W, H);
    let mut pushed = 0;
    let mut next = |history: &mut History<u8>, values: &ParamValues| {
        let before = SegcamMotion::default().frames_before(values, None);
        let frame = &clip.frames[pushed % clip.frames.len()];
        history.push_slot(before, before).copy_from_slice(frame);
        pushed += 1;
    };
    let mut kept = SegcamMotion::default();
    let mut plain = SegcamMotion::default();

    // While the models load, the output is what it is with faces off. Opening the GPU device
    // races with the load here, which could deadlock, hence the time limit.
    let started = Instant::now();
    let mut held = 0;
    while !faces::ready() || gpu::opening() {
        assert!(
            started.elapsed() < LIMIT,
            "the load or the GPU never came up"
        );
        next(&mut history, &swarm);
        let got = render(&mut kept, &mut history, &swarm);
        let off = render(&mut plain, &mut history, &without);
        if !faces::ready() && same_path(&kept, &plain) {
            held += 1;
            assert!(got == off, "render {held} during the load");
        }
    }
    assert!(
        held > 0,
        "the models were up before the first render: the test proves nothing"
    );

    // Detection runs beside the renders, so faces arrive some renders after the load. Faces only,
    // since motion windows stack above faces and can cover them whole.
    let faces_only = |mut values: ParamValues| {
        values.set("detect", ParamValue::Int(2)).unwrap();
        values
    };
    let (swarm, without) = (faces_only(swarm), faces_only(without));
    let started = Instant::now();
    loop {
        assert!(started.elapsed() < LIMIT, "no faces after the load");
        next(&mut history, &swarm);
        let got = render(&mut kept, &mut history, &swarm);
        let off = render(&mut plain, &mut history, &without);
        if got != off {
            break;
        }
    }
}
