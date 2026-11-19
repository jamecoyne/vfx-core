//! A live host's renders while its device opens and while the face models load. A file of its
//! own, so the process starts with no models and no device. It reads a portrait, so it is
//! ignored like `faces.rs`.
#![cfg(not(target_arch = "wasm32"))]

mod motion_only;
mod portrait;

use std::time::{Duration, Instant};

use portrait::{H, W, drifting, portrait};
use segcam_motion::faces;
use segcam_motion::{Argb, SegcamMotion, ViewMut};
use vfx_core::cpu::{History, ImageMut};
use vfx_core::{Context, CpuEffect, FrameIn, FrameOut, ParamValue, ParamValues, RenderError};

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
) -> Result<Vec<Argb<u8>>, RenderError> {
    let ctx = Context {
        frame: history.frame_number(),
        ..Context::at(0.0)
    };
    let mut out = vec![Argb::<u8>::default(); (W * H) as usize];
    let view = ViewMut::from_pixels(&mut out, W, H);
    let count = history.len();
    effect.render(
        history,
        count,
        FrameIn::Pixels,
        FrameOut::Pixels(ImageMut::U8(view)),
        params,
        &ctx,
    )?;
    Ok(out)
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

    // With faces off nothing starts the load, so the device opens first. A render fails with
    // `DeviceOpening` until it is open. A time limit stops a hung load or device open.
    let started = Instant::now();
    loop {
        assert!(started.elapsed() < LIMIT, "the device never opened");
        next(&mut history, &without);
        match render(&mut plain, &mut history, &without) {
            Ok(_) => break,
            Err(RenderError::DeviceOpening) => {}
            Err(e) => panic!("a render while the device opens failed: {e}"),
        }
    }

    // The first render with faces on starts the load. Until the models are up, the output is
    // what it is with faces off.
    let started = Instant::now();
    let mut compared = 0;
    loop {
        assert!(started.elapsed() < LIMIT, "the models never loaded");
        next(&mut history, &swarm);
        let got = render(&mut kept, &mut history, &swarm).expect("a render during the load");
        let off = render(&mut plain, &mut history, &without).expect("a render without faces");
        if faces::ready() {
            break;
        }
        compared += 1;
        assert!(got == off, "render {compared} during the load");
    }
    assert!(
        compared > 0,
        "the models were up before the first render with faces on"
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
        let got = render(&mut kept, &mut history, &swarm).expect("a render with the models");
        let off = render(&mut plain, &mut history, &without).expect("a render without faces");
        if got != off {
            break;
        }
    }
}
