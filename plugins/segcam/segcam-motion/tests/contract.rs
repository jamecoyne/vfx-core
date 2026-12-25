//! segcam Motion keeps work between renders, so it is checked against the contract every
//! host relies on: whatever it keeps, a render gives what a fresh effect renders.

mod motion_only;

use segcam_motion::SegcamMotion;
use vfx_core::cpu::Argb;
use vfx_core::{CpuEffect, ParamKind, ParamValue, ParamValues, Processor};
use vfx_host::contract::{Clip, check, check_state_key};

/// A bright square crossing a grey frame, then standing still.
fn crossing() -> Clip {
    let (width, height) = (160, 90);
    let frames = (0..18)
        .map(|f: i32| {
            let x0 = 4 + f.min(12) * 10;
            (0..width * height)
                .map(|i| {
                    let (x, y) = (i % width, i / width);
                    let v = if (x0..x0 + 20).contains(&x) && (30..50).contains(&y) {
                        240
                    } else {
                        70
                    };
                    Argb {
                        alpha: 255,
                        red: v,
                        green: v,
                        blue: v,
                    }
                })
                .collect()
        })
        .collect();
    Clip {
        width,
        height,
        frames,
        frame_rate: None,
    }
}

/// An effect drawing on the process's device, once it has opened: a live render shows the
/// input until then.
fn make() -> Processor {
    segcam_motion::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
    Processor::Cpu(Box::new(SegcamMotion::default()))
}

fn with(changes: &[(&str, ParamValue)]) -> ParamValues {
    let mut values = motion_only::motion_only(SegcamMotion::default().params());
    for (name, value) in changes {
        values.set(name, *value).expect("a segcam parameter");
    }
    values
}

#[test]
fn overlay_and_mattes_hold_contract() {
    let sets = [
        with(&[("background", ParamValue::Int(4))]),
        with(&[
            ("output", ParamValue::Int(1)),
            ("background", ParamValue::Int(4)),
        ]),
        with(&[
            ("output", ParamValue::Int(2)),
            ("background", ParamValue::Int(6)),
        ]),
        // Threshold reads no background.
        with(&[("detect", ParamValue::Int(1))]),
    ];
    for frame_rate in [None, Some(60.0), Some(120.0)] {
        let clip = Clip {
            frame_rate,
            ..crossing()
        };
        check(make, &clip, &sets).unwrap();
    }
}

#[test]
fn swarm_holds_contract() {
    let swarm = |mirror| {
        with(&[
            ("output", ParamValue::Int(3)),
            ("background", ParamValue::Int(4)),
            ("trail", ParamValue::Int(8)),
            ("mirror", ParamValue::Bool(mirror)),
        ])
    };
    for frame_rate in [None, Some(60.0), Some(120.0)] {
        let clip = Clip {
            frame_rate,
            ..crossing()
        };
        check(make, &clip, &[swarm(false), swarm(true)]).unwrap();
    }
}

/// At 240 frames a second a trail of 2 is shorter than the way back to the last analysis.
#[test]
fn swarm_overlay_holds_contract() {
    let swarm = |marked| {
        with(&[
            ("output", ParamValue::Int(3)),
            ("background", ParamValue::Int(4)),
            ("trail", ParamValue::Int(2)),
            ("swarm_overlay", ParamValue::Bool(marked)),
        ])
    };
    for frame_rate in [None, Some(120.0), Some(240.0)] {
        let clip = Clip {
            frame_rate,
            ..crossing()
        };
        check(make, &clip, &[swarm(true), swarm(false)]).unwrap();
    }
}

mod look {
    use super::*;

    /// Swarm with Overlay's marks, so every look parameter shows in it.
    fn base() -> ParamValues {
        with(&[
            ("output", ParamValue::Int(3)),
            ("background", ParamValue::Int(4)),
            ("trail", ParamValue::Int(8)),
            ("max_tiles", ParamValue::Int(8)),
            ("swarm_overlay", ParamValue::Bool(true)),
        ])
    }

    fn base_with(changes: &[(&str, ParamValue)]) -> ParamValues {
        let mut values = base();
        for (name, value) in changes {
            values.set(name, *value).unwrap();
        }
        values
    }

    /// `base` with each parameter that the state key leaves out changed, one at a time,
    /// except those that decide which frames have windows.
    fn single_changes() -> Vec<ParamValues> {
        let effect = SegcamMotion::default();
        let base = base();
        let params = effect
            .params()
            .iter()
            .filter(|param| !["output", "trail", "max_tiles"].contains(&param.name));
        let changed = params.map(|param| {
            let value = match param.kind {
                ParamKind::Bool { .. } => ParamValue::Bool(!base.bool(param.name)),
                ParamKind::Int { min, .. } => match base.int(param.name) {
                    value if value > min => ParamValue::Int((value / 2).max(min)),
                    value => ParamValue::Int(value + 1),
                },
                ParamKind::Float { min, .. } => ParamValue::Float(min),
                ParamKind::Color { .. } => ParamValue::Color([1.0, 0.0, 1.0, 1.0]),
                ParamKind::Point { .. } => ParamValue::Point([0.25, 0.75]),
            };
            let mut values = base.clone();
            values.set(param.name, value).unwrap();
            values
        });
        changed
            .filter(|values| effect.state_key(values) == effect.state_key(&base))
            .collect()
    }

    #[test]
    fn single_change_keeps_frames() {
        for frame_rate in [None, Some(120.0)] {
            let clip = Clip {
                frame_rate,
                ..crossing()
            };
            for changed in single_changes() {
                check_state_key(make, &clip, &[base(), changed], 0).unwrap();
            }
        }
    }

    #[test]
    fn joint_change_keeps_frames() {
        let both = base_with(&[
            ("swarm_background", ParamValue::Int(1)),
            ("box_color", ParamValue::Color([1.0, 0.0, 0.0, 1.0])),
        ]);
        let mut sets = vec![base(), both];
        sets.extend(single_changes());
        check_state_key(make, &crossing(), &sets, 0).unwrap();
    }

    #[test]
    fn trail_growth_reads_added_frames() {
        let short = base_with(&[("trail", ParamValue::Int(5))]);
        check_state_key(make, &crossing(), &[base(), short], 8 - 5).unwrap();
    }

    /// A smaller pile frees the frames whose windows it hides.
    #[test]
    fn pile_growth_reads_uncovered_frames() {
        let small = base_with(&[("max_tiles", ParamValue::Int(5))]);
        check_state_key(make, &crossing(), &[base(), small], 8 - 5).unwrap();
    }

    #[test]
    fn swarm_reads_frames_of_other_outputs() {
        let overlay = base_with(&[("output", ParamValue::Int(0))]);
        check_state_key(make, &crossing(), &[base(), overlay], 1).unwrap();
    }

    #[test]
    fn output_changes_hold_contract() {
        let sets = [3, 0, 3, 1, 2].map(|output| base_with(&[("output", ParamValue::Int(output))]));
        check(make, &crossing(), &sets).unwrap();
    }

    /// Sensitivity and Mirror change what is kept. A trail this long outlasts the frames
    /// that a render with the short one leaves.
    #[test]
    fn analysis_changes_hold_contract() {
        let sets = [
            base_with(&[("trail", ParamValue::Int(18))]),
            base_with(&[("trail", ParamValue::Int(1))]),
            base_with(&[("sensitivity", ParamValue::Float(40.0))]),
            base_with(&[("max_tiles", ParamValue::Int(1))]),
            base_with(&[("mirror", ParamValue::Bool(true))]),
            base(),
        ];
        check(make, &crossing(), &sets).unwrap();
    }
}
