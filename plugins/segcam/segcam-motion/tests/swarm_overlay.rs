//! Swarm overlay draws the boxes and labels that Overlay draws, over the picture that Swarm
//! draws without it.

use segcam_motion::{
    AnalysisStep, Argb, DetectionMode, IncrementalRenderer, OutputMode, RenderSettings,
    SwarmBackground, View, ViewMut,
};
use vfx_core::cpu::{FrameSource, Image};

const W: i32 = 320;
const H: i32 = 180;

type Pixels = Vec<Argb<u8>>;

struct Frames<'a>(&'a [Pixels]);

impl FrameSource for Frames<'_> {
    fn with_frame(&mut self, index: usize, f: &mut dyn FnMut(Option<Image<'_>>)) {
        let frame = self.0.get(index);
        f(frame.map(|p| Image::U8(View::from_pixels(p, W, H))));
    }
}

/// Two bright squares crossing a grey gradient. No pixel has the colour of a box or a label.
fn clip() -> Vec<Pixels> {
    let pixel = |f: i32, i: i32| {
        let (x, y) = (i % W, i / W);
        let near = |x0: i32, y0: i32| (x0..x0 + 34).contains(&x) && (y0..y0 + 40).contains(&y);
        let inside = near(10 + f * 9, 50) || near(250 - f * 7, 110);
        let level = if inside { 230 } else { 40 + (x % 50) as u8 };
        Argb {
            alpha: 255,
            red: level,
            green: level,
            blue: level,
        }
    };
    (0..20)
        .map(|f| (0..W * H).map(|i| pixel(f, i)).collect())
        .collect()
}

/// The last frame of `clip`, after `renderer` rendered every frame in order.
fn last_frame(clip: &[Pixels], s: &RenderSettings) -> Pixels {
    segcam_motion::gpu::status().expect("a GPU adapter");
    let mut renderer = IncrementalRenderer::default();
    let needed = segcam_motion::previous_frames_needed(s) as usize;
    let mut out = vec![Argb::default(); (W * H) as usize];
    for n in 0..clip.len() {
        let frames = &clip[n.saturating_sub(needed)..=n];
        let view = &mut ViewMut::from_pixels(&mut out, W, H);
        renderer
            .render_frame(s, &mut Frames(frames), frames.len(), n as i64, view)
            .expect("a render");
    }
    out
}

/// Checks that Swarm with the overlay is Overlay's picture where that has a mark and Swarm's
/// everywhere else.
fn assert_marks_over_swarm(s: RenderSettings) {
    let swarm = RenderSettings {
        mode: OutputMode::Swarm,
        background_frames: 4,
        trail_frames: 8,
        ..s
    };
    let overlay = RenderSettings {
        mode: OutputMode::Overlay,
        ..swarm
    };
    let unmarked = RenderSettings {
        boxes: false,
        labels: false,
        ..overlay
    };
    let marked = RenderSettings {
        swarm_overlay: true,
        ..swarm
    };
    let clip = clip();
    let [windows, boxes, frame, got] =
        [swarm, overlay, unmarked, marked].map(|s| last_frame(&clip, &s));
    let want: Pixels = (windows.iter().zip(&boxes).zip(&frame))
        .map(|((window, mark), plain)| if mark == plain { *window } else { *mark })
        .collect();
    assert!(boxes != frame, "Overlay drew no marks");
    assert!(windows != frame, "Swarm drew no windows");
    assert!(got == want, "the marks or the swarm under them differ");
}

#[test]
fn transparent_swarm_gets_marks() {
    assert_marks_over_swarm(RenderSettings::default());
}

#[test]
fn mirrored_source_swarm_gets_marks() {
    assert_marks_over_swarm(RenderSettings {
        swarm_background: SwarmBackground::Source,
        mirror: true,
        straight_alpha: true,
        ..RenderSettings::default()
    });
}

#[test]
fn threshold_swarm_gets_marks() {
    assert_marks_over_swarm(RenderSettings {
        detection_mode: DetectionMode::Threshold,
        swarm_background: SwarmBackground::Black,
        ..RenderSettings::default()
    });
}

/// The clip's last frame falls between analyses, so the marks are the analysis before it.
#[test]
fn frame_between_analyses_gets_marks() {
    assert_marks_over_swarm(RenderSettings {
        analysis_step: AnalysisStep::for_frame_rate(Some(120.0)),
        ..RenderSettings::default()
    });
}

/// With Boxes and Labels off, the overlay has nothing to draw.
#[test]
fn hidden_marks_leave_swarm() {
    let hidden = RenderSettings {
        mode: OutputMode::Swarm,
        background_frames: 4,
        boxes: false,
        labels: false,
        ..RenderSettings::default()
    };
    let marked = RenderSettings {
        swarm_overlay: true,
        ..hidden
    };
    let clip = clip();
    assert!(last_frame(&clip, &hidden) == last_frame(&clip, &marked));
}
