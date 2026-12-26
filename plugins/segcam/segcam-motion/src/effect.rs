//! segcam Motion as a vfx-core [`CpuEffect`]: its controls, and a render at whatever depth
//! the host works in. Hosts fetch (or keep) the frames before the current one that
//! [`CpuEffect::frames_before`] asks for.

use vfx_core::cpu::{Argb, FrameSource, Image, ImageMut, View, ViewMut};
use vfx_core::{
    Context, CpuEffect, FrameIn, FrameOut, ParamSpec, ParamValues, RenderError, Report, Unit,
};

use crate::incremental::KeptSettings;
use crate::{
    AnalysisStep, Color, DetectionMode, FaceParts, IncrementalRenderer, MotionSettings, OutputMode,
    RenderSettings, SwarmBackground, ThresholdSettings,
};

/// Detect starts as segcam 1.1 does, on faces. The web preview opens on a test pattern, where
/// faces alone would show nothing at all.
const DETECT_DEFAULT: i32 = if cfg!(target_arch = "wasm32") { 0 } else { 2 };

/// The output starts as Swarm, the look segcam 1.1 has (index 3 of [`OutputMode::NAMES`]).
const OUTPUT_DEFAULT: i32 = 3;

/// The controls, with segcam's units (percentages are 0-100), ranges and defaults: those of
/// [`RenderSettings::default`], but Output starts as Swarm, and Detect and the face parts start
/// as segcam 1.1 does.
pub const PARAMS: &[ParamSpec] = &[
    ParamSpec::choice("output", &OutputMode::NAMES, OUTPUT_DEFAULT).label("Output"),
    ParamSpec::choice(
        "detect",
        &["Motion", "Threshold", "Faces only"],
        DETECT_DEFAULT,
    )
    .label("Detect"),
    ParamSpec::float("sensitivity", 0.0, 100.0, 86.4)
        .label("Sensitivity")
        .group("Motion")
        .unit(Unit::Percent),
    ParamSpec::float("adaptation", 0.1, 50.0, 6.0)
        .label("Adaptation")
        .group("Motion")
        .unit(Unit::Percent)
        .slider(0.1, 25.0),
    ParamSpec::int("background", 1, 120, 64)
        .label("Background")
        .group("Motion")
        .slider(1.0, 120.0),
    ParamSpec::float("min_size", 0.0, 25.0, 0.25)
        .label("Minimum size")
        .group("Motion")
        .unit(Unit::Percent)
        .slider(0.0, 5.0),
    ParamSpec::int("max_segments", 1, 256, 16)
        .label("Max segments")
        .group("Motion")
        .slider(1.0, 64.0),
    ParamSpec::int("grid", 32, 1024, 192)
        .label("Grid width")
        .group("Motion")
        .slider(64.0, 384.0),
    ParamSpec::toggle("mirror", false).label("Mirror"),
    ParamSpec::int("level", 0, 255, 170)
        .label("Level")
        .group("Threshold"),
    ParamSpec::toggle("auto_level", false)
        .label("Auto level")
        .group("Threshold"),
    ParamSpec::toggle("invert", false)
        .label("Invert")
        .group("Threshold"),
    ParamSpec::toggle("face", false)
        .label("Face")
        .group("Faces"),
    ParamSpec::toggle("eyes", true).label("Eyes").group("Faces"),
    ParamSpec::toggle("mouth", true)
        .label("Mouth")
        .group("Faces"),
    ParamSpec::toggle("body", false)
        .label("Body")
        .group("Faces"),
    ParamSpec::toggle("boxes", true)
        .label("Boxes")
        .group("Overlay"),
    ParamSpec::toggle("labels", true)
        .label("Labels")
        .group("Overlay"),
    ParamSpec::color("box_color", [0.25, 1.0, 0.4, 1.0])
        .label("Box color")
        .group("Overlay"),
    ParamSpec::int("trail", 1, 120, 60)
        .label("Trail frames")
        .group("Swarm")
        .slider(1.0, 60.0),
    ParamSpec::int("max_tiles", 1, 1000, 100)
        .label("Swarm max tiles")
        .group("Swarm")
        .slider(1.0, 300.0),
    ParamSpec::choice("swarm_background", &["Transparent", "Source", "Black"], 0)
        .label("Swarm backdrop")
        .group("Swarm"),
    ParamSpec::toggle("live_windows", false)
        .label("Live windows")
        .group("Swarm"),
    ParamSpec::toggle("swarm_overlay", false)
        .label("Swarm overlay")
        .group("Swarm"),
];

/// One frame's settings, analysing every frame. `premultiplied` says how the host's frames
/// store colour.
pub fn settings_from_params(p: &ParamValues, premultiplied: bool) -> RenderSettings {
    let [r, g, b, _] = p.color("box_color");
    RenderSettings {
        mode: OutputMode::from_choice(p.int("output")).unwrap_or(OutputMode::Overlay),
        detection_mode: match p.int("detect") {
            1 => DetectionMode::Threshold,
            2 => DetectionMode::FacesOnly,
            _ => DetectionMode::Motion,
        },
        faces: FaceParts {
            face: p.bool("face"),
            eyes: p.bool("eyes"),
            mouth: p.bool("mouth"),
            body: p.bool("body"),
        },
        threshold: ThresholdSettings {
            level: p.int("level"),
            auto: p.bool("auto_level"),
            invert: p.bool("invert"),
        },
        motion: MotionSettings {
            sensitivity: f64::from(p.float("sensitivity")) / 100.0,
            adaptation: p.float("adaptation") / 100.0,
            min_area_fraction: f64::from(p.float("min_size")) / 100.0,
            max_segments: p.int("max_segments"),
        },
        background_frames: p.int("background"),
        grid_width: p.int("grid"),
        mirror: p.bool("mirror"),
        boxes: p.bool("boxes"),
        labels: p.bool("labels"),
        straight_alpha: !premultiplied,
        hidden_color: false,
        box_color: Color { r, g, b },
        trail_frames: p.int("trail"),
        max_tiles: p.int("max_tiles"),
        swarm_background: match p.int("swarm_background") {
            1 => SwarmBackground::Source,
            2 => SwarmBackground::Black,
            _ => SwarmBackground::Transparent,
        },
        live_windows: p.bool("live_windows"),
        swarm_overlay: p.bool("swarm_overlay"),
        analysis_step: AnalysisStep::EVERY_FRAME,
    }
}

/// segcam Motion. Caches per-frame analysis (see [`IncrementalRenderer`]), so a kept instance
/// recomputes only what changed.
pub struct SegcamMotion {
    /// The renderer. The slot's loss thread reaches it to drop its drawer.
    renderer: crate::gpu::ContextUser,
    /// Holds what a render into a texture draws in RAM. It's uploaded to the texture
    /// unless the swarm drew into the texture itself.
    canvas: Vec<Argb<u8>>,
    drew_into_texture: bool,
}

/// Sets aside face models with DirectML on the host's shared device, for the last
/// instance to go: nothing else would release them before a loss.
fn release_shared_faces() {
    if let Some(gpu) = vfx_core::Gpu::shared() {
        crate::faces::set_aside_on_d3d12_adapter(&gpu.device.adapter_info());
    }
}

impl Default for SegcamMotion {
    /// Draws on the process's GPU device, and fails a render while there is none.
    fn default() -> Self {
        let renderer = IncrementalRenderer::default();
        let release = IncrementalRenderer::release_device;
        Self {
            renderer: (crate::gpu::SLOT_CONTEXT).user_with(renderer, release, release_shared_faces),
            canvas: Vec::new(),
            drew_into_texture: false,
        }
    }
}

impl SegcamMotion {
    /// Whether the swarm drew the last render straight into its texture
    /// output, without uploading from RAM. The integration tests use it.
    #[doc(hidden)]
    pub fn drew_into_texture(&self) -> bool {
        self.drew_into_texture
    }

    /// How the live renders from a frame texture waited for their own frame's grid. The
    /// integration tests use it.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn grid_waits(&self) -> crate::grid_wait::WaitCounts {
        self.renderer.lock().grid_waits()
    }

    /// Whether faces from an earlier detection are held for the next live renders. The
    /// integration tests use it.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn holds_faces(&self) -> bool {
        self.renderer.lock().holds_faces()
    }
}

impl CpuEffect for SegcamMotion {
    fn params(&self) -> &[ParamSpec] {
        PARAMS
    }

    fn keeps_state(&self) -> bool {
        true
    }

    fn state_key(&self, params: &ParamValues) -> String {
        let kept = KeptSettings::new(&settings_from_params(params, false));
        format!("{kept:?}")
    }

    fn clear_history(&mut self) -> bool {
        self.renderer.lock().clear_history();
        true
    }

    fn frames_before(&self, params: &ParamValues, frame_rate: Option<f64>) -> usize {
        let s = RenderSettings {
            analysis_step: AnalysisStep::for_frame_rate(frame_rate),
            ..settings_from_params(params, false)
        };
        crate::previous_frames_needed(&s) as usize
    }

    /// Returns 0: cached grids, segments and tiles replace held frames.
    fn frames_held(&self, _params: &ParamValues, _frame_rate: Option<f64>) -> usize {
        0
    }

    fn values_known(&self, params: &ParamValues) {
        if settings_from_params(params, false).faces.any() {
            crate::faces::start();
        }
    }

    fn prepare(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        crate::gpu::prepare();
    }

    fn render(
        &mut self,
        frames: &mut dyn FrameSource,
        count: usize,
        input: FrameIn<'_>,
        out: FrameOut<'_>,
        params: &ParamValues,
        ctx: &Context,
    ) -> Result<(), RenderError> {
        // Only a draw into a texture output reads a texture input.
        let input = match input {
            FrameIn::Texture(texture) => Some(texture),
            FrameIn::Pixels => None,
        };
        let s = RenderSettings {
            analysis_step: AnalysisStep::for_frame_rate(ctx.frame_rate),
            hidden_color: ctx.hidden_color,
            ..settings_from_params(params, ctx.premultiplied)
        };
        #[cfg(target_arch = "wasm32")]
        crate::web_faces::note_wanted(s.faces);
        let mut renderer = self.renderer.lock();
        let (renderer, n) = (&mut *renderer, ctx.frame);
        self.drew_into_texture = false;
        match out {
            FrameOut::Pixels(ImageMut::U8(mut out)) => {
                renderer.render_frame(&s, frames, count, n, &mut out)?
            }
            FrameOut::Pixels(ImageMut::U16(mut out)) => {
                renderer.render_frame(&s, frames, count, n, &mut out)?
            }
            FrameOut::Pixels(ImageMut::F32(mut out)) => {
                renderer.render_frame(&s, frames, count, n, &mut out)?
            }
            FrameOut::Texture(texture) => {
                let (w, h) = (texture.frame.width as i32, texture.frame.height as i32);
                self.canvas.resize(w as usize * h as usize, Argb::default());
                renderer.offer_texture(texture);
                let mut canvas = ViewMut::from_pixels(&mut self.canvas, w, h);
                let drawn = renderer.render(&s, input, frames, count, n, &mut canvas);
                self.drew_into_texture = renderer.took_texture();
                drawn?;
                if !self.drew_into_texture {
                    #[cfg(not(target_arch = "wasm32"))]
                    let _software = crate::gpu::software_upload_lock(&texture.gpu.device)?;
                    texture.write(Image::U8(View::from_pixels(&self.canvas, w, h)))?;
                }
            }
        }
        Ok(())
    }

    fn report(&self) -> Report {
        let mut report = self.renderer.lock().report();
        report.atlas_hint = Some("Lowering Trail frames or Swarm max tiles helps.");
        report
    }

    fn device_lost(&mut self) {
        self.renderer.lock().device_lost();
        // Face models on DirectML hold the adapter's D3D12 device apart from the
        // slot. The host still shares the lost device here.
        if let Some(gpu) = vfx_core::Gpu::shared() {
            crate::faces::release_on_d3d12_adapter(&gpu.device.adapter_info());
        }
        crate::gpu::SLOT_CONTEXT.release_host_shared();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vfx_core::cpu::{Argb, History, ViewMut};
    use vfx_core::{ParamKind, ParamValue};

    #[test]
    fn atlas_hint_uses_labels() {
        let hint = SegcamMotion::default().report().atlas_hint.unwrap();
        for name in ["trail", "max_tiles"] {
            let label = PARAMS.iter().find(|p| p.name == name).unwrap().label;
            assert!(hint.contains(label), "{label}");
        }
    }

    #[test]
    fn default_params_match_segcam_1_1() {
        let mut s = settings_from_params(&ParamValues::new(PARAMS), false);
        let expected = RenderSettings {
            mode: OutputMode::Swarm,
            detection_mode: DetectionMode::FacesOnly,
            faces: FaceParts {
                eyes: true,
                mouth: true,
                ..FaceParts::default()
            },
            straight_alpha: true,
            ..RenderSettings::default()
        };
        // Parameters are f32, so 86.4% arrives as 0.86400002: the same threshold.
        assert_eq!(s.motion.threshold(), expected.motion.threshold());
        s.motion.sensitivity = expected.motion.sensitivity;
        assert_eq!(s, expected);
    }

    /// A parameter that detection doesn't use lands in this list, so a new one fails here
    /// until it is added to the list or to [`KeptSettings`].
    #[test]
    fn state_key_ignores_look_params() {
        let effect = SegcamMotion::default();
        let defaults = ParamValues::new(PARAMS);
        let ignored = PARAMS.iter().filter(|p| {
            let mut changed = defaults.clone();
            changed.set(p.name, other_value(p)).unwrap();
            effect.state_key(&changed) == effect.state_key(&defaults)
        });
        assert_eq!(
            ignored.map(|p| p.name).collect::<Vec<_>>(),
            [
                "output",
                "boxes",
                "labels",
                "box_color",
                "trail",
                "max_tiles",
                "swarm_background",
                "live_windows",
                "swarm_overlay",
            ]
        );
    }

    /// A value of `param` that isn't its default.
    fn other_value(param: &ParamSpec) -> ParamValue {
        match param.kind {
            ParamKind::Float { min, max, default } => {
                ParamValue::Float(if default == min { max } else { min })
            }
            ParamKind::Int {
                min, max, default, ..
            } => ParamValue::Int(if default == min { max } else { min }),
            ParamKind::Bool { default } => ParamValue::Bool(!default),
            ParamKind::Color { default } => ParamValue::Color(default.map(|v| 1.0 - v)),
            ParamKind::Point { default } => ParamValue::Point(default.map(|v| 1.0 - v)),
        }
    }

    #[test]
    fn labels_fit_ffgl() {
        for p in PARAMS {
            assert!(p.display_label().len() < 16, "{}", p.display_label());
        }
    }

    #[test]
    fn shipped_names_are_frozen() {
        let shipped = [
            ("output", "choice 4"),
            ("detect", "choice 3"),
            ("sensitivity", "float"),
            ("adaptation", "float"),
            ("background", "int"),
            ("min_size", "float"),
            ("max_segments", "int"),
            ("grid", "int"),
            ("mirror", "bool"),
            ("level", "int"),
            ("auto_level", "bool"),
            ("invert", "bool"),
            ("face", "bool"),
            ("eyes", "bool"),
            ("mouth", "bool"),
            ("body", "bool"),
            ("boxes", "bool"),
            ("labels", "bool"),
            ("box_color", "color"),
            ("trail", "int"),
            ("max_tiles", "int"),
            ("swarm_background", "choice 3"),
            ("live_windows", "bool"),
            ("swarm_overlay", "bool"),
        ];
        let current: Vec<(&str, String)> = PARAMS
            .iter()
            .map(|p| {
                let kind = match p.kind {
                    ParamKind::Float { .. } => "float".to_string(),
                    ParamKind::Int { options: [], .. } => "int".to_string(),
                    ParamKind::Int { options, .. } => format!("choice {}", options.len()),
                    ParamKind::Bool { .. } => "bool".to_string(),
                    ParamKind::Color { .. } => "color".to_string(),
                    _ => "other".to_string(),
                };
                (p.name, kind)
            })
            .collect();
        let expected: Vec<(&str, String)> =
            shipped.iter().map(|(n, k)| (*n, k.to_string())).collect();
        assert_eq!(
            current, expected,
            "a shipped parameter name or kind may not change: hosts save projects by it. \
             Change the label instead. New parameters go at the end, with this list updated."
        );
    }

    /// A clip loop or new source: the history starts over and the same numbers hold other pixels.
    #[test]
    fn history_restart_after_clear_matches_fresh_effect() {
        let (w, h) = (160, 90);
        let frame_with_square = |frame: &mut [Argb<u8>], x0: i32| {
            for (i, p) in frame.iter_mut().enumerate() {
                let (x, y) = (i as i32 % w, i as i32 / w);
                let v = if (x0..x0 + 24).contains(&x) && (20..44).contains(&y) {
                    250
                } else {
                    80
                };
                *p = Argb {
                    alpha: 255,
                    red: v,
                    green: v,
                    blue: v,
                };
            }
        };
        let mut params = ParamValues::new(PARAMS);
        for (name, value) in [
            ("output", vfx_core::ParamValue::Int(3)),
            ("detect", vfx_core::ParamValue::Int(0)),
            ("eyes", vfx_core::ParamValue::Bool(false)),
            ("mouth", vfx_core::ParamValue::Bool(false)),
        ] {
            params.set(name, value).expect("a segcam parameter");
        }
        let play = |effect: &mut SegcamMotion, history: &mut History<u8>, xs: &[i32]| {
            let mut out = vec![Argb::<u8>::default(); (w * h) as usize];
            for &x in xs {
                let before = effect.frames_before(&params, None);
                let frame = history.push_slot(before, effect.frames_held(&params, None));
                frame_with_square(frame, x);
                let ctx = Context {
                    frame: history.frame_number(),
                    ..Context::at(0.0)
                };
                let count = history.len();
                let view = ViewMut::from_pixels(&mut out, w, h);
                effect
                    .render(
                        history,
                        count,
                        FrameIn::Pixels,
                        FrameOut::Pixels(ImageMut::U8(view)),
                        &params,
                        &ctx,
                    )
                    .unwrap();
            }
            out
        };
        let other_clip: Vec<i32> = (0..8).map(|f| 120 - f * 12).collect();
        // A live render shows the input until the device is there.
        crate::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
        let mut kept = SegcamMotion::default();
        let mut history = History::<u8>::default();
        history.resize(w, h);
        play(&mut kept, &mut history, &[10, 22, 34, 46, 58, 70, 82, 94]);
        history.clear();
        assert!(kept.clear_history());
        let got = play(&mut kept, &mut history, &other_clip);

        let mut fresh = SegcamMotion::default();
        let mut history = History::<u8>::default();
        history.resize(w, h);
        let want = play(&mut fresh, &mut history, &other_clip);
        assert!(got == want, "a kept effect kept something across the clear");
        assert!(want.iter().any(|p| p.alpha == 255), "no windows drawn");
    }

    /// Driven the way a streaming host drives it: one frame at a time, kept in a history.
    #[test]
    fn history_driven_matte_keeps_moving_square() {
        let (w, h) = (160, 90);
        let grey = |v: u8| Argb {
            alpha: 255,
            red: v,
            green: v,
            blue: v,
        };
        crate::gpu::status().expect("an adapter: CI has lavapipe, WARP or Metal");
        let mut effect = SegcamMotion::default();
        let mut params = ParamValues::new(PARAMS);
        for (name, value) in [
            ("output", vfx_core::ParamValue::Int(1)),
            ("detect", vfx_core::ParamValue::Int(0)),
            ("eyes", vfx_core::ParamValue::Bool(false)),
            ("mouth", vfx_core::ParamValue::Bool(false)),
        ] {
            params.set(name, value).expect("a segcam parameter");
        }
        let mut history = History::<u8>::default();
        history.resize(w, h);
        let mut out = vec![Argb::<u8>::default(); (w * h) as usize];
        for f in 0..8 {
            let before = effect.frames_before(&params, None);
            let frame = history.push_slot(before, effect.frames_held(&params, None));
            frame.fill(grey(80));
            for y in 20..44 {
                for x in 10 + f * 12..34 + f * 12 {
                    frame[(y * w + x) as usize] = grey(250);
                }
            }
            let ctx = Context {
                frame: history.frame_number(),
                ..Context::at(f64::from(f) / 30.0)
            };
            let count = history.len();
            let view = ViewMut::from_pixels(&mut out, w, h);
            effect
                .render(
                    &mut history,
                    count,
                    FrameIn::Pixels,
                    FrameOut::Pixels(ImageMut::U8(view)),
                    &params,
                    &ctx,
                )
                .unwrap();
        }
        let at = |x: i32, y: i32| out[(y * w + x) as usize].alpha;
        assert_eq!(at(2, 2), 0, "still background is cut out");
        assert_eq!(at(10 + 7 * 12 + 12, 32), 255, "the square is kept");
    }
}
