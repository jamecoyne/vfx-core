//! The control panel: the input, which effect is shown, and that effect's parameters,
//! drawn from its own parameter list. Only one effect runs at a time.

use std::time::Duration;

use egui::{Color32, RichText, Ui};
use vfx_core::{ParamKind, ParamSpec, ParamValue, ParamValues};

use crate::catalog;
use crate::effects::PATTERNS;
use crate::modulation::{self, Expressions, Target, VariableValues};

#[derive(Clone)]
pub struct Controls {
    pub pattern: usize,
    pub animate: bool,
    /// The effect shown, an index into the catalog.
    pub effect: usize,
    /// Each effect's second layer, for effects that read one: a pattern, or `None` for no
    /// layer (as a host's layer menu starts).
    pub layers: Vec<Option<usize>>,
    /// Every effect's parameters and values, kept while another effect is shown.
    pub params: Vec<ParamValues>,
    specs: Vec<Vec<ParamSpec>>,
}

impl Default for Controls {
    fn default() -> Self {
        let specs: Vec<Vec<ParamSpec>> = catalog::entries()
            .iter()
            .map(|e| (e.make)().params().to_vec())
            .collect();
        Self {
            pattern: 0,
            animate: true,
            effect: 0,
            layers: catalog::entries()
                .iter()
                .map(|e| e.layer_by_default.then_some(1))
                .collect(),
            params: specs.iter().map(|s| ParamValues::new(s)).collect(),
            specs,
        }
    }
}

impl Controls {
    /// Sets every effect's `mirror` toggle for a new source: on for a camera, which otherwise
    /// reads backwards, and off for a file, as segcam 1.1 does. Every effect and not just the
    /// shown one, so picking the effect after the camera gives the same result. The panel can
    /// change it afterwards.
    pub fn mirror_for_source(&mut self, camera: bool) {
        for params in &mut self.params {
            // Most effects have no such parameter.
            let _ = params.set("mirror", ParamValue::Bool(camera));
        }
    }

    /// Flips the shown effect's toggle called `name`, if it has one.
    pub fn flip_toggle(&mut self, name: &str) {
        let values = &mut self.params[self.effect];
        if let Some(ParamValue::Bool(on)) = values.get(name) {
            let _ = values.set(name, ParamValue::Bool(!on));
        }
    }

    /// Moves the shown effect's primary control by `steps` of 2% of its range: for segcam the
    /// level while it detects by threshold, otherwise its sensitivity. Those are segcam's
    /// parameter names, frozen once shipped; an effect without them is left alone.
    pub fn step_primary(&mut self, steps: f32) {
        let values = &self.params[self.effect];
        let name = match values.get("detect") {
            Some(ParamValue::Int(1)) => "level",
            _ => "sensitivity",
        };
        let Some(spec) = self.specs[self.effect].iter().find(|s| s.name == name) else {
            return;
        };
        let value = match (spec.kind, values.get(name)) {
            (ParamKind::Float { min, max, .. }, Some(ParamValue::Float(v))) => {
                ParamValue::Float(v + steps * 0.02 * (max - min))
            }
            (ParamKind::Int { min, max, .. }, Some(ParamValue::Int(v))) => {
                let step = (0.02 * (max - min) as f32).ceil().max(1.0);
                ParamValue::Int(v + (steps * step) as i32)
            }
            _ => return,
        };
        let _ = self.params[self.effect].set(name, value);
    }

    /// The shown effect's values.
    pub fn values(&self) -> &ParamValues {
        &self.params[self.effect]
    }

    /// The shown effect's parameter list.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn specs(&self) -> &[ParamSpec] {
        &self.specs[self.effect]
    }

    /// The pattern the shown effect's second layer shows, if it has one.
    pub fn layer(&self) -> Option<usize> {
        self.layers[self.effect]
    }

    /// The shown effect's first point parameter, which a click on the image sets.
    pub fn point_param(&self) -> Option<&'static str> {
        self.specs[self.effect]
            .iter()
            .find(|s| matches!(s.kind, ParamKind::Point { .. }))
            .map(|s| s.name)
    }

    /// Sets the shown effect's point parameter to `p` (normalised, top-left origin).
    pub fn place_point(&mut self, p: [f32; 2]) {
        if let Some(name) = self.point_param() {
            let _ = self.params[self.effect].set(name, ParamValue::Point(p));
        }
    }
}

/// What the panel reports back to the app.
#[derive(Default)]
pub struct Actions {
    /// Clear was pressed: the shown effect forgets earlier frames.
    pub clear_history: bool,
    pub use_pattern: bool,
    /// Open a file picker for a layer's video or image.
    #[cfg(not(target_arch = "wasm32"))]
    pub import_layer: bool,
    /// Feed the layer from this index of `PanelStatus::cameras`.
    #[cfg(not(target_arch = "wasm32"))]
    pub start_layer_camera: Option<usize>,
    /// Go back to a test pattern (or none) for the layer.
    pub clear_layer: bool,
    /// The video's sound was switched on or off.
    pub sound: Option<bool>,
    /// Record was pressed: starts recording, or stops and saves.
    pub toggle_record: bool,
    /// Open a file picker for a video or image.
    pub import: bool,
    /// Start the camera at this index of `PanelStatus::cameras`.
    pub start_camera: Option<usize>,
    /// Read the sender at this index of `PanelStatus::senders`.
    #[cfg(gpu_input)]
    pub start_sender: Option<usize>,
    #[cfg(not(target_arch = "wasm32"))]
    pub refresh_cameras: bool,
    /// Face tracking was switched on or off.
    #[cfg(not(target_arch = "wasm32"))]
    pub face_tracking: Option<bool>,
    pub toggle_play: bool,
    /// The position slider is being dragged here (seconds).
    pub scrub: Option<f64>,
    /// The position slider was let go (or clicked) here.
    pub scrub_done: Option<f64>,
}

/// A video file's transport, for the play button and position slider.
pub struct Playback {
    pub position: f64,
    pub duration: f64,
    pub playing: bool,
}

/// Status shown at the top of the panel.
pub struct PanelStatus<'a> {
    pub source_name: Option<&'a str>,
    pub message: Option<&'a str>,
    /// The source is a video file, so the Play sound box applies.
    pub video: bool,
    pub sound_on: bool,
    /// How long Record has been on, while it is.
    pub recording: Option<Duration>,
    /// How the last recording ended: saved, discarded or failed.
    pub record_result: Option<&'a str>,
    pub cameras: &'a [String],
    /// The Spout senders or Syphon servers running.
    #[cfg(gpu_input)]
    pub senders: &'a [String],
    #[cfg(not(target_arch = "wasm32"))]
    pub face_tracking: bool,
    /// Set for video files.
    pub playback: Option<Playback>,
    /// How many extra layers the shown effect reads.
    pub layers: usize,
    /// The fed layer's name, when a video, webcam or image is its source.
    pub layer_name: Option<&'a str>,
}

/// Seconds as m:ss.s.
fn format_clock(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    format!("{}:{:04.1}", (seconds / 60.0) as u32, seconds % 60.0)
}

/// Play/pause and a position slider that seeks as it's dragged.
fn transport(ui: &mut Ui, playback: &Playback, actions: &mut Actions) {
    ui.horizontal(|ui| {
        let label = if playback.playing { "Pause" } else { "Play" };
        if ui.button(label).on_hover_text("Space").clicked() {
            actions.toggle_play = true;
        }
        ui.label(
            RichText::new(format!(
                "{} / {}",
                format_clock(playback.position),
                format_clock(playback.duration)
            ))
            .monospace(),
        );
    });
    let mut position = playback.position;
    ui.spacing_mut().slider_width = ui.available_width();
    let response = ui.add(
        egui::Slider::new(&mut position, 0.0..=playback.duration.max(0.001)).show_value(false),
    );
    if response.drag_stopped() || (response.changed() && !response.dragged()) {
        actions.scrub_done = Some(position);
    } else if response.changed() {
        actions.scrub = Some(position);
    }
}

/// A boxed section across the sidebar's width, with a heading that opens and closes it.
fn section(ui: &mut Ui, title: &str, default_open: bool, body: impl FnOnce(&mut Ui)) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        // No vertical line down the open section's left edge.
        ui.visuals_mut().indent_has_left_vline = false;
        egui::CollapsingHeader::new(RichText::new(title).strong())
            .default_open(default_open)
            .show(ui, body);
    });
    ui.add_space(4.0);
}

fn choice_menu(ui: &mut Ui, id: &str, value: &mut usize, options: &[&str]) -> bool {
    let before = *value;
    egui::ComboBox::from_id_salt(id)
        .width(ui.available_width())
        .selected_text(options[*value])
        .show_ui(ui, |ui| {
            for (i, option) in options.iter().enumerate() {
                ui.selectable_value(value, i, *option);
            }
        });
    *value != before
}

/// A slider across the whole row, with room left at its end for the value.
fn full_slider(ui: &mut Ui, slider: egui::Slider) -> egui::Response {
    ui.scope(|ui| {
        ui.spacing_mut().slider_width = (ui.available_width() - 64.0).max(60.0);
        ui.add(slider)
    })
    .inner
}

/// One parameter's control, with expression boxes under the ones expressions can drive.
fn param(
    ui: &mut Ui,
    spec: &ParamSpec,
    values: &mut ParamValues,
    exprs: &mut Expressions,
    effect: usize,
) {
    let label = spec.display_label();
    let Some(value) = values.get(spec.name) else {
        return;
    };
    let mut set = |v| {
        let _ = values.set(spec.name, v);
    };
    match (spec.kind, value) {
        (ParamKind::Float { min, max, .. }, ParamValue::Float(mut v)) => {
            let target = Target::new(effect, spec.name);
            modulation::param_header(ui, exprs, target, &label);
            if exprs.is_on(target) {
                modulation::expression_field(ui, exprs, target);
            } else if full_slider(ui, egui::Slider::new(&mut v, min..=max).fixed_decimals(2))
                .changed()
            {
                set(ParamValue::Float(v));
            }
        }
        (ParamKind::Int { options, .. }, ParamValue::Int(v)) if !options.is_empty() => {
            let target = Target::new(effect, spec.name);
            modulation::param_header(ui, exprs, target, &label);
            if exprs.is_on(target) {
                modulation::expression_field(ui, exprs, target);
            } else {
                let mut i = v.clamp(0, options.len() as i32 - 1) as usize;
                if choice_menu(ui, spec.name, &mut i, options) {
                    set(ParamValue::Int(i as i32));
                }
            }
        }
        (ParamKind::Int { min, max, .. }, ParamValue::Int(mut v)) => {
            let target = Target::new(effect, spec.name);
            modulation::param_header(ui, exprs, target, &label);
            if exprs.is_on(target) {
                modulation::expression_field(ui, exprs, target);
            } else if full_slider(ui, egui::Slider::new(&mut v, min..=max)).changed() {
                set(ParamValue::Int(v));
            }
        }
        (ParamKind::Bool { .. }, ParamValue::Bool(mut v)) => {
            if ui.checkbox(&mut v, label).changed() {
                set(ParamValue::Bool(v));
            }
        }
        (ParamKind::Color { .. }, ParamValue::Color(mut c)) => {
            ui.label(label);
            if ui.color_edit_button_rgba_unmultiplied(&mut c).changed() {
                set(ParamValue::Color(c));
            }
        }
        (ParamKind::Point { .. }, ParamValue::Point(mut p)) => {
            for (axis, name) in ["x", "y"].into_iter().enumerate() {
                let target = Target::axis(effect, spec.name, axis);
                modulation::param_header(ui, exprs, target, &format!("{label} {name}"));
                if exprs.is_on(target) {
                    modulation::expression_field(ui, exprs, target);
                } else if full_slider(
                    ui,
                    egui::Slider::new(&mut p[axis], 0.0..=1.0).fixed_decimals(2),
                )
                .changed()
                {
                    set(ParamValue::Point(p));
                }
            }
            ui.label(RichText::new("Or click the image to place it.").weak());
        }
        _ => {}
    }
}

/// A refresh button drawn as a circular arrow, since the UI font has no such glyph.
#[cfg(not(target_arch = "wasm32"))]
fn refresh_button(ui: &mut Ui) -> egui::Response {
    let side = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::click());
    let visuals = ui.style().interact(&response);
    if response.hovered() {
        ui.painter()
            .rect_filled(rect, visuals.corner_radius, visuals.weak_bg_fill);
    }

    // An arc of about 300 degrees, with an arrowhead at its end.
    let stroke = visuals.fg_stroke;
    let centre = rect.center();
    let r = side * 0.3;
    let angle = |t: f32| (-60.0 + 300.0 * t).to_radians();
    let point = |t: f32| centre + r * egui::vec2(angle(t).cos(), angle(t).sin());
    let arc: Vec<egui::Pos2> = (0..=24).map(|i| point(i as f32 / 24.0)).collect();
    let end = point(1.0);
    // The arc's direction at its end, and the perpendicular to it.
    let a = angle(1.0);
    let forward = egui::vec2(-a.sin(), a.cos());
    let side_dir = egui::vec2(a.cos(), a.sin());
    let head = [
        end + forward * r * 0.6,
        end + side_dir * r * 0.5 - forward * r * 0.3,
        end - side_dir * r * 0.5 - forward * r * 0.3,
    ];
    let painter = ui.painter();
    painter.add(egui::Shape::line(arc, stroke));
    painter.add(egui::Shape::convex_polygon(
        head.to_vec(),
        stroke.color,
        egui::Stroke::NONE,
    ));
    response
}

/// The input box: one menu of test patterns, a video or image, and webcams, then the
/// controls for whichever is running.
fn input_box(ui: &mut Ui, c: &mut Controls, status: &PanelStatus, actions: &mut Actions) {
    ui.horizontal(|ui| {
        let shown = match status.source_name {
            Some(name) => name.to_string(),
            None => PATTERNS[c.pattern].to_string(),
        };
        egui::ComboBox::from_id_salt("input")
            // Leaves room for the refresh button beside it.
            .width(ui.available_width() - 32.0)
            // A long file name would otherwise widen the panel past the window.
            .truncate()
            .selected_text(shown)
            .show_ui(ui, |ui| {
                if let Some(i) =
                    pattern_items(ui, |i| status.source_name.is_none() && c.pattern == i)
                {
                    c.pattern = i;
                    if status.source_name.is_some() {
                        actions.use_pattern = true;
                    }
                }
                source_items(ui, status, &mut actions.import, &mut actions.start_camera);
                #[cfg(gpu_input)]
                sender_items(ui, status, &mut actions.start_sender);
            });
        #[cfg(not(target_arch = "wasm32"))]
        {
            if refresh_button(ui)
                .on_hover_text("Refresh input options")
                .clicked()
            {
                actions.refresh_cameras = true;
            }
        }
    });

    if status.source_name.is_some() {
        if let Some(playback) = &status.playback {
            transport(ui, playback, actions);
        }
        if status.video {
            let mut sound = status.sound_on;
            if ui.checkbox(&mut sound, "Play sound").changed() {
                actions.sound = Some(sound);
            }
        }
    }
}

/// The test patterns as rows, returning the one clicked this frame. `current` says which
/// row is the shown one.
fn pattern_items(ui: &mut Ui, current: impl Fn(usize) -> bool) -> Option<usize> {
    ui.label(RichText::new("Test patterns").weak());
    let mut picked = None;
    for (i, name) in PATTERNS.iter().enumerate() {
        if ui.selectable_label(current(i), *name).clicked() {
            picked = Some(i);
        }
    }
    picked
}

/// The video-or-image and webcam rows of the source menus. A click sets `import` or
/// `camera` for the caller to act on.
fn source_items(ui: &mut Ui, status: &PanelStatus, import: &mut bool, camera: &mut Option<usize>) {
    // The browser build opens videos only (web_media.rs).
    let open = if cfg!(target_arch = "wasm32") {
        "Video…"
    } else {
        "Video or image…"
    };
    ui.separator();
    if ui.selectable_label(false, open).clicked() {
        *import = true;
    }
    ui.separator();
    ui.label(RichText::new("Webcams").weak());
    if status.cameras.is_empty() {
        ui.label(RichText::new("No webcam found").weak());
    }
    for (i, name) in status.cameras.iter().enumerate() {
        if ui.selectable_label(false, name.as_str()).clicked() {
            *camera = Some(i);
        }
    }
}

/// The rows of the source menu for other apps' outputs. A click sets `sender`
/// for the caller to act on.
#[cfg(gpu_input)]
fn sender_items(ui: &mut Ui, status: &PanelStatus, sender: &mut Option<usize>) {
    ui.separator();
    let (heading, prefix) = match cfg!(windows) {
        true => ("Spout senders", "Spout: "),
        false => ("Syphon servers", "Syphon: "),
    };
    ui.label(RichText::new(heading).weak());
    if status.senders.is_empty() {
        ui.label(RichText::new("None running").weak());
    }
    for (i, name) in status.senders.iter().enumerate() {
        let current = status.source_name.and_then(|s| s.strip_prefix(prefix)) == Some(name);
        if ui.selectable_label(current, name.as_str()).clicked() {
            *sender = Some(i);
        }
    }
}

/// The layer menu: None, a test pattern, or a video, image or webcam (when one is fed).
fn layer_menu(ui: &mut Ui, c: &mut Controls, status: &PanelStatus, actions: &mut Actions) {
    let shown = match (status.layer_name, c.layers[c.effect]) {
        (Some(name), _) => name.to_string(),
        (None, Some(pattern)) => PATTERNS[pattern].to_string(),
        (None, None) => "None".to_string(),
    };
    egui::ComboBox::from_id_salt("layer")
        .width(ui.available_width())
        .selected_text(shown)
        .show_ui(ui, |ui| {
            if ui
                .selectable_label(
                    status.layer_name.is_none() && c.layers[c.effect].is_none(),
                    "None",
                )
                .clicked()
            {
                c.layers[c.effect] = None;
                actions.clear_layer = true;
            }
            if let Some(i) = pattern_items(ui, |i| {
                status.layer_name.is_none() && c.layers[c.effect] == Some(i)
            }) {
                c.layers[c.effect] = Some(i);
                actions.clear_layer = true;
            }
            #[cfg(not(target_arch = "wasm32"))]
            source_items(
                ui,
                status,
                &mut actions.import_layer,
                &mut actions.start_layer_camera,
            );
        });
}

/// The effect box: the effect to show, its layer and animation settings, and its parameters.
fn effect_box(
    ui: &mut Ui,
    c: &mut Controls,
    status: &PanelStatus,
    exprs: &mut Expressions,
    actions: &mut Actions,
) {
    let entries = catalog::entries();
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    choice_menu(ui, "effect", &mut c.effect, &names);
    ui.label(RichText::new(&entries[c.effect].about).weak());
    if status.layers > 0 {
        ui.label("Layer");
        layer_menu(ui, c, status, actions);
    }
    ui.separator();

    let effect = c.effect;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Parameters").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Reset").clicked() {
                c.params[effect] = ParamValues::new(&c.specs[effect]);
            }
            if ui
                .button("Clear")
                .on_hover_text(
                    "Forgets earlier frames, so the collage or trail starts empty (key: c). \
                     Motion takes a moment to come back.",
                )
                .clicked()
            {
                actions.clear_history = true;
            }
        });
    });

    // Capped in height, so a long parameter list scrolls and the panel stays on screen.
    egui::ScrollArea::vertical()
        .max_height(360.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for spec in &c.specs[effect] {
                param(ui, spec, &mut c.params[effect], exprs, effect);
            }
            if c.specs[effect].is_empty() {
                ui.label(RichText::new("No parameters.").weak());
            }
        });
}

/// Draws the control panel and returns what the app should do.
pub fn panel(
    ui: &mut Ui,
    c: &mut Controls,
    exprs: &mut Expressions,
    variables: &VariableValues,
    status: &PanelStatus,
) -> Actions {
    let mut actions = Actions::default();
    ui.add_space(4.0);
    ui.heading("VFX Preview")
        .on_hover_text("h hides this panel and the bar");
    if let Some(message) = status.message {
        ui.colored_label(Color32::from_rgb(230, 120, 90), message);
    }
    ui.separator();

    section(ui, "Input", true, |ui| {
        input_box(ui, c, status, &mut actions)
    });
    ui.add_space(4.0);

    section(ui, "Effect", true, |ui| {
        effect_box(ui, c, status, exprs, &mut actions)
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical().show(ui, |ui| {
        section(ui, "Expressions", false, |ui| {
            ui.checkbox(&mut c.animate, "Animate")
                .on_hover_text("Advances the clock behind the time variable and test patterns");
            #[cfg(not(target_arch = "wasm32"))]
            if crate::face::HAS_TRACKER {
                let mut tracking = status.face_tracking;
                if ui
                    .checkbox(&mut tracking, "Detect faces")
                    .on_hover_text(
                        "Finds a face in video or webcam frames for the face, eye, nose \
                             and mouth variables in expressions",
                    )
                    .changed()
                {
                    actions.face_tracking = Some(tracking);
                }
            }
            ui.separator();
            modulation::variables_help(ui, variables);
        });

        section(ui, "Record", true, |ui| {
            let (text, hint) = if let Some(elapsed) = status.recording {
                (
                    // Monospace, so the label stays still as the digits change.
                    RichText::new(format!("Recording {}", recording_length(elapsed))).monospace(),
                    if cfg!(target_arch = "wasm32") {
                        "Click again to stop and download the file."
                    } else {
                        "Click again to stop and choose where to save the MP4."
                    },
                )
            } else {
                (
                    RichText::new("Record"),
                    "Saves the effect's output, with its layers and expressions, to a video file.",
                )
            };
            let mut button = egui::Button::new(text.strong()).min_size(egui::vec2(
                ui.available_width(),
                ui.spacing().interact_size.y,
            ));
            if status.recording.is_some() {
                button = button.fill(Color32::from_rgb(190, 50, 50));
            }
            if ui.add(button).clicked() {
                actions.toggle_record = true;
            }
            ui.label(RichText::new(hint).weak());
            if let Some(result) = status.record_result {
                ui.label(result);
            }
        });
    });
    actions
}

/// A recording's length as `m:ss`, or `h:mm:ss` from an hour up, as a show can run that long.
pub fn recording_length(length: Duration) -> String {
    let seconds = length.as_secs();
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

/// A finished file's length, to the nearest second. The running time counts whole seconds, which
/// would read most of a second short of the file.
pub fn final_recording_length(length: Duration) -> String {
    recording_length(length + Duration::from_millis(500))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_recording_length_rounds_to_second() {
        let text = |millis| final_recording_length(Duration::from_millis(millis));
        assert_eq!(text(6200), "0:06");
        assert_eq!(text(6900), "0:07");
    }

    #[test]
    fn recording_length_formats_clock() {
        let text = |seconds| recording_length(Duration::from_secs(seconds));
        assert_eq!(text(0), "0:00");
        assert_eq!(text(9), "0:09");
        assert_eq!(text(75), "1:15");
        assert_eq!(text(3599), "59:59");
        assert_eq!(text(3600), "1:00:00");
        assert_eq!(text(36_061), "10:01:01");
    }

    #[test]
    fn key_actions_change_shown_effect_params() {
        let mut c = Controls {
            effect: catalog::find("segcam").unwrap(),
            ..Controls::default()
        };
        c.flip_toggle("labels");
        assert!(!c.values().bool("labels"));
        c.flip_toggle("no such toggle");

        let before = c.values().float("sensitivity");
        c.step_primary(1.0);
        assert!((c.values().float("sensitivity") - before - 2.0).abs() < 1e-3);

        c.params[c.effect]
            .set("detect", ParamValue::Int(1))
            .unwrap();
        let level = c.values().int("level");
        c.step_primary(-1.0);
        assert_eq!(c.values().int("level"), level - 6);

        // An effect with neither is left alone.
        c.effect = catalog::find("Flip").unwrap();
        c.step_primary(1.0);
        c.flip_toggle("labels");
    }

    #[test]
    fn mirror_for_source_on_only_for_camera() {
        let mut c = Controls::default();
        let segcam = &c.params[catalog::find("segcam").unwrap()];
        assert!(!segcam.bool("mirror"));
        c.mirror_for_source(true);
        let segcam = catalog::find("segcam").unwrap();
        assert!(c.params[segcam].bool("mirror"), "the effect isn't shown");
        c.mirror_for_source(false);
        assert!(!c.params[segcam].bool("mirror"));
    }

    #[test]
    fn params_kept_per_effect() {
        let mut c = Controls::default();
        assert_eq!(c.params.len(), catalog::entries().len());
        c.effect = catalog::find("Vignette").unwrap();
        assert_eq!(c.point_param(), Some("center"));
        c.place_point([0.25, 0.75]);
        assert_eq!(c.values().point("center"), [0.25, 0.75]);
        c.effect = catalog::find("Colour Adjust").unwrap();
        assert_eq!(c.point_param(), None);
        c.place_point([0.0, 0.0]);
        let vignette = &c.params[catalog::find("Vignette").unwrap()];
        assert_eq!(
            vignette.point("center"),
            [0.25, 0.75],
            "other effects keep their values"
        );
    }
}
