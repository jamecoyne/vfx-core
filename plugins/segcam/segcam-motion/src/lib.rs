//! segcam's **motion** segmenter as a vfx-core effect: it finds whatever is moving in a
//! layer, then draws it the segcam way (boxes with ID chips, mattes, or the swarm collage).
//!
//! A Rust port of segcam's C++ effect (`segcam/ae`). It is a [`vfx_core::CpuEffect`]
//! ([`effect::SegcamMotion`]): it works on frames in RAM at the host's own depth, and reads
//! the frames before the current one, which hosts fetch or keep for it. The host targets
//! (After Effects, OpenFX, FFGL, the preview app) are vfx-core's; `src/bin` runs the render
//! path on raw frames from the command line.

mod analysed_frame;
#[rustfmt::skip]
mod chrome;
pub mod effect;
mod face_inputs;
pub mod faces;
mod first_use;
pub mod font;
pub mod gpu;
pub mod grid_pass;
#[cfg(not(target_arch = "wasm32"))]
mod grid_wait;
pub mod incremental;
pub mod motion;
pub mod output_pass;
pub mod pixel;
pub mod render;
pub mod swarm;
pub mod swarm_pass;
mod tile_cut;
mod tile_gate;
#[cfg(target_arch = "wasm32")]
mod web_faces;

pub use effect::SegcamMotion;
#[doc(hidden)]
#[cfg(not(target_arch = "wasm32"))]
pub use grid_wait::WaitCounts;
pub use incremental::IncrementalRenderer;

vfx_plugin::export!(cpu: SegcamMotion);
pub use motion::{
    Blob, LumaGrid, MotionSettings, NormRect, SegmentKind, Segmentation, ThresholdSettings,
};
pub use pixel::{Argb, Channel, Color, View, ViewMut};
pub use render::{
    AnalysisStep, DetectionMode, FaceParts, OutputMode, RenderSettings, SwarmBackground,
    previous_frames_needed, render, segment_label,
};
