//! YuNet's pre- and post-processing: the model runs in [`crate::runtime::OrtYuNet`].

use crate::{Image, Rect};

/// YuNet's graph has a fixed 640x640 input; frames are scaled to fit and padded.
pub const INPUT: usize = 640;
const STRIDES: [usize; 3] = [8, 16, 32];

/// YuNet's outputs in the order [`faces`] takes them.
pub const OUTPUTS: [&str; 12] = [
    "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16", "bbox_32",
    "kps_8", "kps_16", "kps_32",
];

/// The lowest YuNet score that becomes a face window. YuNet's usual 0.6 finds half faces and far
/// faces that Vision, and so segcam 1.1, leave out; this cut agrees best with Vision on which
/// frames have a face.
pub const SEGMENTER_SCORE: f32 = 0.85;
pub const NMS_THRESHOLD: f32 = 0.3;
pub const MAX_FACES: usize = 4;

/// A detected face, normalized to the frame: origin top-left, y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub rect: Rect,
    /// Left eye, right eye, nose tip, left and right mouth corners, by side of the image.
    pub landmarks: [(f64, f64); 5],
    pub score: f32,
}

/// The scale from a frame of `(width, height)` to YuNet's input: the longer side fits.
pub fn scale(width: usize, height: usize) -> f64 {
    INPUT as f64 / width.max(height) as f64
}

/// Scales the image into the top-left of YuNet's 1x3x640x640 BGR input, nearest pixel, 0 to 255.
/// The frame fills `(width, height) * 640 / longer side` input pixels, rounded down, and input
/// pixel `(x, y)` reads frame pixel `(x, y) * longer side / 640`, rounded down. The rest is 0.
/// Returns the scale used, or `None` for an unusable image.
pub fn fill_input(image: &Image, input: &mut [f32]) -> Option<f64> {
    let plane = INPUT * INPUT;
    if !image.is_usable() || input.len() < 3 * plane {
        return None;
    }
    let (w, h) = (image.width, image.height);
    let longer = w.max(h);
    input.fill(0.0);
    for y in 0..h * INPUT / longer {
        let sy = y * longer / INPUT;
        for x in 0..w * INPUT / longer {
            let [r, g, b] = image.rgb(x * longer / INPUT, sy);
            let i = y * INPUT + x;
            (input[i], input[plane + i], input[2 * plane + i]) = (b, g, r);
        }
    }
    Some(scale(w, h))
}

/// Fills YuNet's input from its bytes, three planes of 640 x 640 in [`fill_input`]'s order.
pub fn fill_input_from_bytes(bytes: &[u8], input: &mut [f32]) -> Option<()> {
    let len = 3 * INPUT * INPUT;
    if bytes.len() < len || input.len() < len {
        return None;
    }
    for (value, &byte) in input.iter_mut().zip(&bytes[..len]) {
        *value = f32::from(byte);
    }
    Some(())
}

/// Faces from YuNet's outputs for an input filled by [`fill_input`] at `scale` from a frame of
/// `frame_size`, best first. `outputs` are the class, objectness, box and landmark maps for
/// strides 8, 16 and 32.
pub fn faces(
    outputs: &[&[f32]; 12],
    frame_size: (usize, usize),
    scale: f64,
    score_threshold: f32,
    nms_threshold: f32,
    max_faces: usize,
) -> Vec<Face> {
    let mut faces = crate::non_max_suppression(
        decode(outputs, score_threshold),
        |face| face.rect,
        |face| face.score,
        nms_threshold,
        max_faces,
    );
    let (fw, fh) = (frame_size.0 as f64 * scale, frame_size.1 as f64 * scale);
    for face in &mut faces {
        let r = face.rect;
        face.rect = Rect {
            x: r.x / fw,
            y: r.y / fh,
            w: r.w / fw,
            h: r.h / fh,
        };
        for point in &mut face.landmarks {
            *point = (point.0 / fw, point.1 / fh);
        }
    }
    faces
}

/// The width in input pixels from which a face is a close up, and the score that is enough for one.
/// YuNet is less sure of a face the frame's edge or hair cuts off, and few other things look like a
/// large face to it.
const CLOSE_UP_WIDTH: f64 = 0.15 * INPUT as f64;
const CLOSE_UP_SCORE: f32 = 0.7;

/// Reads YuNet's twelve outputs into faces in input pixels.
fn decode(outputs: &[&[f32]; 12], threshold: f32) -> Vec<Face> {
    let close_up_threshold = threshold.min(CLOSE_UP_SCORE);
    let mut faces = Vec::new();
    for (level, stride) in STRIDES.iter().enumerate() {
        let [cls, obj, bbox, kps] = [0, 3, 6, 9].map(|map| outputs[map + level]);
        let cols = INPUT / stride;
        let s = *stride as f64;
        for i in 0..cls
            .len()
            .min(obj.len())
            .min(bbox.len() / 4)
            .min(kps.len() / 10)
        {
            let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            if score < close_up_threshold {
                continue;
            }
            let (col, row) = ((i % cols) as f64, (i / cols) as f64);
            let b = &bbox[i * 4..i * 4 + 4];
            let (cx, cy) = ((col + b[0] as f64) * s, (row + b[1] as f64) * s);
            let (w, h) = ((b[2] as f64).exp() * s, (b[3] as f64).exp() * s);
            if score < threshold && w < CLOSE_UP_WIDTH {
                continue;
            }
            let k = &kps[i * 10..i * 10 + 10];
            let landmarks = std::array::from_fn(|p| {
                ((col + k[2 * p] as f64) * s, (row + k[2 * p + 1] as f64) * s)
            });
            let rect = Rect {
                x: cx - w / 2.0,
                y: cy - h / 2.0,
                w,
                h,
            };
            faces.push(Face {
                rect,
                landmarks,
                score,
            });
        }
    }
    faces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether a face `width` input pixels wide is found at `score`, with a cut of 0.85.
    fn found(width: f64, score: f32) -> bool {
        // One cell of the stride 32 maps holds the face.
        let mut maps: [Vec<f32>; 12] = Default::default();
        maps[2] = vec![score];
        maps[5] = vec![score];
        maps[8] = vec![0.0, 0.0, (width / 32.0).ln() as f32, 0.0];
        maps[11] = vec![0.0; 10];
        let maps: [&[f32]; 12] = std::array::from_fn(|i| maps[i].as_slice());
        !faces(&maps, (1920, 1080), scale(1920, 1080), 0.85, 0.3, 4).is_empty()
    }

    #[test]
    fn close_up_needs_lower_score() {
        assert!(found(200.0, 0.75));
        assert!(!found(200.0, 0.65));
    }

    #[test]
    fn small_face_needs_full_score() {
        assert!(!found(60.0, 0.75));
        assert!(found(60.0, 0.9));
    }
}
