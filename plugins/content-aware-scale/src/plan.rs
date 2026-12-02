//! What a GPU render does, worked out before anything is drawn: the steps, and the size of the
//! picture after each. Every size follows from the settings alone, as [`crate::carve`] would
//! reach it, so nothing is read back from the GPU to decide the next step.

use crate::Settings;
use crate::carve::Carver;

/// One carve in one direction: seams of `block` pixels taken from (or added to) a grid of
/// cells `stride` to a line, `lines` lines.
#[derive(Clone, Debug, PartialEq)]
pub struct Carve {
    /// 0: seams run top to bottom and the width changes. 1: the height.
    pub axis: usize,
    pub block: u32,
    pub grow: bool,
    pub stride: u32,
    pub lines: u32,
    /// The last cell of a line is wider than a block, and no seam takes it.
    pub keep_last: bool,
    /// How many seams each pass takes.
    pub seams: Vec<u32>,
}

impl Carve {
    pub fn seam_count(&self) -> u32 {
        self.seams.iter().sum()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// A plain bilinear resize.
    Resize,
    /// Centred on a transparent picture.
    Centre,
    Carve(Carve),
}

/// A step and the size of the picture it makes.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub kind: Kind,
    pub size: [u32; 2],
}

/// The steps that take a `width` by `height` frame through `settings` and back to its size.
/// Empty when the settings leave the frame as it is.
pub fn plan(settings: &Settings, width: usize, height: usize) -> Vec<Step> {
    let frame = [width as u32, height as u32];
    let (tw, th) = settings.target(width, height);
    let target = [tw as u32, th as u32];
    let mut plan = Plan {
        carver: settings.carver,
        size: frame,
        steps: Vec::new(),
    };
    match settings.method {
        1 => {
            plan.simple(Kind::Resize, target);
            plan.scale(frame);
        }
        2 => {
            plan.scale(target);
            plan.scale(frame);
        }
        3 => {
            plan.scale(target);
            plan.simple(Kind::Centre, frame);
        }
        _ => {
            plan.scale(target);
            plan.simple(Kind::Resize, frame);
        }
    }
    // A carve that ran out of cells stops short of its size.
    plan.simple(Kind::Resize, frame);
    plan.steps
}

struct Plan {
    carver: Carver,
    size: [u32; 2],
    steps: Vec<Step>,
}

impl Plan {
    fn simple(&mut self, kind: Kind, size: [u32; 2]) {
        if size != self.size {
            self.size = size;
            self.steps.push(Step { kind, size });
        }
    }

    /// As [`Carver::scale`]: the width, then the height.
    fn scale(&mut self, to: [u32; 2]) {
        self.carve(0, to[0].max(1));
        self.carve(1, to[1].max(1));
    }

    fn carve(&mut self, axis: usize, target: u32) {
        let (len, other) = (self.size[axis], self.size[1 - axis]);
        if len == 0 || other == 0 || target == len {
            return;
        }
        let block = self.carver.detail.max(1) as u32;
        if block > 1 && other >= block && len / block >= 3 {
            let blocks = (i64::from(target) - i64::from(len)) / i64::from(block);
            if blocks < 0 {
                self.remove(axis, blocks.unsigned_abs() as u32, block);
            } else if blocks > 0 {
                self.grow(axis, blocks as u32, block);
            }
        }
        // What blocks didn't reach, in single seams.
        let len = self.size[axis];
        if target < len {
            self.remove(axis, len - target, 1);
        } else if target > len {
            self.grow(axis, target - len, 1);
        }
    }

    fn remove(&mut self, axis: usize, count: u32, block: u32) {
        let passes = self.carver.passes as u32;
        if let Some(carve) = self.grid(axis, count, block, passes, false) {
            self.size[axis] -= carve.seam_count() * block;
            self.push(carve);
        }
    }

    /// More than half the width again goes in rounds, as [`Carver`] grows.
    fn grow(&mut self, axis: usize, count: u32, block: u32) {
        let mut added = 0;
        while added < count {
            let columns = (self.size[axis] / block).max(1);
            let step = (count - added).min((columns / 2).max(1));
            let passes = (self.carver.passes as u64 * u64::from(step)).div_ceil(u64::from(count));
            let Some(carve) = self.grid(axis, step, block, passes.max(1) as u32, true) else {
                break;
            };
            self.size[axis] += carve.seam_count() * block;
            self.push(carve);
            added += step;
        }
    }

    fn push(&mut self, carve: Carve) {
        self.steps.push(Step {
            kind: Kind::Carve(carve),
            size: self.size,
        });
    }

    /// The grid of the picture as it is and the seams each pass takes, or `None` if it has no
    /// cell to spare.
    fn grid(&self, axis: usize, count: u32, block: u32, passes: u32, grow: bool) -> Option<Carve> {
        let stride = (self.size[axis] / block).max(1);
        let lines = (self.size[1 - axis] / block).max(1);
        let keep_last = stride * block != self.size[axis];
        let count = count.min(stride.saturating_sub(1 + u32::from(keep_last)));
        if count == 0 {
            return None;
        }
        let (mut left, mut passes_left) = (count, passes.max(1));
        let mut seams = Vec::new();
        while left > 0 {
            let want = left.div_ceil(passes_left);
            passes_left = passes_left.saturating_sub(1).max(1);
            seams.push(want);
            left -= want;
        }
        Some(Carve {
            axis,
            block,
            grow,
            stride,
            lines,
            keep_last,
            seams,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carve::Picture;

    fn settings(width: f32, height: f32, method: i32, passes: usize, detail: usize) -> Settings {
        Settings {
            width,
            height,
            method,
            carver: Carver {
                passes,
                protect_skin: false,
                detail,
            },
            live_passes: usize::MAX,
        }
    }

    /// Every plan ends at the frame's size, takes at least one seam a pass, and never more
    /// seams than a grid can spare.
    #[test]
    fn plans_end_at_the_frame() {
        for (w, h) in [(40, 30), (41, 23), (7, 5), (1, 1), (3, 200)] {
            for method in 0..4 {
                for detail in [1, 2, 4] {
                    for (sw, sh) in [(0.5, 1.0), (1.0, 0.4), (2.0, 2.0), (0.01, 0.01), (1.3, 0.7)] {
                        let steps = plan(&settings(sw, sh, method, 5, detail), w, h);
                        let at = format!("{w}x{h}, method {method}, detail {detail}, {sw}x{sh}");
                        if let Some(last) = steps.last() {
                            assert_eq!(last.size, [w as u32, h as u32], "{at}");
                        }
                        for step in &steps {
                            assert!(step.size[0] > 0 && step.size[1] > 0, "{at}");
                            if let Kind::Carve(c) = &step.kind {
                                assert!(c.seams.iter().all(|&k| k > 0), "{at}");
                                let spare = c.stride - 1 - u32::from(c.keep_last);
                                assert!(c.seam_count() <= spare, "{at}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nothing_to_do_at_full_size() {
        for method in 0..4 {
            assert!(plan(&settings(1.0, 1.0, method, 5, 2), 64, 48).is_empty());
        }
    }

    /// The size after each direction's carves is the size the CPU carver reaches.
    #[test]
    fn sizes_match_the_cpu_carver() {
        for (w, h) in [(40, 30), (41, 23), (9, 14)] {
            for detail in [1, 2, 4] {
                for (tw, th) in [(13, 30), (40, 11), (70, 45), (1, 1), (80, 60), (33, 31)] {
                    let s = settings(1.0, 1.0, 3, 4, detail);
                    let mut plan = Plan {
                        carver: s.carver,
                        size: [w, h],
                        steps: Vec::new(),
                    };
                    plan.scale([tw, th]);
                    let cpu = (s.carver).scale(
                        &Picture::new(w as usize, h as usize),
                        tw as usize,
                        th as usize,
                    );
                    let at = format!("{w}x{h} to {tw}x{th}, detail {detail}");
                    assert_eq!(plan.size, [cpu.width as u32, cpu.height as u32], "{at}");
                }
            }
        }
    }
}
