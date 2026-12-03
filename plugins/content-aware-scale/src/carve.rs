//! Seam carving (Avidan and Shamir, 2007) on the CPU: a picture loses or gains width one path
//! of pixels at a time, top to bottom, chosen where the picture changes least.
//!
//! This is the carver of `carve.wgsl` and `draw.wgsl`, stage for stage and to the bit, for the
//! hosts and frames the GPU doesn't take. A render is the steps of a [`crate::plan`], and every
//! number a seam depends on is whole, so both draw the same pixels. Change one and change the
//! other; `gpu_matches_cpu` in `lib.rs` compares them.
//!
//! Each pass works out the energy and its cumulative minimum once, then takes several seams from
//! that one map, so `passes` trades exactness (one seam a pass) for speed.

use vfx_host::by_rows;

use crate::plan::{Carve, Kind, Step};

/// A picture in RAM: alpha, red, green, blue in the unit range (floats may exceed it), rows top
/// to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[f32; 4]>,
}

impl Picture {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 4]; width * height],
        }
    }

    pub fn at(&self, x: usize, y: usize) -> [f32; 4] {
        self.pixels[y * self.width + x]
    }
}

/// How seams are found.
#[derive(Clone, Copy, Debug)]
pub struct Carver {
    /// Energy maps to work out for the seams of one direction: at least one, and more than the
    /// seams there are is one seam a pass, the exact result.
    pub passes: usize,
    /// Treats skin coloured pixels as detail, so seams go round faces and hands.
    pub protect_skin: bool,
    /// 1 finds seams pixel by pixel. 2 or 4 finds them on a copy that size smaller and takes
    /// out (or puts in) whole blocks of 2 or 4 columns, which is about 4 or 16 times less work;
    /// the last few columns to the size are still single seams, so sizes stay exact.
    pub detail: usize,
}

/// What a picture's channels hold, which decides how blends round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Levels {
    /// Whole 8 bit levels over 255: blends are whole numbers.
    Eight,
    /// Any float: blends are sums and halvings.
    Float,
}

const SKIN_BIT: u32 = 0x100_0000;
/// Energy a skin coloured cell gains: more than any edge, so seams cross skin last.
const SKIN_ENERGY: u32 = 0x2_0000;

/// `picture` taken through `steps`.
pub fn run(picture: &Picture, steps: &[Step], levels: Levels, protect_skin: bool) -> Picture {
    let mut current = None::<Picture>;
    for step in steps {
        let source = current.as_ref().unwrap_or(picture);
        let size = [step.size[0] as usize, step.size[1] as usize];
        current = Some(match &step.kind {
            Kind::Resize => resized(source, size, levels),
            Kind::Centre => centred(source, size),
            Kind::Carve(carve) => carved(source, carve, size, levels, protect_skin),
        });
    }
    current.unwrap_or_else(|| picture.clone())
}

/// A pixel as whole levels. A float that is infinite or not a number counts as 0.
fn levels_of(pixel: [f32; 4], levels: Levels) -> [u32; 4] {
    match levels {
        Levels::Eight => pixel.map(|c| (c * 255.0).round_ties_even() as u32),
        Levels::Float => pixel.map(|c| {
            let unit = if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            };
            (unit * 65535.0).round_ties_even() as u32
        }),
    }
}

/// Where destination pixel `p` samples a source `src` long: the pixel before, the pixel after,
/// and how far between them it is in 256ths. Pixel centres line up, and the ends clamp.
fn along(p: usize, src: usize, dst: usize) -> (usize, usize, u32) {
    let n = ((2 * p + 1) * src).max(dst) - dst;
    let whole = 2 * dst;
    let a = (n / whole).min(src - 1);
    (a, (a + 1).min(src - 1), ((n % whole) * 256 / whole) as u32)
}

/// The point `w` 256ths of the way from `a` to `b`, by halving the gap eight times.
fn part(a: [f32; 4], b: [f32; 4], w: u32) -> [f32; 4] {
    let (mut lo, mut hi) = (a, b);
    for bit in (0..8).rev() {
        let mid: [f32; 4] = std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5);
        if (w >> bit) & 1 == 1 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// A plain bilinear resize, sampling at pixel centres.
fn resized(source: &Picture, [width, height]: [usize; 2], levels: Levels) -> Picture {
    let mut out = Picture::new(width, height);
    if source.width == 0 || source.height == 0 {
        return out;
    }
    let xs: Vec<_> = (0..width).map(|x| along(x, source.width, width)).collect();
    by_rows(&mut out.pixels, width, |y, row| {
        let (y0, y1, wy) = along(y, source.height, height);
        for (o, &(x0, x1, wx)) in row.iter_mut().zip(&xs) {
            let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| source.at(x, y));
            *o = match levels {
                Levels::Eight => {
                    let [a, b, c, d] = corners.map(|p| levels_of(p, levels));
                    std::array::from_fn(|i| {
                        let top = a[i] * (256 - wx) + b[i] * wx;
                        let bottom = c[i] * (256 - wx) + d[i] * wx;
                        let sum = top * (256 - wy) + bottom * wy;
                        ((sum + 32768) >> 16) as f32 / 255.0
                    })
                }
                Levels::Float => {
                    let [a, b, c, d] = corners;
                    part(part(a, b, wx), part(c, d, wx), wy)
                }
            };
        }
    });
    out
}

/// `source` centred on a transparent canvas, cropped if larger.
fn centred(source: &Picture, [width, height]: [usize; 2]) -> Picture {
    let mut out = Picture::new(width, height);
    let offset = |dst: usize, src: usize| (dst / 2) as isize - (src / 2) as isize;
    let (ox, oy) = (offset(width, source.width), offset(height, source.height));
    for y in 0..height {
        let sy = y as isize - oy;
        if sy < 0 || sy >= source.height as isize {
            continue;
        }
        for x in 0..width {
            let sx = x as isize - ox;
            if sx >= 0 && sx < source.width as isize {
                out.pixels[y * width + x] = source.at(sx as usize, sy as usize);
            }
        }
    }
    out
}

/// The source pixels of cell `c` of `cells` along `len` pixels; the last takes what's left over.
fn cell_pixels(c: usize, cells: usize, block: usize, len: usize) -> std::ops::Range<usize> {
    c * block..if c + 1 == cells { len } else { (c + 1) * block }
}

/// A common RGB rule for skin in daylight (Kovac, Peer and Solina, 2003), on 8 bit levels.
fn is_skin(r: u32, g: u32, b: u32) -> bool {
    let (high, low) = (r.max(g).max(b), r.min(g).min(b));
    r > 95 && g > 40 && b > 20 && high - low > 15 && r.abs_diff(g) > 15 && r > g && r > b
}

/// How far two cells are apart: in luma, and in alpha on the same scale.
fn change(a: u32, b: u32) -> u32 {
    (a & 0xffff).abs_diff(b & 0xffff) + 256 * ((a >> 16) & 0xff).abs_diff((b >> 16) & 0xff)
}

/// One carve of `source`: seams of cells taken from (or added to) the lines along `carve.axis`.
fn carved(
    source: &Picture,
    carve: &Carve,
    [out_width, out_height]: [usize; 2],
    levels: Levels,
    protect_skin: bool,
) -> Picture {
    let (stride, lines) = (carve.stride as usize, carve.lines as usize);
    let block = carve.block as usize;
    let size = [source.width, source.height];
    let (src_len, src_other) = (size[carve.axis], size[1 - carve.axis]);
    let pixel = |along: usize, other: usize| {
        let along = along.min(src_len - 1);
        if carve.axis == 0 {
            source.at(along, other)
        } else {
            source.at(other, along)
        }
    };

    // features: each cell's luma, alpha and whether it is skin.
    let mut feat = vec![0u32; stride * lines];
    by_rows(&mut feat, stride, |v, row| {
        let across = cell_pixels(v, lines, block, src_other);
        for (u, f) in row.iter_mut().enumerate() {
            let along = cell_pixels(u, stride, block, src_len);
            let mut sum = [0u32; 4];
            for o in across.clone() {
                for a in along.clone() {
                    let p = levels_of(pixel(a, o), levels);
                    sum = std::array::from_fn(|i| sum[i] + p[i]);
                }
            }
            let count = (along.len() * across.len()) as u32;
            let shift = if levels == Levels::Eight { 0 } else { 8 };
            let [alpha, r, g, b] = sum.map(|s| (s / count) >> shift);
            *f = (77 * r + 150 * g + 29 * b) | (alpha << 16);
            if protect_skin && alpha > 0 && is_skin(r, g, b) {
                *f |= SKIN_BIT;
            }
        }
    });

    // For each cell left in a line, the column it had when the carve began.
    let mut idx: Vec<u32> = (0..stride * lines).map(|i| (i % stride) as u32).collect();
    let mut cost = vec![0u32; stride * lines];
    let mut cells = vec![0u32; stride * lines];
    let mut total = vec![0u32; stride * lines];
    let mut width = stride;
    // The lines above the middle: seams are joined, and start, on the last of them.
    let upper = lines.div_ceil(2);
    let middle = upper - 1;
    for &seams in &carve.seams {
        let seams = seams as usize;
        let open = width - usize::from(carve.keep_last);

        // energy: steps to each neighbour. `cells` is each line's cells as they stand.
        by_rows(&mut cells, stride, |v, row| {
            let line = v * stride;
            for (cell, &column) in row[..width].iter_mut().zip(&idx[line..]) {
                *cell = feat[line + column as usize];
            }
        });
        by_rows(&mut cost, stride, |v, row| {
            let line = |v: usize| &cells[v * stride..][..width];
            let (here, up, down) = (line(v), line(v.max(1) - 1), line((v + 1).min(lines - 1)));
            for (u, e) in row[..width].iter_mut().enumerate() {
                let c = here[u];
                let sum = change(c, here[u.max(1) - 1])
                    + change(c, here[(u + 1).min(width - 1)])
                    + change(c, up[u])
                    + change(c, down[u]);
                let bonus = if c & SKIN_BIT != 0 { SKIN_ENERGY } else { 0 };
                *e = (sum >> 3) + bonus;
            }
        });

        // cumulate: down from the first line and up from the last, to meet in the middle.
        let (above, below) = total.split_at_mut(upper * stride);
        let (cost_above, cost_below) = cost.split_at(upper * stride);
        let cumulate = |total: &mut [u32], cost: &[u32], count: usize, up: bool| {
            let line = |step: usize| if up { count - 1 - step } else { step } * stride;
            if count > 0 {
                total[line(0)..][..width].copy_from_slice(&cost[line(0)..][..width]);
            }
            for step in 1..count {
                let (before, here) = (line(step - 1), line(step));
                // The line before and this one never overlap.
                let (before, here) = if before < here {
                    let (a, b) = total.split_at_mut(here);
                    (&a[before..][..width], &mut b[..width])
                } else {
                    let (a, b) = total.split_at_mut(before);
                    (&b[..width], &mut a[here..][..width])
                };
                let cost = &cost[line(step)..][..width];
                // A cell beyond either end counts as the end cell: the least is the same.
                let left = before[..1].iter().chain(before);
                let right = before[1..].iter().chain(&before[width - 1..]);
                for ((((t, &c), &m), &l), &r) in
                    here.iter_mut().zip(cost).zip(before).zip(left).zip(right)
                {
                    *t = c + m.min(l).min(r);
                }
            }
        };
        // The two halves share nothing, so they go side by side where there are threads and
        // enough cells to be worth one.
        let halves = |above: &mut [u32], below: &mut [u32]| {
            #[cfg(not(target_arch = "wasm32"))]
            if width * lines >= 1 << 18 {
                std::thread::scope(|scope| {
                    scope.spawn(|| cumulate(above, cost_above, upper, false));
                    cumulate(below, cost_below, lines - upper, true);
                });
                return;
            }
            cumulate(above, cost_above, upper, false);
            cumulate(below, cost_below, lines - upper, true);
        };
        halves(above, below);

        // join: the cheapest seam through each cell of the middle line.
        let whole: Vec<u32> = (0..open)
            .map(|u| {
                let mut whole = total[middle * stride + u];
                if upper < lines {
                    let below = upper * stride;
                    let mut least = total[below + u];
                    if u > 0 {
                        least = least.min(total[below + u - 1]);
                    }
                    if u + 1 < open {
                        least = least.min(total[below + u + 1]);
                    }
                    whole += least;
                }
                whole
            })
            .collect();

        // rank and starts: the cheapest cells, equal costs to the lower column, in order.
        let mut starts: Vec<usize> = (0..open).collect();
        starts.sort_unstable_by_key(|&u| (whole[u], u));
        starts.truncate(seams);
        starts.sort_unstable();

        // march: each seam from the middle line to both ends, to the cheapest cell next to it.
        // `seam` holds, per line, the columns of the seams.
        let mut seam = vec![0u32; lines * seams];
        for (j, &start) in starts.iter().enumerate() {
            seam[middle * seams + j] = start as u32;
            for down in [false, true] {
                let steps = if down { lines - upper } else { middle };
                let mut c = start;
                for n in 1..=steps {
                    let v = if down { middle + n } else { middle - n };
                    let line = v * stride;
                    let (mut best, mut least) = (c, total[line + c]);
                    if c > 0 && total[line + c - 1] < least {
                        least = total[line + c - 1];
                        best = c - 1;
                    }
                    if c + 1 < open && total[line + c + 1] < least {
                        best = c + 1;
                    }
                    c = best;
                    seam[v * seams + j] = c as u32;
                }
            }
        }

        // spread and apply: move a line's seams apart, and close the line up over them.
        let room = open as i64 - seams as i64;
        by_rows(&mut idx, stride, |v, row| {
            let (mut last, mut kept) = (-1i64, 0);
            for (j, &at) in seam[v * seams..][..seams].iter().enumerate() {
                let from = (last + 1) as usize;
                last = i64::from(at).max(last + 1).min(room + j as i64);
                // The cells between the seam before and this one.
                row.copy_within(from..last as usize, kept);
                kept += last as usize - from;
            }
            row.copy_within((last + 1) as usize..width, kept);
        });
        width -= seams;
    }

    // gather: the picture of what is left, or grown.
    let mut out = Picture::new(out_width, out_height);
    let last = src_len - 1;
    by_rows(&mut out.pixels, out_width, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (along, other) = if carve.axis == 0 { (x, y) } else { (y, x) };
            let line = &idx[(other / block).min(lines - 1) * stride..][..width];
            if !carve.grow {
                // Each cell left, in order. The last may be wider than a block.
                let u = (along / block).min(width - 1);
                *o = pixel(line[u] as usize * block + (along - u * block), other);
                continue;
            }
            // Every cell of the source in order, and after each one a seam took, a blend of it
            // and the next. Cell `c` with `i` kept cells before it lands on `2c - i`.
            let cells = 2 * stride - width;
            let u = (along / block).min(cells - 1);
            let within = along - u * block;
            // How many kept cells landed at or before `u`.
            let (mut before, mut end) = (0, width);
            while before < end {
                let mid = (before + end) / 2;
                if 2 * line[mid] as usize - mid <= u {
                    before = mid + 1;
                } else {
                    end = mid;
                }
            }
            // The last kept cell at or before `u`, and where it landed; -1 for none.
            let (kept, landed) = match before {
                0 => (-1, -1),
                n => {
                    let kept = line[n - 1] as isize;
                    (kept, 2 * kept - (n - 1) as isize)
                }
            };
            let past = u as isize - landed;
            if past == 0 {
                *o = pixel(kept as usize * block + within, other);
                continue;
            }
            let c = (kept + 1 + (past - 1) / 2) as usize;
            if (past - 1) & 1 == 0 {
                *o = pixel(c * block + within, other);
                continue;
            }
            let next = (c + 1).min(stride - 1) * block;
            let here = pixel((c * block + within).min(last), other);
            let there = pixel((next + within).min(last), other);
            *o = match levels {
                Levels::Eight => {
                    let (a, b) = (levels_of(here, levels), levels_of(there, levels));
                    std::array::from_fn(|i| ((a[i] + b[i] + 1) >> 1) as f32 / 255.0)
                }
                Levels::Float => std::array::from_fn(|i| (here[i] + there[i]) * 0.5),
            };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Settings;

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

    /// An opaque grey, at a whole 8 bit level.
    fn grey(level: u8) -> [f32; 4] {
        let v = f32::from(level) / 255.0;
        [1.0, v, v, v]
    }

    /// Flat grey with a white line one pixel wide at column `at`.
    fn stripe(width: usize, height: usize, at: usize) -> Picture {
        let mut p = Picture::new(width, height);
        for (i, pixel) in p.pixels.iter_mut().enumerate() {
            *pixel = grey(if i % width == at { 255 } else { 64 });
        }
        p
    }

    /// Carve only, to half the width: the line is still there, once in every row, at every
    /// detail and however many passes.
    #[test]
    fn narrowing_takes_the_flat_parts() {
        for detail in [1, 2, 4] {
            for passes in [1, 4, 40] {
                let picture = stripe(64, 24, 41);
                let out = settings(0.5, 1.0, 3, passes, detail).apply(&picture, Levels::Eight);
                assert_eq!((out.width, out.height), (64, 24));
                for row in out.pixels.chunks(64) {
                    let lit = row.iter().filter(|p| **p == grey(255)).count();
                    let clear = row.iter().filter(|p| **p == [0.0; 4]).count();
                    let at = format!("detail {detail}, {passes} passes");
                    assert_eq!((lit, clear), (1, 32), "{at}");
                }
            }
        }
    }

    /// Carving wider and taller adds to the flat parts and keeps the line one pixel wide.
    #[test]
    fn widening_adds_flat_parts() {
        for levels in [Levels::Eight, Levels::Float] {
            let picture = stripe(40, 20, 13);
            let wide = crate::plan::plan(&settings(1.5, 1.0, 3, 6, 1), 40, 20);
            let wide = run(&picture, &wide[..wide.len() - 1], levels, false);
            assert_eq!((wide.width, wide.height), (60, 20));
            for row in wide.pixels.chunks(60) {
                assert_eq!(row.iter().filter(|p| **p == grey(255)).count(), 1);
                assert_eq!(row.iter().filter(|p| **p == grey(64)).count(), 59);
            }
        }
    }

    /// Seams go round skin when it is protected.
    #[test]
    fn skin_is_protected() {
        let skin = [1.0, 0.8, 0.55, 0.45];
        let mut picture = Picture::new(60, 16);
        for (i, pixel) in picture.pixels.iter_mut().enumerate() {
            let x = i % 60;
            // A flat skin coloured patch on a busy background.
            *pixel = if (20..40).contains(&x) {
                skin
            } else {
                grey(if (x + i / 60) % 2 == 0 { 50 } else { 180 })
            };
        }
        let mut s = settings(0.5, 1.0, 3, 4, 1);
        let count = |p: &Picture| p.pixels.iter().filter(|p| **p == skin).count();
        let plain = count(&s.apply(&picture, Levels::Float));
        s.carver.protect_skin = true;
        let kept = count(&s.apply(&picture, Levels::Float));
        assert_eq!(kept, 20 * 16);
        assert!(plain < kept, "{plain}");
    }

    #[test]
    fn resize_and_centre() {
        let mut picture = Picture::new(4, 2);
        for (i, pixel) in picture.pixels.iter_mut().enumerate() {
            *pixel = grey(i as u8 * 32);
        }
        for levels in [Levels::Eight, Levels::Float] {
            assert_eq!(resized(&picture, [4, 2], levels).pixels.len(), 8);
            let up = resized(&picture, [8, 4], levels);
            assert_eq!(up.pixels[0], picture.pixels[0]);
            assert_eq!(up.pixels[31], picture.pixels[7]);
        }
        assert_eq!(resized(&picture, [4, 2], Levels::Float), picture);
        let centre = centred(&picture, [6, 4]);
        assert_eq!(centre.at(0, 0), [0.0; 4]);
        assert_eq!(centre.at(1, 1), picture.at(0, 0));
        assert_eq!(centre.at(4, 2), picture.at(3, 1));
        let cropped = centred(&picture, [2, 2]);
        assert_eq!(cropped.at(0, 0), picture.at(1, 0));
    }
}
