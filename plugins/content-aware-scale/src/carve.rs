//! Seam carving (Avidan and Shamir, 2007): a picture loses or gains width one connected path
//! of pixels at a time, top to bottom, chosen where the picture changes least. Height is width
//! carved on the transposed picture.
//!
//! Each pass works out the energy and its cumulative minimum once, then takes several seams
//! that don't touch from that one map, so `passes` trades exactness (one seam a pass) for speed.

use vfx_host::by_rows;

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

    pub fn transposed(&self) -> Picture {
        let mut out = Picture::new(self.height, self.width);
        for y in 0..self.height {
            for x in 0..self.width {
                out.pixels[x * self.height + y] = self.pixels[y * self.width + x];
            }
        }
        out
    }

    /// A plain bilinear resize, sampling at pixel centres. The same size is a copy.
    pub fn resized(&self, width: usize, height: usize) -> Picture {
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        let mut out = Picture::new(width, height);
        if self.width == 0 || self.height == 0 {
            return out;
        }
        let axis = |dst: usize, src: usize| -> Vec<(usize, usize, f32)> {
            (0..dst)
                .map(|i| {
                    let s = ((i as f32 + 0.5) * src as f32 / dst as f32 - 0.5)
                        .clamp(0.0, (src - 1) as f32);
                    let a = s.floor() as usize;
                    (a, (a + 1).min(src - 1), s - a as f32)
                })
                .collect()
        };
        let (xs, ys) = (axis(width, self.width), axis(height, self.height));
        for (y, &(y0, y1, fy)) in ys.iter().enumerate() {
            for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
                let top = mix(self.at(x0, y0), self.at(x1, y0), fx);
                let bottom = mix(self.at(x0, y1), self.at(x1, y1), fx);
                out.pixels[y * width + x] = mix(top, bottom, fy);
            }
        }
        out
    }

    /// This picture centred on a transparent `width` by `height` canvas, cropped if larger.
    pub fn centred(&self, width: usize, height: usize) -> Picture {
        let mut out = Picture::new(width, height);
        let offset = |dst: usize, src: usize| dst as isize / 2 - src as isize / 2;
        let (ox, oy) = (offset(width, self.width), offset(height, self.height));
        for y in 0..height {
            let sy = y as isize - oy;
            if sy < 0 || sy >= self.height as isize {
                continue;
            }
            for x in 0..width {
                let sx = x as isize - ox;
                if sx >= 0 && sx < self.width as isize {
                    out.pixels[y * width + x] = self.at(sx as usize, sy as usize);
                }
            }
        }
        out
    }
}

fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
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

/// Energy a skin coloured pixel gains: more than any edge, so seams cross skin last.
const SKIN: f32 = 4.0;

impl Carver {
    /// `picture` carved (or grown with inserted seams) to `width` by `height`, width first.
    pub fn scale(&self, picture: &Picture, width: usize, height: usize) -> Picture {
        let (width, height) = (width.max(1), height.max(1));
        let wide = self.carve_width(picture, width);
        if height == wide.height {
            return wide;
        }
        self.carve_width(&wide.transposed(), height).transposed()
    }

    fn carve_width(&self, picture: &Picture, width: usize) -> Picture {
        if picture.width == 0 || picture.height == 0 || width == picture.width {
            return picture.clone();
        }
        let block = self.detail.max(1);
        let mut blocked = None;
        if block > 1 && picture.height >= block && picture.width / block >= 3 {
            let blocks = (width as isize - picture.width as isize) / block as isize;
            if blocks < 0 {
                blocked = Some(self.remove(picture, blocks.unsigned_abs(), block));
            } else if blocks > 0 {
                blocked = Some(self.grow(picture, blocks as usize, block));
            }
        }
        // What blocks didn't reach, in single seams.
        let picture = blocked.as_ref().unwrap_or(picture);
        match width.cmp(&picture.width) {
            std::cmp::Ordering::Less => self.remove(picture, picture.width - width, 1),
            std::cmp::Ordering::Greater => self.grow(picture, width - picture.width, 1),
            std::cmp::Ordering::Equal => picture.clone(),
        }
    }

    /// `picture` without `count` seams of `block` columns.
    fn remove(&self, picture: &Picture, count: usize, block: usize) -> Picture {
        let mut grid = Grid::new(self, picture, block);
        grid.remove(count, self.passes, None);
        grid.gather(picture)
    }

    /// Adds `count` seams of `block` columns where removing them would have cost least, each a
    /// blend of its neighbours. More than half the width again goes in rounds, so a round
    /// doesn't stretch the same seams.
    fn grow(&self, picture: &Picture, count: usize, block: usize) -> Picture {
        let mut out = picture.clone();
        let mut added = 0;
        while added < count {
            let columns = (out.width / block).max(1);
            let step = (count - added).min((columns / 2).max(1));
            let passes = (self.passes * step).div_ceil(count).max(1);
            let mut grid = Grid::new(self, &out, block);
            let mut removed = vec![Vec::new(); grid.height];
            grid.remove(step, passes, Some(&mut removed));
            if removed[0].is_empty() {
                break;
            }
            out = insert(&out, &removed, block);
            added += step;
        }
        out
    }
}

/// One cell of the grid, a pixel or a block of them: its column in the source's row of cells,
/// and what its energy is made from.
#[derive(Clone, Copy, Default)]
struct Px {
    column: u32,
    luma: f32,
    alpha: f32,
    /// The skin bonus.
    bonus: f32,
}

/// The source columns of cell column `c` of `cells`, with any left over in the last.
fn block_columns(c: usize, cells: usize, block: usize, width: usize) -> std::ops::Range<usize> {
    c * block..if c + 1 == cells {
        width
    } else {
        (c + 1) * block
    }
}

/// The cells of a picture left after carving, `width` of them in each row of `stride`. A cell is
/// a `block` by `block` square of the picture (wider and taller at the right and bottom edges,
/// where the size doesn't divide). Rows are independent but for the cumulative energy, so the
/// work on them is shared out over threads.
struct Grid {
    width: usize,
    height: usize,
    stride: usize,
    block: usize,
    /// The source picture's width.
    source_width: usize,
    /// The last column is a wider cell, which seams must not take: every row loses as many
    /// source columns as the others.
    keep_last: bool,
    px: Vec<Px>,
    /// Each cell's gradient, then its cheapest seam from the top.
    energy: Vec<f32>,
    /// The pass a seam through the cell was taken in; earlier passes' marks are stale.
    taken: Vec<u32>,
    pass: u32,
}

impl Grid {
    fn new(carver: &Carver, picture: &Picture, block: usize) -> Self {
        let block = block.max(1);
        let (source_width, source_height) = (picture.width, picture.height);
        let width = (source_width / block).max(1);
        let height = (source_height / block).max(1);
        let protect = carver.protect_skin;
        let mut px = vec![Px::default(); width * height];
        by_rows(&mut px, width, |r, row| {
            let ys = block_columns(r, height, block, source_height);
            for (c, p) in row.iter_mut().enumerate() {
                let xs = block_columns(c, width, block, source_width);
                let mut sum = [0.0f32; 4];
                for y in ys.clone() {
                    for x in xs.clone() {
                        let q = picture.pixels[y * source_width + x];
                        for (s, v) in sum.iter_mut().zip(q) {
                            *s += v;
                        }
                    }
                }
                let n = (ys.len() * xs.len()) as f32;
                let [a, r, g, b] = sum.map(|s| s / n);
                *p = Px {
                    column: c as u32,
                    luma: 0.299 * r + 0.587 * g + 0.114 * b,
                    alpha: a,
                    bonus: if protect && a > 0.0 && is_skin(r, g, b) {
                        SKIN
                    } else {
                        0.0
                    },
                };
            }
        });
        Self {
            width,
            height,
            stride: width,
            block,
            source_width,
            keep_last: width * block != source_width,
            px,
            energy: vec![0.0; width * height],
            taken: vec![0; width * height],
            pass: 0,
        }
    }

    /// Removes `count` seams in up to `passes` passes (at least one seam each). With
    /// `removed`, records each seam's source cell column per row of cells.
    fn remove(&mut self, count: usize, passes: usize, mut removed: Option<&mut Vec<Vec<u32>>>) {
        let keep_last = usize::from(self.keep_last);
        let count = count.min(self.width.saturating_sub(1 + keep_last));
        let mut left = count;
        let mut passes_left = passes.max(1);
        let mut path = vec![0usize; self.height];
        let mut order: Vec<usize> = Vec::with_capacity(self.width);
        while left > 0 {
            let want = left.div_ceil(passes_left);
            passes_left = passes_left.saturating_sub(1).max(1);
            self.cumulative_energy();
            self.pass += 1;
            let stamp = self.pass;
            let (w, h, s) = (self.width, self.height, self.stride);
            // Columns a seam may take: all but a kept last one.
            let open = w - keep_last;
            let last = (h - 1) * s;
            order.clear();
            order.extend(0..open);
            let energy = &self.energy;
            order.sort_unstable_by(|&a, &b| energy[last + a].total_cmp(&energy[last + b]));
            let mut found = 0;
            for &start in &order {
                if found == want {
                    break;
                }
                if self.taken[last + start] == stamp {
                    continue;
                }
                path[h - 1] = start;
                let mut whole = true;
                for y in (0..h - 1).rev() {
                    let below = path[y + 1];
                    let row = y * s;
                    let mut best: Option<usize> = None;
                    for x in below.saturating_sub(1)..=(below + 1).min(open - 1) {
                        if self.taken[row + x] == stamp {
                            continue;
                        }
                        if best.is_none_or(|b| energy[row + x] < energy[row + b]) {
                            best = Some(x);
                        }
                    }
                    match best {
                        Some(x) => path[y] = x,
                        None => {
                            whole = false;
                            break;
                        }
                    }
                }
                if !whole {
                    continue;
                }
                for (y, &x) in path.iter().enumerate() {
                    self.taken[y * s + x] = stamp;
                    if let Some(removed) = removed.as_deref_mut() {
                        removed[y].push(self.px[y * s + x].column);
                    }
                }
                found += 1;
            }
            // The cheapest start always makes a whole seam, so every pass takes one.
            debug_assert!(found > 0);
            let taken = &self.taken;
            by_rows(&mut self.px, s, |y, row| {
                let marks = &taken[y * s..y * s + w];
                let mut to = 0;
                for from in 0..w {
                    if marks[from] != stamp {
                        row[to] = row[from];
                        to += 1;
                    }
                }
            });
            self.width -= found;
            left -= found;
        }
    }

    /// Fills `energy` with each cell's gradient, then each cell's cheapest seam from the top.
    fn cumulative_energy(&mut self) {
        let (w, h, s) = (self.width, self.height, self.stride);
        let px = &self.px;
        by_rows(&mut self.energy, s, |y, out| {
            let row = &px[y * s..y * s + w];
            let up = &px[y.saturating_sub(1) * s..][..w];
            let down = &px[(y + 1).min(h - 1) * s..][..w];
            let out = &mut out[..w];
            for x in 0..w {
                // Steps to each neighbour, not across them: a line one cell wide differs from
                // both sides, which a central difference doesn't see.
                let c = &row[x];
                let (l, r) = (&row[x.saturating_sub(1)], &row[(x + 1).min(w - 1)]);
                let (u, d) = (&up[x], &down[x]);
                let step = |a: &Px, b: &Px| (a.luma - b.luma).abs() + (a.alpha - b.alpha).abs();
                out[x] = (step(c, l) + step(c, r) + step(c, u) + step(c, d)) * 0.5 + c.bonus;
            }
        });
        for y in 1..h {
            let (above, rest) = self.energy[(y - 1) * s..].split_at_mut(s);
            let (above, row) = (&above[..w], &mut rest[..w]);
            if w == 1 {
                row[0] += above[0];
                continue;
            }
            row[0] += above[0].min(above[1]);
            row[w - 1] += above[w - 2].min(above[w - 1]);
            for (e, a) in row[1..w - 1].iter_mut().zip(above.windows(3)) {
                *e += a[0].min(a[1]).min(a[2]);
            }
        }
    }

    /// The pixels left, from the picture the grid was made from: each row takes the cells its
    /// row of cells kept.
    fn gather(&self, picture: &Picture) -> Picture {
        let (w, s, block) = (self.width, self.stride, self.block);
        let gone = (self.stride - w) * block;
        let out_width = self.source_width - gone;
        let mut out = Picture::new(out_width, picture.height);
        by_rows(&mut out.pixels, out_width, |y, row| {
            let cells = &self.px[cell_row(y, block, self.height) * s..][..w];
            let source = &picture.pixels[y * picture.width..(y + 1) * picture.width];
            let mut to = 0;
            for p in cells {
                let xs = block_columns(p.column as usize, s, block, self.source_width);
                row[to..to + xs.len()].copy_from_slice(&source[xs.clone()]);
                to += xs.len();
            }
        });
        out
    }
}

/// The row of cells source row `y` is in.
fn cell_row(y: usize, block: usize, rows: usize) -> usize {
    (y / block).min(rows - 1)
}

/// `picture` with a seam of `block` columns added after each of `removed`'s cell columns in each
/// row of cells (every row lists as many), a blend of that cell and the next.
fn insert(picture: &Picture, removed: &[Vec<u32>], block: usize) -> Picture {
    let added = removed.first().map_or(0, Vec::len);
    let (width, cells) = (picture.width, (picture.width / block).max(1));
    let out_width = width + added * block;
    let mut out = Picture::new(out_width, picture.height);
    let marks: Vec<Vec<bool>> = removed
        .iter()
        .map(|columns| {
            let mut seam = vec![false; cells];
            for &c in columns {
                seam[c as usize] = true;
            }
            seam
        })
        .collect();
    by_rows(&mut out.pixels, out_width, |y, row| {
        let seam = &marks[cell_row(y, block, removed.len())];
        let source = &picture.pixels[y * width..(y + 1) * width];
        let mut to = 0;
        for (c, &after) in seam.iter().enumerate() {
            let xs = block_columns(c, cells, block, width);
            row[to..to + xs.len()].copy_from_slice(&source[xs.clone()]);
            to += xs.len();
            if after {
                let next = (c + 1).min(cells - 1) * block;
                for j in 0..block {
                    let here = source[(c * block + j).min(width - 1)];
                    let there = source[(next + j).min(width - 1)];
                    row[to] = mix(here, there, 0.5);
                    to += 1;
                }
            }
        }
    });
    out
}

/// A common RGB rule for skin in daylight (Kovač, Peer and Solina, 2003), on straight colour.
fn is_skin(r: f32, g: f32, b: f32) -> bool {
    let (r, g, b) = (r * 255.0, g * 255.0, b * 255.0);
    r > 95.0
        && g > 40.0
        && b > 20.0
        && r.max(g).max(b) - r.min(g).min(b) > 15.0
        && (r - g).abs() > 15.0
        && r > g
        && r > b
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    const BLACK: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
    const GREY: [f32; 4] = [1.0, 0.5, 0.5, 0.5];

    /// A flat grey picture with a black and white checker block in columns `from..from + 4`.
    fn block_picture(width: usize, height: usize, from: usize) -> Picture {
        let mut p = Picture::new(width, height);
        for y in 0..height {
            for x in 0..width {
                p.pixels[y * width + x] = if (from..from + 4).contains(&x) {
                    if (x + y) % 2 == 0 { WHITE } else { BLACK }
                } else {
                    GREY
                };
            }
        }
        p
    }

    /// Each row still holds the block's four columns, side by side.
    fn block_intact(p: &Picture) -> bool {
        (0..p.height).all(|y| {
            let row = &p.pixels[y * p.width..(y + 1) * p.width];
            row.windows(4).any(|w| {
                w.iter().all(|&c| c != GREY) && w.windows(2).all(|pair| pair[0] != pair[1])
            })
        })
    }

    #[test]
    fn narrowing_takes_the_flat_parts() {
        let p = block_picture(40, 12, 10);
        for passes in [1, 4, 1000] {
            let carver = Carver {
                passes,
                protect_skin: false,
                detail: 1,
            };
            let out = carver.scale(&p, 12, 12);
            assert_eq!((out.width, out.height), (12, 12));
            assert!(block_intact(&out), "{passes} passes");
        }
    }

    #[test]
    fn widening_adds_flat_parts() {
        let p = block_picture(20, 10, 6);
        let carver = Carver {
            passes: 8,
            protect_skin: false,
            detail: 1,
        };
        let out = carver.scale(&p, 70, 10);
        assert_eq!((out.width, out.height), (70, 10));
        assert!(block_intact(&out));
        let block = out.pixels.iter().filter(|&&c| c != GREY).count();
        assert_eq!(block, 4 * 10, "no seam went through the block");
    }

    #[test]
    fn height_carves_the_transposed_picture() {
        let p = block_picture(12, 40, 4).transposed();
        let carver = Carver {
            passes: 3,
            protect_skin: false,
            detail: 1,
        };
        let out = carver.scale(&p, 40, 9).transposed();
        assert_eq!((out.width, out.height), (9, 40));
        assert!(block_intact(&out));
    }

    /// Removal keeps each row's pixels in order, and any number of seams down to one column.
    #[test]
    fn rows_keep_their_order() {
        let mut p = Picture::new(30, 8);
        for (i, px) in p.pixels.iter_mut().enumerate() {
            let v = ((i * 7919) % 101) as f32 / 100.0;
            *px = [1.0, v, (i % 30) as f32, 0.0];
        }
        let carver = Carver {
            passes: 5,
            protect_skin: false,
            detail: 1,
        };
        for width in [1, 2, 17, 29] {
            let out = carver.scale(&p, width, 8);
            for y in 0..8 {
                let row = &out.pixels[y * width..(y + 1) * width];
                assert!(row.windows(2).all(|w| w[0][2] < w[1][2]), "row {y}");
            }
        }
    }

    #[test]
    fn skin_is_protected() {
        // A skin coloured block among flat grey with a faint ramp: without protection the ramp
        // and the block are alike to the seams.
        let skin = [1.0, 0.85, 0.6, 0.45];
        let mut p = Picture::new(30, 6);
        for y in 0..6 {
            for x in 0..30 {
                p.pixels[y * 30 + x] = if (12..18).contains(&x) {
                    skin
                } else {
                    [1.0, 0.5, 0.5, 0.5]
                };
            }
        }
        let carver = Carver {
            passes: 30,
            protect_skin: true,
            detail: 1,
        };
        let out = carver.scale(&p, 8, 6);
        let kept = out.pixels.iter().filter(|&&c| c == skin).count();
        assert_eq!(kept, 6 * 6);
    }

    /// A grey picture with a white stripe in columns `from..from + 4`.
    fn stripe_picture(width: usize, height: usize, from: usize) -> Picture {
        let mut p = Picture::new(width, height);
        for (i, px) in p.pixels.iter_mut().enumerate() {
            *px = if (from..from + 4).contains(&(i % width)) {
                WHITE
            } else {
                GREY
            };
        }
        p
    }

    /// At half and quarter detail sizes are still exact, whole blocks go, and the stripe stays,
    /// whether or not the width divides into blocks.
    #[test]
    fn blocks_keep_detail_and_exact_sizes() {
        for detail in [2, 4] {
            for (width, target) in [(40, 13), (41, 13), (43, 70), (40, 97)] {
                let p = stripe_picture(width, 10, 8);
                let carver = Carver {
                    passes: 6,
                    protect_skin: false,
                    detail,
                };
                let out = carver.scale(&p, target, 10);
                let at = format!("detail {detail}, {width} to {target}");
                assert_eq!((out.width, out.height), (target, 10), "{at}");
                for y in 0..10 {
                    let white = (0..target).filter(|&x| out.at(x, y) == WHITE).count();
                    assert_eq!(white, 4, "{at}, row {y}");
                }
            }
        }
    }

    #[test]
    fn resize_and_centre() {
        let p = block_picture(8, 4, 2);
        assert_eq!(p.resized(8, 4), p);
        let big = p.resized(16, 8);
        assert_eq!((big.width, big.height), (16, 8));
        let c = p.centred(12, 4);
        assert_eq!(c.at(0, 0), [0.0; 4]);
        assert_eq!(c.at(2, 1), p.at(0, 1));
        let cropped = p.centred(4, 2);
        assert_eq!(cropped.at(0, 0), p.at(2, 1));
    }
}
