//! Seam carving (Avidan and Shamir, 2007): a picture loses or gains width one connected path
//! of pixels at a time, top to bottom, chosen where the picture changes least. Height is width
//! carved on the transposed picture.
//!
//! Each pass works out the energy and its cumulative minimum once, then takes several seams
//! that don't touch from that one map, so `passes` trades exactness (one seam a pass) for speed.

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
        if width < picture.width {
            let mut grid = Grid::new(self, picture);
            grid.remove(picture.width - width, self.passes, None);
            grid.gather(picture)
        } else {
            self.grow(picture, width)
        }
    }

    /// Adds seams where removing them would have cost least, each a blend of its neighbours.
    /// More than half the width again goes in rounds, so a round doesn't stretch the same seams.
    fn grow(&self, picture: &Picture, width: usize) -> Picture {
        let total = width - picture.width;
        let mut out = picture.clone();
        let mut added = 0;
        while added < total {
            let step = (total - added).min((out.width / 2).max(1));
            let passes = (self.passes * step).div_ceil(total).max(1);
            let mut removed = vec![Vec::new(); out.height];
            let mut grid = Grid::new(self, &out);
            grid.remove(step, passes, Some(&mut removed));
            out = insert(&out, &removed);
            added += step;
        }
        out
    }
}

/// The columns of a picture left after carving: per row, the source column of each pixel,
/// `width` of them in a row of `stride`.
struct Grid {
    width: usize,
    height: usize,
    stride: usize,
    columns: Vec<u32>,
    /// Per source pixel: luma, alpha and the skin bonus.
    luma: Vec<f32>,
    alpha: Vec<f32>,
    bonus: Vec<f32>,
    energy: Vec<f32>,
    /// `pass + 1` where a seam of that pass runs.
    taken: Vec<u32>,
    pass: u32,
}

impl Grid {
    fn new(carver: &Carver, picture: &Picture) -> Self {
        let (width, height) = (picture.width, picture.height);
        let mut luma = Vec::with_capacity(width * height);
        let mut alpha = Vec::with_capacity(width * height);
        let mut bonus = Vec::with_capacity(width * height);
        for &[a, r, g, b] in &picture.pixels {
            luma.push(0.299 * r + 0.587 * g + 0.114 * b);
            alpha.push(a);
            bonus.push(if carver.protect_skin && a > 0.0 && is_skin(r, g, b) {
                SKIN
            } else {
                0.0
            });
        }
        let columns = (0..height)
            .flat_map(|_| 0..width as u32)
            .collect::<Vec<_>>();
        Self {
            width,
            height,
            stride: width,
            columns,
            luma,
            alpha,
            bonus,
            energy: vec![0.0; width * height],
            taken: vec![0; width * height],
            pass: 0,
        }
    }

    /// Removes `count` seams in up to `passes` passes (at least one seam each). With
    /// `removed`, records each seam's source column per row.
    fn remove(&mut self, count: usize, passes: usize, mut removed: Option<&mut Vec<Vec<u32>>>) {
        let count = count.min(self.width - 1);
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
            let last = (h - 1) * s;
            order.clear();
            order.extend(0..w);
            let energy = &self.energy;
            order.sort_by(|&a, &b| energy[last + a].total_cmp(&energy[last + b]));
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
                    for x in below.saturating_sub(1)..=(below + 1).min(w - 1) {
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
                        removed[y].push(self.columns[y * s + x]);
                    }
                }
                found += 1;
            }
            // The cheapest start always makes a whole seam, so every pass takes one.
            debug_assert!(found > 0);
            for y in 0..h {
                let row = y * s;
                let mut to = row;
                for from in row..row + w {
                    if self.taken[from] != stamp {
                        self.columns[to] = self.columns[from];
                        self.taken[to] = self.taken[from];
                        to += 1;
                    }
                }
            }
            self.width -= found;
            left -= found;
        }
    }

    /// Fills `energy` with each pixel's gradient, then each pixel's cheapest seam from the top.
    fn cumulative_energy(&mut self) {
        let (w, h, s) = (self.width, self.height, self.stride);
        let source = |y: usize, x: usize| y * s + self.columns[y * s + x] as usize;
        for y in 0..h {
            let (up, down) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let (l, r) = (
                    source(y, x.saturating_sub(1)),
                    source(y, (x + 1).min(w - 1)),
                );
                let (u, d) = (source(up, x), source(down, x));
                let here = source(y, x);
                self.energy[y * s + x] = (self.luma[r] - self.luma[l]).abs()
                    + (self.luma[d] - self.luma[u]).abs()
                    + (self.alpha[r] - self.alpha[l]).abs()
                    + (self.alpha[d] - self.alpha[u]).abs()
                    + self.bonus[here];
            }
        }
        for y in 1..h {
            let (above, row) = ((y - 1) * s, y * s);
            for x in 0..w {
                let mut least = self.energy[above + x];
                if x > 0 {
                    least = least.min(self.energy[above + x - 1]);
                }
                if x + 1 < w {
                    least = least.min(self.energy[above + x + 1]);
                }
                self.energy[row + x] += least;
            }
        }
    }

    /// The pixels left, from the picture the grid was made from.
    fn gather(&self, picture: &Picture) -> Picture {
        let mut out = Picture::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let column = self.columns[y * self.stride + x] as usize;
                out.pixels[y * self.width + x] = picture.at(column, y);
            }
        }
        out
    }
}

/// `picture` with a pixel added after each of `removed`'s columns in each row (every row lists
/// as many), a blend of that column and the next.
fn insert(picture: &Picture, removed: &[Vec<u32>]) -> Picture {
    let added = removed.first().map_or(0, Vec::len);
    let width = picture.width + added;
    let mut out = Picture::new(width, picture.height);
    let mut seam = vec![false; picture.width];
    for (y, columns) in removed.iter().enumerate() {
        seam.fill(false);
        for &c in columns {
            seam[c as usize] = true;
        }
        let mut to = y * width;
        for (x, &after) in seam.iter().enumerate() {
            let here = picture.at(x, y);
            out.pixels[to] = here;
            to += 1;
            if after {
                let next = picture.at((x + 1).min(picture.width - 1), y);
                out.pixels[to] = mix(here, next, 0.5);
                to += 1;
            }
        }
    }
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
        };
        let out = carver.scale(&p, 8, 6);
        let kept = out.pixels.iter().filter(|&&c| c == skin).count();
        assert_eq!(kept, 6 * 6);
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
