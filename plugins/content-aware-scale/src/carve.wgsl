// Seam carving in compute stages, for one direction of one picture. The picture is a grid of
// cells (a pixel, or a block of them at half and quarter detail) in lines the seams cross: a
// seam takes one cell from every line. `idx` holds, for each cell left in a line, the column it
// had when the carve began; a pass finds `seams` seams that don't touch and closes `idx` up.
//
// The stages of a pass, in order: energy, cumulate, rank, starts, march, apply. cumulate and
// march go line by line, each line reading the one before, so their workgroups loop over lines
// with a barrier between them: no dispatch per line.

struct Params {
    // Cells in a line when the carve began: the row length of every buffer.
    stride: u32,
    lines: u32,
    // Cells in a line now.
    width: u32,
    // Columns a seam may take: all but a wider last cell.
    open: u32,
    // Seams this pass.
    seams: u32,
    // The row length of `seam`.
    seam_stride: u32,
    block: u32,
    // 0: lines are rows. 1: lines are columns.
    axis: u32,
    // The source picture's pixels along a line, and its lines of pixels.
    src_len: u32,
    src_other: u32,
    grow: u32,
    protect_skin: u32,
    // cumulate: the first line of this dispatch's band.
    row: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
// Per cell of the source grid: luma, and alpha plus SKIN_MARK where the cell is skin.
@group(0) @binding(1) var<storage, read_write> feat: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> idx_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> idx_out: array<u32>;
// Each cell's energy.
@group(0) @binding(4) var<storage, read_write> cost: array<f32>;
// Per line, the columns of this pass's seams, rising.
@group(0) @binding(5) var<storage, read_write> seam: array<u32>;
// Per column of the last line, whether a seam starts there.
@group(0) @binding(6) var<storage, read_write> sel: array<u32>;
// Each cell's cheapest seam from the first line: its energy and every cell's before it.
@group(0) @binding(7) var<storage, read_write> total: array<f32>;
@group(1) @binding(0) var src: texture_2d<f32>;

const SKIN_MARK: f32 = 16.0;
// Energy a skin coloured cell gains: more than any edge, so seams cross skin last.
const SKIN_ENERGY: f32 = 4.0;
const THREADS: u32 = 256u;

fn src_px(along: u32, other: u32) -> vec4<f32> {
    let p = select(vec2<u32>(other, along), vec2<u32>(along, other), P.axis == 0u);
    return textureLoad(src, vec2<i32>(p), 0);
}

// The source pixels of cell `c` of `cells` along `len` pixels; the last takes what's left over.
fn cell_pixels(c: u32, cells: u32, len: u32) -> vec2<u32> {
    return vec2<u32>(c * P.block, select((c + 1u) * P.block, len, c + 1u == cells));
}

// A common RGB rule for skin in daylight (Kovac, Peer and Solina, 2003), on straight colour.
fn is_skin(c: vec3<f32>) -> bool {
    let v = c * 255.0;
    let high = max(v.r, max(v.g, v.b));
    let low = min(v.r, min(v.g, v.b));
    return v.r > 95.0 && v.g > 40.0 && v.b > 20.0 && high - low > 15.0
        && abs(v.r - v.g) > 15.0 && v.r > v.g && v.r > v.b;
}

// `x`, or 0 if it is infinite or not a number: one such cost would break the ranking.
fn finite(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    return select(x, 0.0, (bits & 0x7f800000u) == 0x7f800000u);
}

@compute @workgroup_size(8, 8)
fn features(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    let v = id.y;
    if u >= P.stride || v >= P.lines {
        return;
    }
    let along = cell_pixels(u, P.stride, P.src_len);
    let across = cell_pixels(v, P.lines, P.src_other);
    var sum = vec4<f32>(0.0);
    for (var o = across.x; o < across.y; o++) {
        for (var a = along.x; a < along.y; a++) {
            sum += src_px(a, o);
        }
    }
    let c = sum / f32((along.y - along.x) * (across.y - across.x));
    let luma = clamp(finite(dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114))), -1.0e6, 1.0e6);
    var alpha = clamp(finite(c.a), 0.0, 4.0);
    if P.protect_skin != 0u && c.a > 0.0 && is_skin(c.rgb) {
        alpha += SKIN_MARK;
    }
    let i = v * P.stride + u;
    feat[i] = vec2<f32>(luma, alpha);
    idx_in[i] = u;
}

fn cell(u: u32, v: u32) -> vec2<f32> {
    let line = v * P.stride;
    return feat[line + idx_in[line + u]];
}

fn alpha_of(f: vec2<f32>) -> f32 {
    return select(f.y, f.y - SKIN_MARK, f.y >= SKIN_MARK * 0.5);
}

fn change(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return abs(a.x - b.x) + abs(alpha_of(a) - alpha_of(b));
}

// Steps to each neighbour, not across them: a line one cell wide differs from both sides.
@compute @workgroup_size(8, 8)
fn energy(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    let v = id.y;
    if u >= P.width || v >= P.lines {
        return;
    }
    let c = cell(u, v);
    let l = cell(max(u, 1u) - 1u, v);
    let r = cell(min(u + 1u, P.width - 1u), v);
    let up = cell(u, max(v, 1u) - 1u);
    let down = cell(u, min(v + 1u, P.lines - 1u));
    let bonus = select(0.0, SKIN_ENERGY, c.y >= SKIN_MARK * 0.5);
    cost[v * P.stride + u] =
        (change(c, l) + change(c, r) + change(c, up) + change(c, down)) * 0.5 + bonus;
}

// A band of `BAND` lines in one dispatch, the next band in the next. A workgroup owns `TILE`
// columns and works on `BAND` more each side, a thread to a column, in memory of its own: what
// it can't know of the columns beyond those spoils one more column a line, and reaches the
// columns it owns only after the band's last line.
const BAND: u32 = 32u;
const TILE: u32 = 192u;
const NEVER: f32 = 1.0e30;
var<workgroup> held: array<f32, 512>;

@compute @workgroup_size(256)
fn cumulate(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let column = i32(group.x * TILE + thread) - i32(BAND);
    let inside = column >= 0 && column < i32(P.width);
    let owned = inside && thread >= BAND && thread < BAND + TILE;
    let u = u32(max(column, 0));
    var before = NEVER;
    if inside {
        if P.row == 0u {
            before = cost[u];
            if owned {
                total[u] = before;
            }
        } else {
            before = total[(P.row - 1u) * P.stride + u];
        }
    }
    held[thread] = before;
    workgroupBarrier();
    var now = 0u;
    let stop = min(P.row + BAND, P.lines);
    for (var v = max(P.row, 1u); v < stop; v++) {
        var value = NEVER;
        if inside {
            var least = held[now + thread];
            if thread > 0u {
                least = min(least, held[now + thread - 1u]);
            }
            if thread < THREADS - 1u {
                least = min(least, held[now + thread + 1u]);
            }
            value = cost[v * P.stride + u] + least;
            if owned {
                total[v * P.stride + u] = value;
            }
        }
        now = THREADS - now;
        held[now + thread] = value;
        workgroupBarrier();
    }
}

// Marks the `seams` cheapest ends in the last line; equal costs go to the lower column.
@compute @workgroup_size(64)
fn rank(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    if u >= P.open {
        return;
    }
    let last = (P.lines - 1u) * P.stride;
    let mine = total[last + u];
    var cheaper = 0u;
    for (var x = 0u; x < P.open; x++) {
        let other = total[last + x];
        if other < mine || (other == mine && x < u) {
            cheaper++;
        }
    }
    sel[u] = u32(cheaper < P.seams);
}

// Lists the marked columns in order: the seams' ends.
@compute @workgroup_size(64)
fn starts(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    if u >= P.open || sel[u] == 0u {
        return;
    }
    var before = 0u;
    for (var x = 0u; x < u; x++) {
        before += sel[x];
    }
    seam[(P.lines - 1u) * P.seam_stride + min(before, P.seams - 1u)] = u;
}

// Traces every seam up from its end, a line at a time, each to the cheapest of the three cells
// above it. A seam moves towards a neighbour only with three cells between them, so that
// whatever the neighbour does they stay in order and never share a cell.
@compute @workgroup_size(256)
fn march(@builtin(local_invocation_index) thread: u32) {
    let k = P.seams;
    let run = (k + THREADS - 1u) / THREADS;
    let first = min(thread * run, k);
    let stop = min(first + run, k);
    for (var n = 1u; n < P.lines; n++) {
        let v = P.lines - 1u - n;
        let below = (v + 1u) * P.seam_stride;
        let here = v * P.seam_stride;
        let line = v * P.stride;
        for (var j = first; j < stop; j++) {
            let c = seam[below + j];
            var best = c;
            var least = total[line + c];
            if c > 0u {
                var free = true;
                if j > 0u {
                    free = seam[below + j - 1u] + 2u < c;
                }
                let left = total[line + c - 1u];
                if free && left < least {
                    least = left;
                    best = c - 1u;
                }
            }
            if c + 1u < P.open {
                var free = true;
                if j + 1u < k {
                    free = seam[below + j + 1u] > c + 2u;
                }
                let right = total[line + c + 1u];
                if free && right < least {
                    least = right;
                    best = c + 1u;
                }
            }
            seam[here + j] = best;
        }
        storageBarrier();
    }
}

// Closes each line up over its seams.
@compute @workgroup_size(8, 8)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    let v = id.y;
    if u >= P.width - P.seams || v >= P.lines {
        return;
    }
    let seams = v * P.seam_stride;
    // How many seams lie at or before the cell that lands on `u`: seam `j` is at
    // `seam[j]`, which closes up to `seam[j] - j`.
    var lo = 0u;
    var hi = P.seams;
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if seam[seams + mid] - mid <= u {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let line = v * P.stride;
    idx_out[line + u] = idx_in[line + u + lo];
}
