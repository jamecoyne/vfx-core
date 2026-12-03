// Seam carving in compute stages, for one direction of one picture. The picture is a grid of
// cells (a pixel, or a block of them at half and quarter detail) in lines the seams cross: a
// seam takes one cell from every line. `idx` holds, for each cell left in a line, the column it
// had when the carve began; a pass finds `seams` seams that don't touch and closes `idx` up.
//
// The stages of a pass, in order: energy, cumulate, join, rank, starts, march, spread, apply.
//
// What costs time is a thread doing one thing after another, far more than how many threads
// there are: cumulate and march go line by line, each line reading the one before. So both work
// from the middle line: cumulate down to it from the first line and up to it from the last, and
// march from a seam's cell there to both ends, which halves the lines a thread goes through.
//
// Everything a seam depends on is a whole number, from the cells' levels on, so the CPU carver
// (`carve.rs`, which follows this file stage by stage) finds the same seams to the pixel.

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
    // 255 where the picture is 8 bits a channel, 65535 where it is floats.
    quantum: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
// Per cell of the source grid: luma in the low 16 bits, alpha in the next 8, then SKIN_BIT.
@group(0) @binding(1) var<storage, read_write> feat: array<u32>;
@group(0) @binding(2) var<storage, read_write> idx_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> idx_out: array<u32>;
// Each cell's energy. After cumulate its first line holds what `join` writes.
@group(0) @binding(4) var<storage, read_write> cost: array<u32>;
// Per line, the columns of this pass's seams, rising.
@group(0) @binding(5) var<storage, read_write> seam: array<u32>;
// Per column, whether a seam crosses the middle there.
@group(0) @binding(6) var<storage, read_write> sel: array<u32>;
// Each cell's cheapest seam from the first line, for the lines above the middle, and from the
// last line for the rest: its energy and every cell's on the way.
@group(0) @binding(7) var<storage, read_write> total: array<u32>;
@group(1) @binding(0) var src: texture_2d<f32>;

const SKIN_BIT: u32 = 0x1000000u;
// Energy a skin coloured cell gains: more than any edge, so seams cross skin last.
const SKIN_ENERGY: u32 = 0x20000u;
// More than any seam's cost: a cell's energy is under 2^18, and a picture has under 2^14 lines.
const NEVER: u32 = 0xffffffffu;
const THREADS: u32 = 256u;

fn src_px(along: u32, other: u32) -> vec4<f32> {
    let p = select(vec2<u32>(other, along), vec2<u32>(along, other), P.axis == 0u);
    return textureLoad(src, vec2<i32>(p), 0);
}

// The source pixels of cell `c` of `cells` along `len` pixels; the last takes what's left over.
fn cell_pixels(c: u32, cells: u32, len: u32) -> vec2<u32> {
    return vec2<u32>(c * P.block, select((c + 1u) * P.block, len, c + 1u == cells));
}

// A common RGB rule for skin in daylight (Kovac, Peer and Solina, 2003), on 8 bit levels.
fn is_skin(c: vec3<u32>) -> bool {
    let high = max(c.r, max(c.g, c.b));
    let low = min(c.r, min(c.g, c.b));
    return c.r > 95u && c.g > 40u && c.b > 20u && high - low > 15u
        && max(c.r, c.g) - min(c.r, c.g) > 15u && c.r > c.g && c.r > c.b;
}

// A pixel as whole levels, 0 to `quantum`. A float that is infinite or not a number counts as 0.
fn levels(c: vec4<f32>) -> vec4<u32> {
    if P.quantum == 255u {
        return vec4<u32>(round(c * 255.0));
    }
    let bits = bitcast<vec4<u32>>(c);
    let finite = (bits & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u);
    let unit = clamp(select(vec4<f32>(0.0), c, finite), vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<u32>(round(unit * 65535.0));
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
    var sum = vec4<u32>(0u);
    for (var o = across.x; o < across.y; o++) {
        for (var a = along.x; a < along.y; a++) {
            sum += levels(src_px(a, o));
        }
    }
    // The cell's mean, as 8 bit levels.
    var mean = sum / vec4<u32>((along.y - along.x) * (across.y - across.x));
    if P.quantum != 255u {
        mean = mean >> vec4<u32>(8u);
    }
    var packed = (77u * mean.r + 150u * mean.g + 29u * mean.b) | (mean.a << 16u);
    if P.protect_skin != 0u && mean.a > 0u && is_skin(mean.rgb) {
        packed |= SKIN_BIT;
    }
    let i = v * P.stride + u;
    feat[i] = packed;
    idx_in[i] = u;
}

fn cell(u: u32, v: u32) -> u32 {
    let line = v * P.stride;
    return feat[line + idx_in[line + u]];
}

fn apart(a: u32, b: u32) -> u32 {
    return max(a, b) - min(a, b);
}

// How far two cells are apart: in luma, and in alpha on the same scale.
fn change(a: u32, b: u32) -> u32 {
    return apart(a & 0xffffu, b & 0xffffu) + 256u * apart((a >> 16u) & 0xffu, (b >> 16u) & 0xffu);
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
    let bonus = select(0u, SKIN_ENERGY, (c & SKIN_BIT) != 0u);
    cost[v * P.stride + u] =
        ((change(c, l) + change(c, r) + change(c, up) + change(c, down)) >> 3u) + bonus;
}

// The lines above the middle: seams are joined, and start, on the last of them.
fn upper() -> u32 {
    return (P.lines + 1u) / 2u;
}

// A band of `BAND` lines in one dispatch, the next band in the next; the workgroups with
// `group.y` 0 go down from the first line and the others up from the last. A workgroup owns
// `TILE` columns and works on `BAND` more each side, a thread to a column, in memory of its
// own: what it can't know of the columns beyond those spoils one more column a line, and
// reaches the columns it owns only after the band's last line.
const BAND: u32 = 64u;
const TILE: u32 = 128u;
var<workgroup> held: array<u32, 512>;

// The line `step` lines in from the first (or, going `up`, from the last).
fn line_of(step: u32, up: bool) -> u32 {
    return select(step, P.lines - 1u - step, up) * P.stride;
}

@compute @workgroup_size(256)
fn cumulate(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let up = group.y == 1u;
    let steps = select(upper(), P.lines - upper(), up);
    let column = i32(group.x * TILE + thread) - i32(BAND);
    let inside = column >= 0 && column < i32(P.width) && P.row < steps;
    let owned = inside && thread >= BAND && thread < BAND + TILE;
    let u = u32(max(column, 0));
    var before = NEVER;
    if inside {
        if P.row == 0u {
            before = cost[line_of(0u, up) + u];
            if owned {
                total[line_of(0u, up) + u] = before;
            }
        } else {
            before = total[line_of(P.row - 1u, up) + u];
        }
    }
    held[thread] = before;
    workgroupBarrier();
    var now = 0u;
    // The same for every workgroup, as a loop with a barrier has to be.
    let stop = min(P.row + BAND, upper());
    for (var step = max(P.row, 1u); step < stop; step++) {
        var value = NEVER;
        if inside && step < steps {
            var least = held[now + thread];
            if thread > 0u {
                least = min(least, held[now + thread - 1u]);
            }
            if thread < THREADS - 1u {
                least = min(least, held[now + thread + 1u]);
            }
            let cell = line_of(step, up) + u;
            value = cost[cell] + least;
            if owned {
                total[cell] = value;
            }
        }
        now = THREADS - now;
        held[now + thread] = value;
        workgroupBarrier();
    }
}

// The cheapest seam through each cell of the middle line, into the first line of `cost`: the
// way to it from the first line and the cheapest way on to the last.
@compute @workgroup_size(64)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    if u >= P.open {
        return;
    }
    let middle = upper() - 1u;
    var whole = total[middle * P.stride + u];
    if upper() < P.lines {
        let below = upper() * P.stride;
        var least = total[below + u];
        if u > 0u {
            least = min(least, total[below + u - 1u]);
        }
        if u + 1u < P.open {
            least = min(least, total[below + u + 1u]);
        }
        whole += least;
    }
    cost[u] = whole;
}

// Marks the `seams` cheapest cells of the middle line; equal costs go to the lower column.
@compute @workgroup_size(64)
fn rank(@builtin(global_invocation_id) id: vec3<u32>) {
    let u = id.x;
    if u >= P.open {
        return;
    }
    let mine = cost[u];
    var cheaper = 0u;
    for (var x = 0u; x < P.open; x++) {
        let other = cost[x];
        if other < mine || (other == mine && x < u) {
            cheaper++;
        }
    }
    sel[u] = u32(cheaper < P.seams);
}

// Lists the marked columns in order: where the seams cross the middle line.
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
    seam[(upper() - 1u) * P.seam_stride + min(before, P.seams - 1u)] = u;
}

// Traces a seam from its cell in the middle line to the first line (`id.y` 0) or to the last,
// each line to the cheapest of the three cells next to it there: a thread to each half of a
// seam and none waiting for another. Seams in order stay in order, but two may come to share
// cells.
@compute @workgroup_size(64)
fn march(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if j >= P.seams {
        return;
    }
    let down = id.y == 1u;
    let middle = upper() - 1u;
    let steps = select(middle, P.lines - upper(), down);
    var c = seam[middle * P.seam_stride + j];
    for (var n = 1u; n <= steps; n++) {
        let v = select(middle - n, middle + n, down);
        let line = v * P.stride;
        var best = c;
        var least = total[line + c];
        if c > 0u {
            let left = total[line + c - 1u];
            if left < least {
                least = left;
                best = c - 1u;
            }
        }
        if c + 1u < P.open {
            let right = total[line + c + 1u];
            if right < least {
                best = c + 1u;
            }
        }
        c = best;
        seam[v * P.seam_stride + j] = c;
    }
}

// Moves the seams of a line apart, a thread to a line: each to the first column after the seam
// before it, and no further right than leaves room for the seams after it.
@compute @workgroup_size(64)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if v >= P.lines {
        return;
    }
    let seams = v * P.seam_stride;
    let room = i32(P.open) - i32(P.seams);
    var last = -1;
    for (var j = 0u; j < P.seams; j++) {
        let at = clamp(i32(seam[seams + j]), last + 1, room + i32(j));
        seam[seams + j] = u32(at);
        last = at;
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
