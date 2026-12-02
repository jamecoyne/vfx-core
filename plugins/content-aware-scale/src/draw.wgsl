// The pictures of a GPU carve, drawn as fullscreen passes: `gather` draws what a carve left (or
// grew), and `blit` resizes or centres a picture. Pixels are read with `textureLoad`, so any
// float format works.

struct Params {
    stride: u32,
    lines: u32,
    // gather: cells left in a line.
    width: u32,
    open: u32,
    seams: u32,
    seam_stride: u32,
    block: u32,
    axis: u32,
    src_len: u32,
    src_other: u32,
    grow: u32,
    protect_skin: u32,
}

// What `blit` reads in the same 64 bytes.
struct Blit {
    src: vec2<u32>,
    dst: vec2<u32>,
    // 0: a bilinear resize, sampling at pixel centres. 1: centred, transparent around.
    mode: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> idx: array<u32>;
@group(1) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn src_px(along: u32, other: u32) -> vec4<f32> {
    let p = select(vec2<u32>(other, along), vec2<u32>(along, other), P.axis == 0u);
    return textureLoad(src, vec2<i32>(p), 0);
}

@fragment
fn gather(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<u32>(position.xy);
    let along = select(p.y, p.x, P.axis == 0u);
    let other = select(p.x, p.y, P.axis == 0u);
    let b = P.block;
    let line = min(other / b, P.lines - 1u) * P.stride;
    if P.grow == 0u {
        // Each cell left, in order. The last may be wider than a block.
        let u = min(along / b, P.width - 1u);
        return src_px(idx[line + u] * b + (along - u * b), other);
    }
    // Every cell of the source in order, and after each one a seam took, a blend of it and the
    // next. Cell `c` with `i` kept cells before it lands on `2c - i`.
    let cells = 2u * P.stride - P.width;
    let u = min(along / b, cells - 1u);
    let within = along - u * b;
    var lo = 0u;
    var hi = P.width;
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if 2u * idx[line + mid] - mid <= u {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    // The last kept cell at or before `u`, and where it landed; -1 for none.
    var kept = -1;
    var landed = -1;
    if lo > 0u {
        kept = i32(idx[line + lo - 1u]);
        landed = 2 * kept - i32(lo - 1u);
    }
    let past = i32(u) - landed;
    if past == 0 {
        return src_px(u32(kept) * b + within, other);
    }
    let c = u32(kept + 1 + (past - 1) / 2);
    if ((past - 1) & 1) == 0 {
        return src_px(c * b + within, other);
    }
    let last = P.src_len - 1u;
    let next = min(c + 1u, P.stride - 1u) * b;
    let here = src_px(min(c * b + within, last), other);
    let there = src_px(min(next + within, last), other);
    return mix(here, there, 0.5);
}

@group(0) @binding(0) var<uniform> B: Blit;

fn texel(x: u32, y: u32) -> vec4<f32> {
    return textureLoad(src, vec2<i32>(i32(x), i32(y)), 0);
}

@fragment
fn blit(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<u32>(position.xy);
    if B.mode == 1u {
        let offset = vec2<i32>(B.dst / 2u) - vec2<i32>(B.src / 2u);
        let s = vec2<i32>(p) - offset;
        if s.x < 0 || s.y < 0 || s.x >= i32(B.src.x) || s.y >= i32(B.src.y) {
            return vec4<f32>(0.0);
        }
        return textureLoad(src, s, 0);
    }
    let size = vec2<f32>(B.src);
    let at = clamp((vec2<f32>(p) + 0.5) * size / vec2<f32>(B.dst) - 0.5, vec2<f32>(0.0), size - 1.0);
    let a = vec2<u32>(floor(at));
    let b = min(a + 1u, B.src - 1u);
    let t = at - floor(at);
    let top = mix(texel(a.x, a.y), texel(b.x, a.y), t.x);
    let bottom = mix(texel(a.x, b.y), texel(b.x, b.y), t.x);
    return mix(top, bottom, t.y);
}
