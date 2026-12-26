// Overlay and the mattes (output_pass.rs), compiled after swarm_pass.wgsl in one module.
// The composite holds pixels as the host stores them, so `host_pixel` only packs them.

const MASKED: u32 = 16u;

// Any other shape is a fill.
const MARK_FRAME: u32 = 1u;
const MARK_GLYPH: u32 = 2u;

@group(0) @binding(6) var mask: texture_2d<f32>;
@group(0) @binding(7) var glyphs: texture_2d<f32>;
// Row 0 for canvas columns, row 1 for rows: the first grid cell and the next one's
// weight.
@group(0) @binding(8) var mask_samples: texture_2d<f32>;

struct Mark {
    @location(0) rect: vec4<i32>,
    @location(1) color: vec4<f32>,
    // The shape, the glyph's first atlas column, the output pixels a font pixel takes, and
    // how many windows the mark lies over.
    @location(2) shape: vec4<u32>,
}

struct MarkVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) rect: vec4<i32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) shape: vec4<u32>,
}

// `c` rounded as the CPU rounds a host's 8 bit levels; deeper canvases keep every bit.
fn stored(c: vec4<f32>) -> vec4<f32> {
    if g.depth == 0u {
        return floor(clamp(c, vec4(0.0), vec4(1.0)) * 255.0 + 0.5) / 255.0;
    }
    return c;
}

fn mask_cell(cell: vec2<i32>) -> f32 {
    return textureLoad(mask, clamp(cell, vec2(0), g.mask_size - 1), 0).r;
}

// The mask's bilinear sample at the centre of canvas pixel `p`, in the unmirrored frame.
fn coverage(p: vec2<i32>) -> f32 {
    let x = select(p.x, g.canvas.x - 1 - p.x, has(MIRRORED));
    let column = textureLoad(mask_samples, vec2(x, 0), 0).rg;
    let row = textureLoad(mask_samples, vec2(p.y, 1), 0).rg;
    let c = vec2<i32>(vec2(column.x, row.x));
    let t = vec2(column.y, row.y);
    let top = mask_cell(c) * (1.0 - t.x) + mask_cell(c + vec2(1, 0)) * t.x;
    let bottom = mask_cell(c + vec2(0, 1)) * (1.0 - t.x) + mask_cell(c + vec2(1, 1)) * t.x;
    return top * (1.0 - t.y) + bottom * t.y;
}

// The frame under the marks, cut out by the motion mask when MASKED is set. Straight
// pixels lose alpha only.
@fragment
fn fs_marks_backdrop(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy);
    var c = frame_at(p);
    if has(MASKED) {
        let k = coverage(p);
        if k <= 0.0 {
            return vec4(0.0);
        }
        if k < 1.0 && has(STRAIGHT) {
            c.a *= k;
        } else if k < 1.0 {
            c *= k;
        }
    }
    return stored(c);
}

// The corners `vs_body` leaves out, or the whole window in quarters where it draws nothing.
@vertex
fn vs_corners(@builtin(vertex_index) vertex: u32, i: WindowInstance) -> Varyings {
    let size = vec2<f32>(i.window.zw);
    var columns = between_corners(i.window.z);
    var rows = between_corners(i.window.w);
    if g.inner_coverage < 1.0 {
        columns = vec2(floor(size.x * 0.5));
        rows = vec2(floor(size.y * 0.5));
    }
    let far = vec2((vertex / 6u) % 2u, vertex / 12u) == vec2(1u);
    let low = select(vec2(0.0), vec2(columns.y, rows.y), far);
    let high = select(vec2(columns.x, rows.x), size, far);
    let pixel = vec2<f32>(i.window.xy) + mix(low, high, unit_corner(vertex));
    return varyings(pixel, i);
}

// Writes depth alone, where the rounded corner covers at least half the pixel.
@fragment
fn fs_corners(v: Varyings) -> @location(0) vec4<f32> {
    if window_coverage(v.window, vec2<i32>(v.position.xy)) < 0.5 {
        discard;
    }
    return vec4(0.0);
}

// Half a step nearer than the last window under the mark (`varyings` in swarm_pass.wgsl), so
// the depth test rejects what newer windows cover.
@vertex
fn vs_mark(@builtin(vertex_index) vertex: u32, m: Mark) -> MarkVaryings {
    let pixel = vec2<f32>(m.rect.xy) + unit_corner(vertex) * vec2<f32>(m.rect.zw);
    let ndc = pixel / vec2<f32>(g.canvas) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let z = 1.0 - (f32(m.shape.w) + 0.5) / f32(g.window_count + 1u);
    return MarkVaryings(vec4(ndc, z, 1.0), m.rect, m.color, m.shape);
}

@fragment
fn fs_mark(v: MarkVaryings) -> @location(0) vec4<f32> {
    let p = vec2<i32>(v.position.xy);
    if v.shape.x == MARK_FRAME {
        return stored(frame_at(p));
    }
    if v.shape.x == MARK_GLYPH {
        let font_pixel = (p - v.rect.xy) / i32(v.shape.z);
        let texel = vec2(i32(v.shape.y) + font_pixel.x, font_pixel.y);
        if textureLoad(glyphs, texel, 0).r == 0.0 {
            discard;
        }
    }
    return stored(v.color);
}
