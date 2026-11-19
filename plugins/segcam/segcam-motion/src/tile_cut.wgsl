// Cuts tiles out of a frame into the tile atlas (swarm_pass.rs, `SwarmPass::cut_tiles`).
// Each tile is one instanced quad over its atlas slot. A slot texel takes the frame pixel
// `swarm.rs` picks for it, converted to 8 bits as `u8::from_unit` converts it, with the
// channels in the frame's ARGB order.

// One tile of the cut: `CutInstance` in tile_cut.rs.
struct CutInstance {
    // The slot in the atlas layer: x, y, width, height.
    @location(0) slot: vec4<u32>,
    // The tile's rect on the canvas: x, y, width, height.
    @location(1) content: vec4<i32>,
    // Where the clipped tile starts inside the content rect, then 1 when mirrored.
    @location(2) clip: vec4<i32>,
    // The segment's crop of the frame: x, y, width, height.
    @location(3) crop: vec4<i32>,
}

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) slot: vec4<u32>,
    @location(1) @interpolate(flat) content: vec4<i32>,
    @location(2) @interpolate(flat) clip: vec4<i32>,
    @location(3) @interpolate(flat) crop: vec4<i32>,
}

// The atlas layer's size in `xy`. WebGL2 binds uniforms in steps of 16 bytes.
@group(0) @binding(0) var<uniform> layer_size: vec4<u32>;
// 8 bit frames as Rgba8Unorm, float frames as Rgba32Float.
@group(0) @binding(1) var frame: texture_2d<f32>;
// 16 bit frames, white at 32768.
@group(0) @binding(2) var frame_16: texture_2d<u32>;

@vertex
fn vs_tile(@builtin(vertex_index) vertex: u32, tile: CutInstance) -> Varyings {
    let corner = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u));
    let texel = vec2<f32>(tile.slot.xy) + corner * vec2<f32>(tile.slot.zw);
    let ndc = texel / vec2<f32>(layer_size.xy) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return Varyings(vec4<f32>(ndc, 0.0, 1.0), tile.slot, tile.content, tile.clip, tile.crop);
}

// The crop pixel tile pixel `t` of `tile_len` shows: the nearest of `crop_len`.
fn crop_index(t: i32, crop_len: i32, tile_len: i32) -> i32 {
    let at = (2u * u32(t) + 1u) * u32(crop_len) / (2u * u32(tile_len));
    return min(crop_len - 1, i32(at));
}

// The frame pixel under the fragment, as `swarm.rs` picks it.
fn source(v: Varyings) -> vec2<i32> {
    let texel = vec2<i32>(v.position.xy) - vec2<i32>(v.slot.xy);
    var t = texel + v.clip.xy;
    if v.clip.z != 0 {
        t.x = v.content.z - 1 - t.x;
    }
    return v.crop.xy + vec2<i32>(
        crop_index(t.x, v.crop.z, v.content.z),
        crop_index(t.y, v.crop.w, v.content.w),
    );
}

// `u8::from_unit` of a float channel: `(clamp(x, 0, 1) * 255 + 0.5) as u8`, with both f32
// roundings. It runs on the bits alone, so no fused multiply add or fast NaN rule can
// change it.
fn byte_of_float(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    // Negative, or NaN of either sign.
    if (bits >> 31u) == 1u || bits > 0x7f800000u {
        return 0u;
    }
    if bits >= 0x3f800000u {
        return 255u;
    }
    let exponent = bits >> 23u;
    // Below 2^-10 the product is under 0.25.
    if exponent < 117u {
        return 0u;
    }
    // x is mantissa / 2^shift, and the product mantissa * 255 / 2^shift.
    let mantissa = (bits & 0x7fffffu) | 0x800000u;
    let shift = 150u - exponent;
    let product = mantissa * 255u;
    // Round the product to 24 significant bits, to nearest even. It has 31 or 32 bits, as
    // the mantissa has 24.
    let dropped = select(7u, 8u, product >= 0x80000000u);
    let half = 1u << (dropped - 1u);
    let low = product & ((1u << dropped) - 1u);
    var rounded = product >> dropped;
    if low > half || (low == half && (rounded & 1u) == 1u) {
        rounded += 1u;
    }
    // The product is rounded / 2^exact_shift. Just below 0.5 its two largest values round up
    // to 1 when 0.5 is added; anywhere else the add is exact or crosses no integer.
    let exact_shift = shift - dropped;
    if exact_shift == 25u && rounded >= 0xffffffu {
        return 1u;
    }
    return ((rounded >> (exact_shift - 1u)) + 1u) >> 1u;
}

@fragment
fn fs_cut_8(v: Varyings) -> @location(0) vec4<f32> {
    return textureLoad(frame, source(v), 0);
}

@fragment
fn fs_cut_16(v: Varyings) -> @location(0) vec4<f32> {
    let level = min(textureLoad(frame_16, source(v), 0), vec4<u32>(32768u));
    return vec4<f32>((level * 255u + 16384u) >> vec4<u32>(15u)) / 255.0;
}

@fragment
fn fs_cut_float(v: Varyings) -> @location(0) vec4<f32> {
    let c = textureLoad(frame, source(v), 0);
    let bytes = vec4<u32>(byte_of_float(c.x), byte_of_float(c.y), byte_of_float(c.z), byte_of_float(c.w));
    return vec4<f32>(bytes) / 255.0;
}
