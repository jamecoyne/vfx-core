// Cuts tiles out of a frame into the tile atlas (swarm_pass.rs, `SwarmPass::cut_tiles`).
// Each tile is one instanced quad over its atlas slot. A slot texel takes the frame pixel
// `swarm.rs` picks for it. The frame is at 8 bits, with the channels in its ARGB order.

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
// Rgba8Unorm, holding the frame's ARGB bytes.
@group(0) @binding(1) var frame: texture_2d<f32>;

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

@fragment
fn fs_cut(v: Varyings) -> @location(0) vec4<f32> {
    return textureLoad(frame, source(v), 0);
}
