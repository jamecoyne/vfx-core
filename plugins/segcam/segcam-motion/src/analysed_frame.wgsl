// Copies a host's RGBA frame into an RGBA8 texture in the ARGB order the tile cut reads
// (analysed_frame.rs).

@group(0) @binding(0) var frame: texture_2d<f32>;

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn argb(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(frame, vec2<i32>(position.xy), 0);
    return c.argb;
}
