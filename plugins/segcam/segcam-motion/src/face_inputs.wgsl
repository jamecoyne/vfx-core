// Makes a face model's input bytes from an analysed frame's RGBA8 copy, which holds ARGB
// bytes (face_inputs.rs). A model's target is 256 texels wide, and each texel holds the next
// four bytes of the input in the model's own layout. A row is 1024 bytes, which the readback
// copies without padding. Vision's target holds one pixel a texel, in BGRA order.

struct Params {
    frame_width: u32,
    frame_height: u32,
    // The input's side in pixels.
    side: u32,
    // 0: YuNet, BGR planes, scaled to fit from the top left. 1: PicoDet, RGB planes,
    // stretched. 2: Face Mesh, interleaved RGB, a turned crop. 3: Vision, a BGRA pixel a
    // texel, every `crop.x`th pixel of every `crop.x`th row.
    model: u32,
    // Face Mesh: the crop's centre in frame pixels and its side. Vision: the step.
    crop: vec4<f32>,
    // Face Mesh: the cosine and sine of the crop's angle.
    turn: vec4<f32>,
}

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Red, green or blue (0, 1, 2) of the frame pixel at `at`, from 0 to 1.
fn channel_at(at: vec2<u32>, channel: u32) -> f32 {
    let argb = textureLoad(frame, vec2<i32>(at), 0);
    return select(select(argb.a, argb.b, channel == 1u), argb.g, channel == 0u);
}

// Byte `index` of YuNet's input, as `yunet::fill_input` makes it.
fn yunet_byte(index: u32) -> f32 {
    let plane_size = params.side * params.side;
    let pixel = index % plane_size;
    let x = pixel % params.side;
    let y = pixel / params.side;
    let longer = max(params.frame_width, params.frame_height);
    if x >= params.frame_width * params.side / longer
        || y >= params.frame_height * params.side / longer {
        return 0.0;
    }
    let at = vec2<u32>(x * longer / params.side, y * longer / params.side);
    return channel_at(at, 2u - index / plane_size);
}

// Byte `index` of PicoDet's input before normalizing, as `picodet::fill_input` makes it.
fn picodet_byte(index: u32) -> f32 {
    let plane_size = params.side * params.side;
    let pixel = index % plane_size;
    let x = pixel % params.side;
    let y = pixel / params.side;
    let at = vec2<u32>(x * params.frame_width / params.side, y * params.frame_height / params.side);
    return channel_at(at, index / plane_size);
}

// Byte `index` of Face Mesh's input, as `mesh::fill_input` makes it, in single precision.
fn mesh_byte(index: u32) -> f32 {
    let pixel = index / 3u;
    let u = f32(pixel % params.side) + 0.5;
    let v = f32(pixel / params.side) + 0.5;
    let side = f32(params.side);
    let d = (vec2<f32>(u, v) / side - 0.5) * params.crop.z;
    let cos_sin = params.turn.xy;
    let at = params.crop.xy + vec2<f32>(d.x * cos_sin.x - d.y * cos_sin.y, d.x * cos_sin.y + d.y * cos_sin.x);
    if at.x < 0.0 || at.y < 0.0 || at.x >= f32(params.frame_width) || at.y >= f32(params.frame_height) {
        return 0.0;
    }
    return channel_at(vec2<u32>(at), index % 3u);
}

fn input_byte(index: u32) -> f32 {
    switch params.model {
        case 0u: {
            return yunet_byte(index);
        }
        case 1u: {
            return picodet_byte(index);
        }
        default: {
            return mesh_byte(index);
        }
    }
}

@fragment
fn input(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    if params.model == 3u {
        // Vision's pixel, as `vision.rs` scales a frame for Vision.
        let at = vec2<u32>(u32(position.x), u32(position.y)) * u32(params.crop.x);
        let argb = textureLoad(frame, vec2<i32>(at), 0);
        return vec4<f32>(argb.a, argb.b, argb.g, 1.0);
    }
    let first = (u32(position.y) * 256u + u32(position.x)) * 4u;
    return vec4<f32>(
        input_byte(first),
        input_byte(first + 1u),
        input_byte(first + 2u),
        input_byte(first + 3u),
    );
}
