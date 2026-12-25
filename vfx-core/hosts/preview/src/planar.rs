//! Decoded video on the GPU, as a luma and a chroma plane, drawn into a frame.
//!
//! The maths is that of ffmpeg's swscale, whose frames these stand in for: at the video's own
//! size every byte is the same.

use std::cell::OnceCell;

use vfx_core::{Frame, Gpu};

/// The two planes of a 4:2:0 picture: luma at the picture's size and chroma at
/// half of it. For 8 bits `R8Unorm` and `Rg8Unorm`, for 10 `R16Unorm` and
/// `Rg16Unorm` with the value in the high bits.
#[derive(Clone)]
pub struct Planes {
    pub luma: wgpu::TextureView,
    pub chroma: wgpu::TextureView,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
}

/// How a video's values name colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colour {
    pub matrix: Matrix,
    pub full_range: bool,
    pub ten_bit: bool,
}

impl Colour {
    /// swscale's fixed point coefficients, by the names the shader overrides.
    fn constants(self) -> [(&'static str, f64); 7] {
        // ff_yuv2rgb_coeffs: red from V, blue from U, green from U, green from V.
        let table = match self.matrix {
            Matrix::Bt601 => [104_597, 132_201, 25_675, 53_279],
            Matrix::Bt709 => [117_489, 138_438, 13_975, 34_925],
        };
        let (luma, black, chroma) = match self.full_range {
            true => (65_536, 0, table.map(|c: i64| c * 224 / 255)),
            false => (65_536 * 255 / 219, 16, table),
        };
        let [red_v, blue_u, green_u, green_v] = chroma;
        let fixed = |c: i64| (((c << 13) + 0x8000) >> 16) as f64;
        // What a texel of 1.0 is worth in 8 bit levels.
        let texel_scale = match self.ten_bit {
            true => 65_535.0 / 256.0,
            false => 255.0,
        };
        [
            ("TEXEL_SCALE", texel_scale),
            ("LUMA", fixed(luma)),
            ("BLACK", f64::from(black * 8)),
            ("RED_V", fixed(red_v)),
            ("BLUE_U", fixed(blue_u)),
            ("GREEN_U", fixed(-green_u)),
            ("GREEN_V", fixed(-green_v)),
        ]
    }
}

/// Draws [`Planes`] of one size and colour into RGBA8 frames of one size.
pub struct PlanarPass {
    picture: (u32, u32),
    target: (u32, u32),
    colour: Colour,
    /// Goes through swscale's filters at the same size too, which smooth the chroma.
    filtered: bool,
    layout: wgpu::BindGroupLayout,
    unscaled: OnceCell<wgpu::RenderPipeline>,
    scaled: OnceCell<Scaled>,
}

/// swscale's bicubic: each plane scaled across, then down while its colours convert.
struct Scaled {
    luma_across: wgpu::RenderPipeline,
    chroma_across: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    luma: Frame,
    chroma: Frame,
}

impl PlanarPass {
    pub fn new(gpu: &Gpu, picture: (u32, u32), target: (u32, u32), colour: Colour) -> Self {
        let plane = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("video planes"),
                entries: &[plane(0), plane(1)],
            });
        Self {
            picture,
            target,
            colour,
            // swscale converts planar 8 bits at the same size without its filters, but not 10.
            filtered: picture != target || colour.ten_bit,
            layout,
            unscaled: OnceCell::new(),
            scaled: OnceCell::new(),
        }
    }

    /// As swscale converts NV12, whatever the size.
    fn for_nv12(self) -> Self {
        Self {
            filtered: true,
            ..self
        }
    }

    pub fn fits(&self, picture: (u32, u32), target: (u32, u32), colour: Colour) -> bool {
        (self.picture, self.target, self.colour) == (picture, target, colour)
    }

    pub fn draw(&self, gpu: &Gpu, planes: &Planes, target: &Frame) {
        debug_assert_eq!((target.width, target.height), self.target);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let source = self.bind(gpu, &planes.luma, &planes.chroma);
        if !self.filtered {
            let pipeline = (self.unscaled)
                .get_or_init(|| self.pipeline(gpu, "unscaled", wgpu::TextureFormat::Rgba8Unorm));
            draw_pass(&mut encoder, pipeline, &source, &target.view);
        } else {
            let scaled = self.scaled.get_or_init(|| self.scaled(gpu));
            draw_pass(
                &mut encoder,
                &scaled.luma_across,
                &source,
                &scaled.luma.view,
            );
            let chroma = &scaled.chroma.view;
            draw_pass(&mut encoder, &scaled.chroma_across, &source, chroma);
            let across = self.bind(gpu, &scaled.luma.view, chroma);
            draw_pass(&mut encoder, &scaled.down, &across, &target.view);
        }
        gpu.queue.submit(Some(encoder.finish()));
    }

    fn scaled(&self, gpu: &Gpu) -> Scaled {
        use wgpu::TextureFormat::{R32Float, Rg32Float, Rgba8Unorm};
        let ((width, _), (_, height)) = (self.target, self.picture);
        Scaled {
            luma_across: self.pipeline(gpu, "luma_across", R32Float),
            chroma_across: self.pipeline(gpu, "chroma_across", Rg32Float),
            down: self.pipeline(gpu, "down", Rgba8Unorm),
            luma: Frame::new(gpu, width, height, R32Float),
            chroma: Frame::new(gpu, width.div_ceil(2), height.div_ceil(2), Rg32Float),
        }
    }

    fn bind(
        &self,
        gpu: &Gpu,
        luma: &wgpu::TextureView,
        chroma: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let entry = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("video planes"),
            layout: &self.layout,
            entries: &[entry(0, luma), entry(1, chroma)],
        })
    }

    fn pipeline(
        &self,
        gpu: &Gpu,
        entry_point: &str,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("video planes"),
            source: wgpu::ShaderSource::Wgsl(PLANAR_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let mut constants = self.colour.constants().to_vec();
        constants.extend([
            ("WIDTH", f64::from(self.target.0)),
            ("HEIGHT", f64::from(self.target.1)),
        ]);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

/// NV12 frames from RAM, drawn as [`Planes`].
pub struct Nv12Upload {
    luma: wgpu::Texture,
    chroma: wgpu::Texture,
    planes: Planes,
    pass: PlanarPass,
}

impl Nv12Upload {
    /// For frames of `size`, which is even, drawn at that size.
    pub fn new(gpu: &Gpu, size: (u32, u32), colour: Colour) -> Self {
        use wgpu::TextureFormat::{R8Unorm, Rg8Unorm};
        let plane = |width, height, format| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("video plane"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let luma = plane(size.0, size.1, R8Unorm);
        let chroma = plane(size.0 / 2, size.1 / 2, Rg8Unorm);
        Self {
            planes: Planes {
                luma: luma.create_view(&Default::default()),
                chroma: chroma.create_view(&Default::default()),
            },
            luma,
            chroma,
            pass: PlanarPass::new(gpu, size, size, colour).for_nv12(),
        }
    }

    /// Draws tightly packed `nv12` into `target`.
    pub fn draw(&self, gpu: &Gpu, nv12: &[u8], target: &Frame) {
        let size = self.luma.size();
        let (luma, chroma) = nv12.split_at((size.width * size.height) as usize);
        for (texture, bytes) in [(&self.luma, luma), (&self.chroma, chroma)] {
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width),
                    rows_per_image: None,
                },
                texture.size(),
            );
        }
        self.pass.draw(gpu, &self.planes, target);
    }
}

fn draw_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bind: &wgpu::BindGroup,
    target: &wgpu::TextureView,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("video planes"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.draw(0..3, 0..1);
}

const PLANAR_WGSL: &str = r#"
override TEXEL_SCALE: f32;
override LUMA: i32;
override BLACK: i32;
override RED_V: i32;
override BLUE_U: i32;
override GREEN_U: i32;
override GREEN_V: i32;
override WIDTH: f32;
override HEIGHT: f32;

@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var chroma: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

// Values are eighths of an 8 bit level, products keep their high 16 bits.
fn rgba(y: i32, uv: vec2<i32>) -> vec4<f32> {
    let light = ((y - BLACK) * LUMA) >> 16u;
    let u = uv.x - 1024;
    let v = uv.y - 1024;
    let red = light + ((v * RED_V) >> 16u);
    let green = light + ((u * GREEN_U) >> 16u) + ((v * GREEN_V) >> 16u);
    let blue = light + ((u * BLUE_U) >> 16u);
    return vec4<f32>(clamp(vec3<f32>(vec3<i32>(red, green, blue)) / 255.0, vec3(0.0), vec3(1.0)), 1.0);
}

@fragment
fn unscaled(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(pos.xy);
    let y = i32(round(textureLoad(luma, at, 0).r * TEXEL_SCALE));
    let uv = vec2<i32>(round(textureLoad(chroma, at / 2, 0).rg * TEXEL_SCALE));
    return rgba(y * 8, uv * 8);
}

// swscale's default bicubic: B = 0, C = 0.6.
fn bicubic(distance: f32) -> f32 {
    let d = abs(distance);
    if d < 1.0 {
        return (1.4 * d - 2.4) * d * d + 1.0;
    }
    if d < 2.0 {
        return ((-0.6 * d + 3.0) * d - 4.8) * d + 2.4;
    }
    return 0.0;
}

// The texels a target texel covers: the first, the last and their centre.
struct Reach {
    first: i32,
    last: i32,
    centre: f32,
    step: f32,
}

fn reach(at: f32, step: f32, offset: f32) -> Reach {
    let wide = max(step, 1.0);
    let centre = at * step - 0.5 + offset;
    return Reach(i32(ceil(centre - 2.0 * wide)), i32(floor(centre + 2.0 * wide)), centre, wide);
}

@fragment
fn luma_across(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(luma));
    let r = reach(pos.x, f32(size.x) / WIDTH, 0.0);
    var sum = 0.0;
    var weights = 0.0;
    for (var x = r.first; x <= r.last; x++) {
        let w = bicubic((f32(x) - r.centre) / r.step);
        sum += w * textureLoad(luma, vec2(clamp(x, 0, size.x - 1), i32(pos.y)), 0).r;
        weights += w;
    }
    return vec4(min(sum / weights * TEXEL_SCALE, 255.99), 0.0, 0.0, 1.0);
}

// Chroma sits a quarter of its texel left of the texel's centre.
@fragment
fn chroma_across(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(chroma));
    let r = reach(pos.x, f32(size.x) * 2.0 / WIDTH, 0.25);
    var sum = vec2(0.0);
    var weights = 0.0;
    for (var x = r.first; x <= r.last; x++) {
        let w = bicubic((f32(x) - r.centre) / r.step);
        sum += w * textureLoad(chroma, vec2(clamp(x, 0, size.x - 1), i32(pos.y)), 0).rg;
        weights += w;
    }
    return vec4(min(sum / weights * TEXEL_SCALE, vec2(255.99)), 0.0, 1.0);
}

@fragment
fn down(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let luma_rows = i32(textureDimensions(luma).y);
    var r = reach(pos.y, f32(luma_rows) / HEIGHT, 0.0);
    var y = 0.0;
    var weights = 0.0;
    for (var row = r.first; row <= r.last; row++) {
        let w = bicubic((f32(row) - r.centre) / r.step);
        y += w * textureLoad(luma, vec2(i32(pos.x), clamp(row, 0, luma_rows - 1)), 0).r;
        weights += w;
    }
    y /= weights;
    let chroma_rows = i32(textureDimensions(chroma).y);
    r = reach(pos.y, f32(chroma_rows) / HEIGHT, 0.0);
    var uv = vec2(0.0);
    weights = 0.0;
    for (var row = r.first; row <= r.last; row++) {
        let w = bicubic((f32(row) - r.centre) / r.step);
        uv += w * textureLoad(chroma, vec2(i32(pos.x) / 2, clamp(row, 0, chroma_rows - 1)), 0).rg;
        weights += w;
    }
    uv /= weights;
    // swscale's rounding: an eighth of a level for luma, half a level for chroma.
    return rgba(i32(floor(y * 8.0 + 1.0)), vec2<i32>(floor(uv * 8.0 + 4.0)));
}
"#;
