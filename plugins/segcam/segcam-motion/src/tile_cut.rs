//! Cuts the swarm's tiles out of a frame on the GPU, into the tile atlas
//! (`tile_cut.wgsl`). A tile's texels are the frame pixels its crop shows, nearest, at
//! 8 bits, in the frame's ARGB order. A frame in RAM is converted to 8 bits before its
//! crops are uploaded ([`write_crop`]).

use bytemuck::{Pod, Zeroable};
use vfx_core::wgpu;

use crate::pixel::{Argb, Channel, View};
use crate::render::PixelRect;
use crate::swarm::Tile;

/// One tile of a cut. Must match `CutInstance` in tile_cut.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CutInstance {
    slot: [u32; 4],
    content: [i32; 4],
    clip: [i32; 4],
    /// The frame's crop this tile reads: x, y, width and height.
    pub(crate) crop: [i32; 4],
}

impl CutInstance {
    /// `tile` cut from `crop` into the atlas texels at `at`, x and y, flipped when
    /// `mirrored`.
    pub(crate) fn new(tile: &Tile, crop: PixelRect, at: [u32; 2], mirrored: bool) -> Self {
        let (r, c) = (tile.content_rect, tile.clipped_rect);
        Self {
            slot: [at[0], at[1], c.w as u32, c.h as u32],
            content: [r.x, r.y, r.w, r.h],
            clip: [c.x - r.x, c.y - r.y, i32::from(mirrored), 0],
            crop: [crop.x, crop.y, crop.w, crop.h],
        }
    }
}

/// The cut's pipeline and its bind group layout.
pub(crate) struct TileCut {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl TileCut {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("segcam tile cut"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tile_cut.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("segcam tile cut"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("segcam tile cut"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            0 => Uint32x4, 1 => Sint32x4, 2 => Sint32x4, 3 => Sint32x4
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("segcam tile cut"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_tile"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<CutInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &ATTRIBUTES,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_cut"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { layout, pipeline }
    }
}

/// The same byte as `u8::from_unit(v)` for every `f32`, NaN included.
fn unit_byte(v: f32) -> u8 {
    // NaN fails the comparison and becomes 0, as `from_unit`'s cast makes it.
    let v = if v > 0.0 { v } else { 0.0 };
    let v = if v < 1.0 { v } else { 1.0 };
    // SAFETY: the two selects leave v in 0.0..=1.0 for every input, NaN and the
    // infinities included, so the sum is finite and in 0.5..=255.5, which an i32 holds.
    unsafe { (v * 255.0 + 0.5).to_int_unchecked::<i32>() as u8 }
}

/// Each pixel's channels at 8 bits, as `u8::from_unit(c.to_unit())` makes them, in ARGB
/// order. `out` holds four bytes a pixel.
fn argb_bytes<C: Channel>(pixels: &[Argb<C>], out: &mut [u8]) {
    if size_of::<C>() == 1 {
        out.copy_from_slice(bytemuck::cast_slice(pixels));
        return;
    }
    for (out, p) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
        *out = [p.alpha, p.red, p.green, p.blue].map(|c| unit_byte(c.to_unit()));
    }
}

/// Writes `crop` of `frame` into `texture` at the same place, at 8 bits
/// ([`argb_bytes`]). `texture` is RGBA8 of the frame's size. `texels` is scratch for the
/// crop's 8 bit rows: its contents are replaced and its capacity is reused.
pub(crate) fn write_crop<C: Channel>(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    frame: &View<C>,
    crop: PixelRect,
    texels: &mut Vec<u8>,
) {
    let row = crop.w as usize * 4;
    texels.resize(row * crop.h as usize, 0);
    for (i, y) in (crop.y..crop.y + crop.h).enumerate() {
        let pixels = &frame.row(y)[crop.x as usize..(crop.x + crop.w) as usize];
        argb_bytes(pixels, &mut texels[i * row..(i + 1) * row]);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: crop.x as u32,
                y: crop.y as u32,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row as u32),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: crop.w as u32,
            height: crop.h as u32,
            depth_or_array_layers: 1,
        },
    );
}

/// What one cut pass reads and writes.
pub(crate) struct CutPass<'a> {
    pub cut: &'a TileCut,
    /// The atlas's layer size, as a uniform.
    pub layer_size: &'a wgpu::Buffer,
    pub atlas: &'a wgpu::Texture,
    /// The frame: RGBA8 texels holding its ARGB bytes.
    pub frame: &'a wgpu::TextureView,
}

impl CutPass<'_> {
    /// Records the cut of `instances`, each with the atlas layer it goes to.
    pub(crate) fn record(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut instances: Vec<(u32, CutInstance)>,
    ) {
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("segcam tile cut"),
            layout: &self.cut.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.layer_size.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(self.frame),
                },
            ],
        });
        instances.sort_by_key(|(layer, _)| *layer);
        let tiles = Vec::from_iter(instances.iter().map(|(_, instance)| *instance));
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segcam tile cut tiles"),
            size: size_of_val(tiles.as_slice()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&tiles));
        let mut first = 0;
        for run in instances.chunk_by(|a, b| a.0 == b.0) {
            let end = first + run.len() as u64;
            let view = self.atlas.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: run[0].0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("segcam tile cut"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.cut.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            // Each layer's run from its offset in the buffer: WebGL2 can't start at an instance.
            let stride = size_of::<CutInstance>() as u64;
            pass.set_vertex_buffer(0, buffer.slice(first * stride..end * stride));
            pass.draw(0..4, 0..run.len() as u32);
            first = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu;
    use crate::motion::{Blob, NormRect};
    use crate::swarm::TileFrame;
    use crate::swarm_pass::SwarmPass;

    /// Boxes that cover the frame, grow past their crop, run off the canvas, or are a pixel.
    fn blobs() -> Vec<Blob> {
        let rects = [
            (0.0, 0.0, 1.0, 1.0),
            (0.1, 0.2, 0.3, 0.25),
            (0.7, 0.6, 0.5, 0.6),
            (-0.2, -0.1, 0.4, 0.3),
            (0.5, 0.5, 0.01, 0.01),
        ];
        Vec::from_iter(rects.map(|(x, y, w, h)| Blob {
            bounds: NormRect { x, y, w, h },
            ..Blob::default()
        }))
    }

    /// The texels `tile_cut.wgsl` gives `tile` from `frame`, worked out here: nearest
    /// crop pixel, converted to 8 bits.
    fn expected<C: Channel>(tile: &Tile, frame: &View<C>, mirrored: bool) -> Vec<[u8; 4]> {
        let (r, c) = (tile.content_rect, tile.clipped_rect);
        let crop = tile.crop.expect("a crop");
        let index = |t: i32, crop_len: i32, tile_len: i32| {
            let at = (2 * i64::from(t) + 1) * i64::from(crop_len) / (2 * i64::from(tile_len));
            (crop_len - 1).min(at as i32)
        };
        let mut texels = Vec::new();
        for y in 0..c.h {
            let sy = crop.y + index(c.y - r.y + y, crop.h, r.h);
            for x in 0..c.w {
                let mut tx = c.x - r.x + x;
                if mirrored {
                    tx = r.w - 1 - tx;
                }
                let p = frame.row(sy)[(crop.x + index(tx, crop.w, r.w)) as usize];
                let byte = |v: C| u8::from_unit(v.to_unit());
                texels.push([byte(p.alpha), byte(p.red), byte(p.green), byte(p.blue)]);
            }
        }
        texels
    }

    /// Cuts every blob's tile from `pixels`, `w` x `h` with rows `stride` pixels apart, onto
    /// a canvas of `canvas`, and asserts each texel equals [`expected`].
    fn assert_cut_exact<C: Channel>(
        pixels: &[Argb<C>],
        (w, h, stride): (i32, i32, i32),
        canvas: (i32, i32),
        mirrored: bool,
    ) {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let mut pass = SwarmPass::new(context.swarm.clone());
        let bytes = bytemuck::cast_slice(pixels);
        let frame = View::<C>::new(bytes, w, h, stride as usize * size_of::<Argb<C>>());
        let tiles = Vec::from_iter(blobs().iter().map(|blob| {
            Tile::new(
                blob,
                Some((w, h)),
                String::new(),
                canvas.0,
                canvas.1,
                mirrored,
            )
        }));
        let allocation = pass
            .cut_tiles(&tiles, Some(&frame), None, mirrored, canvas.1)
            .expect("the atlas has room");
        for (tile, slot) in tiles.iter().zip(&allocation.slots) {
            let Some(at) = slot.tile_at() else {
                assert!(tile.crop.is_none(), "a tile with a crop got no slot");
                continue;
            };
            let c = tile.clipped_rect;
            let cut = pass.read_tile_texels(at, (c.w as u32, c.h as u32));
            let want = expected(tile, &frame, mirrored);
            let wrong = Vec::from_iter(cut.iter().zip(&want).filter(|(a, b)| a != b));
            assert!(
                wrong.is_empty(),
                "{} of {} texels differ in {tile:?}, first (cut, expected) {:?}",
                wrong.len(),
                want.len(),
                &wrong[..wrong.len().min(4)]
            );
        }
    }

    /// Every level of `C`'s channel from `levels`, spread over channels and pixels, with
    /// alpha varying too.
    fn sweep<C: Channel>(levels: &[C], (w, h): (i32, i32)) -> Vec<Argb<C>> {
        Vec::from_fn((w * h) as usize, |i| {
            let at = |k: usize| levels[(i * 4 + k) % levels.len()];
            Argb {
                alpha: at(0),
                red: at(1),
                green: at(2),
                blue: at(3),
            }
        })
    }

    /// Cut texels against the frame pixels [`expected`] picks and converts.
    mod texels {
        use super::*;

        /// Every 8 bit level, from rows padded past the frame's width.
        #[test]
        fn match_eight_bit_frame() {
            let levels = Vec::from_fn(256, |v| v as u8);
            let pixels = sweep(&levels, (101, 61));
            assert_cut_exact(&pixels, (97, 61, 101), (97, 61), false);
        }

        #[test]
        fn match_mirrored_frame() {
            let levels = Vec::from_fn(256, |v| v as u8);
            let pixels = sweep(&levels, (97, 61));
            assert_cut_exact(&pixels, (97, 61, 97), (160, 90), true);
        }

        #[test]
        fn match_sixteen_bit_frame() {
            let levels = Vec::from_fn(40_000, |v| v as u16);
            let pixels = sweep(&levels, (200, 120));
            assert_cut_exact(&pixels, (200, 120, 200), (200, 120), false);
        }

        #[test]
        fn match_float_frame() {
            // Every level's rounding edge, a step either side, then the values a host may send.
            let mut levels = Vec::new();
            for k in 0..256u16 {
                let edge = (f32::from(k) + 0.5) / 255.0;
                levels.extend([edge.next_down(), edge, edge.next_up(), f32::from(k) / 255.0]);
            }
            levels.extend([
                f32::NAN,
                -f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                1e-40,
                -1e-40,
                f32::MIN_POSITIVE,
                0.000_9,
                1.0,
                1.0f32.next_up(),
                1.5,
                f32::MAX,
                -0.5,
            ]);
            let pixels = sweep(&levels, (160, 90));
            assert_cut_exact(&pixels, (160, 90, 160), (160, 90), false);
        }
    }

    #[test]
    fn unit_byte_matches_from_unit() {
        let mut values = vec![
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            1e-40,
            -1e-40,
            1.0f32.next_up(),
            f32::MAX,
        ];
        for k in 0..256u16 {
            let edge = (f32::from(k) + 0.5) / 255.0;
            values.extend([edge.next_down(), edge, edge.next_up()]);
        }
        values.extend((0..=u16::MAX).map(Channel::to_unit));
        // Every exponent and sign, with mantissas a prime step apart.
        values.extend((0..=u32::MAX).step_by(4099).map(f32::from_bits));
        for v in values {
            assert_eq!(
                unit_byte(v),
                u8::from_unit(v),
                "{v:e}, bits {:#x}",
                v.to_bits()
            );
        }
    }

    /// With a frame and a faces' frame in RAM and every crop cut from both, a tile's texels
    /// come from its own frame.
    #[test]
    fn two_sources_cut_own_tiles() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let mut pass = SwarmPass::new(context.swarm.clone());
        let (w, h) = (97, 61);
        let levels = Vec::from_fn(1021, |v| v as f32 / 1000.0);
        let frame_pixels = sweep(&levels, (w, h));
        let faces_pixels = sweep(&levels[500..], (w, h));
        let frame = View::<f32>::from_pixels(&frame_pixels, w, h);
        let faces = View::<f32>::from_pixels(&faces_pixels, w, h);
        let tiles = Vec::from_iter(blobs().iter().flat_map(|blob| {
            [TileFrame::Analysed, TileFrame::Faces].map(|cut_from| Tile {
                cut_from,
                ..Tile::new(blob, Some((w, h)), String::new(), w, h, false)
            })
        }));
        let allocation = pass
            .cut_tiles(&tiles, Some(&frame), Some(&faces), false, h)
            .expect("the atlas has room");
        let mut compared = [0; 2];
        for (tile, slot) in tiles.iter().zip(&allocation.slots) {
            let Some(at) = slot.tile_at() else { continue };
            let c = tile.clipped_rect;
            let source = match tile.cut_from {
                TileFrame::Analysed => &frame,
                TileFrame::Faces => &faces,
            };
            assert_eq!(
                pass.read_tile_texels(at, (c.w as u32, c.h as u32)),
                expected(tile, source, false),
                "{tile:?}"
            );
            compared[tile.cut_from as usize] += 1;
        }
        assert!(
            compared.iter().all(|&n| n > 0),
            "tiles cut per source: {compared:?}"
        );
    }

    /// A host's RGBA8 frame copied by [`AnalysedFrames`](crate::analysed_frame::AnalysedFrames)
    /// cuts the same texels as its pixels uploaded crop by crop.
    #[test]
    fn analysed_copy_cuts_like_rows() {
        let _lock = gpu::gpu_test_lock();
        let context = gpu::test_context();
        let (device, queue) = (context.swarm.device(), context.swarm.queue());
        let (w, h) = (97, 61);
        let levels = Vec::from_fn(256, |v| v as u8);
        let pixels = sweep(&levels, (w, h));
        let rgba = Vec::from_iter(
            pixels
                .iter()
                .flat_map(|p| [p.red, p.green, p.blue, p.alpha]),
        );
        let size = wgpu::Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w as u32 * 4),
            rows_per_image: None,
        };
        queue.write_texture(texture.as_image_copy(), &rgba, layout, size);
        let frame = vfx_core::Frame {
            view: texture.create_view(&Default::default()),
            texture,
            width: w as u32,
            height: h as u32,
            format: wgpu::TextureFormat::Rgba8Unorm,
        };
        let grids = crate::grid_pass::GridReadback::new(context.swarm.grid_pass());
        let mut frames = crate::analysed_frame::AnalysedFrames::new(device, queue, grids);
        frames.submit(&frame, 0, 32).expect("the grid starts");
        vfx_core::poll_device(device, wgpu::PollType::wait_indefinitely()).expect("a device");
        let analysed = frames
            .newest_finished()
            .expect("a grid")
            .expect("frame 0's grid");

        let view = View::<u8>::new(bytemuck::cast_slice(&pixels), w, h, w as usize * 4);
        let tiles = Vec::from_iter(
            (blobs().iter()).map(|blob| Tile::new(blob, Some((w, h)), String::new(), w, h, false)),
        );
        let mut from_rows = SwarmPass::new(context.swarm.clone());
        let mut from_copy = SwarmPass::new(context.swarm.clone());
        let rows = from_rows.cut_tiles(&tiles, Some(&view), None, false, h);
        let copy = from_copy.cut_tiles_from_texture(&tiles, &analysed.copy.view, None, false, h);
        let (rows, copy) = (rows.expect("room"), copy.expect("room"));
        let mut compared = 0;
        for (tile, (a, b)) in tiles.iter().zip(rows.slots.iter().zip(&copy.slots)) {
            let (Some(a), Some(b)) = (a.tile_at(), b.tile_at()) else {
                assert!(
                    tile.crop.is_none(),
                    "a tile with a crop got no slot: {tile:?}"
                );
                continue;
            };
            let c = tile.clipped_rect;
            let size = (c.w as u32, c.h as u32);
            assert_eq!(
                from_rows.read_tile_texels(a, size),
                from_copy.read_tile_texels(b, size),
                "{tile:?}"
            );
            compared += 1;
        }
        assert!(compared > 0, "no tile was cut");
    }
}
