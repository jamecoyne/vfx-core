# Content Aware Scale

Seam carving on every frame, brought back to the frame's size: the animated content-aware scale
look that [Neil Cicierega's Photoshop script](https://neilblr.com/post/42948042669) made popular.
Below 100% the background gives way and faces and figures keep their pixels, so they come back
squashed with big eyes; above 100% they come back thin. Keyframe Width and Height (or give them
expressions in the preview, like `50 + 40 * sin(time)`) to animate it.

It runs in After Effects, OpenFX hosts (Resolve, Nuke, Natron), Resolume and the preview, on
the desktop and in the browser. The hosts see a CPU effect, and it does its carving on the GPU
where there is one with compute shaders: the whole render is one submit (`src/gpu.rs`, with the
seam search in `src/carve.wgsl`), drawn straight into the host's texture where the host offers
one (the preview) and read back otherwise. Where the host has the frame as a texture too, the
render starts from that texture and the frame never goes through RAM. The CPU carver (`src/carve.rs`) takes over in the
browser, on a software adapter, on a live host while the device opens, after any GPU error, and
with `CONTENT_AWARE_GPU=0`. The status line says which one drew ("GPU (Apple M5, metal), half
detail, 12 passes, live"), and why when the GPU was passed over.

The two draw the same pixels, to the bit, at 8 bits, 16 bits and in floats: the CPU carver
follows the shaders stage by stage, everything a seam depends on is a whole number, and blends
are whole numbers at 8 bits and sums and halvings in floats, which no GPU rounds differently.
The tests render a few hundred mixes of sizes and settings both ways and compare every pixel
(`gpu_matches_cpu_*`). One case is outside that: a host that hands floats in and takes an 8 bit
texture back has the GPU round the last step, which can differ from the CPU by one level.

| Control | What it does |
|---|---|
| Width, Height | the size to carve to, as a percentage of the frame (1 to 200) |
| Method | Carve, stretch: carve to the size, then a plain resize back. Stretch, carve: a plain resize to the size, then carve back. Carve twice: carve to the size, then carve back (adding seams); slower and less predictable. Carve only: the carved picture centred, with transparency round it |
| Protect Skin | skin coloured pixels count as detail, so seams go round faces and hands |
| Passes | energy maps worked out per direction. More is closer to exact seam carving (one seam a pass) and slower; fewer takes many seams per pass, which shears straight edges into diagonals |
| Detail | Full finds seams pixel by pixel. Half and Quarter find them on a copy 2 or 4 times smaller and take out (or put in) whole blocks of 2 or 4 pixels: about 3 and 6 times faster, still sharp, with chunkier seams. The last few pixels to the size are single seams, so sizes stay exact |
| Live Passes | the most passes a live host uses: the preview and Resolume, where frames arrive as they play. After Effects and OpenFX renders use Passes. The preview's status bar shows which ran |

Speed on an Apple M5, one 1920x1080 frame as an export renders it (8 bit pixels in and out),
GPU / CPU:

| Settings | Full | Half | Quarter |
|---|---|---|---|
| 50% width, 24 passes | 23 / 42 ms | 10 / 17 ms | 7 / 12 ms |
| 50% width, 128 passes | 101 / 151 ms | 36 / 49 ms | 18 / 29 ms |
| Carve twice, 50% width | 41 / 74 ms | 16 / 33 ms | 9 / 23 ms |
| 200% both ways | 92 / 282 ms | 38 / 127 ms | 19 / 84 ms |

A pass costs the GPU about as much whatever the detail (a thread walks half a seam's lines one
after another, and that is what takes the time), so many passes on few pixels is where the
two are closest.

In the preview at 1080p, where nothing is read back, the defaults (12 live passes) play at about
72 fps on the GPU (29 on the CPU), and Half and Quarter detail at the display's rate (50 and 62
on the CPU).

Try it on a still, through ffmpeg:

```bash
cargo run --release -p content-aware-scale --example still -- in.png out.png 50 100 0 24 - 1
```

The arguments after the files are Width, Height, Method (0 to 3), Passes, `skin` (or `-`), Detail
(0 to 2) and `cpu` to keep it off the GPU. It prints the time and what drew it.
