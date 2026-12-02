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
one (the preview) and read back otherwise. The CPU carver (`src/carve.rs`) takes over in the
browser, on a software adapter, on a live host while the device opens, after any GPU error, and
with `CONTENT_AWARE_GPU=0`. The status line says which one drew ("GPU (Apple M5, metal), half
detail, 12 passes, live"), and why when the GPU was passed over.

The two don't draw the same picture: the CPU carver picks a pass's seams one after another,
and the GPU traces them side by side. Both keep what has detail and take what is flat.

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
| 50% width, 24 passes | 37 / 54 ms | 15 / 19 ms | 8 / 11 ms |
| 50% width, 128 passes | 184 / 139 ms | 70 / 40 ms | 32 / 20 ms |
| Carve twice, 50% width | 67 / 111 ms | 28 / 29 ms | 14 / 15 ms |
| 200% both ways | 168 / 413 ms | 71 / 154 ms | 33 / 78 ms |

A pass costs the GPU about as much whatever the detail (its lines are walked one after
another), so many passes on few pixels is where the CPU is ahead: set `CONTENT_AWARE_GPU=0`
for renders like the second row.

In the preview at 1080p, where nothing is read back, the defaults (12 live passes) play at about
48 fps on the GPU (32 on the CPU), Half detail at about 105 (50) and Quarter at the display's 120
(65).

Try it on a still, through ffmpeg:

```bash
cargo run --release -p content-aware-scale --example still -- in.png out.png 50 100 0 24 - 1
```

The arguments after the files are Width, Height, Method (0 to 3), Passes, `skin` (or `-`), Detail
(0 to 2) and `cpu` to keep it off the GPU. It prints the time and what drew it.
