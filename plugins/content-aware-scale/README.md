# Content Aware Scale

Seam carving on every frame, brought back to the frame's size: the animated content-aware scale
look that [Neil Cicierega's Photoshop script](https://neilblr.com/post/42948042669) made popular.
Below 100% the background gives way and faces and figures keep their pixels, so they come back
squashed with big eyes; above 100% they come back thin. Keyframe Width and Height (or give them
expressions in the preview, like `50 + 40 * sin(time)`) to animate it.

A CPU effect, so it runs in After Effects, OpenFX hosts (Resolve, Nuke, Natron), Resolume and
the preview, on the desktop and in the browser.

| Control | What it does |
|---|---|
| Width, Height | the size to carve to, as a percentage of the frame (1 to 200) |
| Method | Carve, stretch: carve to the size, then a plain resize back. Stretch, carve: a plain resize to the size, then carve back. Carve twice: carve to the size, then carve back (adding seams); slower and less predictable. Carve only: the carved picture centred, with transparency round it |
| Protect Skin | skin coloured pixels count as detail, so seams go round faces and hands |
| Passes | energy maps worked out per direction. More is closer to exact seam carving (one seam a pass) and slower; fewer takes many seams per pass, which shears straight edges into diagonals |
| Detail | Full finds seams pixel by pixel. Half and Quarter find them on a copy 2 or 4 times smaller and take out (or put in) whole blocks of 2 or 4 pixels: about 3 and 6 times faster, still sharp, with chunkier seams. The last few pixels to the size are single seams, so sizes stay exact |
| Live Passes | the most passes a live host uses: the preview and Resolume, where frames arrive as they play. After Effects and OpenFX renders use Passes. The preview's status bar shows which ran |

Speed on an Apple M5, one 1920x1080 frame:

| Settings | Full | Half | Quarter |
|---|---|---|---|
| 50% width, 24 passes | 52 ms | 17 ms | 9 ms |
| 50% width, 128 passes | 138 ms | 38 ms | 18 ms |
| Carve twice, 50% width | 111 ms | 30 ms | 14 ms |
| 200% both ways | 438 ms | 175 ms | 98 ms |

In the preview at 1080p the defaults (12 live passes) play at about 32 fps, and Half detail at
about 50. The preview and Resolume render CPU effects on their own thread, so a slow setting
slows the whole window; hosts that render at reduced resolution are faster still.

Try it on a still, through ffmpeg:

```bash
cargo run --release -p content-aware-scale --example still -- in.png out.png 50 100 0 24 - 2
```

The arguments after the files are Width, Height, Method (0 to 3), Passes, `skin` (or `-`) and Detail
(1, 2 or 4).
