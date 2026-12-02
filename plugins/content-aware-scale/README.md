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
| Width, Height | the size to carve to, as a percentage of the frame (1 to 400) |
| Method | Carve, stretch: carve to the size, then a plain resize back. Stretch, carve: a plain resize to the size, then carve back. Carve twice: carve to the size, then carve back (adding seams); slower and less predictable. Carve only: the carved picture centred, with transparency round it |
| Protect Skin | skin coloured pixels count as detail, so seams go round faces and hands |
| Passes | energy maps worked out per direction. More is closer to exact seam carving (one seam a pass) and slower; fewer takes many seams per pass, which shears straight edges into diagonals |

Speed on an Apple M5, one 1920x1080 frame at 50% width: 140 ms at 24 passes, 4.9 s exact
(one seam per pass). Hosts that render at reduced resolution are much faster.

Try it on a still, through ffmpeg:

```bash
cargo run --release -p content-aware-scale --example still -- in.png out.png 50 100 0 24
```

The arguments after the files are Width, Height, Method (0 to 3), Passes and, optionally, `skin`.
