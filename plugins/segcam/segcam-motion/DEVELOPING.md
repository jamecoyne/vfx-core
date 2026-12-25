# Developing segcam

segcam's motion segmenter as a vfx-core effect, ported from jamecoyne's C++ After Effects effect. It is one crate: a `CpuEffect`, exported to After Effects, OpenFX
and FFGL with `vfx_plugin::export!(cpu: SegcamMotion)` and offered by the preview app.

Its detection does the same arithmetic as the C++ core. The `f32` and `f64` operations run in the same
order, with the same rounding. Every output draws on the GPU. With the same settings, Overlay and
Box matte match the C++ byte for byte, and Motion matte within one level. See
[Checking it](#checking-it). The GPU draw, faces and the current defaults came after the port.

| file | |
| --- | --- |
| `src/effect.rs` | the `CpuEffect`: its parameters and a render at the host's depth |
| `src/motion.rs` | the segmenter: background model, morphology, 8 connected labeller |
| `src/render.rs` | settings, the luma grid, the overlay and mattes, and `render`, generic over 8/16/32 bpc |
| `src/swarm.rs` | the swarm: tiles, the window chrome, title layout and the window shadow |
| `src/chrome.rs` | the window chrome baked out of real macOS windows, converted from `Chrome.h` by `tools/chrome_to_rust.py` |
| `src/font.rs` | the 5x7 bitmap font for labels |
| `src/pixel.rs` | colour helpers over vfx-core's CPU pixels (`vfx_core::cpu`) |
| `src/bin/segcam-motion.rs` | the render path as a command line filter on raw ARGB frames |
| `tests/core.rs` | the core checks, ported |
| `ae-tests/`, `ofx-tests/`, `ffgl-tests/` | renders it in each host and compares with the C++ effect, when it is installed, or the CLI |

## How it renders

### Frames and the cache

`CpuEffect::frames_before` asks for the frames of the **Background** analyses before the current
one, plus **Trail frames** minus one in Swarm, plus what the analysis rate adds (below).
`src/incremental.rs` keeps each frame's grid, motion and tiles until they age out, keyed by a hash
of the frame's bytes as the host holds them. A check hashes every frame the render depends on, so an
upstream edit is found however far back it is. Only frames whose hash changed are analysed again,
with the motion and tiles that depend on them. `FrameSource::with_frame_if_wanted` lets the check
hash a frame without converting it, and only frames that need analysis get converted.

While Resolve streams, a render reads the current frame and the frames not yet analysed. An edit is
caught when its frame renders, or at the next full check. A full check runs on the render after a
pause or a jump. If the next render comes within 100 ms and asks for another frame, it trusts that
check. A slower one checks again. So does the render after a failed one. The step back of a swapped pair
within a second doesn't. A frame the host couldn't hand over counts as empty for that render and is read
again on the next. In the OpenFX mini host, renders run forwards, backwards, shuffled and cold give
the same output ([OpenFX](#openfx)). After Effects keeps the work between
renders until something upstream changes ([host guide](../../../docs/DEVELOPING.md)). Multi Frame Rendering on and off give the same frames.

### Resolve playback

The OpenFX wrapper (`vfx-core/wrappers/ofx/src/lib.rs`) treats a stream as playback after 8 single
steps in a row and a skip of two frames or more, or of one frame and another step forward. The render
that skips one frame still reads it: a TIFF export renders some frames in swapped pairs, and its step
back comes next. After that playback doesn't fetch the frames Resolve dropped, since a dropped frame
costs far more to fetch than a decoded one, so playback output can differ from an export. A step of
more than 16 frames out of a run is a stop, and that render does the full check, since its frame
stays on screen while paused. No host property separates playback from a render Resolve will save,
and Resolve's render cache can carry playback pictures into an export. The user
facing limit is in the [segcam README](../README.md#known-limits).

### Analysis rate

With a known frame rate (OpenFX, After Effects, a video in the preview), the analysed frames are
those whose number is a multiple of `round(rate / 60)`, capped at 4: every frame below 90 fps,
every 2nd below 150, every 3rd below 210 and every 4th above. Frames between show the last analysis,
its boxes and IDs, with no new windows. **Background** counts analyses, not frames. Resolume gives no
frame rate, so every frame is analysed there. Outside Swarm a render reads back to the analysis its
frame shows, and when the host can't hand that frame over, the render analyses its own frame. With
faces on, a render reads one analysis further back, for the analysis whose faces it reuses.

### Faces

Faces run on every 2nd analysis: the even frame numbers, below 90 fps. The analysis between reuses
the previous one's faces and IDs, and runs its own detection only when the host doesn't hand that
frame over.

A live render on macOS finds faces on every analysis. A live Swarm there still makes face windows
from every second answer. Renders that may be exported keep every 2nd analysis on every platform.

On Windows the models load on their own thread and log the device they run on to stderr. A short
trial at startup times DirectML against the CPU and picks DirectML when it is within 1.5x of the
faster, because the CPU shares its cores with the render. `SEGCAM_FACE_DEVICE` (`cpu`, or a DXGI
adapter index) skips the trial (`plugins/segcam/segcam-face/src/runtime.rs`).

In live hosts (Resolume and the preview, `plan.live`), detection runs beside the renders through
`LiveFaces::exchange` in `src/faces.rs`. Faces can arrive a few frames late, each new window shows
the frame its face was found in, and a slow device detects less often instead of the render waiting.

### Live hosts

Resolume and the preview hand frames over one at a time and hold only the current one in full
(`CpuEffect::frames_held`). Earlier frames survive only as their grids, segments and the
tiles the pile still draws, so a detection or Mirror setting changed live reaches new windows only.
A Grid width change starts the windows over. With pixel input,
a picture that holds exactly still counts as one frame (`History::drop_repeat`), and its windows
stay until it changes.

In Resolume on Windows and macOS the swarm draws straight into the texture Resolume shows
(`FrameOut::Texture`), on the device the plugin shares with Resolume. Nothing is read back. With
pixel input the output is byte identical to the swarm read back. Overlay and the mattes draw into
it the same way.

A live host can also hand the frame over as a texture (`FrameIn::Texture`; the preview does), so
segcam draws without copying the frame back to the CPU. This works when the host's output is an
8-bit texture on the device the plugin shares with the host. Motion detection reads a small grid
of the frame's brightness, which the GPU makes and sends back. A render waits for its own frame's
grid up to the bound (default 16 ms), then analyses and draws that frame. In every build but the
web build:

- Overlay's boxes and the mattes' masks belong to the frame they are drawn over.
- A wait that times out draws the newest analysis that has come back, a frame or two behind.
- After a wait times out or takes longer than the bound, renders don't wait for 1 s.
- A render that draws without its own frame's analysis reports itself incomplete
  (`Report::incomplete`), so a host holding the picture renders it again.
- A render between analyses doesn't wait, nor does one whose grid couldn't start. A bound of 0
  turns the wait off.
- When the readback has lost track of a render's grid, the wait returns at once and counts as
  timed out.
- After a start, Overlay doesn't draw boxes and the mattes are empty until the first analysis
  comes back. After a device loss, the analyses kept in RAM draw at once.

The web build can't wait, so its Overlay and mattes sit a frame or two behind, and its swarm's
windows trail the backdrop. In the other builds the swarm's windows trail the backdrop only when
the wait runs out.

The web build finds faces from the texture too. The page reads the models' small inputs back
without blocking, and a Web Worker runs the models (`web_faces.rs`, and segcam-face's `web.rs`).

Faces still need the pixels on macOS and on a software adapter. With faces on,
once the face models are loaded, segcam reads the frame's pixels from the texture and analyses
them as pixel input. Until then a live render draws without faces, on the texture input above.

Resolume on macOS and Windows hands the frame over as a texture so that a live show doesn't copy
every frame through the CPU. It does so whenever segcam asks the host to hold none of the earlier
frames, with faces on or off. The frame's pixels are read only when segcam asks for them. Each
frame is compared whole with the one before, so a repeat is known exactly. A repeat with unchanged
values isn't rendered again: the plugin shows the output it kept. It renders again only while
segcam reports the picture incomplete and the host has stopped bringing new frames.

The swarm draws frame n with the windows of its own analysis when the wait is met. When the wait
runs out, it draws them from an earlier analysis, and the trail (the windows of the last **Trail
frames** analyses) then holds fewer analysed frames. A source backdrop shows frame n. So do live
windows (the **Live windows** option, windows showing the current frame).

On macOS the frame comes in through an IOSurface. A wait that runs out draws frame n - 1's
analysis.

On Windows this needs Resolume's OpenGL on an NVIDIA GPU. With any other GPU every frame comes in
through RAM. The frame is drawn into an 8 bit Vulkan image shared with OpenGL. A wait that runs out
draws frame n - 1's or frame n - 2's analysis, which of the two differing from frame to frame. A
frame that goes through RAM shows its own analysis. Frames go through RAM for a minute after a
present that timed out. While a lost device is replaced, the source frame is shown.

### Device loss

segcam draws on the core's device slot (`vfx_core::device`), which every effect in the plugin file
shares. When the device is lost, the slot drops it and opens a new one.

While there is no device, as the first one opens or after a loss:

- A render returns a `RenderError` instead of a frame.
- Live hosts show their input.
- Editors (OpenFX, After Effects) wait for the device and render the frame again. The wait is up
  to 30 s in segcam, then once more in the plugin, for up to 30 s of backoff and 30 s for the
  open. Resolve's playback waits too once it has dropped frames. So an export and playback draw every frame.
- If that wait times out, later renders fail right away. They don't wait again until a device is
  back.

On the next device:

- The trail's tiles were on the lost device. The analysis records are kept in RAM, so an editor
  reads the trail's frames again and cuts their tiles, and its first frame draws the whole trail.
  Past Resolve's memory limit the trail starts short and fills up again. A live host can't hand earlier frames over again, so its trail fills from new frames.
- segcam builds its pipelines with the core's `DeviceBuild`, on a thread of its own. A build that
  fails is tried again on that device after 5 s.

When the slot reopens:

- It starts as soon as nothing holds the lost device any more.
- If something still holds it, the slot retries after 1, 2, 4, 8 and 16 s, then every 30 s.
- It always asks for the adapter it lost.
- A failed open is retried on the same delays for as long as the process runs. That includes the
  first open.

Other cases:

- A wait for the GPU that times out returns `RenderError::Timeout` and keeps the device. The wait
  is 1 s for a live render, and 10 s for an export or on a software adapter.
- A machine without a GPU draws on a software adapter (WARP on Windows). A render there holds
  the core's software draw lock until the GPU is done, because two devices drawing at once on
  WARP crash it. The render waits at most 10 s for the lock and 10 s for the GPU. Past either,
  it fails with `RenderError::Timeout`.
- An open holds the D3D12 device lock. Each DirectML session holds it only while it is made or
  dropped, so an open waits for one session at most, not for the whole face model load. Face
  models that keep failing to load are retried on the same delays.
- Face models on the CPU are released when a D3D12 device is lost, if the CPU was picked while a
  DirectML adapter was timed. The reload times the devices again, since the card may be free.
- A render fails when no device opens at all, and with `RenderError::OutOfMemory` for a canvas
  larger than the device supports.
- A full tile atlas gives up the oldest frames' windows, and the report says so. The first
  editor render that gives windows up writes one line to the log. After Effects fails such a render,
  since an export must not leave windows out. OpenFX writes a line to the log for each such
  render that may be exported.
- In a browser, a render that can't draw into the host's texture fails, and the page shows its
  input.

### Tile memory

Each instance keeps its windows' pixels in a tile atlas on the GPU (`swarm_pass.rs`).

- Live renders on a device share 2 GiB of atlas, or 256 MiB in a browser.
- An editor render can grow its own atlas to that limit, whatever the others hold.
- After Effects renders many frames at once. Each waits until the card has room for it
  (`tile_gate.rs`). The limit is the card's memory less 5 GiB, and at least 2 GiB.
- A render short of room can empty the atlases of idle editor instances. They read their trail
  again on their next render.
- A live render can also empty the atlas of a live instance that hasn't rendered for 3 s, such as the
  segcam on a clip that stopped. That trail starts over when the clip plays again.
- A live instance keeps its atlas after the trail gets shorter, because a new texture costs a slow
  render. It gives layers back when another instance needs the room. In an editor the atlas shrinks
  after a while.
- A live atlas grows before it is full, a few layers a render.

### Detection and drawing

Detection runs on the CPU: a connected component labeller over a grid, 192 columns by default, fed
one frame at a time. Every output draws on the GPU every render
([Swarm draw](../BENCHMARK.md#swarm-draw)). Overlay and the mattes are laid out on the CPU in whole
output pixels (`output_pass.rs`), and the GPU copies the frame and fills the rects. Each analysed
frame's tiles are cut into the GPU's tile atlas while its pixels are at hand (`tile_cut.wgsl`).
Without a device a render fails ([Device loss](#device-loss)).

## Building

```bash
cargo vfx build -p segcam-motion      # segcam.plugin, .ofx.bundle and .bundle
cargo vfx package -p segcam-motion    # macOS installers for After Effects and OpenFX
cargo vfx install -p segcam-motion    # Resolume; on macOS prints the sudo commands for the others
```

In every host it shows as **segcam**: **Effect ▸ LO.FI.SCI.FI ▸ segcam** in After Effects,
**LO.FI.SCI.FI / segcam** in OpenFX hosts and **segcam** in Resolume.

Saved projects find the plugin by its identifiers: the After Effects match name
`LOFISCIFI segcam`, the OpenFX identifier `com.lofiscifi.segcam` and the FFGL code `SGCM`.
v0.1.0 used `LOFISCIFI segcam Motion Rust` and `com.lofiscifi.SegcamMotionRust`, so its After
Effects and OpenFX projects need segcam added again; from v0.1.1 on they stay. They differ from
jamecoyne's C++ effect's, so both install side by side and a project keeps whichever of the two
it was saved with. The files are named `segcam`, and its logs are
`~/Library/Logs/segcam-<host>.log` (on Windows, in `%TEMP%`).

## In the preview app

```bash
cargo vfx preview -p segcam-motion -- clip.mp4
```

opens the preview on segcam, with test patterns, images, video files, a webcam, or Spout or Syphon
input. On the web build,
add `?effect=segcam` to the page's address.

The preview hands segcam one frame per render. A new time adds the input to its history. The same
time renders that frame again with the current parameters. An earlier time, such as a seek back,
starts over.

On the desktop, the preview waits for each frame's readback, so an MP4 export sees every frame. A
browser can't wait on the GPU, so its output runs a frame or two behind.

## Checking it

```bash
cargo test -p segcam-motion
```

runs the core checks, and the effect through vfx-core's `CpuEffect` interface:

- A jumping square is found where it lands and where it left.
- A still frame never moves, and the first frame is only a reference.
- 8, 16 and 32 bpc agree, and only the frames the output draws from are read.
- Mirroring lands on the other side, and the mattes are opaque only on motion.
- The swarm caps its pile, and the window chrome matches the bake.

`segcam-motion` takes the same options as the C++ effect's CLI, and the two can be compared on any
clip. Its Background default is 64 where the C++ CLI's is 16, and its Trail frames default is 60
where the C++ CLI's is 24. Pass both to compare:

```bash
cargo build --release -p segcam-motion --bin segcam-motion
ffmpeg -i in.mov -vf scale=960:540 -f rawvideo -pix_fmt argb - |
  target/release/segcam-motion 960 540 --mode overlay --background 16 |
  ffmpeg -f rawvideo -pix_fmt argb -s 960x540 -r 30 -i - -pix_fmt yuv420p out.mp4
```

The host harnesses run the CLI as `segcam-motion --cases`, which reads one sequence per line from
stdin, so many sequences share one GPU device. Tests that draw share one device too, and hold
`gpu::gpu_test_lock` while they do.

Overlay and Box matte match byte for byte, at sizes up to 1920x1080 and with non default options,
when the C++ is built with `-ffp-contract=off`. Every output draws on the GPU and holds to the stored
references (`tests/gpu.rs`). The GPU computes Motion matte's soft edges in 32-bit float, so a few of
those pixels can be one level apart from the C++, and so can Swarm's. The CLI's `--straight-alpha`
selects the straight alpha convention, `--hidden-color` treats colour under transparent pixels as
masked, as After Effects renders do, and `--float` renders the same 8 bit stream with the float
core, for the host comparisons.

Two options aren't in the C++ CLI. `--preset 1.1` renders segcam 1.1's look (the benchmark's "1.1
look"), and `--fps` gives the clip's frame rate, to analyse as often as the plugins do. The CLI keeps
its work between frames as Resolume does, which gives the same output as rendering each frame from
scratch.

### The grid wait in tests

`SEGCAM_GRID_WAIT` is the FFGL harness's switch between the two texture paths. segcam reads it
when the process makes its first renderer:

- `off` turns the wait off, for the path that draws the newest analysis back.
- `1000` waits up to a second, so every frame gets its own analysis on a slow runner too.
- `1000,500` also sets the pause after a timed out wait to 500 ms.

### After Effects

With the plugin installed (and the C++ effect, for the comparison):

```bash
python3 plugins/segcam/segcam-motion/ae-tests/run.py
```

(`python` or `py` on Windows) builds 8, 16 and 32 bpc projects in After Effects, with a comp per
output mode for each effect, renders them with `aerender`, and checks that the Rust effect matches
the C++ one within a level (at 16 and 32 bpc After Effects dithers its 8 bit TIFF output), that
Multi Frame Rendering on and off give identical frames, and that the movers were found. `--clip`
uses real footage instead of the generated squares.

It runs on macOS and Windows. On Windows the plugin is a folder in MediaCore,
`C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\segcam\`, holding
`segcam.aex` and the DXC files beside it; the face models use the `DirectML.dll` After Effects
ships in its own folder. The harness runs its project script with `AfterFX.exe -r`. Without the
C++ effect installed, the comparison is skipped.

### OpenFX

```bash
SEGCAM_TEST_DIR=/tmp/segcam OFX_INCLUDE=/path/to/openfx/include ./plugins/segcam/segcam-motion/ofx-tests/run.sh
```

renders a 32 frame, 320x180 moving square sequence through the VFX Preview mini host's suites and
compares it with the CLI in Overlay, Motion matte and Swarm, at all three depths, both row orders,
and straight and premultiplied alpha, each rendered forwards, backwards, shuffled and cold: 144
comparisons (`--quick`: the 48 at 8 bits). High depth outputs are compared after rounding to 8 bit
levels; this is not a native 16 bit or HDR precision check.

Six more comparisons use a clip whose left half is transparent with colour under it. On an
unpremultiplied clip none of that colour may show. On a clip marked opaque it counts as visible.

On Windows the script also removes the D3D12 device in the middle of a run, and quits or unloads the
plugin while the face models load.

The OpenFX target declares temporal access, except in DaVinci Resolve, where playback needs it off.
RGBA images are converted to top down ARGB, with either sign of row stride; 8 bit renders in u8, 16
bit (white 65535) and float render in float. The host's alpha convention is kept.

After Effects, Premiere and unpremultiplied OpenFX clips can hold colour under transparent pixels,
such as footage under a mask (`Context::hidden_color`). segcam finds nothing in it. Windows stay
solid and show transparent parts black.

### Resolume (FFGL)

```bash
./plugins/segcam/segcam-motion/ffgl-tests/run.sh
```

runs the shared FFGL mini host's checks (metadata, padded textures, GL state, the current Windows
context) with segcam's own cases. It times all four modes at 720p and 1080p after filling the
history. Then it sends 48 frame moving object sequences through the plugin and the CLI.
They cover exact and padded allocations, partial and zero alpha, non default settings, backwards
time and resize. Some hand each picture over twice, also across a rewind and after a resize.
The outputs must match byte for byte after converting the CLI's straight ARGB to
FFGL's premultiplied ARGB.

That holds for frames through RAM (`VFX_FFGL_PATH=ram`). It holds for a texture input too, with
the grid wait at a second (`SEGCAM_GRID_WAIT=1000`), so each render draws its own analysis. On
Windows the mini host also checks that the plugin's log says every frame went in as a texture, so
run it with OpenGL on an NVIDIA GPU.
Without the wait a texture input shows an earlier analysis. On macOS that is always the frame
before's, so the swarm is also compared with the CLI's frame before. On Windows it differs from
run to run, so that comparison runs on macOS only.

A picture handed over twice must show the same pixels the second time, on every path. The plugin
counts the repeats it showed from the kept output and the ones it rendered again. Their sum must
equal the repeats handed over, and at least one must be kept. A repeat renders again when its
picture was incomplete and the source has stopped bringing frames. A
value changed in between makes it render. `segcam-small-change` moves a 16 pixel block across a
still 1080p picture, and no call may show the kept output. On macOS, `segcam-input-read-failure`
makes one texture input read fail (`VFX_FFGL_FAIL_INPUT_READ_AFTER`). That call passes the frame
through, and every other repeat must still be kept or rendered again.
`segcam` skips the frame time benchmark; `segcam-timing` runs only that benchmark; `--work-dir PATH`
after the case selects where the temporary raw files go. `FFGL_MINIHOST_SOFTWARE=1` selects Apple's
software GL renderer, as on macOS CI. On Windows, run from Git Bash with `CC` set. `--quick` before
the case sends only the default settings through each mode, for iterating.

On Windows it also reopens a lost device, repeats frame sizes, and deinitialises the plugin while it
is busy.

FFGL expresses Box color as consecutive Box red, Box green and Box blue parameters. Host time running
backwards, or a size change, starts the history over. More Background or Trail frames take time to
fill; scrubbing cannot ask the host for missing history.
