# segcam

segcam picks out sections of a shot (what moves, what is bright, faces and bodies) and turns them
into labelled boxes, mattes, or Swarm: a collage of frozen tiles drawn as macOS style windows that trail
the subject.

## Install

Download segcam from the [latest release](https://github.com/jamecoyne/vfx-core/releases/latest).
Close the app before you install, then start it again.

| | Windows | macOS |
|---|---|---|
| Installer | `segcam-<version>-Windows-Setup.exe`: Resolve, Nuke and Natron, Resolume, After Effects and Premiere Pro | `segcam-<version>-macOS.pkg`: Resolve, Nuke and Natron, Resolume, After Effects and Premiere Pro |
| By hand | `segcam-<version>-Windows-OpenFX.zip`, `-Resolume.zip`, `-AfterEffects.zip` | `segcam-<version>-macOS-OpenFX.zip`, `-Resolume.zip`, `-AfterEffects.zip` |

Each installer lets you pick the apps, with the ones it finds already checked, and whether to add
vfx-core's example effects. On macOS the examples go to Resolve, Nuke, Natron, After Effects
and Premiere Pro, not to Resolume. Resolume's plugin goes in your Documents, in
`Resolume Arena/Extra Effects` (or `Resolume Avenue`). Each zip holds one app's plugin and a
`README.txt` naming the folder it goes in.

The Windows installer isn't signed yet, so Windows warns that it is from an unknown publisher. Click
**More info**, then **Run anyway**.

| Host | Find it under |
|---|---|
| DaVinci Resolve | Effects, Open FX, Filters, LO.FI.SCI.FI, segcam |
| Resolume Arena and Avenue | Effects, segcam |
| After Effects | Effect, LO.FI.SCI.FI, segcam |

On macOS, if Arena hangs at start after you copy the bundle from the zip, clear the download flag on
it and start Arena again:

```bash
xattr -dr com.apple.quarantine ~/Documents/Resolume\ Arena/Extra\ Effects/segcam.bundle
```

To try segcam without installing anything, open the
[browser build](https://jamecoyne.github.io/vfx-core/?effect=segcam). To build the plugins from a
clone of this repository, see the [developer guide](../../docs/DEVELOPING.md#building-and-running).

### From v0.1.0

v0.1.0 named the plugin `SegcamMotionRust`, and the installers remove it for each app you install.
If you copied v0.1.0 by hand, delete
`SegcamMotionRust.ofx.bundle`, `SegcamMotionRust.dll` or `SegcamMotionRust.bundle`, or the
`SegcamMotionRust` folder or `SegcamMotionRust.plugin` in MediaCore. Resolume keeps loading v0.1.0
while it is there, because both have the same plugin ID.

Resolve and After Effects projects saved with v0.1.0 will need segcam added to the clip again,
with its controls set again. Resolve won't export a clip that still has v0.1.0's segcam on it, even
switched off, and says GPU processing failed: delete that segcam from the clip (Resolve's notice
about a missing plugin calls it `com.lofiscifi.SegcamMotionRust`) and add segcam again.

### Uninstall

On Windows, remove **segcam plugins** in Settings, Apps. On macOS, delete what you installed;
Finder asks for your password for the first three:

- `/Library/OFX/Plugins/segcam.ofx.bundle`
- `/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/segcam.plugin`
- `/Library/Application Support/segcam`
- `~/Documents/Resolume Arena/Extra Effects/segcam.bundle` (or `Resolume Avenue`)
- any example effects you added, next to segcam's bundles, such as `Blend.ofx.bundle` and
  `Blend.plugin`

To clear the installer's records of segcam and the examples too, run
`pkgutil --pkgs | grep -e com.lofiscifi.segcam -e com.vfx-core | xargs -n 1 sudo pkgutil --forget`.
segcam's logs, `segcam-*.log` in `~/Library/Logs`, can go as well.

## Using it

Add segcam to a clip or layer and pick an **Output**. It starts as Swarm:

| Output | What you get |
|---|---|
| Overlay | the clip, with a labelled box on each section |
| Motion matte | the clip cut out by what moves |
| Box matte | the clip cut out by the boxes |
| Swarm | the window collage, newest on top |

**Detect** picks what counts as a section: Motion, Threshold (brighter than **Level**, or darker
with **Invert**) or Faces only. **Face**, **Eyes**, **Mouth** and **Body** enable detection of
those. **Mirror** flips the picture for a selfie camera. Every control is listed under
[Parameters](segcam-motion/README.md#parameters).

In After Effects a frame renders the same however you get to it, and in Resolve an export from the
start of a clip does too. When Resolve's playback has skipped frames or jumped ahead, segcam reads
about 1 GB of earlier frames a render, at most 2 GB, and the trail fills in over the next frames. A paused frame or
an export reads all the frames it needs, up to a memory limit. An export that starts in the middle of
a clip and needs more than that can show a shorter trail in its first frames: start it a second
earlier and trim.
During playback, Resolve skips any dropped frames to keep up, and playback can differ from an
export.

Colour hidden under transparent pixels, such as footage under an After Effects mask, isn't analysed.
Swarm's windows show those parts black.

In Resolume, detection settings and Mirror that you change while it plays reach new windows only.
Windows already on screen keep the ones they were made with. Swarm backdrop, Live windows, Swarm
overlay, a shorter trail and fewer tiles apply at once. A longer trail or more tiles fill in from
new frames. Changing Grid width starts the windows over.

## The browser and the preview app

The [browser build](https://jamecoyne.github.io/vfx-core/?effect=segcam) runs segcam with
nothing to install, in a current Chrome, Edge or Safari. It draws with WebGPU where the browser has
it, and falls back to WebGL2 where it doesn't. Drop a video on the page, open one from the source
menu, or pick the webcam there.

The preview app runs it on a test pattern, an image, a video file, a webcam, or another app's Spout
(Windows) or Syphon (macOS) output, such as TouchDesigner's. It has a panel for every control and
records the result to an MP4. On
Windows it draws with D3D12. It [builds from a clone](../../docs/DEVELOPING.md#building-and-running):

```bash
cargo vfx preview -p segcam-motion -- clip.mp4
```

## What it needs

On a Mac, macOS 14 or later. Integrated graphics from 2020 or later (Intel UHD 770 or Iris Xe, AMD Radeon 680M, any Apple M1 or
newer) with a 6 core CPU. A discrete GPU from 2019 or later (AMD RX 5700 XT, NVIDIA RTX 2060) or an
Apple M1 Pro and up runs it comfortably. segcam always draws on the GPU. A machine
without one draws in software, which is much slower.

## Known limits

- After Effects renders each frame from scratch on an adjustment layer, on a layer that plays
  backwards, and while a detection setting, Grid width or Mirror is animated. That is much slower.
- In After Effects, three or more segcams on one layer take very long to render, even for a single
  frame.
- If a frame's windows don't fit on the graphics card, After Effects fails the render with an error.
  Resolve leaves out the oldest windows and writes a line to the log. Lowering Trail frames or Swarm
  max tiles helps.
- In Resolve, the first picture after a pause or a seek can take a few seconds, since segcam reads
  every frame its trail needs. That way an export has the right picture from its first frame.
- In Resolve on Windows, several segcams on one clip need a lot of graphics memory. With 12 GB or less,
  their trails can be shorter in the first seconds of an export, and all through an export that is
  slower than one frame a second. A shorter Trail avoids it. We recommend one segcam per clip:
  three or more can use up all the memory and end Resolve.
- In Resolume, segcams that play at the same time share 2 GB of graphics memory for their windows.
  Two of them at 4K can lose their oldest windows.
- In Resolve, a keyframed detection control shortens the trail when the earlier frames don't fit the
  memory limit, as at 4K in float or with very long trails.
- In Premiere Pro segcam gets one frame at a time, so Motion finds nothing and Swarm has no trail.
- Detect starts on Motion in the browser build. Its faces run on the CPU, so on a slow machine
  their windows appear less often. The picture keeps its frame rate.
- Record doesn't work in the browser build on WebGL2 yet. It works on WebGPU.
- We recommend a DXV copy of a clip for a show in Resolume. Resolume decodes DXV on the GPU and
  H.264 on the CPU, and H.264 with few keyframes can drop frames after a trigger and at each loop
  point. Resolume [recommends DXV](https://resolume.com/support/en/preparing-media) too, and its
  Alley app converts a clip.
- We recommend keeping Resolve's render cache off for segcam. An export can contain wrong pictures
  when all three of these are on:
  - Playback, Render Cache, User
  - The clip's Render Cache OFX Filter, segcam
  - Use render cached images in the export's Advanced Settings

  Resolve's cache can then hold pictures from playback. A plugin can't tell a render that will be
  saved from playback. New projects have all three off.
- Under a constant retime, a Resolve export depends on the order Resolve opens frames in, and two
  exports can differ. Speed ramps have not been tested.

## For developers

- [segcam spec](SPEC.md)
- [Roadmap](ROADMAP.md)
- [Testing performance](BENCHMARK.md)
- [segcam Motion internals](segcam-motion/DEVELOPING.md)
