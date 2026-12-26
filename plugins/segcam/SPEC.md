# segcam 1.0 technical spec

Status: draft. Behaviour decisions: jamecoyne.
Work order and later plans: [ROADMAP.md](ROADMAP.md). How to measure speed: [BENCHMARK.md](BENCHMARK.md).

## 1. Scope

segcam 1.0 is the `segcam-motion` effect (with `segcam-face`) shipped as plugins for three hosts:

| Host | Plugin | Platforms |
|---|---|---|
| DaVinci Resolve | OpenFX | Windows, macOS |
| Resolume Avenue and Arena | FFGL | Windows, macOS |
| After Effects | After Effects | Windows, macOS |

The preview app keeps working with every 1.0 effect, on the desktop and in the browser.

## 2. Definitions

| Term | Meaning |
|---|---|
| Reference | segcam 1.1, jamecoyne's macOS app, for look and behaviour |
| Live host | hands over frames forward, one at a time, never changed: Resolume, the preview |
| Editing host | asks for frames in any order, may change earlier frames, may skip some: Resolve, After Effects |
| Fresh render | a render by a newly made effect, with no kept state |
| Kept render | a render by an effect that kept work from earlier renders |
| Level | 1/255 of white, at every depth |
| Streaming | the host asking for a frame 1 to 120 frames after the last one, within 1 s of rendering it |

## 3. Functional requirements

Status: done (on `main`), PR (written, in review), todo.

| ID | Requirement | Acceptance | Status |
|---|---|---|---|
| F1 | Detection finds motion, threshold, faces, eyes, mouths and bodies as the reference does | against jamecoyne's C++ CLI ("Checking it" in `segcam-motion/DEVELOPING.md`): Overlay and Box matte byte for byte, Motion matte within one level, Swarm as F8. `tests/core.rs` passes | done |
| F2 | Output modes Overlay, Motion matte, Box matte and Swarm, with every control in the effect README | each mode renders in all three hosts; Overlay and Swarm compared with the CLI by the mini hosts | done |
| F3 | In editing hosts a kept render equals a fresh render, within the limits in "Kept renders" below | `vfx_host::contract::check` passes, without a budget and under one, for a held frame after every kind of change and for a stream longer than a render reads; OpenFX mini host 150 comparisons identical; `ofx-tests/host.c` checks a stream, a held frame and a stream after a jump under a budget | PR |
| F4 | While an editing host streams, earlier frames are taken as unchanged. In Resolve a render that could start an export (after a pause, a jump, an edit or a repeat) reads every frame it needs, and one of another frame within 100 ms of it trusts that. Resolve keeps each image until the render returns, so those reads have a limit: 60% of the Mac's memory if all of them fit in it (192 frames at 1080p in float on 24 GB, 128 on 16 GB, 64 on 8 GB), or 30%. On Windows two thirds of what the card has over 5 GiB, between 1 and 4 GiB of pixels, if all of them fit, or half: 129 frames on 12 GB, 64 on 8 GB. Of several segcams on one clip there, each gets a third of that room, at least 1 GiB, so their trails take longer to fill. 2 or 1 GiB elsewhere. The defaults, faces only, read 61 frames; with motion at Trail 60 and Background 64 it's 125. Past the limit the render reads the newest frames, forgets the others and leaves out every window that isn't backed by frames read since, so the trail is short and never old; the next renders read the rest (with motion at 4K on 24 GB, the 5th was whole). Until then, about 4 renders, motion is found against the part of the background read so far, as at the start of a clip. In an export with over a second between renders every render checks, so from the third neighbouring one on they keep the trail and check it in turn, and forget it when a check finds a change. Up to 8 renders in a row that come less than a second apart check nothing and keep it too. A longer stream, a repeat, a jump, a failed render or 3 seconds without a render ends this, so an export with longer waits between renders has the short trail throughout. Playback that has dropped frames, or just jumped, may draw what it kept. It fetches at most 1 GiB (32 at 1080p in float, 8 at 4K). Resolve playback that skips frames doesn't read them, except a single one at its first skip | Resolve export of frames 0 to 299 identical to main's, 300 of 300, and to stepping frame by frame, also after frames Resolve skipped while stepping (294 frames, 6 skipped); VRAM over play, stops, steps, seeks and an edit at 1080p on an RTX 4070 5.4 GB at most (5.6 GB with exports), against 10.2 GB with every frame checked, measured when an export's first render read at most 1 GiB of frames; with today's limit an export from mid clip took the card to 9.2 GB in all. On an M4 with 24 GB at 1080p in float, Resolve 21.2.2: 41 frames 0.35 to 0.6 s, 125 frames 1.6 to 2.5 s, 185 frames 2.7 to 4.1 s with Resolve at 17 GB | PR |
| F5 | An export's first renders check earlier frames | an edit followed by an immediate export renders the edited frames | done as far as the memory limit in F4. Past it an export that starts mid clip has a shorter trail in its first frames, and nothing from before an edit. So do the frames after a single pause of over a second. Past the limit, an edit can show a few frames late. It takes an edit during a render of such a slow run or within 3 seconds after it, a next render of a neighbouring frame, and an edit that leaves the frames this render checks unchanged. Each checks at least 2 once the trail has filled, so an edit to the whole clip shows at once then. While the trail fills, such an edit can show a few frames late too. Resolve's render cache can meet this and keep such a frame, if its background caching is set to start after less than 3 seconds. Resolve 21 sends a one frame begin around every render, so nothing tells an export from a play from a pause, so every such start checks. On Windows (i7-12700K, H.264) and macOS (M4, H.264), one run each, an edit a few seconds before an export matched a fresh start; the replays in `ofx-tests/host.c` cover the orders seen and In points around the paused frame, each after four edits, with and without a budget, and past the memory limit |
| F6 | A clip keeps its start: frames before the clip's first are never requested or used | Resolve render of a trimmed clip identical to the same frames rendered alone | done |
| F7 | Faces run on every 2nd analysis, the even host frame numbers (`ctx.frame`) below 90 fps; the analysis between reuses the faces and window IDs of the one before, or runs faces if it isn't available. A live render on macOS runs faces on every analysis, and a live Swarm there still makes face windows from every second answer. A live source never waits for faces: it takes the newest faces finished so far, so they can arrive late | F3 still passes on a face fixture at 60 and 120 fps, with the analysis before missing, shuffled and backwards, for sources that aren't live; a live render returns with the models locked; face cost halved in Resolve, and in Resolume on Windows, in the benchmark | done |
| F8 | Every output draws on the GPU, every render. A machine without a GPU draws on a software adapter | matches stored references within a bound on every supported GPU (`tests/gpu.rs`, "The bound" below) | done offline; the lossless Resolve export is to run again on the render passes |
| F9 | A lost GPU never crashes the app or blocks a live render. Editors wait for the next device and the effect recovers on it: segcam waits up to 30 s, then the plugin once more, for up to 30 s of backoff and 30 s for the open. Past that the render fails. Face models that stop working get up to 30 s to load again, and past that exports go on without faces. Past the memory limit of F4 a lost device is a new start, so the trail is short and fills up again; an old window never shows | A D3D12 device removal on WARP, in the preview and the OpenFX test app. Live: the input is shown and nothing panics. Editor: the frame is rendered again on the next device, and every frame after that equals an uninterrupted run's. Run by hand in Resolve 21 on an RTX 4070 (export and playback). Not run in After Effects or Resolume | done in the preview and the OpenFX test app |
| F11 | Parameter `name`s are frozen from 1.0 | `shipped_names_are_frozen` in `segcam-motion/src/effect.rs` fails if a shipped `name` changes | done |
| F12 | Windows plugins load the DirectML that ships next to them, not the system's | faces use DirectML on Windows 10 with an old system32 copy; the tests check the same | done |
| F13 | Swarm as in segcam 1.1: a window stays until Swarm max tiles newer ones push it out, within Trail frames; analysis of the frames whose number divides by round(rate / 60), at most 4, from the host's frame rate, so every frame below 90 fps, the frames between showing the last; Background counts analyses | F3 passes at 120 fps, with the analysis a frame shows missing, shuffled and backwards; the benchmark's 1.1 look preset | done |
| F14 | The core API a host implements is listed in [DEVELOPING.md](../../docs/DEVELOPING.md#what-a-host-implements); a PR that adds to it adds a row | the table names every public trait method, `Context` field and `Gpu` function on `main` | done |

### Kept renders

F3 holds a kept render in an editing host to what a fresh render gives.

- A kept render equals a fresh render in any order, after earlier frames change, and with
  frames missing.
- Where the host sets a fetch budget, as the OpenFX plugin does in Resolve, that holds for
  renders in order.
- After a pause, a jump, an edit or a parameter change, each render reads at most the budget. In
  Resolve that budget is the memory limit in F4, so within it the first render is already exact.
- In the counts below, frames are the frames a render depends on, the current one included.
- A frame held still matches a fresh render within frames / budget + 1 renders, rounded up.
  This holds after a jump, a change to every earlier frame, or a parameter change.
- A stream after a jump matches from render (frames - budget) / (budget - 1) + 1 on, rounded up.
- After a change to some earlier frames, or frames coming back, the catch up takes longer,
  because the checks first have to find the change. In a test with Background 16, Trail 12 and
  a budget of 2 it took 18 to 25 renders, where a jump takes 15.
- The budget is never under 2 frames. Two frames pass 1 GiB only above 8K in float.

### The bound

F8's Swarm references are 12 offline cases at 8 bit (6 settings at 2 sizes) and 3 in float,
drawn on WARP. Overlay, Motion matte and Box matte have 20 cases at 8 bit and 4 in float. They
were stored from the CPU draw before it went, and WARP draws them identically. Adapters round to
8 bits at different points, so where windows stack they drift apart.

- Overlay: identical.
- Swarm at 8 bit: within 8 levels. At most 300 pixels in 10,000 are off by over half a level, and
  30 by over one.
- The mattes, and Swarm in float: within one level. At most 1 pixel in 10,000 is off by over half
  a level.

## 4. Host behaviour

| | Resolve (OpenFX) | After Effects | Resolume (FFGL) |
|---|---|---|---|
| Frames in | one per render, earlier frames on request, may skip when behind | checked out before the render, renders in parallel (MFR) | one per call, forward, GL texture |
| Depth | float | 8, 16 and 32 bit | 8 bit |
| Kept state | a cache under F3, F4 | one effect per input layer and the settings that detection, the grid and Mirror use, until one of those or anything upstream changes or 10 s pass without a render; none on adjustment layers, on layers played backwards, or while one of those settings is animated | kept for the run; holds the current frame in full, and of earlier frames what the trail draws, so a detection or Mirror setting changed live reaches new windows only, and Grid width starts them over |
| Frame number | timeline frame | time divided by frame length | frames received, back to 0 on a seek back or resize |
| Analysis (F13) | every frame below 90 fps, from the project's frame rate | same, from the frame length | every frame: no frame rate |
| Faces every 2nd analysis (F7) | halves face cost | halves face cost where work is kept; otherwise one detection per render | halves face cost on Windows; on macOS faces run on every analysis |

## 5. Non functional requirements

All numbers at 1080p, measured as [BENCHMARK.md](BENCHMARK.md) says. Targets are proposals until the
first full benchmark table. The tiers include the CPU, since faces, decoding and encoding run there:

| Tier | Hardware |
|---|---|
| Must | integrated graphics from 2020 or later (Intel UHD 770 or Iris Xe, AMD Radeon 680M, any Apple M1 or newer) with a 6 core CPU |
| Target | a mid range discrete GPU from 2019 or later (AMD RX 5700 XT, NVIDIA RTX 2060), or an Apple M1 Pro or newer, with an 8 core CPU |

| ID | Requirement | Must | Target |
|---|---|---|---|
| N1 | Resolume, Overlay | 60 fps | 60 fps |
| N2 | Resolume, Swarm | 30 fps | 60 fps |
| N3 | Resolume, Swarm with all face parts | 15 fps | 30 fps |
| N4 | Resolve export, Overlay | 30 renders/s | real time |
| N5 | Resolve export, Swarm | 15 renders/s | real time |
| N6 | Resolve export, Swarm with all face parts | 10 renders/s | 24 renders/s |
| N7 | Resolve playback | no freeze over 1 s | smooth at half playback resolution |
| N8 | Resolume over 30 minutes | memory flat, no stall over 100 ms after the first 40 frames | same |
| N9 | After Effects, `aerender` of the show preset at 8 bit | no slower than 3x jamecoyne's C++ effect on the same machine; MFR on no slower per frame than off | same |
| N10 | Web preview, Swarm at the default size, in Chrome on a 2020 laptop GPU | 30 fps, no freeze over 1 s on an effect or mode switch | same |

## 6. Verification

| Check | Against | Tolerance | Guards |
|---|---|---|---|
| Detection and placement | segcam 1.1's output, recorded on footage the project can share (to record) | identical | the product |
| Motion boxes, same grid | jamecoyne's C++ effect | identical | the product |
| The effect in After Effects | jamecoyne's C++ effect | one 8 bit level | the product |
| GPU drawing | the stored references (`tests/gpu.rs`) | as F8 | the GPU path |
| Kept against fresh | `vfx_host::contract::check` | identical | F3 |

A refactor changes no output. A deliberate behaviour change must move closer to the reference and
keep F3; its PR says so and updates the reference outputs.

## 7. Release

| ID | Requirement | Status |
|---|---|---|
| R1 | One tag, `v1.0.0`, names the segcam plugins; vfx-core keeps its own version | todo |
| R2 | macOS installers signed and notarized by `release.yml` | done |
| R3 | Windows plugins as an installer and segcam's zips, each zip with a readme naming its folder | done |
| R4 | User docs: install per host, every control, the editing promise, the floor, known limits | todo |
| R5 | Before the tag: full checks, the benchmark table, a smoke test in each host on each platform and in the web preview | todo |

## 8. Non goals for 1.0

Planned after 1.0 in [ROADMAP.md](ROADMAP.md).

Premiere Pro, Nuke, Natron, Linux, iOS, the web; a draft playback mode; frames staying on the
host's GPU in apps where they go through RAM today (Resolve, After Effects, and Resolume on Windows
without an NVIDIA GPU); Windows code signing; a live only build option; splitting or refactoring vfx-core for reuse.
