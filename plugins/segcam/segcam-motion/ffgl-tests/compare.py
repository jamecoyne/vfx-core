#!/usr/bin/env python3
"""Compare the FFGL texture output against the standalone CLI, byte for byte."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from batch import Batch


def sequence(width, height, count):
    frames = bytearray()
    for frame in range(count):
        image = bytearray(width * height * 4)
        left = 16 + (frame * 7) % (width - 80)
        top = 20 + (frame * 3) % (height - 70)
        for y in range(height):
            for x in range(width):
                moving = left <= x < left + 40 and top <= y < top + 35
                alpha = 0 if x < 5 else (128 if y > height * 2 // 3 else 255)
                color = (232, 201, 169) if moving else (19 + x % 11, 29 + y % 9, 43)
                i = (y * width + x) * 4
                image[i:i + 4] = bytes((alpha, *(color if alpha else (0, 0, 0))))
        frames.extend(image)
    return bytes(frames)


#: Where the host's frame reaches segcam as a texture unless VFX_FFGL_PATH=ram is set. On Windows
#: that needs OpenGL on an NVIDIA GPU.
TEXTURE_INPUT = sys.platform in ("darwin", "win32")
#: Where a render without the grid wait always shows the frame before's analysis. On Windows
#: it shows this frame's, the frame before's or an older one, differently in every run.
STEADY_LAG = sys.platform == "darwin"
#: The RAM path, which takes the input's pixels.
RAM = dict(os.environ, VFX_FFGL_PATH="ram")
#: The texture path waiting up to a second for each frame's grid, so a slow runner still
#: draws every frame with its own analysis. On Windows the mini host fails unless the
#: plugin's log says every frame went in as a texture.
WAITED = dict(os.environ, SEGCAM_GRID_WAIT="1000", FFGL_MINIHOST_REQUIRE_TEXTURE_INPUT="1")
#: The texture path without the wait, drawing the newest analysis that is back.
UNWAITED = dict(os.environ, SEGCAM_GRID_WAIT="off", FFGL_MINIHOST_REQUIRE_TEXTURE_INPUT="1")


def premultiply(argb):
    result = bytearray(argb)
    table = [bytes((v * a + 127) // 255 for v in range(256)) for a in range(256)]
    for i in range(0, len(result), 4):
        lut = table[result[i]]
        result[i + 1] = lut[result[i + 1]]
        result[i + 2] = lut[result[i + 2]]
        result[i + 3] = lut[result[i + 3]]
    return bytes(result)


class Renderers:
    """The CLI and the mini host, one process each and one more for each way frames go in, so a
    comparison opens a GPU device for each and not for every sequence."""

    def __init__(self, args, directory):
        self.args = args
        self.directory = directory
        self.cli_process = Batch([args.cli.resolve(), "--cases"])
        self.hosts = {}

    def cli(self, options, raw):
        """The CLI's frames for `raw`. `options` start with the width and height."""
        source, output = self.directory / "cli-input.argb", self.directory / "cli-output.argb"
        source.write_bytes(raw)
        self.cli_process.run(f"the CLI, {' '.join(options)}", source, output, *options)
        return output.read_bytes()

    def host(self, path, env, name, *fields):
        """The plugin's frames for `fields`: width, height, mode, input, padding, variant."""
        if path not in self.hosts:
            self.hosts[path] = Batch([self.args.host.resolve(), self.args.plugin.resolve(), "segcam-streams"], env)
        *before, padding, variant = fields
        output = self.directory / "plugin.argb"
        self.hosts[path].run(f"{name}/{path}", *before, output, padding, variant)
        return output.read_bytes()

    def close(self):
        for process in (self.cli_process, *self.hosts.values()):
            process.close()


def lagged_swarm(renderers, command, segments, size):
    """What a live swarm from a texture input shows without the grid wait: the analysis of
    the frame before, so frame n is the CLI's n - 1, and its trail counts from frame n, one
    analysed frame fewer. The first frame of a run has none before it and shows its own. A
    source backdrop would show frame n, which the CLI can't, so it isn't compared here."""
    command = command.copy()
    if "--trail" in command:
        i = command.index("--trail") + 1
        command[i] = str(int(command[i]) - 1)
    else:
        command += ["--trail", "59"]
    frames = b""
    for segment in segments:
        drawn = renderers.cli(command, segment)
        frames += drawn[:size] + drawn[:-size]
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RUNNER_TEMP", "target/ffgl-minihost")))
    parser.add_argument("--quick", action="store_true", help="the default settings only, in every mode")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    width, height, count = 320, 180, 48
    raw = sequence(width, height, count)
    size = width * height * 4
    cases = 0
    with tempfile.TemporaryDirectory(prefix="segcam-", dir=args.work_dir) as directory:
        directory = Path(directory)
        source = directory / "input.argb"
        source.write_bytes(raw)
        renderers = Renderers(args, directory)
        for mode, name in enumerate(("overlay", "matte", "boxmatte", "swarm")):
            base = [str(width), str(height), "--mode", name, "--straight-alpha"]
            # The "twice" variants hand each picture over twice; the mini host checks the
            # repeats and writes the first calls.
            variants = ["default"] if args.quick else ["default", "custom", "rewind", "resize", "twice",
                                                       "twice-rewind", "twice-resize"]
            if name == "swarm":
                variants.append("source")
            for variant in variants:
                command = base.copy()
                if variant == "source":
                    command += ["--swarm-background", "source"]
                if variant == "custom":
                    command += ["--sensitivity", "90", "--adaptation", "12.5", "--background", "4",
                                "--min-size", "0.125", "--max-segments", "8", "--grid", "96",
                                "--mirror", "--no-labels", "--trail", "5", "--max-tiles", "12"]
                segments = (raw[:24 * size], raw[24 * size:]) if "rewind" in variant else (raw,)
                reference = b"".join(renderers.cli(command, segment) for segment in segments)
                assert len(reference) == len(raw), "CLI returned the wrong number of frames"
                expected = premultiply(reference)
                # The RAM path takes pixels and matches the CLI frame for frame. So does
                # the texture path while each render waits for its own frame's grid.
                paths = [("ram", expected, RAM)]
                if TEXTURE_INPUT:
                    paths.append(("texture", expected, WAITED))
                # Unwaited renders are incomplete, so a repeat after a hitch renders again with
                # newer analysis. Ram and texture check the twice variants' repeats.
                if STEADY_LAG and name == "swarm" and variant != "source" and not variant.startswith("twice"):
                    lagged = premultiply(lagged_swarm(renderers, command, segments, size))
                    paths.append(("no-wait", lagged, UNWAITED))
                # Both padded and exact allocations exercise the default settings.
                for padding in ((0, 1) if variant == "default" else (1,)):
                    for path, want, env in paths:
                        actual = renderers.host(path, env, f"{name}/{variant}/pad={padding}",
                                                width, height, mode, source, padding, variant)
                        if actual != want:
                            first = next((i for i, (a, b) in enumerate(zip(actual, want)) if a != b), min(len(actual), len(want)))
                            raise AssertionError(f"{name}/{variant}/pad={padding}/{path}: mismatch at byte {first}, "
                                                 f"frame {first // size}, got {actual[first:first+4]!r}, expected {want[first:first+4]!r}")
                        cases += 1
                        print(f"IDENTICAL {name:8} {variant:7} padded={padding} {path:7}: {count} frames", flush=True)
        cases += unwaited_marks(renderers, source, raw, width, height, size)
        cases += held_swarm(renderers, directory, raw, width, height, size)
        renderers.close()
    print(f"{cases} sequences, {cases * count} frames: identical 8-bit premultiplied ARGB")


def unwaited_marks(renderers, source, raw, width, height, size):
    """Overlay and the mattes from a texture input without the grid wait draw the newest
    analysis that is back over the current frame, which no CLI frame shows. Checked here:

    - the first frame is the CLI's;
    - the mattes move with the subject after it;
    - a run repeats exactly;
    - it differs from the RAM path's, so the texture path was taken.

    Returns the number of sequences checked."""
    if not STEADY_LAG:
        return 0
    checked = 0
    for mode, name in enumerate(("overlay", "matte", "boxmatte")):
        first = premultiply(renderers.cli([str(width), str(height), "--mode", name, "--straight-alpha"], raw[:size]))
        runs = []
        for path, env in (("no-wait", UNWAITED), ("no-wait", UNWAITED), ("ram", RAM)):
            runs.append(renderers.host(path, env, f"{name}/marks", width, height, mode, source, 1, "default"))
        assert runs[0][:size] == first, f"{name}/texture: the first frame isn't the CLI's"
        # A matte is only the marks. The subject is somewhere else in every frame after the
        # first, so from frame 2 on, when the newest analysis that is back is a later one, no
        # matte repeats the first. Overlay draws over the current frame, which differs anyway.
        if name != "overlay":
            frozen = [n for n in range(2, len(raw) // size) if runs[0][n * size:(n + 1) * size] == first]
            assert not frozen, f"{name}/texture: frames {frozen} repeat the first, the marks don't move"
        assert runs[0] == runs[1], f"{name}/texture: two runs differ"
        assert runs[0] != runs[2], f"{name}/texture: the same as the RAM path, so not drawn from the texture"
        print(f"IDENTICAL {name:8} default padded=1 no-wait: first frame, and run to run",
              flush=True)
        checked += 1
    return checked


def held_swarm(renderers, directory, raw, width, height, size):
    """A clip paused halfway: its last frame comes again and again. A repeat isn't a new frame,
    so the swarm's windows stay, on the texture path as on the RAM path. Returns the number of
    sequences checked."""
    assert len(raw) >= 24 * size, "the held sequence needs 24 frames"
    held = raw[:24 * size] + raw[23 * size:24 * size] * 24
    source = directory / "held.argb"
    source.write_bytes(held)
    # Without the wait, frame 23 draws with frame 22's analysis and is incomplete. From it on, the
    # picture changes once at most, and the last frame is the waited run's still.
    paths = [("ram", RAM)]
    if TEXTURE_INPUT:
        paths.append(("texture", WAITED))
    if STEADY_LAG:
        paths.append(("no-wait", UNWAITED))
    stills = {}
    for path, env in paths:
        frames = renderers.host(path, env, "held", width, height, 3, source, 1, "default")
        held_frames = [frames[n * size:(n + 1) * size] for n in range(23, 48)]
        if path == "no-wait":
            changes = sum(a != b for a, b in zip(held_frames, held_frames[1:]))
            assert changes <= 1, f"held/{path}: the picture changed {changes} times while held"
            assert held_frames[-1] == stills["texture"], f"held/{path}: the last frame differs from the waited still"
            print(f"IDENTICAL swarm    held    padded=1 {path:7}: frames 23 to 47 settle on the waited still",
                  flush=True)
            continue
        still = held_frames[0]
        assert any(still[i] for i in range(0, size, 4)), f"held/{path}: no windows on the held frame"
        for n, frame in enumerate(held_frames[1:], start=24):
            assert frame == still, f"held/{path}: frame {n} changed while held"
        stills[path] = still
        print(f"IDENTICAL swarm    held    padded=1 {path:7}: frames 23 to 47 stay", flush=True)
    if not TEXTURE_INPUT:
        return len(paths)
    # Time runs back at frame 24 onto the held picture: the history starts over with it, so the
    # texture path draws what the RAM path draws. Overlay shows the frame itself, which a
    # history left empty would not.
    runs = {}
    for path, env in (("ram", RAM), ("texture", WAITED)):
        frames = renderers.host(path, env, "rewound held", width, height, 0, source, 1, "rewind")
        runs[path] = frames[24 * size:]
    assert any(runs["ram"][i] for i in range(0, size, 4)), "rewound held: an empty picture on the RAM path"
    assert runs["texture"] == runs["ram"], "rewound held: the texture path differs from the RAM path"
    print("IDENTICAL overlay  rewound held padded=1 texture: frames 24 to 47 as on the RAM path", flush=True)
    return len(paths) + 1


if __name__ == "__main__":
    main()
