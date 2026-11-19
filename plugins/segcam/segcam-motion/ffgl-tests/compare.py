#!/usr/bin/env python3
"""Compare the FFGL texture output against the standalone CLI, byte for byte."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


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


#: The RAM path, which takes the input's pixels.
RAM = dict(os.environ, VFX_FFGL_PATH="ram")
#: The texture path waiting up to a second for each frame's grid, so a slow runner still
#: draws every frame with its own analysis.
WAITED = dict(os.environ, SEGCAM_GRID_WAIT="1000")
#: The texture path without the wait, drawing the newest analysis that is back.
UNWAITED = dict(os.environ, SEGCAM_GRID_WAIT="off")


def premultiply(argb):
    result = bytearray(argb)
    table = [bytes((v * a + 127) // 255 for v in range(256)) for a in range(256)]
    for i in range(0, len(result), 4):
        lut = table[result[i]]
        result[i + 1] = lut[result[i + 1]]
        result[i + 2] = lut[result[i + 2]]
        result[i + 3] = lut[result[i + 3]]
    return bytes(result)


def lagged_swarm(command, segments, size):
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
        drawn = subprocess.run(command, input=segment, capture_output=True, check=True).stdout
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
        for mode, name in enumerate(("overlay", "matte", "boxmatte", "swarm")):
            base = [str(args.cli.resolve()), str(width), str(height), "--mode", name, "--straight-alpha"]
            variants = ["default"] if args.quick else ["default", "custom", "rewind", "resize"]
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
                segments = (raw[:24 * size], raw[24 * size:]) if variant == "rewind" else (raw,)
                reference = b"".join(subprocess.run(command, input=segment, capture_output=True, check=True).stdout
                                     for segment in segments)
                assert len(reference) == len(raw), "CLI returned the wrong number of frames"
                expected = premultiply(reference)
                # The RAM path takes pixels and matches the CLI frame for frame. So does
                # the texture path while each render waits for its own frame's grid.
                paths = [("ram", expected, RAM)]
                if sys.platform == "darwin":
                    paths.append(("texture", expected, WAITED))
                    if name == "swarm" and variant != "source":
                        lagged = premultiply(lagged_swarm(command, segments, size))
                        paths.append(("no-wait", lagged, UNWAITED))
                # Windows' default path shares the output on Vulkan and still takes the input's
                # pixels, so it matches the CLI too.
                if sys.platform == "win32":
                    paths.append(("default", expected, dict(os.environ)))
                # Both padded and exact allocations exercise the default settings.
                for padding in ((0, 1) if variant == "default" else (1,)):
                    for path, want, env in paths:
                        output = directory / "plugin.argb"
                        subprocess.run([str(args.host.resolve()), str(args.plugin.resolve()), "segcam-stream",
                                        str(width), str(height), str(mode), str(source), str(output),
                                        str(padding), variant], check=True, env=env)
                        actual = output.read_bytes()
                        if actual != want:
                            first = next((i for i, (a, b) in enumerate(zip(actual, want)) if a != b), min(len(actual), len(want)))
                            raise AssertionError(f"{name}/{variant}/pad={padding}/{path}: mismatch at byte {first}, "
                                                 f"frame {first // size}, got {actual[first:first+4]!r}, expected {want[first:first+4]!r}")
                        cases += 1
                        print(f"IDENTICAL {name:8} {variant:7} padded={padding} {path:7}: {count} frames", flush=True)
        cases += unwaited_marks(args, directory, source, raw, width, height, size)
        cases += held_swarm(args, directory, raw, width, height, size)
    print(f"{cases} sequences, {cases * count} frames: identical 8-bit premultiplied ARGB")


def unwaited_marks(args, directory, source, raw, width, height, size):
    """Overlay and the mattes from a texture input without the grid wait draw the newest
    analysis that is back over the current frame, which no CLI frame shows. Checked here:

    - the first frame is the CLI's;
    - the mattes move with the subject after it;
    - a run repeats exactly;
    - it differs from the RAM path's, so the texture path was taken.

    Returns the number of sequences checked."""
    if sys.platform != "darwin":
        return 0
    checked = 0
    for mode, name in enumerate(("overlay", "matte", "boxmatte")):
        command = [str(args.cli.resolve()), str(width), str(height), "--mode", name, "--straight-alpha"]
        first = premultiply(subprocess.run(command, input=raw[:size], capture_output=True, check=True).stdout)
        runs = []
        for env in (UNWAITED, UNWAITED, RAM):
            output = directory / "plugin.argb"
            subprocess.run([str(args.host.resolve()), str(args.plugin.resolve()), "segcam-stream",
                            str(width), str(height), str(mode), str(source), str(output), "1", "default"],
                           check=True, env=env)
            runs.append(output.read_bytes())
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


def held_swarm(args, directory, raw, width, height, size):
    """A clip paused halfway: its last frame comes again and again. A repeat isn't a new frame,
    so the swarm's windows stay, on the texture path (told by sampled rows) as on the RAM path
    (told by the whole frame). Returns the number of sequences checked."""
    assert len(raw) >= 24 * size, "the held sequence needs 24 frames"
    held = raw[:24 * size] + raw[23 * size:24 * size] * 24
    source = directory / "held.argb"
    source.write_bytes(held)
    # Without the wait, the texture path draws frame 23 with frame 22's analysis, and the
    # windows stay from frame 24 on.
    paths = [("ram", 23, RAM)]
    if sys.platform == "darwin":
        paths += [("texture", 23, WAITED), ("no-wait", 24, UNWAITED)]
    for path, first_held, env in paths:
        output = directory / "plugin.argb"
        subprocess.run([str(args.host.resolve()), str(args.plugin.resolve()), "segcam-stream",
                        str(width), str(height), "3", str(source), str(output), "1", "default"],
                       check=True, env=env)
        frames = output.read_bytes()
        still = frames[first_held * size:(first_held + 1) * size]
        assert any(still[i] for i in range(0, size, 4)), f"held/{path}: no windows on the held frame"
        for n in range(first_held + 1, 48):
            assert frames[n * size:(n + 1) * size] == still, f"held/{path}: frame {n} changed while held"
        print(f"IDENTICAL swarm    held    padded=1 {path:7}: frames {first_held} to 47 stay", flush=True)
    if sys.platform != "darwin":
        return len(paths)
    # Time runs back at frame 24 onto the held picture: the history starts over with it, so the
    # texture path draws what the RAM path draws. Overlay shows the frame itself, which a
    # history left empty would not.
    runs = {}
    for path, env in (("ram", RAM), ("texture", WAITED)):
        output = directory / "plugin.argb"
        subprocess.run([str(args.host.resolve()), str(args.plugin.resolve()), "segcam-stream",
                        str(width), str(height), "0", str(source), str(output), "1", "rewind"],
                       check=True, env=env)
        runs[path] = output.read_bytes()[24 * size:]
    assert any(runs["ram"][i] for i in range(0, size, 4)), "rewound held: an empty picture on the RAM path"
    assert runs["texture"] == runs["ram"], "rewound held: the texture path differs from the RAM path"
    print("IDENTICAL overlay  rewound held padded=1 texture: frames 24 to 47 as on the RAM path", flush=True)
    return len(paths) + 1


if __name__ == "__main__":
    main()
