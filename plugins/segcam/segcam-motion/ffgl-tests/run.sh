#!/usr/bin/env bash
# segcam as an FFGL plugin: the shared FFGL mini host's checks (which include segcam's own
# cases), then its frames against the CLI's. Usage: ./ffgl-tests/run.sh [--quick] [case] [compare args]
# --quick sends only the default settings through each mode (8 of the 20 sequences), for iterating.
set -euo pipefail
# Plugin and CLI draw on the same adapter, so these checks are byte for byte.
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../../../.."
target="$root/target"
quick=()
if [ "${1:-}" = --quick ]; then quick=(--quick); shift; fi
case_name="${1:-all}"
# The CLI first: building it rebuilds the library without FFGL.
cargo build -p segcam-motion --bin segcam-motion --release --quiet
EFFECT=segcam-motion SEGCAM_CHECKS="$here" "$root/vfx-core/wrappers/ffgl/minihost/run.sh" "$case_name"
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) plugin="$target/release/segcam_motion.dll" host="$target/ffgl-minihost/minihost.exe" cli="$target/release/segcam-motion.exe" ;;
  *) plugin="$target/release/libsegcam_motion.dylib" host="$target/ffgl-minihost/minihost" cli="$target/release/segcam-motion" ;;
esac
# On the GPU, each in a process of its own, since a process has one device slot. Windows only,
# like the shared frames they need.
if [ "$case_name" = all ] && [ "${host%.exe}" != "$host" ]; then
  "$host" "$plugin" segcam-device-reopen
  "$host" "$plugin" segcam-ram-fallback
  "$host" "$plugin" segcam-size-cycles
fi
# A change between the rows a sample would read, in a process of its own for the same reason.
if [ "$case_name" = all ]; then
  "$host" "$plugin" segcam-small-change
fi
if [ "$case_name" = all ] && [ "${host%.exe}" != "$host" ]; then
  # A host that quits or deinitialises the plugin while it is busy. Each quit is a process of its
  # own, whose exit code tells a crash.
  for ms in 0 40 200 600; do
    for end in exit unload; do
      timeout 120 "$host" "$plugin" segcam-quit load "$ms" "$end" 2
      VFX_FFGL_LOSE_DEVICE_IN_PRESENT=30 timeout 120 "$host" "$plugin" segcam-quit loss "$ms" "$end" 1
    done
  done
  timeout 120 "$host" "$plugin" segcam-quit load 40 again 2
fi
# A failed texture input read, macOS only, like the IOSurface it reads.
if [ "$case_name" = all ] && [ "$(uname -s)" = Darwin ]; then
  "$host" "$plugin" segcam-input-read-failure
fi
if [ "$case_name" = all ] || [ "$case_name" = segcam ]; then
  "$(command -v python3 || command -v python)" "$here/compare.py" "$host" "$plugin" "$cli" ${quick[@]+"${quick[@]}"} "${@:2}"
fi
