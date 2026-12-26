#!/usr/bin/env bash
# Builds an effect as an OpenFX plugin and the minimal OpenFX host, then runs the host's
# checks. The checks are VFX Preview's (plugins/vfx-chain), the default EFFECT.
# Usage: ./minihost/run.sh [case]     (default: all, and what happens without a GPU device)
# Needs the OpenFX headers; DaVinci Resolve installs them on macOS. Set OFX_INCLUDE to
# use others, such as a clone of github.com/AcademySoftwareFoundation/openfx (its include/).
# Runs on macOS, and on Windows from Git Bash. CC picks the C compiler (default cc).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
target="$here/../../../../target"
include="${OFX_INCLUDE:-/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/OpenFX/OpenFX-1.4/include}"
if [ ! -f "$include/ofxCore.h" ]; then
  echo "OpenFX headers not found in $include (set OFX_INCLUDE)" >&2
  exit 2
fi
effect="${EFFECT:-vfx-chain}"
lib="${effect//-/_}"
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) plugin="$target/debug/$lib.dll" host="$target/ofx-minihost/minihost.exe" ;;
  *) plugin="$target/debug/lib$lib.dylib" host="$target/ofx-minihost/minihost" ;;
esac

cargo build -p "$effect" --lib --features ofx --quiet
mkdir -p "$target/ofx-minihost"
"${CC:-cc}" -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-cast-function-type -O1 \
  -I"$include" "$here/minihost.c" -o "$host"
case "${1:-all}" in
  all | device-loss | no-device) ;;
  *) exec "$host" "$plugin" "$1" ;;
esac
[ "${1:-all}" != all ] || "$host" "$plugin"

# The plugin logs to the temp folder on Windows and under HOME on macOS.
logs="$target/ofx-minihost/logs"
if [ "${1:-all}" != no-device ]; then
  rm -rf "$logs" && mkdir -p "$logs/Library/Logs"
  # D3D12 removes the device on Windows. WARP keeps that off the GPU the desktop uses.
  case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) device=(WGPU_ADAPTER_NAME="Microsoft Basic Render Driver" WGPU_BACKEND=dx12) ;;
    *) device=() ;;
  esac
  env ${device[@]+"${device[@]}"} HOME="$logs" TMP="$logs" TEMP="$logs" VFX_OFX_REMOVE_DEVICE_AFTER=1 \
    "$host" "$plugin" device-loss
  grep -rq "removed the GPU device" "$logs" || { echo "the device was never lost" >&2; exit 1; }
fi
if [ "${1:-all}" != device-loss ]; then
  WGPU_ADAPTER_NAME="no such adapter" "$host" "$plugin" no-device
fi
