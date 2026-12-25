#!/usr/bin/env bash
# Builds the preview for the browser (WebGPU, or WebGL2 without it) into target/web/:
#   index.html, vfx-preview.js, vfx-preview_bg.wasm, THIRD-PARTY-NOTICES.txt
#   segcam-face/: the face worker, its models and ONNX Runtime Web, loaded when faces are on
# Usage: vfx-core/hosts/preview/web/build.sh [--serve]
# Needs the wasm32-unknown-unknown target and wasm-bindgen-cli at the version of the
# wasm-bindgen crate in Cargo.lock. --serve starts a local server on port 8123.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../../../.."
out="$root/target/web"
face="$root/plugins/segcam/segcam-face"

# ONNX Runtime Web comes from its npm package, once per version. The checksum is npm's.
ort_version=1.31.1
ort_sha512=e46787f9b590f87c4cd74cfb7ab1a5b16aabcabc0c6d2be6ff5b6422c2934f8f20d1f235f555d5542e37e6de2ded5b0f75241e4bb366b993d7ad0ef793cd9447
ort="$root/target/onnxruntime-web-$ort_version"
ort_files=(ort.wasm.min.mjs ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm)
if [ ! -d "$ort" ]; then
  mkdir -p "$ort.part"
  curl -fsSL -o "$ort.part/package.tgz" \
    "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-$ort_version.tgz"
  got="$(openssl dgst -sha512 -r "$ort.part/package.tgz" | cut -d' ' -f1)"
  if [ "$got" != "$ort_sha512" ]; then
    echo "onnxruntime-web-$ort_version.tgz has the wrong checksum: $got" >&2
    exit 1
  fi
  tar -xzf - -C "$ort.part" --strip-components=2 "${ort_files[@]/#/package/dist/}" \
    < "$ort.part/package.tgz"
  rm "$ort.part/package.tgz"
  mv "$ort.part" "$ort"
fi

cargo build --manifest-path "$here/../Cargo.toml" --release --target wasm32-unknown-unknown
rm -rf "$out"
mkdir -p "$out/segcam-face"
wasm-bindgen --target web --no-typescript --out-dir "$out" \
  "$root/target/wasm32-unknown-unknown/release/vfx-preview.wasm"
cp "$here/index.html" "$out/"
"$root/vfx-core/wrappers/notices/notices.sh" web >"$out/THIRD-PARTY-NOTICES.txt"
cp "$face/web/worker.js" "$face/web/ONNXRUNTIME-LICENSE" "${ort_files[@]/#/$ort/}" \
  "$face"/models/*.onnx "$face"/models/*-LICENSE "$out/segcam-face/"
ls -lh "$out" "$out/segcam-face"

if [ "${1:-}" = "--serve" ]; then
  echo "serving http://localhost:8123"
  cd "$out" && exec python3 -m http.server 8123 --bind 127.0.0.1
fi
