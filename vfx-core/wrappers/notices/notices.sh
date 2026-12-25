#!/usr/bin/env bash
# The third party notices that go with every download, put together from the texts in this folder.
# Usage: ./notices.sh windows|macos|web   prints that package's THIRD-PARTY-NOTICES.txt
#        ./notices.sh check               fails when a shipped crate has no entry
#        ./notices.sh update              writes crates.txt and crates-web.txt again
# Run update after a change to Cargo.lock. It needs cargo-about (cargo install cargo-about
# --features cli). The other texts are written by hand: change them with the version of ONNX
# Runtime, DirectML, a model or the plugin headers.
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../../.."
face="$root/plugins/segcam/segcam-face"

# print FILE...: the files with LF line ends, whatever git checked out.
print() { cat "$@" | tr -d '\r'; }

intro() {
  printf '%s\n\n' "$1 under MIT or Apache 2.0, whichever you prefer.
Both texts come first, then the notices for the third party software in this download.
https://github.com/jamecoyne/vfx-core"
  print "$root/LICENSE-MIT"
  echo
  print "$root/LICENSE-APACHE"
}

# crates TARGET CARGO_TREE_ARGS...: "name version" for each registry crate in the binary.
crates() {
  local target="$1"
  shift
  (cd "$root" && cargo tree --locked --target "$target" -e normal --prefix none -f '{p}' "$@") |
    grep -v '([^)]*[/\\]' | sed -nE 's/^([^ ]+) v([^ ]+).*/\1 \2/p'
}

# missing FILE: the crates on stdin that FILE doesn't list.
missing() {
  sort -u | comm -23 - <(print "$1" | sed -nE 's/^  ([^ ]+ [0-9][^ ]*)(  http.*)?$/\1/p' | sort -u)
}

plugin_crates() {
  local args=() manifest name target
  for manifest in $(cd "$root" && git ls-files 'plugins/*Cargo.toml'); do
    grep -q '^\[package.metadata.vfx\]' "$root/$manifest" || continue
    name="$(sed -nE 's/^name = "([^"]+)".*/\1/p' "$root/$manifest" | head -1)"
    args+=(-p "$name" --features "$name/ae,$name/ofx,$name/ffgl")
  done
  for target in x86_64-pc-windows-msvc aarch64-apple-darwin x86_64-apple-darwin; do
    crates "$target" "${args[@]}" || return 1
  done
}

check() {
  local plugins web lost
  plugins="$(plugin_crates)"
  web="$(crates wasm32-unknown-unknown -p vfx-preview)"
  lost="$(missing "$here/crates.txt" <<<"$plugins"; missing "$here/crates-web.txt" <<<"$web")"
  if [ -n "$lost" ]; then
    echo "no licence notice for these crates; run $here/notices.sh update:" >&2
    echo "$lost" >&2
    return 1
  fi
}

# generate FILE CARGO_ABOUT_ARGS...
generate() {
  local file="$1"
  shift
  cargo about generate --locked --fail -c "$here/about.toml" "$@" -o "$file.new" "$here/crates.hbs"
  print "$file.new" >"$file"
  rm "$file.new"
}

case "${1:-}" in
  windows)
    intro "segcam and vfx-core are licensed"
    printf '\n%s\n' "The licences of dxcompiler.dll are in the DXC-*.txt files beside it."
    print "$here/onnxruntime.txt" "$here/directml.txt" "$here/models.txt" "$face/models/YUNET-LICENSE"
    echo
    print "$here/plugin-headers.txt" "$here/rust.txt" "$here/crates.txt"
    ;;
  macos)
    intro "segcam and vfx-core are licensed"
    print "$here/plugin-headers.txt" "$here/rust.txt" "$here/crates.txt"
    ;;
  web)
    intro "This page is vfx-core's preview, licensed"
    print "$here/onnxruntime.txt" "$here/models.txt" "$face/models/YUNET-LICENSE"
    echo
    print "$here/rust.txt" "$here/crates-web.txt"
    ;;
  check) check ;;
  update)
    # segcam uses every crate the other effects do; check fails when that changes.
    generate "$here/crates.txt" -m "$root/plugins/segcam/segcam-motion/Cargo.toml" --all-features
    generate "$here/crates-web.txt" -m "$root/vfx-core/hosts/preview/Cargo.toml" \
      --target wasm32-unknown-unknown
    check
    ;;
  *)
    sed -n '2,8p' "$0" >&2
    exit 2
    ;;
esac
