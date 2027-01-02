#!/bin/bash
# Builds the prebuilt release archive the Homebrew formula installs:
# swiftlet, swiftlet-repack and swiftlet-server with their resource bundles,
# libswiftCompatibilitySpan.dylib, LICENSE, THIRD_PARTY_NOTICES.md and a short
# README.txt. The version comes from
# Sources/SwiftletCore/SwiftletVersion.swift.
#
#   scripts/package-release.sh [output folder]   (default: dist/)
#
# Prints the archive path and its SHA-256, and writes <archive>.sha256 next
# to it. The binaries are ad-hoc signed by the linker; do not sign them with
# a Developer ID.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
version="$(sed -n 's/.*string = "\([0-9.]*\)".*/\1/p' "$root/Sources/SwiftletCore/SwiftletVersion.swift")"
[ -n "$version" ] || { echo "could not read the version" >&2; exit 1; }
out="${1:-$root/dist}"
name="swiftlet-v$version-macos-arm64"

# macOS 14 and 15 do not ship this Swift runtime library, so it goes next to
# the binaries (@loader_path is one of their rpaths). The folder is named
# swift-6.2 in later toolchains too.
span="$(dirname "$(xcrun --find swift)")/../lib/swift-6.2/macosx/libswiftCompatibilitySpan.dylib"
[ -f "$span" ] || { echo "libswiftCompatibilitySpan.dylib not found at $span" >&2; exit 1; }

cd "$root"
swift build -c release --arch arm64
bin="$(swift build -c release --arch arm64 --show-bin-path)"

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
dir="$stage/$name"
mkdir -p "$dir"
for tool in swiftlet swiftlet-repack swiftlet-server; do
    cp "$bin/$tool" "$dir/"
done
# The binaries load their Metal kernels and tokenizer configs from bundles
# next to them.
for bundle in "$bin"/*.bundle; do
    cp -R "$bundle" "$dir/"
done
# Copied as it is: it keeps Apple's signature.
cp "$span" "$dir/"
cp LICENSE THIRD_PARTY_NOTICES.md "$dir/"

reported="$("$dir/swiftlet" --version)"
case "$reported" in
    *"$version"*) ;;
    *) echo "swiftlet --version says '$reported', expected $version" >&2; exit 1 ;;
esac

cat > "$dir/README.txt" <<EOF
Swiftlet v$version for Apple Silicon Macs (M1 or later).
Source: https://github.com/leonickson1/Swiftlet (Apache License 2.0)

The binaries run on macOS 14 or later without Xcode. macOS 14 and 15 use the
libswiftCompatibilitySpan.dylib in this folder, so keep it next to them.

Quick start (needs about 20 GB of free disk for the 35B model):

  # 1. Download the 4-bit Qwen3.6-35B container (18 GB, resumable)
  ./swiftlet-repack --from-url https://pub-c0cfece2dbc340dbb2cd9d94310a7d68.r2.dev/qwen3.6-35b-qpack --output ~/models/qwen3.6-35b.qpack

  # 2. Chat in the terminal
  ./swiftlet chat ~/models/qwen3.6-35b.qpack "What is the capital of Spain?"

  # 3. Or serve an OpenAI-compatible API on http://127.0.0.1:8080
  ./swiftlet-server --model ~/models/qwen3.6-35b.qpack --port 8080

Options: --cache-gb N sets the expert cache (default shown by ./swiftlet --help).
For the 80B (42 GB): ./swiftlet-repack --from-hf Leonickson/Qwen3-Next-80B-A3B-qpack --output ~/models/qwen3-next-80b.qpack

If macOS blocks a binary that was downloaded with a browser, run:
  xattr -dr com.apple.quarantine .
(Downloading with curl, as in the release notes, avoids this.)
EOF

mkdir -p "$out"
archive="$out/$name.tar.gz"
rm -f "$archive" "$archive.sha256"
COPYFILE_DISABLE=1 tar -C "$stage" --no-mac-metadata -czf "$archive" "$name"
(cd "$out" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$archive"
cat "$archive.sha256"
