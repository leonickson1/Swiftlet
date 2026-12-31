#!/bin/bash
# Builds Swiftlet Chat for a release: the ad-hoc signed app in a zip, and the
# SHA-256 that the Homebrew cask needs.
#
#   SwiftletChat/scripts/build-release.sh [output folder]
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$here/dist}"
derived="$here/build/release"

xcodebuild -project "$here/macai.xcodeproj" -scheme macai -configuration Release \
  -derivedDataPath "$derived" ARCHS=arm64 -quiet build

app="$derived/Build/Products/Release/Swiftlet Chat.app"
version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$app/Contents/Info.plist")"
codesign --verify --deep --strict "$app"

mkdir -p "$out"
zip="$out/Swiftlet-Chat-$version.zip"
rm -f "$zip"
# Leave out extended attributes (com.apple.provenance and the like): an
# unzip that does not merge AppleDouble files would put ._ files inside
# the bundle and break its signature.
ditto -c -k --norsrc --noextattr --noacl --keepParent "$app" "$zip"
echo "$zip"
shasum -a 256 "$zip"
