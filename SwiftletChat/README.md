# Swiftlet Chat

A Mac chat app for Swiftlet. Pick a model folder and start typing: the app
starts `swiftlet-server` with that model, streams the replies, keeps your chats
on your Mac, and stops the server when you quit.

<p align="center">
  <img src="../docs/images/swiftlet-chat.png" alt="Swiftlet Chat answering a question with Qwen3-Next-80B on a Mac" width="800">
</p>

## Install

```bash
brew install leonickson1/tap/swiftlet
brew install --cask leonickson1/tap/swiftlet-chat
```

The first line installs the `swiftlet` formula the app runs, the second the
app. Install them in this order: Homebrew only trusts a tap's formula or cask
that you name in full, so the cask alone stops at "Refusing to load formula
leonickson1/tap/swiftlet from untrusted tap". `brew upgrade` updates both. Then download a model into `~/models` as in the
[quick start](../README.md#quick-start-try-it-on-a-mac); the app finds every
model folder there.

## Using it

- On first launch the app sets up a Swiftlet service with the first model in
  `~/models`. The first message starts the server; later messages reuse it.
- Settings > API Services > Swiftlet holds the model, the expert cache size,
  the reply limit, and the server's status, with Start, Stop and its log.
  "Choose Folder…" adds a model that lives outside `~/models`.
- A reply that reaches the reply limit ends with a note saying so.
- At launch, at most once a day, the app asks GitHub for the latest Swiftlet
  release and shows a banner when it is newer than the app. Settings > General
  turns this off; the app then makes no request.
- The "OpenAI-compatible server" service talks to any other server that speaks
  the Chat Completions API.

The app looks for `swiftlet-server` in `/opt/homebrew/bin`, `/usr/local/bin`
and `~/.local/bin`. To use a build from source instead:

```bash
defaults write io.github.leonickson1.SwiftletChat swiftletServerPath \
  /path/to/Swiftlet/.build/release/swiftlet-server
```

## Build from source

Needs Xcode 26.

```bash
cd SwiftletChat
xcodebuild -project macai.xcodeproj -scheme macai -configuration Release \
  -derivedDataPath build build
open "build/Build/Products/Release/Swiftlet Chat.app"
```

Tests, including two live chats against a real model:

```bash
TEST_RUNNER_SWIFTLET_TEST_MODEL=~/models/qwen3.6-35b.qpack \
TEST_RUNNER_SWIFTLET_TEST_SERVER=../.build/release/swiftlet-server \
xcodebuild -project macai.xcodeproj -scheme macai -derivedDataPath build \
  test -only-testing:macaiTests
```

`scripts/build-release.sh` builds the release zip and prints the SHA-256 for
the Homebrew cask. The app is ad-hoc signed; the cask clears the download
quarantine so it opens without a warning.

## Based on macai

Swiftlet Chat is a modified version of [macai](https://github.com/Renset/macai)
by Renat Notfullin and the macai contributors, licensed under the Apache
License 2.0 (`LICENSE.md`). `NOTICE` lists what changed. The project keeps
macai's file and module names (`macai.xcodeproj`, the `macai` folder) so fixes
from macai still apply.
