#!/bin/zsh
# Compiles and signs the capture app: build.sh OUTPUT.app
# It lives here so that "something under capture/ changed" is the whole rule for when to rebuild.
set -euo pipefail

SRC=${0:A:h}
APP=$1
SDK=$(xcrun --show-sdk-path 2>/dev/null || echo /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk)

mkdir -p "$APP/Contents/MacOS"
clang -fobjc-arc -O2 -Wall -isysroot "$SDK" -mmacosx-version-min=14.4 \
  -framework Foundation -framework CoreAudio -framework AVFoundation \
  "$SRC/main.m" -o "$APP/Contents/MacOS/granola-et-capture"
cp "$SRC/Info.plist" "$APP/Contents/Info.plist"
codesign --force --sign - --identifier com.granola-et.capture "$APP"
