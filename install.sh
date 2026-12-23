#!/bin/zsh
# Builds the capture app, installs the processor and loads the two LaunchAgents.
#   ./install.sh            download models (first run), build, install, enable
#   ./install.sh models     download the models only (about 3.2 GB)
#   ./install.sh build      build only
#   ./install.sh disable    stop both agents, keep files
#   ./install.sh uninstall  stop agents, remove app, agents, queue and Keychain entries (models kept)
set -euo pipefail

ROOT=${0:A:h}
DATA="${GRANOLA_ET_HOME:-$HOME/Library/Application Support/granola-et}"
APP="$DATA/GranolaET.app"
AGENTS="$HOME/Library/LaunchAgents"
WATCH=com.granola-et.capture
DRAIN=com.granola-et.drain
PROCESSOR="$ROOT/processor/.venv/bin/granola-et"
SDK=$(xcrun --show-sdk-path 2>/dev/null || echo /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk)

models() {
  local dir="$DATA/models" hf=https://huggingface.co
  mkdir -p "$dir"
  fetch() { [[ -s "$dir/$1" ]] || { echo "downloading $1"; curl -fL --progress-bar -o "$dir/$1.part" "$2" && mv "$dir/$1.part" "$dir/$1"; }; }
  fetch ggml-et-turbo-2604.bin "$hf/TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604/resolve/main/ggml/ggml-model.bin"
  fetch ggml-large-v3-turbo.bin "$hf/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
  fetch ggml-silero-v5.1.2.bin "$hf/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
}

build() {
  mkdir -p "$APP/Contents/MacOS" "$DATA/queue" "$DATA/logs"
  chmod 700 "$DATA" "$DATA/queue"
  clang -fobjc-arc -O2 -Wall -isysroot "$SDK" -mmacosx-version-min=14.4 \
    -framework Foundation -framework CoreAudio -framework AVFoundation \
    "$ROOT/capture/main.m" -o "$APP/Contents/MacOS/granola-et-capture"
  cp "$ROOT/capture/Info.plist" "$APP/Contents/Info.plist"
  codesign --force --sign - --identifier com.granola-et.capture "$APP"
  (cd "$ROOT/processor" && uv sync -q)
}

agent() { # label, process type, extra plist xml, program args...
  local label=$1 type=$2 extra=$3; shift 3
  local args=""
  for a in "$@"; do args+="    <string>${a}</string>\n"; done
  print -r -- "<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key>
  <array>
$(print -n -- $args)  </array>
  <key>StandardOutPath</key><string>$DATA/logs/$label.log</string>
  <key>StandardErrorPath</key><string>$DATA/logs/$label.log</string>
  <key>ProcessType</key><string>$type</string>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string></dict>
$extra
</dict>
</plist>" > "$AGENTS/$label.plist"
}

unload() { # bootout is asynchronous: wait until launchd has really let go
  launchctl bootout "gui/$UID/$1" 2>/dev/null || true
  for _ in {1..50}; do launchctl print "gui/$UID/$1" >/dev/null 2>&1 || break; sleep 0.2; done
}

enable() {
  mkdir -p "$AGENTS"
  # Interactive: at background priority a busy Mac starves the watcher, so it starts recording
  # late and keeps the microphone open after Granola lets go.
  agent $WATCH Interactive "  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>AbandonProcessGroup</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>" \
    "$APP/Contents/MacOS/granola-et-capture" watch --on-finish "$PROCESSOR" --on-start "$PROCESSOR"
  agent $DRAIN Background "  <key>StartInterval</key><integer>1800</integer>
  <key>RunAtLoad</key><true/>" \
    "$PROCESSOR" drain
  for label in $WATCH $DRAIN; do
    unload $label
    launchctl bootstrap "gui/$UID" "$AGENTS/$label.plist"
  done
  echo "enabled: $WATCH, $DRAIN"
}

disable() {
  for label in $WATCH $DRAIN; do unload $label; done
  echo "disabled (files kept; ./install.sh to re-enable)"
}

uninstall() {
  disable
  rm -f "$AGENTS/$WATCH.plist" "$AGENTS/$DRAIN.plist"
  rm -rf "$APP" "$DATA/queue" "$DATA/logs"
  for account in tokens client expires_at; do
    security delete-generic-password -s granola-et-mcp -a $account >/dev/null 2>&1 || true
  done
  echo "uninstalled. Models remain in $DATA/models (about 3.2 GB); delete that folder to free the space."
}

case ${1:-install} in
  models) models ;;
  build) build ;;
  install) models; build; enable ;;
  enable) enable ;;
  disable) disable ;;
  uninstall) uninstall ;;
  *) echo "usage: $0 [install|models|build|enable|disable|uninstall]"; exit 2 ;;
esac
