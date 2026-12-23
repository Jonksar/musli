#!/bin/zsh
# Builds the capture app, installs the processor and loads the three LaunchAgents.
#   ./install.sh            download models (first run), build, install, enable
#   ./install.sh models     download the models only (about 3.2 GB)
#   ./install.sh build      build only
#   ./install.sh status     installed version, last update, whether updates are automatic
#   ./install.sh update     update to the newest version now
#   ./install.sh updates off|on   turn automatic updates off or on
#   ./install.sh disable    stop all agents, keep files
#   ./install.sh uninstall  stop agents, remove app, agents, queue and Keychain entries (models kept)
zmodload zsh/system
set -euo pipefail

ROOT=${0:A:h}
DATA="${GRANOLA_ET_HOME:-$HOME/Library/Application Support/granola-et}"
APP="$DATA/GranolaET.app"
AGENTS="$HOME/Library/LaunchAgents"
WATCH=com.granola-et.capture
DRAIN=com.granola-et.drain
UPDATE=com.granola-et.update
PROCESSOR="$ROOT/processor/.venv/bin/granola-et"
STATE="$DATA/state"  # what is installed: see update.sh
NEW="$STATE/new.app"

models() {
  local dir="$DATA/models" hf=https://huggingface.co
  mkdir -p "$dir"
  fetch() { [[ -s "$dir/$1" ]] || { echo "downloading $1"; curl -fL --progress-bar --speed-limit 1 --speed-time 60 -o "$dir/$1.part" "$2" && mv "$dir/$1.part" "$dir/$1" || exit 1; }; }
  fetch ggml-et-turbo-2604.bin "$hf/TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604/resolve/main/ggml/ggml-model.bin"
  fetch ggml-large-v3-turbo.bin "$hf/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
  fetch ggml-silero-v5.1.2.bin "$hf/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
}

folders() {
  mkdir -p "$DATA/queue" "$DATA/logs" "$STATE"
  chmod 700 "$DATA" "$DATA/queue"
}

# macOS ties the microphone permission to the app's code hash, so the installed app is replaced only
# when capture/ changed and the result really is different code. Unchanged source builds the same hash.
capture_source() { cat "$ROOT"/capture/*.* | shasum -a 256; }
code_hash() { codesign -dvvv "$1" 2>&1 | sed -n 's/^CDHash=//p' || true; }

compile() {
  rm -rf "$NEW"
  if [[ "$(cat "$STATE/capture" 2>/dev/null)" == "$(capture_source)" ]] && codesign --verify "$APP" 2>/dev/null; then return; fi
  "$ROOT/capture/build.sh" "$NEW"
}

replace_app() {
  [[ -d "$NEW" ]] || return 0
  local new=$(code_hash "$NEW") old=$(code_hash "$APP")
  if [[ $new != $old ]]; then
    rm -rf "$APP"
    mv "$NEW" "$APP"
    old=${old:-$(cat "$STATE/watching" 2>/dev/null || true)}
    if [[ -n $old && $new != $old ]]; then
      echo "recorder replaced: if macOS asks again for the microphone or system audio, allow both"
      osascript -e 'display notification "The recorder was rebuilt. If macOS asks again for the microphone or system audio, allow both, or meetings are not recorded." with title "Granola Estonian transcripts"' >/dev/null 2>&1 || true
    fi
  fi
  rm -rf "$NEW"
  capture_source > "$STATE/capture"
}

sync() { (cd "$ROOT/processor" && uv sync -q --frozen); }  # frozen: never edit uv.lock, which would block updates

record_version() { git -C "$ROOT" rev-parse HEAD > "$STATE/applied" 2>/dev/null || rm -f "$STATE/applied"; }

build() {
  folders
  compile
  replace_app
  sync
}

exclusive() { # wait for a running update, and keep the next one out until this script exits
  folders
  : >> "$STATE/lock"
  zsystem flock -t 0 "$STATE/lock" 2>/dev/null && return
  echo "waiting for a running update to finish"
  zsystem flock "$STATE/lock"
}

# The last step of update.sh, in the new version. Exit status 75: a recording started, 76: an agent
# did not restart; both are finished by the next run. Anything else: update.sh goes back.
apply() {
  folders
  compile
  sync
  local recordings=("$DATA"/queue/*.recording(N))
  (( $#recordings == 0 )) || exit 75
  replace_app
  refresh || exit 76
  record_version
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
</plist>" > "$STATE/$label.plist"
}

unload() { # bootout is asynchronous: wait until launchd has really let go
  launchctl bootout "gui/$UID/$1" 2>/dev/null || true
  for _ in {1..50}; do launchctl print "gui/$UID/$1" >/dev/null 2>&1 || break; sleep 0.2; done
}

loaded() { launchctl print "gui/$UID/$1" >/dev/null 2>&1; }

load() { # (re)start an agent from the plist agent() wrote; if that fails, go back to the previous one
  local previous="$STATE/$1.previous"
  rm -f "$previous"
  [[ ! -f "$AGENTS/$1.plist" ]] || cp "$AGENTS/$1.plist" "$previous"
  unload $1
  if cp "$STATE/$1.plist" "$AGENTS/$1.plist" && bootstrap $1; then return 0; fi
  if [[ -f "$previous" ]]; then cp "$previous" "$AGENTS/$1.plist" && bootstrap $1 || true; fi
  return 1
}

bootstrap() {
  for _ in {1..5}; do
    if launchctl bootstrap "gui/$UID" "$AGENTS/$1.plist"; then
      [[ $1 != $WATCH ]] || code_hash "$APP" > "$STATE/watching"
      return 0
    fi
    sleep 1
  done
  return 1
}

current() { # is the agent running what is installed?
  loaded $1 && cmp -s "$STATE/$1.plist" "$AGENTS/$1.plist" || return 1
  [[ $1 != $WATCH || "$(cat "$STATE/watching" 2>/dev/null)" == "$(code_hash "$APP")" ]]
}

write_agents() {
  # Interactive is normal priority, and the programs an agent starts inherit it. At background priority a busy
  # Mac starves both: the watcher starts recording late and keeps the microphone open after Granola lets go,
  # and transcription can stall. Standard agents run below ordinary programs, so a busy Mac holds them up too.
  agent $WATCH Interactive "  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>AbandonProcessGroup</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>" \
    "$APP/Contents/MacOS/granola-et-capture" watch --on-finish "$PROCESSOR" --on-start "$PROCESSOR"
  agent $DRAIN Interactive "  <key>StartInterval</key><integer>1800</integer>
  <key>RunAtLoad</key><true/>" \
    "$PROCESSOR" drain
  # AbandonProcessGroup: lets the helper in refresh() outlive the agent it reloads.
  agent $UPDATE Standard "  <key>StartInterval</key><integer>900</integer>
  <key>RunAtLoad</key><true/>
  <key>AbandonProcessGroup</key><true/>" \
    /bin/zsh -f "$ROOT/update.sh"
}

agents() { # the agents that should be running
  print -l $WATCH $DRAIN
  [[ -f "$STATE/updates-off" ]] || print $UPDATE
}

enable() {
  mkdir -p "$AGENTS"
  write_agents
  for label in $(agents); do load $label; done
  echo "enabled: ${(f)$(agents)}"
}

refresh() { # restart only the agents that changed; part of apply(), so update.sh is waiting for this
  [[ -f "$AGENTS/$WATCH.plist" ]] || return 0  # disabled
  write_agents
  local label
  for label in $(agents); do
    if current $label; then continue; fi
    if [[ $label == $UPDATE ]]; then
      # Stopping the agent that runs update.sh would end the update half-way: wait for update.sh to finish and
      # release the lock. If the agent was not turned off meanwhile, reload it, or have the next run retry.
      ( zsystem flock "$STATE/lock"
        [[ ! -f "$AGENTS/$UPDATE.plist" ]] || load $UPDATE || rm -f "$STATE/applied" ) &!
    else
      load $label || return 1
    fi
  done
}

updates() {
  case $1 in
    off)
      touch "$STATE/updates-off"
      unload $UPDATE
      rm -f "$AGENTS/$UPDATE.plist" ;;
    on)
      rm -f "$STATE/updates-off"
      if [[ -f "$AGENTS/$WATCH.plist" ]]; then
        write_agents
        load $UPDATE  # only this one: the next update restarts the others, once nothing is recording
      else
        echo "müsli is disabled; ./install.sh starts it, with automatic updates"
      fi ;;
    *) usage ;;
  esac
  status
}

status() {
  local applied=$(cat "$STATE/applied" 2>/dev/null) log="$DATA/logs/$UPDATE.log"
  echo "installed version: $(git -C "$ROOT" log -1 --format='%h (%cs) %s' "${applied:-none}" -- 2>/dev/null || echo unknown)"
  echo "last update:       $(grep ' updated ' "$log" 2>/dev/null | tail -1)"
  echo "last check:        ${(j:, :)${(f)$(cat "$STATE/result" 2>/dev/null)}}"
  if loaded $UPDATE; then echo "automatic updates: on"; else echo "automatic updates: off"; fi
}

disable() {
  for label in $WATCH $DRAIN $UPDATE; do
    unload $label
    rm -f "$AGENTS/$label.plist"  # launchd loads whatever is in this folder at the next login
  done
  echo "disabled (files kept; ./install.sh to re-enable)"
}

uninstall() {
  disable
  rm -rf "$APP" "$DATA/queue" "$DATA/logs" "$STATE"
  for account in tokens client expires_at; do
    security delete-generic-password -s granola-et-mcp -a $account >/dev/null 2>&1 || true
  done
  echo "uninstalled. Models remain in $DATA/models (about 3.2 GB); delete that folder to free the space."
}

usage() { echo "usage: $0 [install|models|build|enable|status|update|updates on|updates off|disable|uninstall]"; exit 2; }

case ${1:-install} in install|build|enable|updates|disable|uninstall) exclusive ;; esac
case ${1:-install} in
  models) models ;;
  build) build ;;
  install) models; build; enable; record_version ;;
  apply) apply ;;
  status) status ;;
  update) /bin/zsh -f "$ROOT/update.sh" || true; status ;;
  updates) updates "${2:-}" ;;
  enable) enable ;;
  disable) disable ;;
  uninstall) uninstall ;;
  *) usage ;;
esac
