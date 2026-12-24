#!/bin/zsh
# Brings this clone up to origin/main and installs what changed. The LaunchAgent com.granola-et.update
# runs it every 15 minutes; `./install.sh update` runs it now. Output: logs/com.granola-et.update.log
#
#   1. fetch origin/main; stop unless the clone is on a clean `main` that can fast-forward
#   2. build that version in a scratch folder, so a broken one is never installed
#   3. wait (until the next run) for any recording or transcription to end
#   4. fast-forward, then let the new version's `install.sh apply` install itself
#
# state/applied is written only when step 4 completes, so an interrupted update is finished next time.
zmodload zsh/system
setopt pipefail

ROOT=${0:A:h}
DATA="${GRANOLA_ET_HOME:-$HOME/Library/Application Support/granola-et}"
STATE="$DATA/state"
QUEUE="$DATA/queue"
STAGE="$STATE/stage"
path+=("$HOME/.local/bin" "$HOME/.cargo/bin" /opt/homebrew/bin /usr/local/bin)
export GIT_TERMINAL_PROMPT=0 GIT_HTTP_LOW_SPEED_LIMIT=1 GIT_HTTP_LOW_SPEED_TIME=60
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=20"

git_() { git -C "$ROOT" "$@"; }

finish() { # result, exit status: record the result, and log it unless it only repeats the last one
  [[ "$(tail -n +2 "$STATE/result" 2>/dev/null)" == "$1" ]] || print -r -- "$(date '+%F %T') $1"
  print -r -- "$(date '+%F %T')"$'\n'"$1" > "$STATE/result"
  rm -rf "$STAGE"
  exit $2
}

guard() { # stop unless the clone is on a clean main
  [[ "$(git_ symbolic-ref --short -q HEAD)" == main ]] || finish "skipped: $ROOT is not on main" 1
  [[ -z "$(git_ status --porcelain --untracked-files=no)" ]] || finish "skipped: $ROOT has local changes" 1
}

limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$@"; } # seconds, command...

recording() { # is a meeting being recorded?
  local open=("$QUEUE"/*.recording(N))
  (( $#open ))
}

processing() { # is a finished recording being transcribed?
  local lock fd
  # Kept until this script exits, so no processing starts during the update (jobs.py: queue_lock).
  zsystem flock -t 0 "$QUEUE/.lock" 2>/dev/null || return 0
  for lock in "$QUEUE"/*/.job.lock(N); do # jobs.py: job_lock
    zsystem flock -t 0 -f fd "$lock" 2>/dev/null || return 0
    zsystem flock -u $fd
  done
  return 1
}

main() { # one function, so all of it is in memory before the fast-forward replaces this file
  mkdir -p "$STATE" "$QUEUE" "$DATA/logs"
  : >> "$STATE/lock"; : >> "$QUEUE/.lock"
  if ! zsystem flock -t 0 "$STATE/lock" 2>/dev/null; then
    echo "an update or install is already running" >&2
    exit 0
  fi
  exec >> "$DATA/logs/com.granola-et.update.log" 2>&1 < /dev/null

  local before target applied
  git_ fetch -q origin main || finish "fetch failed; will retry" 1
  before=$(git_ rev-parse HEAD) target=$(git_ rev-parse FETCH_HEAD)
  applied=$(cat "$STATE/applied" 2>/dev/null)
  [[ $before == $target && $applied == $target ]] && finish "up to date" 0
  guard
  git_ merge-base --is-ancestor HEAD $target || finish "skipped: main has local commits" 1

  recording && finish "waiting to install ${target:0:7}: a recording is open" 0
  rm -rf "$STAGE" && mkdir -p "$STAGE"
  git_ archive $target | tar -x -C "$STAGE" &&
    /bin/zsh -n "$STAGE/update.sh" &&
    GRANOLA_ET_HOME="$STAGE/data" /bin/zsh -f "$STAGE/install.sh" build &&
    GRANOLA_ET_HOME="$STAGE/data" limit 300 "$STAGE/processor/.venv/bin/granola-et" status &&
    limit 300 "$STAGE/processor/.venv/bin/python" -c "import granola_et.live" &&
    limit 300 "$STAGE/data/GranolaET.app/Contents/MacOS/granola-et-capture" probe > /dev/null &&
    /bin/zsh -f "$STAGE/install.sh" models ||
    finish "failed: ${target:0:7} does not build or start; still running ${applied:0:7}, will retry" 1

  recording && finish "waiting to install ${target:0:7}: a recording is open" 0
  processing && finish "waiting to install ${target:0:7}: a recording is being processed" 0
  guard # the build took a while: check again
  [[ "$(git_ rev-parse HEAD)" == $before ]] || finish "skipped: main has local commits" 1
  git_ merge -q --ff-only --no-overwrite-ignore $target || finish "failed: cannot fast-forward to ${target:0:7}; will retry" 1
  /bin/zsh -f "$ROOT/install.sh" apply
  case $? in
    0) finish "updated ${applied:0:7} to ${target:0:7}" 0 ;;
    75) finish "waiting to finish installing ${target:0:7}: a recording is open" 0 ;;
    76) finish "failed: ${target:0:7} is installed but an agent did not restart; will retry" 1 ;;
  esac
  [[ $before != $target ]] || finish "failed: could not finish installing ${target:0:7}; will retry" 1
  if [[ "$(git_ symbolic-ref --short -q HEAD)" == main && "$(git_ rev-parse HEAD)" == $target ]] &&
    git_ reset -q --keep $before && (cd "$ROOT/processor" && uv sync -q --frozen); then
    finish "failed: could not install ${target:0:7}; back on ${before:0:7}, will retry" 1
  fi
  finish "failed: could not install ${target:0:7} or fully restore ${before:0:7}; will retry" 1
}

main "$@"
exit
