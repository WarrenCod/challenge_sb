#!/usr/bin/env bash
# ensure_running.sh <exp_id> [<script>]
#
# Idempotent watchdog for a long training run. Designed to be invoked by:
#   */2 * * * * cd /Data/challenge_sb && bash scripts/ensure_running.sh <exp_id> [<script>] >> logs/ensure_running.log 2>&1
#   @reboot   cd /Data/challenge_sb && sleep 30 && bash scripts/ensure_running.sh <exp_id> [<script>] >> logs/ensure_running.log 2>&1
#
# Optional second arg: relative path of the python entry script (default: src/train.py).
# Use src/pretrain_mae.py for Stage-1 MAE pretraining experiments.
#
# Behavior on each tick:
#   - STOP file present                 → exit (no-op)
#   - <exp>.done marker present         → exit (no-op; training finished)
#   - python <script> experiment=<exp> already running:
#       · log mtime updated within $STALE_THRESHOLD_S → exit (no-op, healthy)
#       · log mtime older than that → SIGKILL the process group; next tick relaunches
#   - _last.pt shows epoch >= training.epochs → touch .done, exit
#   - otherwise: launch under setsid + train_robust.sh (resume from _last.pt)
#
# Concurrent ticks are deduplicated by an flock on $REPO/logs/ensure_${EXP}.lock —
# if two cron ticks fire on top of each other (e.g. system clock jitter), only
# the first proceeds; the second exits without launching.
#
# Uses the venv python explicitly (cron's bare `python` resolves to /usr/bin/python).

set -u

EXP="${1:?usage: $0 <exp_id> [<script>]}"
SCRIPT="${2:-src/train.py}"
REPO="/Data/challenge_sb"
VENV_PY="$REPO/.venv/bin/python"
STOP_FILE="${STOP_FILE:-$REPO/STOP}"
DONE_FILE="$REPO/checkpoints/${EXP}.done"
LAST_CKPT="$REPO/checkpoints/${EXP}_last.pt"
LOG="$REPO/logs/${EXP}.log"
LOCK_FILE="$REPO/logs/ensure_${EXP}.lock"
# Log not updated within this many seconds while the process is "running"
# is treated as a hang (GPU driver, NCCL, frozen dataloader, …). Default:
# 15 min. Override per-cron with STALE_THRESHOLD_S env.
STALE_THRESHOLD_S="${STALE_THRESHOLD_S:-900}"
# Build a pgrep-safe regex for the script path: escape dots, and wrap the
# first character in [..] so the pgrep line itself doesn't self-match.
SCRIPT_RE_BODY="$(echo "$SCRIPT" | sed 's/\./\\./g')"
SCRIPT_RE_FIRST="${SCRIPT_RE_BODY:0:1}"
SCRIPT_RE_REST="${SCRIPT_RE_BODY:1}"
SCRIPT_RE="[${SCRIPT_RE_FIRST}]${SCRIPT_RE_REST}"

log() { echo "[$(date -Iseconds)] ensure_running[$EXP]: $*"; }

# --- single-tick mutex: drop out silently if another tick is mid-launch ---
mkdir -p "$REPO/logs"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    exit 0
fi

if [ -e "$STOP_FILE" ]; then
    exit 0
fi

if [ -e "$DONE_FILE" ]; then
    exit 0
fi

# Already running? Match the exact `experiment=<exp>` token on a python <script> command line.
if pgrep -af "${SCRIPT_RE}.* experiment=${EXP}( |$)" > /dev/null; then
    # --- hang detection: log mtime must keep advancing ---
    if [ -e "$LOG" ]; then
        log_mtime=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
        now=$(date +%s)
        age=$(( now - log_mtime ))
        if [ "$age" -gt "$STALE_THRESHOLD_S" ]; then
            log "process running but log silent for ${age}s (>${STALE_THRESHOLD_S}s); SIGKILLing process group(s) so next tick can relaunch"
            # Find the train_robust.sh wrapper PIDs (one per stale run) and
            # kill the whole process group (negative pgid). This kills the
            # bash wrapper, the python parent, and all dataloader workers.
            for pid in $(pgrep -f "train_robust\.sh.* ${SCRIPT_RE}.* experiment=${EXP}( |$)"); do
                pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
                if [ -n "$pgid" ]; then
                    log "  kill -KILL -$pgid (wrapper pid=$pid)"
                    kill -KILL -"$pgid" 2>/dev/null || true
                fi
            done
            # Also kill any orphaned python that wasn't under a wrapper.
            pkill -KILL -f "${SCRIPT_RE}.* experiment=${EXP}( |$)" 2>/dev/null || true
            # Drop out — next */2 tick will fall through to the launch path.
            exit 0
        fi
    fi
    exit 0
fi

# Completed already? (epoch >= total in _last.pt). Cheap-ish; only hit when no proc is running.
if [ -e "$LAST_CKPT" ]; then
    completed=$("$VENV_PY" - "$LAST_CKPT" <<'PY' 2>/dev/null || true
import sys, torch
try:
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    ep = int(s.get("epoch", 0))
    total = int(s.get("config", {}).get("training", {}).get("epochs", 0))
    print(1 if total > 0 and ep >= total else 0)
except Exception:
    print(0)
PY
)
    if [ "$completed" = "1" ]; then
        log "training complete (epoch >= total); writing $DONE_FILE"
        touch "$DONE_FILE"
        exit 0
    fi
fi

cd "$REPO" || exit 1
log "launching: $VENV_PY $SCRIPT experiment=$EXP"
setsid nohup bash "$REPO/scripts/train_robust.sh" \
    "$VENV_PY" "$SCRIPT" experiment="$EXP" \
    >> "$LOG" 2>&1 < /dev/null &
disown
