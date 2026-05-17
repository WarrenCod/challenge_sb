#!/usr/bin/env bash
# Idempotent launcher for VideoMAE Stage-1 v2 pretrain — survives SSH drop,
# tmux-server death (the 2026-05-08 failure), and reboot (via cron @reboot).
#
# How it survives each failure:
#   * SSH drop          → process is `setsid` daemonized (no controlling tty).
#   * tmux server death → not in a tmux session at all (lesson from 2026-05-08).
#   * parent-shell exit → `nohup` ignores SIGHUP; `disown` removes job from shell.
#   * python crash      → `train_robust.sh` retries with sleep, honors STOP.
#   * reboot            → cron @reboot re-invokes this script.
#
# Idempotent gates (in order):
#   * /Data/challenge_sb/STOP present                         → do nothing.
#   * checkpoints/videomae_stage1_v2.done sentinel exists     → do nothing.
#   * PID file points at a live process                       → do nothing.
#   * otherwise: spawn the watchdog; train_robust.sh resumes
#     from checkpoints/videomae_stage1_v2_last.pt.

set -u
set -o pipefail

REPO=/Data/challenge_sb
EXP=videomae_pretrain_v2
DONE_FILE="$REPO/checkpoints/videomae_stage1_v2.done"
STOP_FILE="${STOP_FILE:-$REPO/STOP}"
LOG="$REPO/logs/${EXP}.log"
PID_FILE="$REPO/logs/${EXP}.pid"
PY="${PY:-$REPO/.venv/bin/python}"

mkdir -p "$REPO/logs" "$REPO/checkpoints"

if [ -e "$STOP_FILE" ]; then
  echo "[start_or_resume] STOP file present at $STOP_FILE — not launching"
  exit 0
fi

if [ -f "$DONE_FILE" ]; then
  echo "[start_or_resume] training complete (sentinel $DONE_FILE present) — nothing to do"
  exit 0
fi

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[start_or_resume] watchdog already running (pid $(cat "$PID_FILE")) — nothing to do"
  exit 0
fi

cd "$REPO"

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[start_or_resume] $(date '+%Y-%m-%d %H:%M:%S') spawning nohup-setsid daemon"

# Daemonize via `nohup setsid` so the watchdog survives SSH drop, parent-shell
# exit, AND tmux-server death. The process becomes a session leader with no
# controlling terminal.
nohup setsid bash -c \
  "exec bash scripts/train_robust.sh $PY src/pretrain_videomae.py experiment=$EXP" \
  >> "$LOG" 2>&1 < /dev/null &
DAEMON_PID=$!
disown "$DAEMON_PID" 2>/dev/null || true
echo "$DAEMON_PID" > "$PID_FILE"

echo "[start_or_resume] watchdog pid $DAEMON_PID  →  tail -f $LOG"
