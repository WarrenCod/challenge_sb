#!/usr/bin/env bash
# Idempotent launcher for videomae_transformer_v2 (Stage 2 transformer head
# after the val-leak fix on nandou). Used for manual launch and reboot hook.
#
# Re-running is always safe:
#   - /Data/challenge_sb/STOP present → do nothing
#   - tmux session 'videomae_transformer_v2' alive → do nothing
#   - target submission already on disk → do nothing
#   - otherwise (re)create the tmux session; train_robust.sh resumes from
#     checkpoints/videomae_transformer_v2_last.pt
set -u
set -o pipefail

REPO=/Data/challenge_sb
SESSION=videomae_transformer_v2
SUBMISSION_CSV="$REPO/submissions/videomae_transformer_v2.csv"
STOP_FILE="${STOP_FILE:-$REPO/STOP}"
RUN_LOG="$REPO/logs/${SESSION}.log"
PY="${PY:-$REPO/.venv/bin/python}"

mkdir -p "$REPO/logs"

if [ -e "$STOP_FILE" ]; then
  echo "[start_or_resume] STOP file present at $STOP_FILE — not launching"
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[start_or_resume] tmux session '$SESSION' already running — nothing to do"
  exit 0
fi

if [ -f "$SUBMISSION_CSV" ]; then
  echo "[start_or_resume] submission already at $SUBMISSION_CSV — nothing to do"
  exit 0
fi

cd "$REPO"

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[start_or_resume] $(date '+%Y-%m-%d %H:%M:%S') launching tmux session '$SESSION'"
tmux new-session -d -s "$SESSION" \
  "bash scripts/train_robust.sh $PY src/train.py experiment=videomae_transformer_v2 2>&1 | tee -a '$RUN_LOG'"

echo "[start_or_resume] tmux session created. Attach with: tmux attach -t $SESSION"
