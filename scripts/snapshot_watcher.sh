#!/usr/bin/env bash
# Periodically snapshots V-JEPA checkpoints into a versioned history so we have
# rollback points when (not if) the run collapses. Read-only relative to the
# training process — it only copies finished files.
#
# Snapshots:
#   - vjepa_stage1_v8_last.pt → snapshots/last_ep{N}_{ts}.pt   (every poll, when epoch advances)
#   - vjepa_stage1_v8.pt      → snapshots/best_ep{N}_loss{L}.pt (when target encoder changes)
#
# Run:  tmux new -d -s snap_v8 'bash scripts/snapshot_watcher.sh vjepa_v8'

set -u
TAG="${1:-vjepa_v8}"
REPO=/Data/challenge_sb
CKPT_DIR="$REPO/checkpoints"
SNAP_DIR="$REPO/checkpoints/snapshots_${TAG}"
LAST="$CKPT_DIR/vjepa_stage1_v8_last.pt"
BEST="$CKPT_DIR/vjepa_stage1_v8.pt"
mkdir -p "$SNAP_DIR"

# Track last-seen hashes to avoid re-copying identical files
prev_last=""
prev_best=""

echo "[snap] watching $LAST and $BEST → $SNAP_DIR"
while true; do
    if [ -f "$LAST" ]; then
        h=$(stat -c "%Y_%s" "$LAST" 2>/dev/null)
        if [ "$h" != "$prev_last" ]; then
            ep=$(/Data/challenge_sb/.venv/bin/python -c "import torch; print(torch.load('$LAST', map_location='cpu', weights_only=False).get('epoch', '?'))" 2>/dev/null || echo "?")
            ts=$(date +%Y%m%d_%H%M%S)
            dst="$SNAP_DIR/last_ep${ep}_${ts}.pt"
            cp -p "$LAST" "$dst" && echo "[snap] last → $dst"
            prev_last="$h"
        fi
    fi
    if [ -f "$BEST" ]; then
        h=$(stat -c "%Y_%s" "$BEST" 2>/dev/null)
        if [ "$h" != "$prev_best" ]; then
            info=$(/Data/challenge_sb/.venv/bin/python -c "import torch; ck=torch.load('$BEST', map_location='cpu', weights_only=False); print(f\"ep{ck.get('epoch','?')}_loss{ck.get('vjepa_train_loss',float('nan')):.4f}\")" 2>/dev/null || echo "ep?_loss?")
            ts=$(date +%Y%m%d_%H%M%S)
            dst="$SNAP_DIR/best_${info}_${ts}.pt"
            cp -p "$BEST" "$dst" && echo "[snap] best → $dst"
            prev_best="$h"
        fi
    fi
    sleep 60
done
