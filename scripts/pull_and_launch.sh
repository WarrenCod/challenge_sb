#!/usr/bin/env bash
# Pull a remote branch and launch an experiment on a fresh A5000 box.
#
# Use this to start work on one of the feature branches (or the integration
# branch) on a machine that already has the repo cloned. The script:
#   1. fetches origin
#   2. checks out the requested branch (creating a local tracking branch if needed)
#   3. fast-forwards from origin (no rebase: tracked branches stay clean)
#   4. syncs the uv venv (`uv sync` if available, otherwise pip-installs the
#      project as a fallback)
#   5. forwards everything else to scripts/launch.sh
#
# Usage:
#   bash scripts/pull_and_launch.sh <branch> <experiment> [pretrain|ibot|train] [hydra overrides...]
#
# Examples:
#   bash scripts/pull_and_launch.sh feat/vjepa2-hand-aux       vjepa2_hand_aux
#   bash scripts/pull_and_launch.sh feat/vjepa2-vmae-future    vjepa2_vmae_future
#   bash scripts/pull_and_launch.sh feat/augmentation-pipeline vjepa2_l_256_probe '+augmentation=heavy' 'augmentation.hflip_prob=0.5'
#   bash scripts/pull_and_launch.sh integration/parallel-experiments vjepa2_completion_aux
#
# Required env (set in the user's shell or before invoking):
#   PYTHON          path to a CUDA-capable python interpreter (script forwards to launch.sh)
#                   default: /usr/local/Anaconda3-2025.06/bin/python3
#
# Optional env:
#   ORIGIN          remote name (default: origin)
#   FORCE_REINSTALL set to 1 to force `uv sync --reinstall`
#   SKIP_SYNC       set to 1 to skip env sync (use if you already pip-installed deps)

set -euo pipefail
cd "$(dirname "$0")/.."

BRANCH="${1:-}"
shift || true
EXP="${1:-}"
shift || true

if [ -z "$BRANCH" ] || [ -z "$EXP" ]; then
    echo "usage: $0 <branch> <experiment_name> [pretrain|ibot|train] [hydra overrides...]" >&2
    exit 64
fi

ORIGIN="${ORIGIN:-origin}"

echo "[pull_and_launch] === branch=$BRANCH exp=$EXP ==="

# Sanity: clean working tree (don't blow away in-progress edits).
if [ -n "$(git status --porcelain)" ]; then
    echo "[pull_and_launch] working tree is dirty — refusing to switch branches." >&2
    git status --short >&2
    exit 65
fi

echo "[pull_and_launch] fetching $ORIGIN ..."
git fetch --prune "$ORIGIN"

# Create or switch to the local branch tracking the remote.
if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
    echo "[pull_and_launch] switching to existing local branch $BRANCH"
    git checkout "$BRANCH"
else
    echo "[pull_and_launch] creating local branch $BRANCH tracking $ORIGIN/$BRANCH"
    git checkout -b "$BRANCH" "$ORIGIN/$BRANCH"
fi

# Fast-forward only — never silently rewrite a divergent local history here.
git merge --ff-only "$ORIGIN/$BRANCH" || {
    echo "[pull_and_launch] local $BRANCH has diverged from $ORIGIN/$BRANCH;" >&2
    echo "[pull_and_launch] resolve manually (rebase or merge) before launching." >&2
    exit 66
}

echo "[pull_and_launch] HEAD is now: $(git log --oneline -1)"

# Env sync.
if [ "${SKIP_SYNC:-0}" = "1" ]; then
    echo "[pull_and_launch] SKIP_SYNC=1 — leaving environment untouched."
elif command -v uv >/dev/null 2>&1; then
    if [ "${FORCE_REINSTALL:-0}" = "1" ]; then
        echo "[pull_and_launch] uv sync --reinstall"
        uv sync --reinstall
    else
        echo "[pull_and_launch] uv sync"
        uv sync
    fi
else
    echo "[pull_and_launch] uv not available — falling back to: pip install -e ."
    "${PYTHON:-/usr/local/Anaconda3-2025.06/bin/python3}" -m pip install --user -e .
fi

# Default PYTHON to the school's Anaconda interpreter (launch.sh respects this).
export PYTHON="${PYTHON:-/usr/local/Anaconda3-2025.06/bin/python3}"

echo "[pull_and_launch] forwarding to scripts/launch.sh $EXP $*"
exec bash scripts/launch.sh "$EXP" "$@"
