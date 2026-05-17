"""Watch vjepa_v8.log for collapse signature; on trigger, kill the tmux session,
bootstrap-switch the most recent best snapshot into v8a (slower EMA), and relaunch.

Collapse signature (any one fires, after warmup):
  - cos drops below COS_FLOOR (default 0.85)
  - L_jepa rises by L_JEPA_RISE in N_RISE consecutive epochs (default +0.05 over 3)
  - nonfinite count > 0

Only arms after MIN_EPOCH (default 30) to avoid warmup oscillations.

Run:  tmux new -d -s wd_v8 'bash -c "cd /Data/challenge_sb && uv run python scripts/collapse_watchdog.py 2>&1 | tee logs/wd_v8.log"'
"""
from __future__ import annotations

import re
import shlex
import subprocess
import time
from pathlib import Path

REPO = Path("/Data/challenge_sb")
LOG = REPO / "vjepa_v8.log"
SNAP_DIR = REPO / "checkpoints/snapshots_vjepa_v8"
TMUX_SESSION = "vjepa_v8"
FALLBACK_EXP = "vjepa_pretrain_v8a_emafix"
FALLBACK_SESSION = "vjepa_v8a"
FALLBACK_LOG = REPO / "vjepa_v8a.log"

MIN_EPOCH = 30           # don't arm before this epoch
COS_FLOOR = 0.85         # cos drops below → collapse
L_JEPA_RISE = 0.05       # cumulative rise over N_RISE epochs
N_RISE = 3
POLL_SECS = 60

EPOCH_RE = re.compile(
    r"^Epoch (\d+)/\d+ \| loss [\d.]+ \(L_jepa ([\d.]+), L_pix [\d.]+\) \| cos ([\d.]+) \|"
    r" tgt_std [\d.]+ \| [\d.]+ min \| best ([\d.]+) \(no_improve=\d+\) \| nonfinite (\d+)"
)


def parse_log() -> list[tuple[int, float, float, float, int]]:
    """Return list of (epoch, l_jepa, cos, best, nonfinite) from epoch-end summaries."""
    out = []
    if not LOG.exists():
        return out
    raw = LOG.read_text(errors="ignore").replace("\r", "\n")
    for line in raw.splitlines():
        m = EPOCH_RE.match(line)
        if m:
            ep, lj, cos, best, nf = m.groups()
            out.append((int(ep), float(lj), float(cos), float(best), int(nf)))
    return out


def find_best_snapshot() -> Path | None:
    if not SNAP_DIR.exists():
        return None
    bests = sorted(SNAP_DIR.glob("best_*.pt"), key=lambda p: p.stat().st_mtime)
    if bests:
        return bests[-1]
    # fallback: most recent last_ snapshot
    lasts = sorted(SNAP_DIR.glob("last_ep*.pt"), key=lambda p: p.stat().st_mtime)
    return lasts[-1] if lasts else None


def kill_run() -> None:
    print("[wd] killing tmux session and any pretrain_vjepa proc")
    subprocess.run(["tmux", "kill-session", "-t", TMUX_SESSION], check=False)
    subprocess.run(["pkill", "-TERM", "-f", "pretrain_vjepa.py"], check=False)
    time.sleep(3)
    subprocess.run(["pkill", "-KILL", "-f", "pretrain_vjepa.py"], check=False)


def switch_and_relaunch(source: Path) -> None:
    print(f"[wd] bootstrap-switch from {source.name} → {FALLBACK_EXP}")
    cmd = [
        "uv", "run", "python", "scripts/bootstrap_switch.py",
        f"experiment={FALLBACK_EXP}",
        f"+source_ckpt={source}",
        "+start_epoch=0",
    ]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
    print(r.stdout)
    if r.returncode != 0:
        print("[wd] bootstrap FAILED:", r.stderr)
        return

    print(f"[wd] launching tmux session {FALLBACK_SESSION}")
    launch_cmd = (
        f"uv run python src/pretrain_vjepa.py experiment={FALLBACK_EXP} "
        f"2>&1 | tee {FALLBACK_LOG}"
    )
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", FALLBACK_SESSION, "-c", str(REPO), launch_cmd],
        check=False,
    )


def main():
    print(f"[wd] watching {LOG} (min_epoch={MIN_EPOCH}, cos_floor={COS_FLOOR},"
          f" l_jepa_rise={L_JEPA_RISE}/{N_RISE}ep)")
    while True:
        rows = parse_log()
        if rows:
            ep, lj, cos, best, nf = rows[-1]
            trigger = None
            if ep >= MIN_EPOCH:
                if nf > 0:
                    trigger = f"nonfinite={nf}"
                elif cos < COS_FLOOR:
                    trigger = f"cos={cos:.3f} < {COS_FLOOR}"
                elif len(rows) >= N_RISE + 1:
                    base_lj = rows[-N_RISE - 1][1]
                    if lj - base_lj > L_JEPA_RISE:
                        trigger = f"L_jepa rose {lj - base_lj:+.3f} over {N_RISE} ep"
            print(f"[wd] ep{ep:3d}  L_jepa={lj:.3f}  cos={cos:.3f}  best={best:.3f}  nf={nf}"
                  + (f"   ⚠ {trigger}" if trigger else ""))
            if trigger:
                print(f"[wd] COLLAPSE DETECTED ({trigger}) — switching to {FALLBACK_EXP}")
                snap = find_best_snapshot()
                if snap is None:
                    print("[wd] no snapshot available; aborting switch")
                else:
                    print(f"[wd] using snapshot: {snap}")
                    kill_run()
                    switch_and_relaunch(snap)
                    print("[wd] switch complete, exiting watchdog")
                    return
        time.sleep(POLL_SECS)


if __name__ == "__main__":
    main()
