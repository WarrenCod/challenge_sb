# Prompt to give a fresh Claude (on another machine) to launch exp4b

Copy everything in the block below.

---

We're on branch `Jabiru` of /Data/challenge_sb — Track 1 (from-scratch) of the "What Happens
Next?" video classification challenge. I want to launch the Stage-2 run **exp4b_vitb_st_antioverfit**.
It is already built (config + note committed); do NOT redesign it. It is exp4a's exact architecture
(MAE v2 ViT-B/16 + K=6 divided SpaceTime + 4-layer full-token Perceiver + pair-direction aux) with
an anti-overfit recipe only: temporal jitter ON, 60→30 epochs, warmup 8→4, SWA start 40→18, weight
decay 0.05→0.10. Read `notes/exp4b_vitb_st_antioverfit.md` for the rationale, and reuse exp4a's
mechanics from `notes/exp4a_launch_runbook.md`.

Before launching, verify the preconditions and STOP if any fail (tell me which):
1. Stage-1 backbone exists: `checkpoints/mae_stage1_v2.pt` is present (this is the frozen-init
   encoder exp4b loads; same one exp4a used). Do NOT pretrain anything.
2. The GPU is free enough to start (`nvidia-smi`): no other training process holding the card; if
   exp4a is still running on this box, ask me before pre-empting it — don't kill it silently.
3. No stale `checkpoints/exp4b_vitb_st_antioverfit*.pt` from an old smoke test (a smoke run always
   writes `_last.pt`). Remove `checkpoints/exp4b_vitb_st_antioverfit.pt` and
   `checkpoints/exp4b_vitb_st_antioverfit_last.pt` unless I tell you this is a resume.

Then follow the per-run protocol from CLAUDE.md:
- Smoke-test FIRST in the foreground, then DELETE its checkpoints:
  `python src/train.py experiment=exp4b_vitb_st_antioverfit dataset.max_samples=64 training.epochs=1 training.batch_size=4`
  then `rm -fv checkpoints/exp4b_vitb_st_antioverfit.pt checkpoints/exp4b_vitb_st_antioverfit_last.pt`.
- Robust launch via `bash scripts/launch.sh exp4b_vitb_st_antioverfit` (tmux + train_robust
  auto-resume), after `export WANDB_NOTES="$(cat notes/exp4b_vitb_st_antioverfit.md)"`.
  W&B logs to the **yahoo** account (stan.mischler@yahoo.com), not gmail — verify the run shows up.
- Reinstall the reboot-proof watchdog as a **systemd-user timer** (NOT cron — this host wipes the
  crontab), calling `bash scripts/ensure_running.sh exp4b_vitb_st_antioverfit src/train.py`.
- Monitor (tmux/nvidia-smi/log tail). exp4b is an anti-overfit run, so explicitly watch the
  train/val gap: it should stay much tighter than exp4a (which hit train 0.77 / val 0.49 by ep31).
  Flag NaN, flat loss, or a re-blowing-up gap early. If batch 8 OOMs, relaunch at `training.batch_size=6`.
- When it finishes: append results to `notes/exp4b_vitb_st_antioverfit.md` — best val top-1/top-5,
  vs exp4a's 0.4971 and exp3a's 0.4938, whether SWA/EMA helped, and the train/val gap at the end.
  Then create a submission with
  `python src/create_submission.py training.checkpoint_path=checkpoints/exp4b_vitb_st_antioverfit.pt`
  and record the CSV filename in the note. (Also try the SWA checkpoint
  `checkpoints/exp4b_vitb_st_antioverfit_swa.pt` if it scored higher on val.)

Constraints: don't redesign the architecture; num_frames stays 4; no hflip/vflip; no mixup/cutmix;
no external/ImageNet weights; don't pretrain a new Stage-1.

---
