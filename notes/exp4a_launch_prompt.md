# Prompt to give a fresh Claude when you want to launch Stage-2 (exp4a)

Copy everything in the block below.

---

We're on branch `Jabiru` of /Data/challenge_sb — Track 1 (from-scratch) of the "What Happens
Next?" video classification challenge. I want to launch the Stage-2 run **exp4a_vitb_st_perceiver**.
It is already built and smoke-tested; do NOT redesign it. The full checklist is in
`notes/exp4a_launch_runbook.md` — read that first and follow it.

Before launching, verify the preconditions and STOP if any fail (tell me which):
1. Stage-1 MAE pretraining is finished — `checkpoints/mae_pretrain_v2.done` exists (don't launch
   on the stale periodic save).
2. The A5000 is free (`nvidia-smi`: no `pretrain_mae` process, VRAM < ~2 GiB).
3. There are no stale `checkpoints/exp4a_vitb_st_perceiver*.pt` from an old smoke test (a smoke
   run always writes `_last.pt`) — remove them unless I tell you this is a resume.

Then follow the per-run protocol from CLAUDE.md:
- Optionally re-run the 64-sample foreground smoke test, then clean its checkpoints.
- Robust launch via `bash scripts/launch.sh exp4a_vitb_st_perceiver` (tmux + train_robust
  auto-resume), after `export WANDB_NOTES="$(cat notes/exp4a_vitb_st_perceiver.md)"`. W&B logs to
  the **yahoo** account, not gmail.
- Reinstall the reboot-proof watchdog as a **systemd-user timer** (NOT cron — this host wipes the
  crontab), calling `bash scripts/ensure_running.sh exp4a_vitb_st_perceiver src/train.py`.
- Monitor (tmux/nvidia-smi/log tail); flag NaN, flat loss, or a blowing-up train/val gap early.
  If batch 8 OOMs, relaunch at `training.batch_size=6`.
- When it finishes: append results (best val top-1/top-5 vs exp3a's 0.4938, did SWA/EMA help) to
  `notes/exp4a_vitb_st_perceiver.md`, then create a submission with
  `python src/create_submission.py training.checkpoint_path=checkpoints/exp4a_vitb_st_perceiver.pt`
  and record the CSV filename in the note.

Constraints: don't kill the Stage-1 run to free the GPU; num_frames stays 4; no hflip/vflip; no
mixup/cutmix; no external/ImageNet weights.

---
