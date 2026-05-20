# exp4a launch runbook (Stage-2 on MAE v2 ViT-B/16, no distillation)

Everything is **built and smoke-tested** (2026-05-20). This run is intentionally **not yet
launched** — it waits for Stage-1 MAE pretraining to finish and free the A5000. This doc is the
checklist for actually launching it.

## What exp4a is
Port of the proven exp3a core (0.4938 real val) onto the new MAE **v2 ViT-B/16** backbone, with
**no distillation** (SWA replaces it). K=6 divided SpaceTimeBlocks + full-token Perceiver
(4 layers, `sinusoidal_fixed_with_scale`, num_heads=12) + pair-direction aux (w=0.3). Dropped:
distillation, multi-clip, mixup/cutmix. LLRD 0.65, lr 1.5e-4, 60 ep, drop_path 0→0.30, LS 0.15,
EMA 0.9999, SWA from ep 40, batch 8, num_frames 4.

Files (already on disk, no edits needed at launch):
- `src/configs/model/vit_mae_st_perceiver_b.yaml`
- `src/configs/experiment/exp4a_vitb_st_perceiver.yaml`
- `notes/exp4a_vitb_st_perceiver.md` (experiment note; append results here after the run)

No new model code: reuses `ViTMAEEncoder` (`vit_b_16` variant) + `SpaceTimeBlock` + Perceiver.

## Preconditions (ALL must hold before launch)
1. **Stage-1 finished:** `checkpoints/mae_pretrain_v2.done` exists (or `mae_stage1_v2.pt` is the
   ep-800 save). The config points at `checkpoints/mae_stage1_v2.pt`, which is overwritten with
   the final encoder at completion — so **no config edit** is needed; just don't launch on the
   stale ~ep-600 save.
2. **GPU free:** `nvidia-smi` shows the A5000 idle (VRAM < ~2 GiB, no `pretrain_mae` process).
   Stage-2 ViT-B will not co-exist with Stage-1 on a 24 GiB card.
3. **No stale exp4a checkpoints** poisoning a fresh start (a smoke test always writes `_last.pt`):
   ```bash
   rm -fv checkpoints/exp4a_vitb_st_perceiver.pt \
          checkpoints/exp4a_vitb_st_perceiver_last.pt \
          checkpoints/exp4a_vitb_st_perceiver_swa.pt
   ```
   (Skip this if you are *resuming* an interrupted real run — then keep `_last.pt`.)

## Smoke test (optional re-check; ~30 s, foreground)
```bash
rm -fv checkpoints/exp4a_vitb_st_perceiver*.pt   # smoke writes _last.pt; clean after
python src/train.py experiment=exp4a_vitb_st_perceiver \
    dataset.max_samples=64 training.epochs=1 training.batch_size=4 wandb.enabled=false
```
Expect: `loaded encoder from .../mae_stage1_v2.pt` with **no missing/unexpected-key lines**,
`wrapped last 6 block(s)`, Perceiver `num_heads: 12`, pair-direction enabled, no NaN, loss down.
Then re-run the cleanup `rm` above.

## Launch (robust — survives SSH drop, tmux-server death, reboot)
W&B logs to **stan.mischler@yahoo.com** (not @gmail) — runs are invisible in the wrong account.
```bash
cd /Data/challenge_sb
rm -f STOP                                   # clear any stop flag
export WANDB_NOTES="$(cat notes/exp4a_vitb_st_perceiver.md)"   # run is self-describing in W&B
bash scripts/launch.sh exp4a_vitb_st_perceiver               # tmux + train_robust auto-resume
```
`scripts/launch.sh` runs `src/train.py experiment=exp4a_vitb_st_perceiver` under
`train_robust.sh` (auto-resume from `_last.pt` on crash, honors `STOP`) inside a detached tmux
session, tee'd to `logs/exp4a_vitb_st_perceiver.log`. W&B resume is `id=exp4a_vitb_st_perceiver`.

If batch 8 OOMs on the A5000: relaunch with `training.batch_size=6` (or add grad accumulation /
gradient checkpointing). Verify in the first minute of the log.

## Watchdog (survives reboots; use systemd-user timer, NOT cron)
This host **wipes the user crontab** (observed twice on Jabiru) — do not rely on cron. Use a
systemd-user `.timer` + `.service` (the `mae-pretrain-v2.{timer,service}` units are a working
template) calling:
```bash
cd /Data/challenge_sb && bash scripts/ensure_running.sh exp4a_vitb_st_perceiver src/train.py
```
`ensure_running.sh` is idempotent: no-op while healthy, relaunches on crash/hang, touches
`checkpoints/exp4a_vitb_st_perceiver.done` when `_last.pt` reaches `training.epochs`. Set
`OnCalendar=*:0/2`, `Persistent=true`. (Copy a working unit; adjust ExecStart/description.)

## Monitor (don't fire-and-forget)
```bash
tmux ls                                    # session alive?
nvidia-smi                                 # GPU utilized, VRAM sane?
tail -f logs/exp4a_vitb_st_perceiver.log   # loss/acc trajectory
```
Watch for: NaN, flat loss, val crash, and a blowing-up train/val gap (exp2m overfit its tail).
In-train val should ≈ real val (no leak on Jabiru). ETA roughly 6–10 h for 60 ep.

## After the run
1. **Interpret** (append 2–4 bullets to `notes/exp4a_vitb_st_perceiver.md`): best val top-1/top-5,
   vs exp3a 0.4938, whether ViT-B offset the dropped distill lever, whether SWA/EMA helped, next
   step. Check both the best-by-val ckpt and the SWA ckpt
   (`checkpoints/exp4a_vitb_st_perceiver_swa.pt`).
2. **Submission** (fire-and-forget, can run in parallel with any next training):
   ```bash
   python src/create_submission.py training.checkpoint_path=checkpoints/exp4a_vitb_st_perceiver.pt
   ```
   Sanity-check CSV shape + class distribution; record the filename in the note. TTA is a wash on
   this line (`submission.tta_clips: 1`).

## Hard constraints / gotchas
- Track 1 from-scratch: **no external/ImageNet weights**, Stage-1 = MAE on challenge data only.
- **num_frames=4** is a hard cap. **No hflip/vflip** (SSv2 is direction-sensitive). No mixup/cutmix.
- Never kill the Stage-1 run to free the GPU early; verify autonomy from static checks, not by
  kill-testing a live long run.
- Don't launch on the stale periodic Stage-1 ckpt — confirm `.done` first.
