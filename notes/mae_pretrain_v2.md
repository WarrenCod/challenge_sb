# mae_pretrain_v2 — pure image-MAE, scaled up

Stage-1 SSL pretrain, separate from the original `mae_pretrain` chain. Same
family (He et al. 2022 image-MAE: 2-D random spatial mask, per-patch MSE on
norm-pix targets, AdamW + cosine, no hflip per SSv2 rule), bigger every-axis
plus one VideoMAE-v2 efficiency trick.

## Diff vs. mae_pretrain (current Stage-1)

```
ENCODER     ViT-S/16  (384/12/6, 24 M)   →   ViT-B/16   (768/12/12, ~86 M)
DECODER     192/4/6                      →   512/8/16   (paper-best, He Tab. 1a/1b)
MASK        0.75 random                  →   0.75 random  (unchanged)
DEC RECON   ALL masked positions         →   50 % subset  (VideoMAE-v2 §3.2)
EPOCHS      400                          →   800        (He Fig. 7 still climbing)
PRECISION   fp16 + GradScaler            →   bf16 + grad-clip 1.0
MEMORY      no grad-ckpt                 →   grad-ckpt every block
DROP-PATH   0                            →   linear 0 → 0.1
AUG (RRC)   scale 0.5–1.0                →   scale 0.2–1.0   (paper code default)
AUG (CJ)    ColorJitter(0.4,0.4,0.4)     →   REMOVED    (He Tab. 1e: −1.6 pp lin)

WHAT IS NOT CHANGED:
  · domain (single frames), mask schema, MSE-norm-pix loss, AdamW(0.9,0.95) +
    WD 0.05 + cosine + 40-ep warmup, sin-cos pos-embed, no hflip
```

ASCII sketch:

```
        ┌────────────────────────────┐    ┌──────────────────────────────┐
input ──►   ViT-B encoder (12×768)   │───►│  ViT decoder (8×512)          │──► MSE on
(196     │   sees 25 % visible       │    │  sees 25 % visible +          │    50 %-of-masked
patches) │                            │    │  50 % subset of masked tokens │    only
        └────────────────────────────┘    └──────────────────────────────┘
                                                 ↑ dual masking
```

## Why each change (one line each)

- **ViT-B encoder.** Largest the A5000 fits in budget; He Tab. 5 monotonic
  S < B < L.
- **512/8 decoder.** Paper-best (Tab. 1a/1b); decoder is discarded so the
  cost is borne at pretraining-time only.
- **Dual masking (`dec_keep_ratio=0.5`).** Decoder reconstructs a random
  subset of masked positions; mechanism redundancy-based, modality-agnostic;
  small ROI on image MAE (~1.1× wall-clock) but trivially revertible.
- **800 epochs.** He Fig. 7: linear probe still climbing at 800.
- **bf16 (+ grad-clip 1.0).** ViT-B in fp16 spikes; bf16 has fp32 exponent
  range; clip 1.0 is the standard safety net.
- **Grad-checkpoint.** Required to keep ViT-B + 512/8 decoder ≤ 20 GiB at
  bs 256.
- **`drop_path` 0→0.1 linear.** Standard ViT-B regularization.
- **RRC scale 0.2–1.0.** MAE-paper code default; partially compensates for
  the missing hflip we can't use (SSv2 direction-sensitive).
- **No ColorJitter.** He Tab. 1e — adding it costs −1.6 pp linear, −0.6 pp
  fine-tune on IN-1k. We had this on by mistake.

## Compute / launch

- Estimated wall-clock: ~3.5–4.5 d (current ≈ 24 h × 1.7 (encoder) × 1.5
  (decoder, dual-mask-adjusted) × 2 (schedule)). Inside the 5–7 d budget.
- Watchdog: `*/2` + `@reboot` crontab calling
  `scripts/ensure_running.sh mae_pretrain_v2`. STOP file is the only halt.

## Incident: 2026-05-19 reboot, watchdog gone

- 2026-05-19 00:33: python process group died at epoch 572 (no traceback in log,
  no `[robust] command exited` retry line → the `train_robust.sh` wrapper was
  killed too, so retry-on-failure couldn't fire).
- 2026-05-19 09:08: host rebooted. `@reboot` did not fire because the user
  crontab was empty (`crontab -l` returned no entries). `ensure_running.log`
  shows ticks through 2026-05-18 11:02:46, then nothing — the crontab was
  removed or lost sometime after that.
- 2026-05-19 10:28: reinstalled crontab (`*/2` + `@reboot`) calling
  `scripts/ensure_running.sh mae_pretrain_v2 src/pretrain_mae.py`, manually
  triggered one tick. Process resumed from epoch 573/800.

Resume-point trail in the log: 315 → 458 → 458 → 535 → 565 → 572 → 573 — the
chain has crashed ≥5 times across two reboots, but each crash lost at most
~30 min (≤3 epochs at ~9 min/ep). Loss is stable around 0.243 at LR 3.7e-5
near the cosine tail.

## 2026-05-19 13:45: cron → systemd cutover

The reinstalled crontab got wiped again ~3 h later (cron *was* firing
through 13:14:01 per the ensure-running lock mtime, then gone by 13:39).
Cron is unusable on jabiru. Switched the `*/2` watchdog to a systemd-user
timer + oneshot service (units were already drafted at
`~/.config/systemd/user/mae-pretrain-v2.{timer,service}` from 2026-05-18).
Edited the timer from `OnBootSec=30s + OnUnitActiveSec=2min` to
`OnCalendar=*:0/2` + `Persistent=true` so it survives a slow user-manager
start at boot (the `OnBootSec` form wedged after today's reboot, hence
the original gap). Removed the crontab entirely; the running process is
unaffected. Linger is on, so user services survive logout + reboot.

## Incident: 2026-05-20 systemd watchdog couldn't revive after 00:33 death

- Trainer died hard mid-epoch at **00:33** (ep 726/800, no `[robust] retry`
  line — same nightly hard-kill pattern). From then the systemd timer fired
  `ensure_running.sh` every 2 min but **nothing survived**: GPU idle, no
  python proc, no new `[robust] launching` line in the log.
- Root cause: the 05-19 cron→systemd cutover made the watchdog a `Type=oneshot`
  service with the **default `KillMode=control-group`**. `ensure_running.sh`
  backgrounds the trainer with `setsid nohup … &` then returns; the moment it
  exits, systemd tears down the unit cgroup and SIGKILLs the just-launched
  child (`setsid` changes session, not cgroup). Under cron this worked; under
  systemd the trainer can never outlive the tick.
- Fix: added **`KillMode=process`** to `mae-pretrain-v2.service`,
  `daemon-reload`, triggered one tick → trainer survived, resumed from ep 725
  (lost ~1 ep), GPU 100%, loss 0.237 @ lr 3.56e-6.
- Also fixed a latent completion-detection gap: the run's ckpt is
  `mae_stage1_v2_last.pt` but the watchdog checks `mae_pretrain_v2_last.pt`
  (derived from exp_id). Added symlink so the `epoch>=total → touch .done`
  path fires at 800; otherwise it would relaunch-loop after completion.
- ETA to ep 800: ~74 ep × ~5 min ≈ 6 h.

## Results

(filled in at end of run — best train loss curve, best Stage-2 probe
real-val top-1/top-5, submission filename)
