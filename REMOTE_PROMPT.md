# Remote Claude Handoff Prompt

Paste the text below as your first message to Claude Code on the remote machine.

---

## Prompt to paste

We're running a LeWM self-supervised pretraining pipeline for the "What Happens Next?" video
classification challenge (École Polytechnique CSC_43M04_EP, Track 1 — closed world).

Read `CLAUDE.md` and `PLAN.md` in the repo root before doing anything else. They contain the
full architecture spec, key constraints, and all run commands.

**State of the repo:**
- `src/models/lewm.py` — LeWM model (ViT-Ti encoder + causal predictor + SIGReg). Written and
  tested for syntax. Not yet run on GPU.
- `src/models/vit_classifier.py` — ViT-Ti + AttentivePool + linear head. Used by probe.py.
- `src/pretrain.py` — LeWM pretraining script (separate Hydra config: `pretrain_config.yaml`).
- `src/probe.py` — loads pretrained encoder, trains classification head, saves standard checkpoint.
- `src/configs/pretrain_config.yaml` — pretraining hyperparameters (batch=128, lr=5e-5, 100 epochs).

**What to do:**

1. `uv sync` to install dependencies (if not already done).

2. Smoke test pretraining (foreground, should finish in <2 min):
   ```
   uv run python src/pretrain.py dataset.max_samples=64 training.epochs=1 training.batch_size=4
   ```
   Fix any errors before proceeding. Common issues to watch for:
   - CUDA OOM → reduce batch size
   - Import errors → check uv sync ran correctly
   - NaN losses on first step → likely a BN issue with batch_size=1 (use ≥4)

3. If smoke test passes, launch full pretraining in tmux:
   ```
   tmux new -s pretrain "uv run python src/pretrain.py 2>&1 | tee pretrain.log"
   ```
   Expected: ~45K steps, a few hours on A5000 24GB with batch=128 bf16.

4. While pretraining runs, you can monitor the log:
   ```
   tail -f pretrain.log
   ```
   Healthy first few epochs: `pred_loss` decreasing, `sigreg_loss` in range 1–20.
   If `loss` is NaN from step 1, stop and diagnose.

5. After pretraining finishes (or at any checkpoint), smoke test the probe:
   ```
   uv run python src/probe.py pretrain_checkpoint=lewm_pretrain.pt \
     dataset.max_samples=64 training.probe_epochs=1 training.batch_size=4 \
     training.checkpoint_path=lewm_probe.pt
   ```

6. Full probe:
   ```
   tmux new -s probe "uv run python src/probe.py pretrain_checkpoint=lewm_pretrain.pt \
     training.probe_epochs=30 training.finetune_epochs=20 \
     training.checkpoint_path=lewm_probe.pt 2>&1 | tee probe.log"
   ```

7. Evaluate and submit:
   ```
   uv run python src/evaluate.py training.checkpoint_path=lewm_probe.pt
   uv run python src/create_submission.py training.checkpoint_path=lewm_probe.pt
   ```

**Hard constraints (never violate):**
- Track 1 only: no pretrained weights, no external data
- No horizontal flip augmentation (directional action classes)
- num_classes = 33 always
- Always wrap long runs in tmux
- Always smoke test before a long run

If anything in the code looks wrong or a run produces unexpected results, diagnose and fix
before proceeding. The plan is in PLAN.md — use it as the spec.
