#!/usr/bin/env bash
set -euo pipefail
cd /Data/challenge_sb
run () {
  local ckpt="$1" out="$2"
  echo "=== test-prob dump: $out ($ckpt) ==="
  uv run python src/create_submission.py \
    training.checkpoint_path="$ckpt" \
    dataset.submission_output="$out" \
    submission.tta_clips=3 submission.dump_probs=true
}
run checkpoints/exp3a_vivit_pairwise_multiclip.pt submissions/_testprobs_exp3a.csv
run checkpoints/exp4a_vitb_st_perceiver.pt        submissions/_testprobs_exp4a.csv
run checkpoints/exp4b_vitb_st_antioverfit.pt      submissions/_testprobs_exp4b.csv
echo "DONE_TEST_DUMPS"
