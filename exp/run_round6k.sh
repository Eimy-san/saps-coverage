#!/bin/bash
# Round 6k: correct r50 LODO evaluation on corrected manifests.
# Reuses round4's r50_lodo_* checkpoints: their cell-level training set is
# identical under both manifest groupings (field grouping only affects
# evaluation splits), and the cccid fold checkpoint never trained on cccid.
# Two evals run concurrently (CPU-bound pipeline, GPU has headroom).
set -u
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

run_eval () {
  FOLD=$1
  python3 exp/eval_protos.py --ckpt ../runs/r50_lodo_$FOLD $M --task binary \
    --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
    --out ../runs/eval_lodor50_$FOLD > ../runs/eval_lodor50_$FOLD.log 2>&1
  echo "eval lodor50 $FOLD exit=$?"
}

run_eval herlev &
P1=$!
run_eval cccid &
P2=$!
wait $P1 $P2
run_eval mend_lbc &
P3=$!
run_eval sipakmed &
P4=$!
wait $P3 $P4

echo ROUNDK_DONE
