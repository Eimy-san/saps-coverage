#!/bin/bash
# Round 6g: BMT single-anchor-pool sensitivity on corrected manifests.
# Screens BMT with each single source as the anchor pool (4 configs x 3 seeds).
set -u
cd /root/gyn/code
declare -A AM=( [herlev]=herlev_canon [cccid]=cccid_canon_v2 [mend_lbc]=mend_canon [sipakmed]=sipakmed_canon )

for ANCHOR in herlev cccid mend_lbc sipakmed; do
  for SEED in 0 1 2; do
    python3 exp/eval_protos.py --ckpt ../runs/all4b_our_s$SEED \
      --manifests ../manifests/${AM[$ANCHOR]}.jsonl ../manifests/bmt_canon.jsonl \
      --eval_only_domains bmt --task binary \
      --lams 0.0 0.5 --bag_level 1 --split_by bag \
      --out ../runs/eval_bmt1_${ANCHOR}_s$SEED > ../runs/eval_bmt1_${ANCHOR}_s$SEED.log 2>&1
    echo "eval_bmt1 $ANCHOR s$SEED exit=$?"
  done
done

echo ROUNDG_DONE
