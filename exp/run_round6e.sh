#!/bin/bash
# Round 6e: rerun the parts of 6b/6c that failed (fixed scripts/paths).
set -u
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"
M5="$M ../manifests/bmt_canon.jsonl"

echo "=== fingerprint baselines x 4 folds (raw score dumps) ==="
for FOLD in herlev cccid mend_lbc sipakmed; do
  python3 exp/fingerprint_baselines.py --ckpt ../runs/lodo_our_$FOLD $M \
    --fp_npz ../runs/scores_fp_b_$FOLD/ood_scores.npz \
    --out ../runs/fpbaseb_$FOLD > ../runs/fpbaseb_$FOLD.log 2>&1
  echo "fpbaseb $FOLD exit=$?"
done

echo "=== fingerprint baselines BMT (3 seeds) ==="
for SEED in 0 1 2; do
  python3 exp/fingerprint_baselines.py --ckpt ../runs/all4b_our_s$SEED $M5 \
    --fp_npz ../runs/fpbmt_s$SEED/ood_scores.npz \
    --out ../runs/fpbmtbase_s$SEED > ../runs/fpbmtbase_s$SEED.log 2>&1
  echo "fpbmtbase s$SEED exit=$?"
done

echo "=== CTP eval (ctpvenv) ==="
/root/ctpvenv/bin/python3 exp/eval_ctp.py $M --out ../runs/fm_ctp_bag \
  --dump_z ../runs/fm_ctp_bag_z.npz > ../runs/fm_ctp_bag.log 2>&1
echo "ctp exit=$?"

echo "=== prop terms (all4b dump) ==="
python3 exp/measure_prop_terms.py --dump ../runs/eval_all4b_s0_z.npz \
  --out ../runs/prop_terms_s0.json > ../runs/prop_terms.log 2>&1
echo "prop exit=$?"

echo "=== BMT multi-k evals (3 seeds x 3 budgets) ==="
for SEED in 0 1 2; do
  for K in top5 top10 all; do
    MK="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl ../manifests/bmt_multi_$K.jsonl"
    python3 exp/eval_protos.py --ckpt ../runs/all4b_our_s$SEED $MK --task binary \
      --lams 0.5 --bag_level 1 --split_by bag \
      --out ../runs/eval_bmt_${K}_s$SEED > ../runs/eval_bmt_${K}_s$SEED.log 2>&1
    echo "eval_bmt $K s$SEED exit=$?"
  done
done

echo ROUNDE_DONE
