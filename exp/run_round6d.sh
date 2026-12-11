#!/bin/bash
# Round 6d: offline analyses after 6c (CPU only).
#  - anchor sweeps on dumped features (2-source and 4-source)
#  - threshold-transfer suite on the retrained all4b checkpoints
#  - OOD fairness suite (matched batch size / matched source FAR / combos)
set -u
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

echo "=== two-source dumps from retrained pairb checkpoints ==="
for SEED in 0 1; do
  python3 exp/eval_protos.py --ckpt ../runs/pairb_our_hc_s$SEED $M --task binary \
    --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
    --dump_z ../runs/pairb_s${SEED}_z.npz \
    --out ../runs/eval_pairb_s$SEED > ../runs/eval_pairb_s$SEED.log 2>&1
  echo "pairb eval s$SEED exit=$?"
done

echo "=== anchor sweep: two-source dumps ==="
for SEED in 0 1; do
  python3 exp/anchor_sweep_offline.py --dump ../runs/pairb_s${SEED}_z.npz \
    --out ../runs/anchor_sweep_2src_s${SEED}.json > ../runs/as2_${SEED}.log 2>&1
  echo "as2 s${SEED} exit=$?"
done

echo "=== anchor sweep: four-source dump ==="
python3 exp/anchor_sweep_offline.py --dump ../runs/eval_all4b_s0_z.npz \
  --out ../runs/anchor_sweep_all4b.json > ../runs/as4.log 2>&1
echo "as4 exit=$?"

echo "=== prop terms on retrained all4b ==="
python3 exp/measure_prop_terms.py --dump ../runs/eval_all4b_s0_z.npz \
  --out ../runs/prop_terms_s0.json > ../runs/prop_terms.log 2>&1
echo "prop exit=$?"

echo "=== threshold transfer (seed 0 scores) ==="
python3 exp/thresholds_transfer.py --scores ../runs/eval_all4b_s0/scores.npz \
  --out ../runs/thresholds_transfer.json > ../runs/tt.log 2>&1
echo "tt exit=$?"

echo "=== OOD fairness (internal folds + BMT raw scores) ==="
python3 exp/ood_fairness.py \
  --internal ../runs/scores_fp_b_herlev/raw_scores.npz \
             ../runs/scores_fp_b_cccid/raw_scores.npz \
             ../runs/scores_fp_b_mend_lbc/raw_scores.npz \
             ../runs/scores_fp_b_sipakmed/raw_scores.npz \
  --bmt ../runs/fpbasebmt_s0/raw_scores.npz ../runs/fpbasebmt_s1/raw_scores.npz ../runs/fpbasebmt_s2/raw_scores.npz \
  --out ../runs/ood_fairness.json > ../runs/oodfair.log 2>&1
echo "oodfair exit=$?"

echo ROUNDD_DONE
