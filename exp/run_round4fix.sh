#!/bin/bash
# Round 4 fixes: correct ckpt paths / drop --indomain + bag-score reruns
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

echo "=== FPB fix (correct checkpoints) ==="
for HOLD in herlev cccid mend_lbc sipakmed; do
  python3 exp/fingerprint_baselines.py --ckpt ../runs/lodo_our_$HOLD $M \
    --fp_npz ../runs/scores_fp_$HOLD/ood_scores.npz \
    --out ../runs/fpbase_$HOLD > ../runs/fpbase_$HOLD.log 2>&1
  echo "fpb $HOLD exit=$?"
done
echo FPB_DONE

echo "=== k4 anchor evals fix ==="
for SEED in 0 1; do
  python3 exp/eval_protos.py --ckpt ../runs/all4_our_s$SEED $M --task binary \
    --anchor_mode eval_batch --lams 0.0 0.5 --anchor_sizes 5 10 25 50 \
    --bag_level 1 --out ../runs/anc4_our_s$SEED > ../runs/anc4_our_s$SEED.log 2>&1
  echo "anc4 s$SEED exit=$?"
done
echo K4FIX_DONE

echo "=== r50 all4 in-coverage eval fix ==="
python3 exp/eval_protos.py --ckpt ../runs/all4_r50_s0 $M --task binary \
  --anchor_mode eval_batch --bag_level 1 \
  --out ../runs/eval_all4_r50 > ../runs/eval_all4_r50.log 2>&1
echo "r50 all4 eval exit=$?"
echo R50FIX_DONE

echo "=== bag scores for clinical metrics (12 our checkpoints) ==="
for CKPT in lodo_our_herlev lodo_our_cccid lodo_our_mend_lbc lodo_our_sipakmed \
            sd1_our_herlev sd1_our_cccid sd1_our_mend_lbc sd1_our_sipakmed \
            sd2_our_herlev sd2_our_cccid sd2_our_mend_lbc sd2_our_sipakmed; do
  python3 exp/eval_protos.py --ckpt ../runs/$CKPT $M --task binary \
    --anchor_mode eval_batch --bag_level 1 \
    --out ../runs/bagscores_$CKPT > ../runs/bagscores_$CKPT.log 2>&1
  echo "bagscores $CKPT exit=$?"
done
echo BAGSCORES_DONE
echo ROUND4_FIX_ALL_DONE
