#!/bin/bash
# Round 6f: retrain ResNet-50 LODO folds whose training included CCCID,
# then re-evaluate all four r50 LODO folds on the corrected manifest.
set -u
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

echo "=== ResNet-50 LODO retrain (folds with cccid in training) ==="
for FOLD in herlev mend_lbc sipakmed; do
  python3 exp/train_cell.py $M --train_domains herlev cccid mend_lbc sipakmed \
    --eval_domains $FOLD --method our --arch resnet50 \
    --task binary --style_aug 1 --epochs 20 --bs 64 --seed 0 --indomain 1 \
    --out ../runs/lodor50_our_$FOLD > ../runs/lodor50_our_$FOLD.log 2>&1
  echo "lodor50 $FOLD exit=$?"
done

echo "=== ResNet-50 LODO evals (4 folds) ==="
for FOLD in herlev cccid mend_lbc sipakmed; do
  CK=../runs/lodor50_our_$FOLD
  [ "$FOLD" = "cccid" ] && CK=../runs/lodo_r50_cccid
  python3 exp/eval_protos.py --ckpt $CK $M --task binary \
    --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
    --out ../runs/eval_lodor50_$FOLD > ../runs/eval_lodor50_$FOLD.log 2>&1
  echo "eval lodor50 $FOLD exit=$?"
done

echo "=== BMT single-crop re-eval on corrected anchors (3 seeds) ==="
for SEED in 0 1 2; do
  python3 exp/eval_protos.py --ckpt ../runs/all4b_our_s$SEED $M ../manifests/bmt_canon.jsonl --task binary \
    --lams 0.0 0.5 --bag_level 1 --split_by bag \
    --out ../runs/eval_bmt1_s$SEED > ../runs/eval_bmt1_s$SEED.log 2>&1
  echo "eval_bmt1 s$SEED exit=$?"
done

echo ROUNDF_DONE
