#!/bin/bash
# Round 4: fingerprint baselines + k=4 anchor sweep + ResNet-50 backbone
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

echo "=== PART 1: fingerprint OOD baselines ==="
for HOLD in herlev cccid mend_lbc sipakmed; do
  python3 exp/fingerprint_baselines.py --ckpt ../runs/bagfix_lodo_our_$HOLD $M \
    --fp_npz ../runs/scores_fp_$HOLD/ood_scores.npz \
    --out ../runs/fpbase_$HOLD > ../runs/fpbase_$HOLD.log 2>&1
  echo "fpb $HOLD exit=$?"
done
echo FPB_DONE

echo "=== PART 2: k=4 in-coverage anchor sweep (our, seeds 0,1) ==="
for SEED in 0 1; do
  python3 exp/train_cell.py $M --train_domains herlev cccid mend_lbc sipakmed \
    --eval_domains herlev cccid mend_lbc sipakmed --method our --lam 0.5 \
    --task binary --epochs 20 --bs 64 --style_aug 1 --seed $SEED \
    --out ../runs/all4_our_s$SEED > ../runs/all4_our_s$SEED.log 2>&1
  echo "all4 train s$SEED exit=$?"
  python3 exp/eval_protos.py --ckpt ../runs/all4_our_s$SEED $M --task binary \
    --indomain 1 --anchor_mode eval_batch --lams 0.0 0.5 \
    --anchor_sizes 5 10 25 50 --bag_level 1 \
    --out ../runs/anc4_our_s$SEED > ../runs/anc4_our_s$SEED.log 2>&1
  echo "all4 eval s$SEED exit=$?"
done
echo K4_DONE

echo "=== PART 3: ResNet-50 (all4 in-coverage + 4 LODO folds, seed 0) ==="
python3 exp/train_cell.py $M --train_domains herlev cccid mend_lbc sipakmed \
  --eval_domains herlev cccid mend_lbc sipakmed --method our --lam 0.5 --arch resnet50 \
  --task binary --epochs 20 --bs 64 --style_aug 1 --seed 0 \
  --out ../runs/all4_r50_s0 > ../runs/all4_r50_s0.log 2>&1
echo "r50 all4 train exit=$?"
python3 exp/eval_protos.py --ckpt ../runs/all4_r50_s0 $M --task binary \
  --indomain 1 --anchor_mode eval_batch --bag_level 1 \
  --out ../runs/eval_all4_r50 > ../runs/eval_all4_r50.log 2>&1
echo "r50 all4 eval exit=$?"
for HOLD in herlev cccid mend_lbc sipakmed; do
  TRAINS=$(for d in herlev cccid mend_lbc sipakmed; do [ "$d" != "$HOLD" ] && echo "$d"; done)
  python3 exp/train_cell.py $M --train_domains $TRAINS --eval_domains $HOLD \
    --method our --lam 0.5 --arch resnet50 --task binary --epochs 20 --bs 64 \
    --style_aug 1 --seed 0 --out ../runs/r50_lodo_$HOLD > ../runs/r50_lodo_$HOLD.log 2>&1
  echo "r50 lodo $HOLD train exit=$?"
  python3 exp/eval_protos.py --ckpt ../runs/r50_lodo_$HOLD $M --task binary \
    --anchor_mode eval_batch --bag_level 1 \
    --out ../runs/eval_r50_lodo_$HOLD > ../runs/eval_r50_lodo_$HOLD.log 2>&1
  echo "r50 lodo $HOLD eval exit=$?"
done
echo R50_DONE
echo ROUND4_ALL_DONE
