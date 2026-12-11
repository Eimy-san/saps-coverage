#!/bin/bash
# Round 5 corrected-protocol rerun: bag-level splits everywhere.
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

echo "=== rebuild sipakmed manifest ==="
python3 exp/rebuild_sip_manifest.py

echo "=== all4b retrain (bag-level indomain), seeds 0-2 ==="
for SEED in 0 1 2; do
  python3 exp/train_cell.py $M --train_domains herlev cccid mend_lbc sipakmed \
    --eval_domains herlev cccid mend_lbc sipakmed --method our --task binary \
    --style_aug 1 --epochs 20 --bs 64 --seed $SEED --indomain 1 \
    --out ../runs/all4b_our_s$SEED > ../runs/all4b_our_s$SEED.log 2>&1
  echo "all4b s$SEED exit=$?"
done

echo "=== all4b r50 (seed 0) ==="
python3 exp/train_cell.py $M --train_domains herlev cccid mend_lbc sipakmed \
  --eval_domains herlev cccid mend_lbc sipakmed --method our --arch resnet50 \
  --task binary --style_aug 1 --epochs 20 --bs 64 --seed 0 --indomain 1 \
  --out ../runs/all4b_r50_s0 > ../runs/all4b_r50_s0.log 2>&1
echo "all4b r50 exit=$?"

echo "=== pairb (k=2) retrain, seeds 0-1 ==="
for SEED in 0 1; do
  python3 exp/train_cell.py ../manifests/herlev_canon.jsonl ../manifests/cccid_canon.jsonl \
    --train_domains herlev cccid --eval_domains herlev cccid --method our \
    --task binary --style_aug 1 --epochs 20 --bs 64 --seed $SEED --indomain 1 \
    --out ../runs/pairb_our_hc_s$SEED > ../runs/pairb_our_hc_s$SEED.log 2>&1
  echo "pairb s$SEED exit=$?"
done

echo "=== evals: all4b (sweep + bag level + dump) ==="
for SEED in 0 1 2; do
  python3 exp/eval_protos.py --ckpt ../runs/all4b_our_s$SEED $M --task binary \
    --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
    --dump_z ../runs/eval_all4b_s${SEED}_z.npz \
    --out ../runs/eval_all4b_s$SEED > ../runs/eval_all4b_s$SEED.log 2>&1
  echo "eval all4b s$SEED exit=$?"
done
python3 exp/eval_protos.py --ckpt ../runs/all4b_r50_s0 $M --task binary \
  --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
  --out ../runs/eval_all4b_r50_s0 > ../runs/eval_all4b_r50_s0.log 2>&1
echo "eval all4b r50 exit=$?"

echo "=== evals: LODO x 3 seeds, bag-split ==="
for FOLD in herlev cccid mend_lbc sipakmed; do
  for PAIR in "lodo_our 0" "sd1_our 1" "sd2_our 2"; do
    set -- $PAIR; CK=$1; S=$2
    python3 exp/eval_protos.py --ckpt ../runs/${CK}_${FOLD} $M --task binary \
      --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
      --out ../runs/eval_lodob_${CK}_${FOLD} > ../runs/eval_lodob_${CK}_${FOLD}.log 2>&1
    echo "eval lodob $CK $FOLD exit=$?"
  done
done

echo "=== evals: pairb (k=2) ==="
for SEED in 0 1; do
  python3 exp/eval_protos.py --ckpt ../runs/pairb_our_hc_s$SEED \
    ../manifests/herlev_canon.jsonl ../manifests/cccid_canon.jsonl --task binary \
    --lams 0.0 0.5 --anchor_sizes 5 10 25 50 --bag_level 1 --split_by bag \
    --out ../runs/eval_pairb_s$SEED > ../runs/eval_pairb_s$SEED.log 2>&1
  echo "eval pairb s$SEED exit=$?"
done

echo "=== fingerprint OOD + baselines rerun (bag-split) ==="
for HOLD in herlev cccid mend_lbc sipakmed; do
  python3 exp/fingerprint_ood.py --ckpt ../runs/lodo_our_$HOLD $M \
    --out ../runs/scores_fp_b_$HOLD > ../runs/scores_fp_b_$HOLD.log 2>&1
  echo "fpoob $HOLD exit=$?"
  python3 exp/fingerprint_baselines.py --ckpt ../runs/lodo_our_$HOLD $M \
    --fp_npz ../runs/scores_fp_b_$HOLD/ood_scores.npz \
    --out ../runs/fpbaseb_$HOLD > ../runs/fpbaseb_$HOLD.log 2>&1
  echo "fpbaseb $HOLD exit=$?"
done

echo "ROUND5_CORE_DONE"
