#!/bin/bash
# Round 6h: re-evaluate training-variant ablation checkpoints on the
# corrected manifest (fig5 / Table-level ablation row data).
set -u
cd /root/gyn/code
M="--manifests ../manifests/herlev_canon.jsonl ../manifests/cccid_canon_v2.jsonl ../manifests/mend_canon.jsonl ../manifests/sipakmed_canon.jsonl"

for VAR in ab_lam0 ab_noadv ab_nosa rei_lodo_erm rei_lodo_our px_erm; do
  for FOLD in herlev cccid mend_lbc sipakmed; do
    python3 exp/eval_protos.py --ckpt ../runs/${VAR}_$FOLD $M --task binary \
      --lams 0.0 0.5 --out ../runs/evalz6h_${VAR}_$FOLD > ../runs/evalz6h_${VAR}_$FOLD.log 2>&1
    echo "evalz6h $VAR $FOLD exit=$?"
  done
done

echo ROUNDH_DONE
