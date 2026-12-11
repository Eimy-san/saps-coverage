#!/bin/bash
# Round 6i: decomposition terms on the two-source dumps (post-6d, CPU only).
set -u
cd /root/gyn/code
for SEED in 0 1; do
  python3 exp/measure_prop_terms.py --dump ../runs/pairb_s${SEED}_z.npz \
    --out ../runs/prop_terms_2src_s${SEED}.json > ../runs/pt2_${SEED}.log 2>&1
  echo "prop_terms 2src s$SEED exit=$?"
done
echo ROUNDI_DONE
