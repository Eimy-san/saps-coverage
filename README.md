# SAPS: Coverage-aware deployment for cross-preparation cervical cytology screening

Source code for the study "Coverage-aware deployment of artificial
intelligence for cross-preparation cervical cytology screening"
(style-anchored prototype screening, domain fingerprint out-of-coverage
detection, and label-free thresholds with coverage-guided few-shot
recovery).

Environment used for the experiments: `/root/gyn` on a single RTX 3090
(torch 2.12.1+cu130, scikit-learn, OpenCV, cellpose).

## Layout
- `prep/` dataset raw -> manifest.jsonl (`dataset, prep, lab, src, path, cls4, gran`)
- `core/` dataset, model (CellNet + PrototypeBank), styleops (stats, partial whitening, canonicalization, W2 DSI)
- `exp/` train_cell.py (ERM/CORAL/DANN/our), sweeps, bag training, fingerprint/coverage analysis, audits, figure-source collection
- `utils/` metrics, stainnorm, config

## Data
All analysed datasets are public:
Herlev Pap-smear, SIPaKMeD, CCCID (Zenodo v2.0), Mendeley-LBC, and BMT
(ThinPrep; Synapse syn55262661, registration-gated - see
`exp/bmt_download.py` for the token setup).

## Reproduce
```bash
python3 prep/extract_sipakmed.py ../data ../manifests/sipakmed.jsonl
python3 prep/extract_herlev.py ../data ../manifests/herlev.jsonl
python3 exp/train_cell.py --manifests ../manifests/*.jsonl \
  --train_domains sipakmed herlev --eval_domains cervix93 \
  --method our --lam 0.5 --out ../runs/our_lam05_seed0
```

Scripts default to the study's run layout (`data/`, `manifests/`,
`runs/` next to the code directory); adjust paths as needed.

## License
Released for non-commercial academic use.
