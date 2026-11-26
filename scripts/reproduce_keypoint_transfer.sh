#!/usr/bin/env bash
# Every keypoint-transfer cell of the paper's main table (base method and +Ours in one pass per cell).
# usage: bash scripts/reproduce_keypoint_transfer.sh [paths.yaml] [results_dir]
set -euo pipefail
PATHS=${1:-configs/paths.yaml}; OUT=${2:-results}
run() { python -m dejavu_eval.run --method configs/methods/$1.yaml --benchmark $2 --paths "$PATHS" --out "$OUT/$1__$2"; }
for m in tlr cleandift; do
  for b in spair71k spair-u pfpascal ap10k-cross-family; do run $m $b; done
done
for m in diysc_dino diysc_sddino; do
  for b in spair71k spair-u ap10k-cross-family; do run $m $b; done
done
python -m dejavu_eval.compare "$OUT"
