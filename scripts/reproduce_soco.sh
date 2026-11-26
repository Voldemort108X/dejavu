#!/usr/bin/env bash
# SOCO table: run from the root of an OmniProbe checkout, inside its environment, with SOCO_ROOT set.
# Backbones, splits and settings come from configs/soco.yaml.
# usage: bash /path/to/dejavu/scripts/reproduce_soco.sh [results_dir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:-results/soco}; PY=${PYTHON:-.venv/bin/python}
read -r SPLITS BACKBONES < <($PY -c "import yaml, sys; c = yaml.safe_load(open(sys.argv[1]))
print(','.join(c['splits']), ','.join(c['backbones']))" "$HERE/configs/soco.yaml")
for split in ${SPLITS//,/ }; do
  for bb in ${BACKBONES//,/ }; do
    $PY "$HERE/integrations/soco/soco_eval.py" --backbone "$bb" --split "$split" --out "$OUT"
  done
done
