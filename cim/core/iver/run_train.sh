#!/bin/bash
# Train IVer on a merged collect cache (with CIM negative-bank features).
# usage: run_train.sh [CACHE_DIR] [NEG_DIR] [OUT_DIR] [EPOCHS] [HIDDEN]
set -e
CACHE=${1:-/mnt/workspace/cv_group/cim/data/iver_cache}
NEG=${2:-/mnt/workspace/cv_group/cim/data/iver_neg}
OUT=${3:-/mnt/workspace/cv_group/cim/results/v2/iver_v1}
EPOCHS=${4:-50}
HIDDEN=${5:-256}
cd /mnt/workspace/cv_group/cim/core
/tmp/venv-cim/bin/python iver/train_iver.py \
  --cache-dir "$CACHE" --neg-dir "$NEG" \
  --split-json /mnt/workspace/cv_group/cim/data/splits/train_pool_split.json \
  --manifest /mnt/workspace/cv_group/cim/data/splits/train_pool_manifest.json \
  --out "$OUT" --epochs "$EPOCHS" --hidden "$HIDDEN"
echo "TRAIN_DONE $OUT"
