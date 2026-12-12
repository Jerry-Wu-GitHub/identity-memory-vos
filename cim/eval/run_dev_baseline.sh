#!/usr/bin/env bash
# Run one inference+eval+aggregate cycle for a tag on a frozen split.
# Usage: eval/run_dev_baseline.sh <tag> <videos.json> [extra run_inference.py args...]
# Env: DATA_ROOT, META, WORKERS, PRED_ROOT, ANN_ROOT. Do not pass --pred-root in extra args.
set -euo pipefail

ROOT=/mnt/workspace/cv_group/cim
PY=/tmp/venv-cim/bin/python
TAG=${1:?usage: run_dev_baseline.sh <tag> <videos.json> [extra...]}
VIDEOS=${2:?usage: run_dev_baseline.sh <tag> <videos.json> [extra...]}
DATA_ROOT=${DATA_ROOT:-/tmp/mose_work/MOSEv2_train}
META=${META:-/mnt/workspace/datasets/MOSEv2/meta_train.json}
ANN_ROOT=${ANN_ROOT:-}
WORKERS=${WORKERS:-6}
PRED=${PRED_ROOT:-$ROOT/results/preds/$TAG}
OUT=$ROOT/results/$TAG

mkdir -p "$OUT" "$PRED"
echo "== [1/3] inference: tag=$TAG videos=$VIDEOS data=$DATA_ROOT"
$PY "$ROOT/tools/run_inference.py" \
  --tag "$TAG" --videos "$VIDEOS" --data-root "$DATA_ROOT" --meta "$META" \
  --pred-root "$PRED" --dtype fp16 ${ANN_ROOT:+--ann-root "$ANN_ROOT"} "${@:3}"

echo "== [2/3] per-video metrics"
$PY "$ROOT/eval/run_eval.py" \
  --tag "$TAG" --videos "$VIDEOS" --pred-root "$PRED" --data-root "$DATA_ROOT" \
  --meta "$META" --out "$OUT" --workers "$WORKERS" --id-switch ${ANN_ROOT:+--ann-root "$ANN_ROOT"}

echo "== [3/3] aggregate"
$PY "$ROOT/eval/aggregate.py" --results "$OUT" --splits-dir "$ROOT/data/splits"

echo "== done: $OUT"
