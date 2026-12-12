#!/usr/bin/env bash
# After train.tar.gz.{aa,ab,ac} are downloaded, extract the frozen dev+test
# subsets (no full extraction) and verify completeness.
# Usage: tools/prepare_subsets.sh [out_root]
set -euo pipefail

ROOT=/mnt/workspace/cv_group/cim
PY=/tmp/venv-cim/bin/python
PARTS_DIR=/mnt/workspace/datasets/MOSEv2/parts
META=/mnt/workspace/datasets/MOSEv2/meta_train.json
OUT=${1:-/tmp/mose_work/MOSEv2_train}
S=$ROOT/data/splits

mkdir -p "$OUT"

echo "== extract dev+test subsets to $OUT"
$PY "$ROOT/tools/extract_subset.py" \
  --parts "$PARTS_DIR/train.tar.gz.aa" "$PARTS_DIR/train.tar.gz.ab" "$PARTS_DIR/train.tar.gz.ac" \
  --splits "$S/s1_dev.json" "$S/s2_dev.json" "$S/s1_test.json" "$S/s2_test.json" \
  --out-root "$OUT" \
  --log-every 5000

echo "== verify completeness"
$PY "$ROOT/eval/check_extracted.py" \
  --data-root "$OUT" --meta "$META" \
  --videos "$S/s1_dev.json" "$S/s2_dev.json" "$S/s1_test.json" "$S/s2_test.json" \
  --out "$OUT/check_extracted.json"

echo "== done: $OUT"
