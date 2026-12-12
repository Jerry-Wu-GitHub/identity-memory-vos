#!/bin/bash
# v2_eval.sh TAG DATA_ROOT VIDEOS_JSON OUT_ROOT MODE [extra run_batch args...]
# MODE: b0 | cim | vcim
set -e
TAG=$1; DR=$2; VJ=$3; OUT=$4; MODE=$5; shift 5
ROOT=/mnt/workspace/cv_group/cim
CORE=$ROOT/core
mkdir -p "$OUT"
EXTRA="--cim 0"
if [ "$MODE" = "cim" ]; then EXTRA="--cim 1 --redetect 1 --readout 0"; fi
if [ "$MODE" = "vcim" ]; then EXTRA="--cim 1 --vcim 1"; fi
cd "$CORE"
/tmp/venv-cim/bin/python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir "$DR/JPEGImages" --ann_dir "$DR/Annotations" \
  --out_dir "$OUT/pred_$TAG" --video_list "$VJ" --dtype fp16 \
  $EXTRA "$@" > "$OUT/run_$TAG.log" 2>&1
cd "$ROOT"
/tmp/venv-cim/bin/python eval/run_eval.py --tag "$TAG" --videos "$VJ" \
  --pred-root "$OUT/pred_$TAG" --data-root "$DR" \
  --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
  --out "$OUT/eval_$TAG" --workers 4 --id-switch > "$OUT/eval_$TAG.log" 2>&1
/tmp/venv-cim/bin/python - <<EOF
import json
p = "$OUT/eval_$TAG/video_metrics.jsonl"
rows = [json.loads(l) for l in open(p)]
valid = [r for r in rows if r.get("objects")]
jf = sum(sum(o["J&F_new"] for o in r["objects"]) / len(r["objects"]) for r in valid) / max(len(valid), 1)
print("TAG", "$TAG", "VIDEO_JF", round(jf * 100, 4), "N", len(valid))
EOF
