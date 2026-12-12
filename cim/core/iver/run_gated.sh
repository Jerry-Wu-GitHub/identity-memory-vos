#!/bin/bash
# TrustGate evaluation pipeline for one set.
# usage: run_gated.sh SET CFG CKPT DATA_ROOT VIDEOS_JSON OUT_ROOT VERIFIER_CKPT DETECTOR THRESHOLD
#   SET: tag (e.g. s1_test, valid433)
#   CFG/ CKPT: baseline segmentation model config and weights
#   DATA_ROOT: directory containing JPEGImages/ and Annotations/
#   VIDEOS_JSON: list of video ids
#   OUT_ROOT: output directory (pred_<SET>, stats, flagged, eval)
#   VERIFIER_CKPT: IVer-D checkpoint
#   DETECTOR: gate_final/detector.json
#   THRESHOLD: e.g. 0.5
set -e
SET=$1; CFG=$2; CKPT=$3; DATA_ROOT=$4; VIDEOS=$5; OUT=$6; VCKPT=$7; DET=$8; TH=$9
ROOT=/mnt/workspace/cv_group/cim
CORE=$ROOT/core
mkdir -p "$OUT"
PRED="$OUT/pred_$SET"
# 1) baseline + verifier stats (masks kept)
cd "$CORE"
/tmp/venv-cim/bin/python run_batch.py \
  --cfg "$CFG" --ckpt "$CKPT" \
  --video_dir "$DATA_ROOT/JPEGImages" --ann_dir "$DATA_ROOT/Annotations" \
  --out_dir "$PRED" --video_list "$VIDEOS" --dtype fp16 \
  --cim 0 --vcim 1 --vcim_stats_only 1 --vcim_ckpt "$VCKPT" --save_masks 1 \
  > "$OUT/run_${SET}_stats.log" 2>&1
echo "[$SET] baseline+stats done"
# 2) stats -> gate
/tmp/venv-cim/bin/python iver/log_stats.py \
  --logs-dir "$PRED/_vcim_logs" --videos "$VIDEOS" \
  --out "$OUT/stats_$SET.jsonl" > "$OUT/log_stats_$SET.log" 2>&1
/tmp/venv-cim/bin/python iver/gate_pick.py \
  --stats "$OUT/stats_$SET.jsonl" --detector "$DET" --threshold "$TH" \
  --empty-override 1 --empty-threshold 0.50 --empty-rate 0.50 \
  --out "$OUT/flagged_$SET.json" --scores-out "$OUT/gate_scores_$SET.jsonl" \
  > "$OUT/gate_$SET.log" 2>&1
cat "$OUT/gate_$SET.log"
# 3) CIM only on flagged videos (overwrite masks)
NFLAG=$(python3 -c "import json;print(len(json.load(open('$OUT/flagged_$SET.json'))))")
if [ "$NFLAG" -gt 0 ]; then
  cd "$CORE"
  /tmp/venv-cim/bin/python run_batch.py \
    --cfg "$CFG" --ckpt "$CKPT" \
    --video_dir "$DATA_ROOT/JPEGImages" --ann_dir "$DATA_ROOT/Annotations" \
    --out_dir "$PRED" --video_list "$OUT/flagged_$SET.json" --dtype fp16 \
    --cim 1 --redetect 1 --readout 0 --save_masks 1 \
    > "$OUT/run_${SET}_cim.log" 2>&1
  echo "[$SET] CIM on $NFLAG flagged videos done"
else
  echo "[$SET] no videos flagged; baseline kept"
fi
echo "[$SET] GATED_PIPELINE_DONE"
