#!/bin/bash
set -u
LOCK=/tmp/v4/collect_ms_full.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo LOCKED
  exit 0
fi
cd /mnt/workspace/cv_group/cim/core || exit 1
export TQDM_DISABLE=1
mkdir -p /tmp/v4/collect_ms_s2dev_m1 /tmp/v4/collect_out_ms_s2dev_m1
nohup /tmp/venv-cim/bin/python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377/train/JPEGImages \
  --ann_dir /tmp/formal377/train/Annotations \
  --out_dir /tmp/v4/collect_out_ms_s2dev_m1 \
  --video_list /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 --cim_multiscale_candidate 1 \
  --collect 1 --collect_candidates 1 --collect_no_switch 1 \
  --collect_stride 1 --collect_dir /tmp/v4/collect_ms_s2dev_m1 --save_masks 0 \
  > /tmp/v4/collect_ms_s2dev_m1.log 2>&1 &
echo $! > /tmp/v4/collect_ms_s2dev_m1.pid
echo STARTED:$(cat /tmp/v4/collect_ms_s2dev_m1.pid)
