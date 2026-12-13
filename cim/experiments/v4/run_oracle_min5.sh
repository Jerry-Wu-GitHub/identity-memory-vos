#!/bin/bash
set -u
LOCK=/tmp/v4/oracle_min5.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "LOCKED"
  exit 0
fi
cd /mnt/workspace/cv_group/cim/core || exit 1
export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup /tmp/venv-cim/bin/python /tmp/oracle_reinit.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377_m2/JPEGImages \
  --ann_dir /tmp/formal377_m2/Annotations \
  --out_dir /tmp/v4/oracle_s2dev_min5 \
  --videos /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --dtype fp16 --min_absent 5 \
  > /tmp/v4/oracle_s2dev_min5.log 2>&1 &
echo $! > /tmp/v4/oracle_s2dev_min5.pid
echo STARTED:$(cat /tmp/v4/oracle_s2dev_min5.pid)
