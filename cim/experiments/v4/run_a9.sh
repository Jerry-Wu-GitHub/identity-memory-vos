#!/bin/bash
set -u
LOCK=/tmp/v4/a9.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo LOCKED; exit 0; fi
cd /mnt/workspace/cv_group/cim/core || exit 1
export TQDM_DISABLE=1
mkdir -p /tmp/v4/a9_s2dev
nohup /tmp/venv-cim/bin/python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377_m2/JPEGImages \
  --ann_dir /tmp/formal377_m2/Annotations \
  --out_dir /tmp/v4/a9_s2dev --video_list /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --dtype fp16 --cim 1 --redetect 1 --readout 0 \
  --vcim 1 --vcim_veto 0 --vcim_tau_hi 0.5 --vcim_delta 0.15 \
  --vcim_stride 5 --vcim_max_trigger 200 --vcim_anchor_add 1.1 \
  --verimem_global 1 --verimem_use_anchors 1 --verimem_global_stride 1 \
  --verimem_repair 1 --verimem_write_absent 1 \
  --vcim_ckpt /mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt \
  --save_masks 1 > /tmp/v4/a9_s2dev.log 2>&1 &
echo $! > /tmp/v4/a9_s2dev.pid
echo STARTED:$(cat /tmp/v4/a9_s2dev.pid)
