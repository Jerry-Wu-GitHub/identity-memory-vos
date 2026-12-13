#!/bin/bash
set -u
LOCK=/tmp/v4/ms_sel_full.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo LOCKED
  exit 0
fi
cd /mnt/workspace/cv_group/cim/core || exit 1
export TQDM_DISABLE=1
mkdir -p /tmp/v4/ms_sel_full_s2dev
nohup /tmp/venv-cim/bin/python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377_m2/JPEGImages \
  --ann_dir /tmp/formal377_m2/Annotations \
  --out_dir /tmp/v4/ms_sel_full_s2dev \
  --video_list /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 \
  --vcim 1 --vcim_veto 1 --vcim_veto_tau 1.1 --vcim_accept_tau 0.0 \
  --cim_raw_candidates 1 --cim_multiscale_candidate 1 \
  --cim_selector_json /mnt/workspace/cv_group/cim/results/v4/candidate_selector/selector.json \
  --cim_selector_tau 0.8 --cim_confirm_w 3 --cim_confirm_gap 4 \
  --vcim_ckpt /mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt \
  --save_masks 1 > /tmp/v4/ms_sel_full_s2dev.log 2>&1 &
echo $! > /tmp/v4/ms_sel_full_s2dev.pid
echo STARTED:$(cat /tmp/v4/ms_sel_full_s2dev.pid)
