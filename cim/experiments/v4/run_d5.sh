#!/bin/bash
set -u
export TQDM_DISABLE=1
cd /mnt/workspace/cv_group/cim/core || exit 1
mkdir -p /tmp/v4/d5_valid15_stats
/tmp/venv-cim/bin/python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml \
  --ckpt /mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt \
  --video_dir /tmp/hw15/homework/JPEGImages \
  --ann_dir /tmp/hw15/homework/Annotations \
  --out_dir /tmp/v4/d5_valid15_stats \
  --video_list /tmp/valid15.json --dtype fp16 \
  --cim 0 --vcim 1 --vcim_stats_only 1 \
  --vcim_ckpt /mnt/workspace/cv_group/cim/results/v3/iver_official/iver.pt \
  --save_masks 0
echo D5_DONE
