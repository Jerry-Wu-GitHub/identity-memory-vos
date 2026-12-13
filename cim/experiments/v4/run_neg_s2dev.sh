#!/bin/bash
set -u
export TQDM_DISABLE=1
cd /mnt/workspace/cv_group/cim/core || exit 1
mkdir -p /tmp/v4/iver_neg_s2dev
/tmp/venv-cim/bin/python iver/collect_negs.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video-dir /tmp/formal377/train/JPEGImages \
  --ann-dir /tmp/formal377/train/Annotations \
  --videos /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --out-dir /tmp/v4/iver_neg_s2dev
echo NEG_DONE
