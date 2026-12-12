# collect 描述子缓存（未随仓库分发）

`iver_cache/*.npz` 是 628 个 pool 视频的逐帧描述子缓存（约 206MB），由 `cim/core/run_batch.py --collect 1` 生成，属于可重建的中间数据，未放入仓库。

重建命令（从 `cim/core`）：

```bash
python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt <sam2.1_hiera_large.pt> \
  --video_dir <train JPEGImages> --ann_dir <train Annotations> \
  --out_dir /tmp/collect_out --video_list ../data/splits/pool_m1.json \
  --dtype fp16 --cim 1 --redetect 1 \
  --collect 1 --collect_candidates 1 --collect_no_switch 1 \
  --collect_stride 2 --collect_dir /tmp/iver_cache_m1 --save_masks 0
```

`data/iver_neg`（首帧负原型，4MB）已随仓库分发；如需重新生成，使用 `iver/collect_negs.py`。
