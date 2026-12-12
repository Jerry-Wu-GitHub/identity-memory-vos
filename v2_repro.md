# TrustGate v2 复现与资产说明

> 2026-12-12；单人在 m1/m2/m3（3 × L20 48G）上完成。
> 代码根：`cim`；venv：`/tmp/venv-cim`（重启后按原 requirements 重建）。

## 1. 资产与哈希

| 资产 | 路径 | SHA256 |
|---|---|---|
| IVer-D（门控默认分） | `cim/results/v2/iver_d/iver.pt` | `cb1b318da38e9141080d4732a2fec3feb51679e07e1a3cd2a06a31f3300c3307` |
| IVer v1b（消融/对照） | `cim/results/v2/iver_v1b/iver.pt` | `dd6c8f9565c8982d99d44437f9c8a0676edb4fcddfb78d4bbb087b5aa87f68c8` |
| TrustGate 检测器 | `cim/results/v2/gate_final/detector.json` | `a0deeeebf87577c714953f96fe2569cb622e268b3802e6cb33e8abeee4491ed8` |
| 训练池清单 | `cim/data/splits/train_pool_628.json` | `223f8d63164a1573f708bb54c655ccf481478859b4e2b12afd96ed42d4282793` |
| verifier 划分 | `cim/data/splits/train_pool_split.json` | `3dac967c3d2087a79fbd51a3b0679e2df926711bb0106e2d4608dc1c8fa7fd8f` |
| 训练池 manifest | `cim/data/splits/train_pool_manifest.json` | `4bed83838128a8d5c9aaeef3e920f93a3d3007b064f3182c8870c7183f59de35` |

- 训练池：628 视频 / 59,067 帧 / 954 目标；排除 655 个评测视频；pool_m1 335 / pool_m2 293，互不重叠。
- collect 缓存：`cim/data/iver_cache/*.npz`（628，因体积未随仓库分发，可按 3.1 重建）、`cim/data/iver_neg/*.npz`（628，已随仓库）；描述子协议见 `decision_log_v2.md` D003。

## 2. 环境与模型

- 三机：NVIDIA L20 48GB，8 核，62GB；Python 3.12，torch 2.10.0+cu128，CUDA 12.8。
- venv：`/tmp/venv-cim`（`--system-site-packages`）+ `pip install -e /tmp/sam2_rcms_cim` + `scikit-image iopath psutil`；m1 的 `sam2` 指向 `/tmp/sam2_rcms_dev`，m2/m3 指向 `/tmp/sam2_rcms_cim`。
- 基线：零样本 SAM2.1-L（`models/sam2/sam2.1_hiera_large.pt`，FP16）；valid：官方 Large MSS-LVT16 + RCMS/MQF（`12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt`）。
- 评测：官方 `eval/official/metricsv2.py`；首末帧不计；train 定量只用零样本。

## 3. 复现命令

### 3.1 训练池与 collect（已完成，缓存已持久化）

```bash
# 提取（分卷）：从 cim/ 运行
cd cim
python tools/extract_subset.py --parts <train.tar.gz.aa..ac> --splits data/splits/pool_m1.json \
  --out-root /tmp/mose_train_pool --kinds frames annotations
# 基线轨迹 + 描述子 + 候选（每个视频一个 npz）：从 cim/core 运行
cd core
python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml --ckpt <L-ckpt> \
  --video_dir /tmp/mose_train_pool/JPEGImages --ann_dir /tmp/mose_train_pool/Annotations \
  --out_dir /tmp/collect_out --video_list ../data/splits/pool_m1.json --dtype fp16 \
  --cim 1 --redetect 1 --collect 1 --collect_candidates 1 --collect_no_switch 1 \
  --collect_stride 2 --collect_dir /tmp/iver_cache_m1 --save_masks 0
# 首帧负原型（CIM grid hard-negative）：从 cim/core 运行
python iver/collect_negs.py --ckpt <L-ckpt> --video-dir ... --ann-dir ... \
  --videos ../data/splits/pool_m1.json --out-dir /tmp/iver_neg_m1
```

### 3.2 IVer 与 TrustGate

```bash
# 以下命令从 cim/core 运行
cd cim/core
# IVer-D（仅默认样本，供门控）
python iver/train_iver.py --cache-dir ../data/iver_cache --neg-dir ../data/iver_neg \
  --split-json ../data/splits/train_pool_split.json --manifest ../data/splits/train_pool_manifest.json \
  --out ../results/v2/iver_d --epochs 50 --hidden 256 --only-default
# 视频级失败检测器（label<20，简单 8 维 logistic，全 pool 拟合）
python iver/train_detector.py --stats ../results/v2/gate_v0/pool_stats.jsonl \
  --out ../results/v2/gate_final --fit-all --label-jf 20 --feature-set simple
```

### 3.3 门控推理（任意集合）

```bash
cd cim/core
bash iver/run_gated.sh <SET> <cfg> <ckpt> <data_root> <videos.json> <out_dir> \
  ../results/v2/iver_d/iver.pt ../results/v2/gate_final/detector.json 0.55
# 规则：p>=0.55 或 (p>=0.50 且 empty_rate>0.5)；命中视频用 CIM v1 覆盖
```

### 3.4 结果核对

- dev60/S1 dev：`/tmp/v2/{dev60,s1dev}/eval_*`；
- formal S1/S2 test：`lan/dev60_results/formal/`；
- test60b/rand200：`lan/dev60_results/{test60b,rand200}/`；
- 合并：`cim/results/v2/merged/merged_655.json` + `merged_655_rows.jsonl`；
- 定性：`cim/viz/v2_demo/gallery.html`（离线单文件）。

## 4. 复现注意事项

1. **不要**把 valid/评测视频加入训练池；pool/评测哈希不相交。
2. test 只评一次；检测器阈值只在 dev（dev60 + S1 dev）上固定。
3. 终端输出是屏幕 diff 编码：命令结果请写文件后用 2001 文件 API 读取；长任务用 `nohup` + `EXIT` 标记。
4. `/tmp` 重启会丢；缓存/权重/结果必须落在 `/mnt/workspace`。`/mnt/workspace` 三机独立，机间通过 2001 文件管理器同步。
5. valid 提交：baseline 54.35（1102402）为本账号最佳/Force_Best 保险；TrustGate 54.07（1102394）；fii86rku 2440 帧 OOM，使用官方参考 baseline mask。

## 5. 交付包

- `lan/trustgate_v2_20261212.tar.gz`（36.9MB），SHA256 `06d2058698c64abcdeace562e2f5db9906e5889027613cfba93ec558035dda81`。
- 内容：`cim/core`（含 `iver/`）、`cim/eval`、`cim/tools`、`cim/data/splits`、`cim/docs`、`cim/results/v2`、`cim/viz/v2_demo`。
- valid 提交包与记录：`submission_log_v2.md`；定性 gallery：`cim/viz/v2_demo/gallery.html`。
