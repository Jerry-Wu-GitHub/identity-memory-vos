# TrustGate（CIM v2）方法冻结 v1

> 2026-12-12。对应报告 `trustgate_cim_v2_report.md`；决策日志 `decision_log_v2.md` D008–D010。

## 1. 组成

| 模块 | 说明 | 资产 |
|---|---|---|
| 基线（train 定量） | 零样本 SAM2.1-Large，FP16，1024，首帧 GT | 外部权重 `sam2.1_hiera_large.pt` |
| 基线（valid 提交） | 官方 Large MSS-LVT16 + RCMS/MQF | 外部权重/配置 |
| CIM v1 | 负原型 + 局部重检测（gate2） | `cim/core/sam2_rcms_cim` |
| IVer-D | 仅默认样本训练的 8 维简单特征身份校验器 | `cim/results/v2/iver_d/iver.pt` |
| TrustGate 检测器 | 8 维 logistic，label=基线 J&F<20 | `cim/results/v2/gate_final/detector.json` |

## 2. 固定参数

- IVer-D：`--only-default`，hidden 256，50 epochs，temperature 1.72；输入描述子 1056 + 9 sims + 10 geom + 3 neg = 1078。
- 检测器：`n_objects, p_mean, p_min, frac_p_lt_010, empty_rate, tiny_rate, obj_score_mean, neg_max_mean`；全部 pool 拟合。
- 门控规则：`p ≥ 0.55`，或（`p ≥ 0.50` 且 `empty_rate > 0.5`）；命中视频才运行 CIM v1。
- CIM v1：gate2 默认参数（`--cim 1 --redetect 1 --readout 0`）。

## 3. 复现命令

```bash
cd cim/core
# IVer-D
python iver/train_iver.py --cache-dir ../data/iver_cache --neg-dir ../data/iver_neg \
  --split-json ../data/splits/train_pool_split.json --manifest ../data/splits/train_pool_manifest.json \
  --out ../results/v2/iver_d --epochs 50 --hidden 256 --only-default
# 检测器
python iver/train_detector.py --stats ../results/v2/gate_v0/pool_stats.jsonl \
  --out ../results/v2/gate_final --fit-all --label-jf 20 --feature-set simple
# 门控推理（任意集合）
bash iver/run_gated.sh <SET> <cfg> <ckpt> <data_root> <videos.json> <out_dir> \
  ../results/v2/iver_d/iver.pt ../results/v2/gate_final/detector.json 0.55
```

## 4. 关键结果（冻结）

- dev60 58.709（B0 +0.279，CIM +0.003）；S1 dev 51.011（CIM +0.775）；S1 test 54.534（CIM +0.406）。
- 唯一 655：67.318 vs B0 67.261（+0.057）、CIM 67.156（+0.162）。
- valid 433：baseline 54.35（1102402，最佳）/ TrustGate 54.07（1102394）；保留 baseline 为最佳。

## 5. 版本纪律

- 本文件对应 trustgate_v1；任何阈值/特征/规则改动必须新建 v2 并在 dev60 + S1 dev 上重新评估；test 只评一次。
