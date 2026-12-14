# 第5轮方法冻结（TRACE / GridVer / DINO）

> 2026-12-13。对应报告 `round5_research_report.md`、实验记录 `round5_experiment_log.md`、决策 `decision_log_v5.md`、复现 `v5_repro.md`。
> **状态：诊断性方法冻结，不用于 valid 提交。** 最好可部署 top-1 30.4%（D8），未过 G2；valid 保留 control 54.40。

## 1. 组成

| 模块 | 说明 | 资产/开关 |
|---|---|---|
| 基线 | 零样本 SAM2.1-L（train）/ 官方 Large MSS-LVT16 + RCMS（valid 观察） | 外部权重 |
| 候选生成 | image-grid dense point grid（stride 24/32，radius 200）；可选 ROI crop grid（400→1024，stride 64）；模板 NCC 候选（CCOEFF 0.6 + 梯度 0.4） | `d6_dino_rerank.py`、`d2_*` |
| GridVer | IVer 输入（1056-d descriptor + block cos + geom + 扩展 pred/面积/距离）在 628 pool image-grid 上重训 | `gridver_v2.pt` |
| DINOv2 | ViT-S/14 CLS cosine；目标模板 = 首帧 GT / last-seen GT crop；候选 crop bbox+20%，背景置前景均值 | torch.hub 缓存 |
| DINO 融合 | 手工 `0.3*p_gridver + 1.0*dino_max`（D8 最好）；或 pool LogisticRegression | `dino_fusion_pool*.json` |
| 时序/影子 | D4 1-step raw IoU、D5 W=3 颜色链、D7 DINO 链；均负 | `d4/d5/d7_*.py` |
| 事件级归因 | 340 GT 重现事件；trigger ±2 / any-correct / default-failure | `d1_events_json.py` |

## 2. 冻结参数（诊断）

- 候选：image-grid stride 24 或 32、radius 200；ROI crop 1024、stride 64；模板尺度 {0.5,0.75,1.0,1.33,1.77,2.0}。
- GridVer：`cim/results/v5/gridver_v2.pt`；输入维 1083（IVer 1078 + pred/面积/log 面积/距离）。
- DINO：`dinov2_vits14`，224 输入，ImageNet 归一化；模板最大 cosine。
- 融合：D8 手工 `0.3*p + 1.0*dino`；D9 pool logistic（features [p,dino] 或加 area/pred/dist/bbox；未迁移）。
- 影子：D4 1-step；D5/D7 W=3，IoU≥0.25 链；均未达到安全 commit。

## 3. 冻结结果

| 变体 | hard5 23 事件 | 说明 |
|---|---:|---|
| GridVer p_t | top-1 5/23（21.7%） | 单帧 GridVer |
| DINO 融合（stride24） | **top-1 7/23（30.4%）**、top-5 8/23 | 当前最好可部署 |
| DINO 融合（最佳候选集 ROI） | top-1 6/23（26.1%）、top-5 8/23；ceiling 16/23 | 候选更多反而稀释 |
| D7 DINO W=3 链 | 2–3/23（8.7–13%） | 链平均伤害 |
| D9 pool 学习式 reranker | hard5 AUC 0.934/0.892；top-1 5–6/23 | 高 AUC ≠ 安全 top-1 |

- **不进入 test/valid**：未达 G2（top-1 ≥40%、commit precision ≥0.7）。
- 最佳官方 valid 仍为 **control 54.40（1104053）**；baseline 54.35（1102402）第二保险。

## 4. 版本纪律

- 本文件冻结第5轮“候选生成 + GridVer + DINO 融合 + 时序/影子诊断”变体；任何阈值/特征改动必须新建 v2 并在 S2 dev/5 困难 videos 上重评。
- 该变体为诊断性负结果，不得用于 valid 提交；valid 保留 control 54.40。
