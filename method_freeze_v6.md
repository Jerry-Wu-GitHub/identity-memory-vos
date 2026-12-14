# 第6轮方法冻结（VERITAS：候选生成 scale + no-GT 身份验证）

> 2026-12-14。对应报告 `round6_research_report.md`、实验记录 `round6_experiment_log.md`、决策 `decision_log_v6.md`、复现 `v6_repro.md`。
> **状态：诊断性方法冻结，不用于 valid 提交。** G2 未通过；valid 保留 control **54.40（1104053）**。

## 1. 组成

| 模块 | 说明 | 资产/开关 |
|---|---|---|
| 事件 | S2 dev 340 个 GT 重现事件 / 98 视频 | `cim/results/v6/events/s2dev_events.json` |
| 候选生成 | 模板 NCC（CCOEFF 0.6+梯度 0.4，6 尺度，top-3 峰）+ 全帧 dense grid（stride 24，radius 200）+ ROI crop grid（400→1024，stride 64） | `cim/experiments/v6/build_candidate_bank_v6.py` |
| batch 推理 | `_prep_prompts` + `_predict`，B=64；单事件 25–32s | 同上 |
| GT-dedup | 保留所有正确候选 + pred/color 高分；**仅诊断** | `--dedup-no-gt` 关闭 |
| no-GT dedup | 只按 pred_iou/color/随机保留；`--max-keep 1200` | `--dedup-no-gt --max-keep 1200` |
| 事件级 verifier | 相对特征（rank/z/margin/source/候选数/缺席）+ HGB；OOF GroupKFold by video | `/tmp/v6/train_verifier_v6c.py`、`train_verifier_v7.py`、`verifier_transfer.py` |
| DINO patch pilot | DINOv2 ViT-S/14 CLS + masked patch + 4×4 grid + 背景 ring 负原型 | `/tmp/v6/dino_patch_pilot.py` |
| 统计 | ceiling、default-failure、缺席/面积分层、commit precision | `/tmp/v6/ceiling_stats.py` |

## 2. 冻结参数（诊断）

- 候选：grid stride 24 / radius 200；ROI crop 1024 / stride 64；模板尺度 {0.5,0.75,1.0,1.33,1.77,2.0}。
- no-GT：`--dedup-no-gt --max-keep 1200`；hard5 完整池约 1,275/事件。
- verifier：HGB max_iter 150–250、lr 0.05、leaf 31、L2 1.0；正例 sample weight 6；GroupKFold by video。
- DINO：`dinov2_vits14`，224；crop bbox+20%，背景置前景均值；16×16 patch → masked avg / 4×4 grid。

## 3. 冻结结果

| 实验 | 结果 | 说明 |
|---|---|---|
| GT-dedup 211 事件 ceiling | 67.3%（142/211） | 诊断上限；default-failure 53.1% |
| GT-dedup ≥30 帧缺席 | 27.3% | 候选生成短板 |
| GT-dedup <0.5% 面积 | 62.0% | 极小目标短板 |
| no-GT hard5 1,200 ceiling | 65.2%（15/23） | 可部署候选口径 |
| GT-dedup verifier 211 OOF top-1 | 64.5% | **泄漏，不可部署** |
| GT-dedup → no-GT hard5 top-1 | 4.3%（1/23） | 分布崩溃 |
| no-GT 53 事件 OOF top-1 | 22.6%（ceiling 64.2%） | metadata-only |
| no-GT 53 → hard5 迁移 top-1 | 8.7%（2/23） | commit precision 0.13–0.22 |
| DINO patch 最好 top-1 | 26.1%（6/23） | 未超过第5轮 D8 30.4% |

- **G2 未通过**：top-1 未达 0.6×ceiling，commit precision 未达 0.7，hard5 top-1 未达 9/23。
- **不进入 test/valid**：不集成 SAM2 推理器、不运行 S2 dev 视频级、不提交 valid。
- 最佳官方 valid 仍为 **control 54.40（1104053）**；baseline 54.35（1102402）第二保险。

## 4. 版本纪律

- 本文件冻结第6轮“batched 候选生成 + GT-dedup/no-GT 对照 + 事件级 metadata verifier + DINO patch pilot”变体。
- 后续任何阈值/特征/候选源改动必须新建 v7，并在 no-GT 候选上重评；**禁止**再用 GT-dedup 候选报告可部署分数。
- 该变体为诊断性负结果，不得用于 valid 提交；valid 保留 control 54.40。
