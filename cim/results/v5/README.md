# 第5轮结果（TRACE / GridVer）

> 详细报告：`round5_research_report.md`；实验记录：`round5_experiment_log.md`；决策：`decision_log_v5.md`。
> 大体积中间数据（候选 npz、逐帧 mask、628 pool image-grid）不随仓库分发；本目录只保留可复核的聚合 JSON。

| 文件 | 内容 |
|---|---|
| `diag/event_ceiling_ms_340.json` | 340 个 GT 重现事件的事件级候选天花板（多尺度候选；trigger/any-correct 精确帧与 ±2） |
| `diag/d3_bank_hard.json` | 5 个困难视频 / 23 事件的候选 bank（grid + ROI + template + default_refine；含 GT IoU、颜色/pred IoU/NCC 等） |
| `diag/d3_bank_iver_0zp_both.json` | 0zp43ehc / 12 事件的候选 bank + IVer 分数（last-seen / first-frame anchor） |
| `diag/d3_bank_shape_0zp.json` | 0zp43ehc 候选 bank + 形状模板 IoU |
| `diag/d4_temporal_hard5.json` | 5 个困难视频/23 事件的 1-step 时序验证（p_t / temporal 规则对比；负结果） |
| `diag/d5_shadow_hard5.json` | 5 个困难视频/23 事件的 W=3 外观条件化影子链（p_t / mean_p / 颜色变体；负结果） |
| `diag/d6_dino_hard5.json` | 5 个困难视频/23 事件的 DINOv2 外观重排序（p_t / dino / 融合权重扫描；小幅正信号） |
| `diag/d6_dino_hard5_s24.json` | 同上，密集候选 stride 24；最佳 `0.3p+dino` top-1 7/23（30.4%） |
| `diag/d7_dino_shadow_hard5.json` | W=3 DINO 影子链（p_t / dino_chain / dino_p_chain；负结果） |
| `diag/d6_dino_hard5_s24roi.json` | 最佳候选集（stride24 grid + ROI）+ DINO 融合；ceiling 16/23，top-1 6/23（负结果） |
| `diag/d6_dino_hard5_s24_feat.json` | D8/D9 的 hard5 逐候选特征（p/dino/area/pred/dist/bbox） |
| `diag/dino_fusion_pool.json` / `dino_fusion_pool_feat.json` | D9 学习式 DINO+GridVer reranker 权重（pool 训练；hard5 迁移负结果） |

## 远程/外部资产（不随仓库）

- `/tmp/v4/collect_ms_s2dev_m1/*.npz`：第4轮多尺度候选；
- `/mnt/workspace/cv_group/cim/results/v5/trace_probe/0zp43ehc.npz`：视频预测器特征 trace probe；
- `/mnt/workspace/cv_group/cim/results/v5/image_grid_m1/`、`image_grid_m2/`：628 pool image-grid 候选；
- `/mnt/workspace/cv_group/cim/results/v5/image_grid_hard5/`：5 个困难视频 image-grid 候选；
- `/mnt/workspace/cv_group/cim/results/v5/gridver_v2.pt`：GridVer 预训练权重（验证 top-1 26%、top-5 73%）；
- `/mnt/workspace/cv_group/cim/results/v5/pool_events*.json`：628 pool 重现事件。

## 结论

- 事件级候选天花板从 13.8% 提升到约 70%（5 个困难视频，best candidate generation）；
- 但选择/验证仍是硬瓶颈：单帧 cue top-1 ≤26%，GridVer val top-1 26%/top-5 73%，hard5 迁移 22%/30%；
- 第5轮不提交 valid，control 54.40 保持。
