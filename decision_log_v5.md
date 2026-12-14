# 决策日志 v5（第5轮：TRACE 收口轮）

> 规范：任何代码/阈值/划分变更追加一条；记录日期、决策、证据、影响范围。
> 关联：`verimem_plan_v5.md`（计划）、`round5_experiment_log.md`（实验记录）、`method_freeze_v5.md`（待建）、`v5_repro.md`（待建）。

## D001（2026-12-13）G0 环境与资产

- m1/m2/m3 三机 GPU 空闲；m1 清理旧 `/tmp` 后 9.5G 可用；m2 42G、m3 55G 可用。
- control 54.40（1104053）与 baseline 54.35（1102402）保底不变。
- 终端服务用 `bash -lc` 创建 terminal，长任务保留 Terminal ID；文件/结果通过 2001 端口读取。

## D002（2026-12-13）D1：事件级候选天花板

- 340 个 GT 重现事件上，多尺度候选 ±2 帧 any-correct 仅 **13.8%**（精确帧 5.3%）；全 trigger 口径 11.51% 与第4轮一致。
- trigger ±2 覆盖 90.6%，精确帧 27.6% → **候选生成是瓶颈，不是 trigger 稀释**。
- 结论：按计划走模板/ROI-AMG 候选生成 + 候选 selector + 影子验证路线；不再调 CIM 阈值。

## D003（2026-12-13）D2：模板 NCC 改用 CCOEFF

- `TM_CCORR_NORMED` + mask 分数饱和、峰值全错；改用灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4，last-seen 帧命中正确（1.0/0.997）。
- 0zp 全局模板 3/12 any-correct；local radius 200 后 7/12，命中 mask IoU median 0.85。
- 其余 4 个困难视频 local 200 仅 2/11；极小目标/长缺席定位不足。

## D004（2026-12-13）D2：点网格与 ROI 放大

- 全帧 local point grid（stride 24，radius 200）0zp 8/12 any-correct；5 个困难视频合计 12/23。
- ROI 裁剪（400→1024，stride 64）在 11 个全帧失败事件上新增 4 个命中（0zp226、e3dcd101/104、zlxq6），3k6 198 到 0.468 仍差。
- 合并候选源后 5 个困难视频事件级 any-correct 约 16/23（70%）；default-failure 子集约 9/18（50%）。
- 模型自身 IoU head 常选错（3k6 485、0zp 230/241/251）；必须训练/设计 selector。

## D005（2026-12-13）下一步：候选 bank + selector

- 生成 5 个困难视频的候选 bank（`grid_full + grid_roi + template + default_refine`），记录颜色直方图相似度、pred IoU、面积比、距离、NCC 等特征与 GT IoU。
- 用简单规则/Logistic 分析 top-1 precision；若 precision ≥0.7 且 recall 可用，扩展到 340 事件/全量 S2 dev；否则优先补候选生成（ROI 放大/AMG）。

## D006（2026-12-13）候选选择是新的硬瓶颈

- 图像特征 bank（23 事件）：事件级 any-correct 16/23（69.6%）；简单 cue top-1 0–6/23；pred_iou/color/iver 多数反相关；shape IoU top-1 2/12。
- 视频预测器特征 probe（0zp）：any-correct 9/12（75%）；IVer-D AUC 0.473、top-1 1/12、top-10 7/12；pred_iou top-1 4/12。
- 结论：IVer-D 在 CIM 候选上训练，对 dense grid 候选分布外；单帧外观/IoU/形状不足以安全选择。
- 影响：不进入 S2 dev 全量，先训练 grid 候选专用 selector（GridVer），再做影子确认。

## D007（2026-12-13）启动 628 pool grid 数据引擎

- 在 m1/m2 的 `/tmp/mose_train_pool` 上分别跑 trace probe（最多 3 事件/视频，stride 32），生成 `pool_probe_m1/m2` npz；用于 GridVer 训练/验证。
- 新增 `/tmp/sam2_rcms_dev` 与 m2/m3 repo 的 `trace_probe` 钩子（默认关闭）；备份原文件 `.orig_trace`。
- 数据按机器本地 `/mnt/workspace` 分开存放，不假设跨机共享；结果需手动同步。

## D008（2026-12-13）GridVer 训练结果与 hard5 迁移

- 在 628 pool 的 image-grid 候选上训练 GridVer（official verifier_train/val）：149–175 train events，31 val events。
- val：top-1 8/31（26%）、top-5 recall 73%；hard5 迁移 top-1 约 5/23、top-5 约 8/23；错误候选过置信（p≥0.9）。
- 结论：GridVer 能把正确候选排进 top-5，但 top-1 precision 不足；不能直接用于切换；影子验证未能在剩余时间内安全实现。

## D009（2026-12-13）G2 判定：不进入确认集/valid，转交付

- 候选生成从 13.8% 提升到约 70% 事件级 ceiling，但选择/验证仍是硬瓶颈；单帧 cue 与 GridVer 均不足以安全提交。
- 按计划 G2 未通过：不运行 S2/S1 test，不提交 valid 方法包；保留 control **54.40（1104053）**。
- 第5轮交付定位：候选生成改进 + 选择瓶颈诊断 + 负结果 + 阶段报告/定性；full pool GridVer 作为附录与后续工作。

## D010（2026-12-13）修正“final_report”命名，继续 D4

- `final_report.md` 的命名过早，已改为 `round5_research_report.md`；该文档明确为阶段报告，不是终点。
- G2 失败只否定“单帧 selector 直接切换”；top-k 候选 + 1-step 时序一致性（D4）与 W 帧影子轨迹（D5）尚未跑完，不能据此宣告路线结束。
- D4 脚本 `cim/experiments/v5/d4_temporal_shadow.py` 已实现；待远端服务恢复后在 5 个困难视频/0zp 上运行；若 temporal cue 把 top-1 提到 ≥40%，继续 W 帧影子；否则再评估更强 ReID/外部 detector。

## D011（2026-12-13）D4 运行结果：1-step raw temporal 负结果

- 5 个困难视频/23 事件，ceiling 11；`p_t` 5/23（21.7%），`p_t+temp_iou` 3/23，`p_t+0.5*p_next+0.5*temp_iou` 4/23，`temp_iou` 单独 0/23。
- 原因：静态背景/大块候选在 t→t+1 的 mask IoU=1.0；真实小目标移动/形变导致 IoU 低。raw mask 一致性反判别。
- 影响：影子确认必须改为**目标外观条件化**（模板/颜色/IVer/ReID + 轨迹稳定性），不能只用 raw IoU；D5 按此设计继续。D4 负结果不等于路线结束。

## D012（2026-12-13）D5 运行结果：W=3 外观链仍负

- 23 事件、ceiling 11；`p_t` 5/23（21.7%）；`mean_p` 2/23（8.7%）；`mean_p+color_last/first/iou` 均 2/23。
- 链平均反而伤害：静态/背景候选在 3 帧持续存在，形成稳定链；颜色/模板相似度不足以区分目标。
- 结论：现有 SAM2 特征下，raw temporal、颜色、GridVer 链式平均都不解决“候选是否为目标”；下一步需要更强身份特征（ReID/DINO/CLIP/外部 detector）或高分辨率 ROI/per-object 隔离。
- 本轮不提交 valid；control 54.40 保持；这不是“路线结束”，是验证器瓶颈的精确定位。

## D013（2026-12-13）DINOv2 可用，D6 小幅正信号

- m1 通过 `torch.hub` 成功加载 DINOv2 ViT-S/14（84MB，22M 参数）；HF 不通但 dl.fbaipublicfiles 可用。
- D6（23 事件）：`p_t` top-1 5/23（21.7%）、top-5 6/23；`dino` 4/23、top-5 7/23；`p+2*dino` **6/23（26.1%）**、top-5 **8/23（recall 72.7%）**。
- 结论：DINO 是当前唯一小幅正信号；top-1 仍不足，但 top-5 recall 72.7% 值得做 D7（DINO 条件化 W=3 影子链）。不直接切换，不提交 valid。

## D014（2026-12-13）D7 链仍负，D8 密集候选+DINO 融合到 30.4%

- D7（DINO W=3 链，23 事件）：`p_t` 5/23；`dino_chain` 2/23；`dino_p_chain` 3/23；`dino_p_iou_chain` 3/23。链平均仍伤害。
- D8（stride 24 + DINO，23 事件/ceiling 12）：`p_t` 5/23；最佳 `0.3p+1.0dino` **top-1 7/23（30.4%）**、top-5 8/23（34.8%）；是目前最好的 top-1。
- 影响：DINO 融合是正方向，但 top-1 仍 <40%；下一步把 DINO 接到最佳候选集（template+stride24+ROI，ceiling 16/23），目标 35–43%；若仍 <35%，考虑更强 ReID/外部 detector。不提交 valid。

## D015（2026-12-13）D8b 最佳候选集 + DINO：ceiling 70%，选择仍失败

- stride24 grid + ROI：23 事件 **ceiling 16/23（69.6%）**，候选生成目标达成；但 `p_t` top-1 5/23、top-5 5/23；DINO 融合最佳 top-1 6/23（26.1%）、top-5 8/23（50% of ceiling）。
- 候选更多（1,635/事件）反而让 top-5 recall 从 8/12 降到 8/16；正确候选被高 p/高 DINO 干扰物淹没。
- 结论：候选生成已解决约 70% ceiling，**选择/身份验证是硬瓶颈**；当前最好 top-1 是 D8 stride24 的 7/23（30.4%），仍 <40%。下一步只能在 628 pool 上训练学习式 DINO+GridVer reranker 或引入更强 ReID/外部 detector；不在 23 事件上调权重。不提交 valid。

## D016（2026-12-13）D9 学习式 pool reranker 负结果

- 数据：m1 pool DINO image-grid 47 视频、65,346 候选、1,164 正例；LogisticRegression（class-balanced）。
- D9a（[p,dino]）：hard5 AUC 0.934、top-1 6/23、top-5 7/23；τ=0.5 覆盖 11、precision 0.455。
- D9b（[p,dino,log area,pred,dist,log w/h]）：hard5 AUC 0.892、top-1 5/23、top-5 6/23；τ 精度 0.20–0.27。
- 结论：高 AUC ≠ 安全 top-1；pool 学习式融合不迁移到 hard5，更多特征/数据反而略差。第5轮最好 top-1 仍是 D8 手工 DINO 融合 30.4%；不提交 valid，control 54.40 保持。下一步需更强 ReID/外部 detector、DINO patch-level/注意力或更大 per-object 训练数据。
