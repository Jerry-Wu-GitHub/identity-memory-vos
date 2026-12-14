# 决策日志 v6（第6轮：VERITAS）

> 规范：任何代码/阈值/划分变更追加一条；记录日期、决策、证据、影响范围。
> 关联：`verimem_plan_v6.md`、`round6_experiment_log.md`。

## D001（2026-12-14 03:00）G0：终端入口与旧进程清理

- m1/m2 的 2000 端口 terminal 服务在平台长跑后挂起（pexpect reader 线程异常；HTTP GET 超时），不能作为主入口。
- 改用三机 7860 主应用的 `/terminal` router；三机健康，WebSocket 可创建终端并回放输出。
- m1 清理 56 个第4/5轮遗留进程；m2 清理 19 个；kill m1 port-2000 terminal 服务进程组（PID 42）后彻底释放 40GB 显存 / 58GB 内存。
- 影响：后续实验全部通过 7860；port 2000 不再使用。未改动任何数据/权重。

## D002（2026-12-14 03:20）E1：候选 bank 使用 batch 推理

- 第5轮 `d3_candidate_bank.py` 逐点 `predictor.predict`，单事件 216s；340 事件不可接受。
- 新脚本 `build_candidate_bank_v6.py` 用 `_prep_prompts` + `_predict` 的 B=64 point batch，单事件降到 25–32s；保持相同的候选源（grid/ROI/template）与 400 上限。
- 本阶段关闭 `shape_iou`（`--shape-features 0`），只保留候选生成/GT IoU 诊断；shape 特征后续按需重算。
- 影响：E1 双机并行约 70–90 分钟完成；输出 `s2dev_shard_a/b.json`。

## D003（2026-12-14 03:30）E2：DINOv2 patch-level pilot

- 第5轮 DINO 只用 CLS cosine，top-1 30.4%，top-5 72.7%；原因是极小目标/背景主导。
- 新脚本 `dino_patch_pilot.py` 取 DINOv2 ViT-S/14 `forward_features` 的 CLS + patch tokens，计算 masked patch average、4×4 grid cosine、背景 ring 负原型。
- 先测 0zp43ehc f226（已知有 1 个正确候选，best IoU 0.73）；若 patch 特征能把正确候选排到 top-1，再扩到 hard5 23 事件。
- 影响：只读候选/特征，不改变第5轮结果；不提交 valid。

## D004（2026-12-14 04:00）E1：GT-dedup 候选 bank 的 ceiling

- 211 事件 / 72 视频（shard A 117 + shard B 94，后因切换 no-GT 提前停止）：事件级 any-correct 67.3%（142/211），default-failure 53.1%。
- 按缺席长度：1 帧 78.0%、2–4 72.9%、5–9 75.0%、10–29 59.0%、≥30 **27.3%**；按面积：<0.5% 62.0%、0.5–2% 82.1%、≥2% 85.7%。
- 结论：候选生成在短/中缺席足够；长缺席与极小目标仍是候选生成短板。G1（≥25%）通过。

## D005（2026-12-14 04:15）GT-dedup 是实验陷阱

- GT-dedup 400 候选上，事件级相对特征 + HGB OOF top-1 64.5%（211 事件），几乎等于 ceiling 67.3%。
- 同一模型迁移到 no-GT 1,200 候选（hard5 23 事件）top-1 仅 1/23（4.3%），commit precision 0.05。
- 结论：GT-dedup 会保留所有正确候选并放大可分性，**不可用于可部署评估**；后续一律使用 no-GT 候选口径。

## D006（2026-12-14 04:20）no-GT hard5 候选 bank

- `--dedup-no-gt --max-keep 1200`：hard5 23 事件 any-correct **15/23（65.2%）**，26,670 候选 / 558 正确（2.1%）。
- 对照 GT-dedup 400：16/23（69.6%）；no-GT 1,200 仅损失 1 个事件（0zp f226 的单个正确候选）。
- 结论：可部署候选生成使用 no-GT + max_keep ≥1,200；候选生成不是主要瓶颈，选择/验证才是。

## D007（2026-12-14 04:40）DINOv2 patch 简单融合负结果

- hard5 23 事件 / 1,275 候选，ceiling 15/23；p+grid 最好 top-1 6/23（26.1%）、top-5 8/23；CLS/masked/grid 单独 4–5/23。
- 未超过第5轮 D8（7/23，30.4%）；raw patch cosine 不能直接作为 top-1 规则。

## D008（2026-12-14 04:50）no-GT metadata verifier 与 G2 失败

- no-GT shard A 53 事件 / 20 视频：OOF top-1 12/53（22.6%），ceiling 64.2%；commit precision th=0.7 0.50。
- 迁移到 hard5 no-GT：top-1 2/23（8.7%），commit precision 0.13–0.22。
- G2 要求 top-1 ≥0.6×ceiling、commit precision ≥0.7、hard5 top-1 ≥9/23：**未通过**。
- 决定：停止 Track A 的集成/valid 提交；不运行 S2 dev 视频级；control 54.40 保持；转研究报告与复现交付。
- 待办：完成 no-GT shard A/B 340 事件，给出最终 no-GT ceiling/verifier OOF；更新报告/方法冻结/复现。
