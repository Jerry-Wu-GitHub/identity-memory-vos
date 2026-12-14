# 第5轮实验记录（执行中）

> 开始：2026-12-13 16:38 CST。三机 m1/m2/m3（3 × L20 45GB）。本文件逐项追加命令、结果、异常与结论。
> 计划：`verimem_plan_v5.md`；决策：`decision_log_v5.md`。

## 0. 环境（G0）

- m1：GPU 空闲；`/` 60G，清理后 9.5G 可用；`/tmp/v4` 692M、`/tmp/v3` 969M、`/tmp/valid_all` 27G、`/tmp/formal377` 7.3G、`/tmp/mose_train_pool` 5.3G、`/tmp/dev60` 1.1G、`/tmp/rand200` 2.6G、`/tmp/test60b` 637M。
- m2：GPU 空闲；`/` 42G 可用；`/tmp/formal377_m2` 7.3G、`/tmp/mose_train_pool` 5.5G、`/tmp/v4` 586M。
- m3：GPU 空闲；`/` 55G 可用；无数据集（本轮暂未使用）。
- 终端服务用法：创建 terminal 时用 `bash -lc "<cmd>"`，输出可从创建起回放；长任务保留 terminal ID 即可。
- 当前最佳 valid：control **54.40（1104053）**；baseline 54.35（1102402）第二保险。

## 1. D1：事件级候选天花板再分析（340 个 GT 重现事件）

数据：`cim/results/v4/diag/s2dev_events.json`（340 events） + `/tmp/v4/collect_ms_s2dev_m1/*.npz`（多尺度候选，5,971 groups / 89,565 candidates）。
脚本：`/tmp/v5/d1_events_json.py`；输出：`cim/results/v5/diag/event_ceiling_ms_340.json`。

| 指标 | 精确帧 | ±2 帧 |
|---|---:|---:|
| trigger 覆盖 | 27.6% | **90.6%** |
| 含正确候选（IoU≥0.5） | 5.3% | **13.8%** |
| top-1 正确（按 IoU head） | 2.6% | — |
| 每事件候选数 | 4.1 | 24.0 |
| 每事件正确候选数 | 0.13 | 0.48 |

- 全 trigger 口径（5,971 groups）仍为 687 any-correct = **11.51%**，与第4轮一致；事件级 ±2 仅 **13.8%**，说明 11.51% 不是被“非事件 trigger”稀释，**候选生成是硬瓶颈**。
- 按缺席长度（±2 any-correct）：1 帧 9.9%、2–4 11.2%、5–9 11.1%、10–29 17.1%、≥30 21.8%。
- 按面积：<0.5% 12.6%、0.5–2% 15.3%、≥2% 25.0%。
- trigger 时机不是主因：±2 覆盖率 90.6%；但精确帧只有 27.6%，候选多在事件附近而非事件帧，后续需要在事件帧/±1 帧上生成候选。

## 2. D2：模板候选与点网格候选（5 个困难视频）

### 2.1 模板 NCC + mask prompt

- 旧 `TM_CCORR_NORMED`（带 mask）在目标帧上分数普遍 0.96+、峰值全错；改为 **灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4** 后，在 last-seen 帧可准确命中（score 1.0 / 0.997）。
- 0zp43ehc 全 12 事件、全局搜索：3/12 any-correct；加 **local radius 200** 后 **7/12（58.3%）**，命中候选 mask IoU median 0.85，最大 0.945。
- 其余 4 个困难视频（3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186）11 事件、local 200：仅 2/11 any-correct；3k6 的 160/204（baseline 已 0.79/0.71）命中，3k6 164（baseline 0）命中 0.507，3k6 485 有 0.527 但选中 mask 错。
- 结论：模板能提供高质量 mask（命中时 IoU 0.8+），但**极小目标/长缺席的定位仍不足**；需要点网格/ROI 放大补充。

### 2.2 全帧点网格（local ROI 200，stride 24）

- 0zp 12 事件：**8/12（66.7%）** any-correct；default-failure 子集 5/9 有正确候选；模型自身 IoU head 选中的 mask 在 230/241/251 上仍错。
- 其余 4 个困难视频 11 事件：4/11 any-correct；新增 3k6 164（0.507）、3k6 485（0.527，选中错）；157/198/214、5s7 11、e3dcd 101/104 仍无。
- 结论：点网格比模板更适合小目标；但全帧 1024 对 <0.5% 目标仍不够。

### 2.3 ROI 裁剪放大点网格（crop 400→1024，stride 64）

在 11 个全帧网格失败的事件上：

| 视频 | 帧 | 面积 | baseline IoU | ROI 网格最好 IoU | 命中 |
|---|---:|---:|---:|---:|---|
| 0zp43ehc | 226 | 6e-5 | 0.0 | **0.730** | 是 |
| e3dcd186 | 101 | 3.7e-4 | 0.0 | **0.542** | 是 |
| e3dcd186 | 104 | 5e-4 | 0.0 | **0.685** | 是 |
| zlxq5x54 | 6 | 1.5e-4 | 0.418 | **0.594** | 是 |
| 3k6x255n | 198 | 1.8e-4 | 0.0 | 0.468 | 否 |
| 0zp43ehc | 29/31/71 | 4e-5–1.5e-4 | 0.0–0.2 | 0.076–0.33 | 否 |
| 3k6x255n | 157/214 | 5e-5–1.6e-4 | 0.0 | 0.20–0.24 | 否 |
| 5s7d1x2b | 11 | 1.4e-4 | 0.14 | 0.088 | 否 |

- 合并全帧网格 + ROI 网格 + 模板，5 个困难视频 23 个事件的事件级 any-correct 约 **16/23（70%）**；default-failure 子集约 9/18（50%）。
- 仍失败的事件几乎都是面积 ≤1.6e-4、严重遮挡/形变的目标；这是 SAM2 1024 分辨率与图像质量的极限。
- 选中问题：模型自身 IoU head 经常选错（如 3k6 485、0zp 230/241/251）；必须用 target descriptor/selector/影子确认，而不能只信 IoU head。

## 3. 当前判断

- **G1 方向判定：候选生成是主瓶颈，且已有可用的正信号**（事件级 any-correct 从 13.8% → 困难视频约 70%）。
- 下一步不是继续做模板匹配调参，而是：
  1. 在候选集上做 **selector/verifier**（颜色/模板/IVer/面积/运动），目标 top-1 precision ≥0.7；
  2. 用 **影子轨迹 W=6** 做相对确认，挡掉高置信错误候选；
  3. 只在确认后做 per-object 修复；
  4. 在 S2 dev 全量上评估，过 G2 才进入确认集/valid。

## 4. 待办

- 生成 5 个困难视频的候选 bank（`d3_candidate_bank.py` 运行中），分析简单 selector 的 top-1 precision/recall。
- 若 selector 有正信号，扩展到 340 事件/全量 S2 dev；否则回到候选生成（ROI 放大/AMG）或转交付。

## 5. D3：候选选择是新的硬瓶颈（负结果，重要）

### 5.1 图像特征候选 bank（5 个困难视频 / 23 事件）

- 候选 bank：`grid_full + grid_roi + template + default_refine`，每事件保留 400 个；事件级 any-correct **16/23（69.6%）**。
- 简单 cue 的 top-1 precision（全事件 / default-failure）：
  - pred_iou：0/23 / 0/18；color_sim：2/23 / 1/18；NCC：4/23 / 2/18；iver（图像特征）：0/23 / 0/18；
  - 最好的 `iver_plus_color`：6/23（26%）；`color_template_first`：6/23。
- 候选级 AUC（正类=IoU≥0.5）：pred_iou 0.010、color_sim 0.294、ncc ~0.73（仅 template 非零）、iver 0.389；多数 cue **反相关**。
- 形状模板 IoU（last-seen mask 平移/缩放后与候选 mask 的 IoU）top-1 2/12、top-20 3/12，仍弱。
- 结论：候选存在 ≠ 能选中；单帧外观/IoU/形状分数都不能安全选择。

### 5.2 视频预测器特征空间（0zp / 12 事件）

- 用视频预测器内部 FPN 特征 + dense point grid（stride 24 / radius 200）生成候选：8976 条记录，事件级 any-correct **9/12（75%）**；部分事件 ceiling：0.56 0.724、0.71 0.541、0.230 0.867、0.239 0.870、0.246 0.935、0.251 0.943。
- IVer-D 在该候选集上：AUC 0.473、top-1 1/12、top-10 7/12；把 geometry 改成 default obj_score/iou_head 后 AUC 更差（0.17）；descriptor block cosine top-1 0–3/12。
- pred_iou top-1 4/12（33%），top-10 6/12；比 IVer-D 好，但仍远低于安全门控要求。
- 结论：IVer-D 是在 CIM 候选分布上训练的，对 dense grid 候选 **分布外**；必须用 grid 候选重新训练 selector。

### 5.3 当前决定

- 候选生成已达到可用上限（困难事件 70%），但单帧选择不可靠；下一步训练 **GridVer**（在 628 pool 的 grid 候选上重训 IVer 输入），并用影子轨迹做时序确认。
- 628 pool 的 trace probe 正在 m1/m2 生成（每视频最多 3 事件，stride 32），完成后训练 GridVer；若 GridVer 在 0zp/S2 dev 上 top-1 仍 <0.5，则判定“单帧选择不可解”，转“时序影子 + 交付/报告”路线。

## 6. GridVer：在 628 pool 的 image-grid 候选上重训（负结果）

### 6.1 数据

- 用 image predictor 在 628 pool 的每个事件帧上生成 dense grid 候选（stride 32、radius 200、每视频最多 3 事件），保存 1056 维 FPN 描述子、anchor、geom、pred_iou、GT IoU；m1/m2 分片并行。
- 到 2026-12-13 约 20:00 时：m1 98/335、m2 111/293 视频；每视频约 1–3 事件、300–1500 候选。

### 6.2 训练/验证（m1 分片，official verifier_train/val）

- 训练 149 events / 9,213 samples，验证 31 events / 15 ceiling。
- 最好 GridVer：val top-1 8/31（26%），top-1 recall 53%，**top-5 recall 73%**；再增到 175 events 仍为 top-1 26%、top-5 73%。
- hard5 直接迁移：top-1 约 5/23、top-5 约 8/23；错误候选的 p 常高达 0.9+（过置信）。
- 结论：GridVer 能在分布内把正确候选排进 top-5，但 top-1 precision 不足（26%），且对 hard5（极小/遮挡）迁移差；不能安全直接切换。

### 6.3 当前判断与 pivot

- 候选生成（13.8%→约 70% ceiling）是有效改进，但选择/验证仍是不可解的硬瓶颈；影子轨迹需要以 top-5 候选为输入，且需要独立的轨迹质量验证器，本轮时间不足以安全实现并验证。
- 决定：**不再尝试 valid 方法包**；保留 control **54.40（1104053）**；把第5轮定位为“候选生成改进 + 选择瓶颈诊断 + 负结果”，转入报告与定性交付；full pool 的 GridVer 作为附录/后续工作。
- 本轮不提交 valid；不改变 leaderboard。

## 7. 继续实验（不是终点）

> “final_report” 曾是错误的命名；已改为 `round5_research_report.md`。G2 失败只否定“单帧 selector 直接切换”，不否定 top-k + 时序/影子验证。

### D4：top-k + 1-step 时序一致性（已运行，负结果）

- 脚本：`cim/experiments/v5/d4_temporal_shadow.py`；输出 `cim/results/v5/diag/d4_temporal_hard5.json`。
- 设置：5 个困难视频 / 23 事件；t 与 t+1 各约 500 个 image-grid 候选；GridVer 打分；按 256×256 mask IoU 匹配 t→t+1。
- 结果（23 事件，ceiling 11）：

| 选择规则 | top-1 正确 | 事件率 | 对 ceiling recall |
|---|---:|---:|---:|
| `p_t`（单帧 GridVer） | 5/23 | 21.7% | 45.5% |
| `p_t + temp_iou` | 3/23 | 13.0% | 27.3% |
| `p_t + 0.5*p_next + 0.5*temp_iou` | 4/23 | 17.4% | 36.4% |
| `temp_iou` 单独 | 0/23 | 0% | 0% |

- 关键现象：`temp_iou` 单独完全失败，因为**静态背景/大块区域**在 t→t+1 的 mask IoU=1.0，而真实小目标移动/形变，IoU 反而低；raw mask 一致性是“反判别”的。
- 结论：1-step raw temporal consistency 不能作为影子确认分数；影子轨迹必须用**目标外观条件**（模板/颜色/IVer/ReID）评估轨迹质量，而不是只看候选自身在两帧的 IoU。

### D5：W=3 外观条件化影子链（已运行，负结果）

- 脚本：`cim/experiments/v5/d5_shadow_chain.py`；输出 `cim/results/v5/diag/d5_shadow_hard5.json`。
- 设置：5 个困难视频 / 23 事件；t、t+1、t+2 各约 500 个候选；GridVer 分数 + last-seen/first-frame 颜色直方图；链匹配 IoU≥0.25。
- 结果（23 事件，ceiling 11）：

| 选择规则 | top-1 正确 | 事件率 | recall |
|---|---:|---:|---:|
| `p_t`（单帧） | 5/23 | 21.7% | 45.5% |
| `mean_p`（链均值） | 2/23 | 8.7% | 18.2% |
| `mean_p + 0.3*color_last` | 2/23 | 8.7% | 18.2% |
| `mean_p + 0.3*color_first` | 2/23 | 8.7% | 18.2% |
| `mean_p + 0.3*color_last + 0.2*mean_iou` | 2/23 | 8.7% | 18.2% |

- 关键现象：链平均反而伤害；高 p 的静态/背景候选在 3 帧上持续存在，形成“稳定链”；颜色/模板相似度也不足以把它与目标区分。
- 结论：在 SAM2 自带特征下，raw temporal、颜色、GridVer 链式平均都不能解决“候选是否为目标”；下一步必须换**更强的身份特征**（RGB ReID / DINO / CLIP / 外部 detector）或更高分辨率 ROI，而不是继续在现有特征上调链分数。
- 这不是“路线结束”：候选生成已证明可改（13.8%→约 70%），瓶颈已精确定位到身份验证；但当前 60h 内可用特征不足以安全转化。

### D6：DINOv2 外观重排序（已运行，小幅正信号）

- 环境：GitHub 可达；`torch.hub` 下载 **DINOv2 ViT-S/14**（84MB，22M 参数）成功；HF 不通，但 DINO 权重在 `dl.fbaipublicfiles.com` 可用，m1 已缓存。
- 脚本：`cim/experiments/v5/d6_dino_rerank.py`；输出 `cim/results/v5/diag/d6_dino_hard5.json`。
- 设置：5 个困难视频 / 23 事件；t 帧约 500 候选；目标模板 = 首帧 GT / last-seen GT 的 mask bbox crop；候选 crop 背景置为前景均值；DINO CLS cosine。
- 结果（23 事件，ceiling 11）：

| 规则 | top-1 正确 | 事件率 | top-5 命中 | top-5 recall |
|---|---:|---:|---:|---:|
| `p_t`（GridVer） | 5/23 | 21.7% | 6/23 | 54.5% |
| `dino` 单独 | 4/23 | 17.4% | 7/23 | 63.6% |
| `p + 2*dino`（或 0.1–0.5p+dino） | **6/23** | **26.1%** | **8/23** | **72.7%** |

- 关键现象：DINO 单分不如 GridVer，但融合后 top-1 +1、top-5 +2；正确候选在 top-5 的比例从 54.5% 提到 **72.7%**（8/11 ceiling）。DINO 对 0zp251、3k6 160 等 GridVer 失败事件有补位作用。
- 结论：DINOv2 是目前唯一带来小幅正信号的“更强身份特征”；但 top-1 仍只有 26%，不能直接切换。下一步做 **DINO 条件化的 W=3 影子链**（D7），看 top-5 的 72.7% 能否转化为更高 top-1/commit precision。

### D7：DINO 条件化的 W=3 影子链（已运行，负结果）

- 脚本：`cim/experiments/v5/d7_dino_shadow.py`；输出 `cim/results/v5/diag/d7_dino_shadow_hard5.json`。
- 结果（23 事件，ceiling 11）：`p_t` 5/23（21.7%）；`dino_chain` 2/23（8.7%）；`dino_p_chain` 3/23（13.0%）；`dino_p_iou_chain` 3/23（13.0%）。
- 结论：即使有 DINO，链式平均仍伤害；静态/背景候选形成稳定链，链级 DINO/IoU 不能把 top-5 的 72.7% 转成 top-1。下一步不再走“链平均”，改为**更密的候选 + DINO 融合**，先把 top-1 提上去，再谈影子。

### D8：密集候选（stride 24）+ DINO 融合（已运行，小幅提升）

- 脚本：`cim/experiments/v5/d6_dino_rerank.py`（`--stride 24`）；输出 `cim/results/v5/diag/d6_dino_hard5_s24.json`。
- 结果（23 事件，ceiling 12）：`p_t` 5/23（21.7%）、top-5 6/23；最佳融合 `0.3*p + 1.0*dino` **top-1 7/23（30.4%）**、top-5 8/23（34.8%，recall 66.7%）。
- 观察：DINO 融合在更密候选上把 top-1 从 5/23 提到 **7/23**，是目前最好的 top-1；但仍低于 40%，且最佳权重在 23 事件上可能过拟合。
- 下一步：把同一 DINO 融合接到**最佳候选集**（template + stride24 grid + ROI，ceiling 16/23），目标 top-1 ≥8–10/23（35–43%）；若达到 ≥40% 再做 top5 重排/影子，若仍 <35% 则需要更强 ReID/外部 detector。

### D8b：最佳候选集（stride24 grid + ROI）+ DINO 融合（已运行，负结果）

- 脚本：`cim/experiments/v5/d6_dino_rerank.py`（加入 ROI crop grid）；输出 `cim/results/v5/diag/d6_dino_hard5_s24roi.json`。
- 结果（23 事件）：**ceiling 16/23（69.6%）**，确认最佳候选生成有效；但 `p_t` top-1 5/23、top-5 5/23；DINO 融合最佳 `0.2–0.3p+dino` top-1 **6/23（26.1%）**、top-5 8/23（50% of ceiling）。
- 关键现象：候选更多（1,635/事件）反而让 top-5 recall 从 8/12 降到 8/16；正确候选存在但排序被大量高 p/高 DINO 干扰物淹没。**候选生成已解决 70% ceiling，选择/身份验证仍是硬瓶颈**。
- 当前最好 top-1 仍是 D8 stride24（无 ROI）DINO 融合 **7/23（30.4%）**；仍低于 40%，不能安全切换。下一步若继续：在 628 pool 上训练 **DINO+GridVer 学习式 reranker** 或引入更强 ReID/外部 detector；不再在 23 事件上调权重。

### D9：628 pool DINO+GridVer 学习式 reranker（已运行，负结果）

- 数据：用 `make_image_grid.py`（DINO 版）在 m1 的 pool 分片上生成 `image_grid_dino_m1`（stride24，每视频最多 3 事件，候选含 `dino_first/last/max`）；到训练时 47 个视频、65,346 候选、1,164 正例。
- 脚本：`cim/experiments/v5/train_dino_fusion.py`；模型：LogisticRegression（class-balanced）。
- D9a（23 视频，特征 `[p, dino]`）：hard5 候选 AUC **0.934**、top-1 6/23、top-5 7/23；阈值 τ=0.5 覆盖 11 事件、precision 0.455；τ≥1 无覆盖。
- D9b（47 视频，特征 `[p, dino, log 面积, pred, dist, log 宽/高]`）：hard5 AUC 0.892、top-1 5/23、top-5 6/23；阈值精度仅 0.20–0.27。
- 结论：**高候选 AUC ≠ 安全的 top-1 precision**；pool 学习式融合在 hard5 上不迁移，更多特征/数据反而略差；当前最好 top-1 仍是 D8 手工融合 30.4%。身份验证/排序精度仍是硬瓶颈。
- 交付：`dino_fusion_pool.json`、`dino_fusion_pool_feat.json`、`d6_dino_hard5_s24_feat.json`。

### 第5轮最终结论

- 事件级候选生成：13.8% → **约 70% ceiling**（16/23 hard5；模板/grid/ROI）。
- 可部署选择：最好 top-1 **30.4%（7/23）**（D8 手工 DINO 融合），top-5 34.8%；学习式 pool reranker 未超过（top-1 5–6/23）。
- 没有达到 G2 的 ≥40% top-1 / commit precision ≥0.7；**不提交 valid 方法包**，control **54.40（1104053）** 保持。
- 结论不是“路线已到头”，而是“当前 SAM2+开放 DINO 特征/小样本 reranker 不足以完成身份验证”；下一步需要更强 ReID/外部 detector、DINO patch-level/注意力特征，或更大规模的 per-object 训练数据。
