# 第6轮研究报告：VERITAS —— 候选生成 scale 与 no-GT 身份验证的负结果

> 日期：2026-12-14。作者：CV Group（单人操作 m1/m2/m3 三机）。
> 计划：`verimem_plan_v6.md`；实验记录：`round6_experiment_log.md`；决策：`decision_log_v6.md`；方法冻结：`method_freeze_v6.md`；复现：`v6_repro.md`。
> 性质：研究/负结果报告，不是期末课堂展示材料。官方 valid 仍保留 **control 54.40（submission 1104053）**，本轮不提交新的方法包。
> 设备：3 × NVIDIA L20 45GB，8 核 / 62GB 内存；数据/权重在 `/mnt/workspace`，临时数据在 `/tmp`。

---

## 摘要

第6轮计划（VERITAS）的目标是把第5轮的“候选存在”推进到“身份可信的提交”。本轮完成了三件事：

1. **候选生成 scale**：把第5轮的模板 NCC + dense grid + ROI 候选生成从 5 个困难视频/23 事件扩展到 S2 dev 全量 340 事件，并把逐点 SAM2 解码改成 batch 推理（单事件 216s → 25–32s）。**no-GT 1,200 候选**全量 340 事件的事件级 any-correct 为 **62.6%（213/340）**，default-failure 子集 **47.2%（85/180）**；hard5 23 事件 **65.2%（15/23）**。候选生成在短/中缺席上已不是主要瓶颈；**10–29 帧缺席**（48.6%）和 **<0.5% 极小目标**（59.4%）仍是候选生成短板。
2. **发现并量化了 GT-dedup 泄漏**：第4/5轮以及本轮早期的候选 bank 在 `dedup` 时用 GT IoU 保留正确候选，导致候选 ceiling 与 verifier 分数被显著高估。GT-dedup 400 候选上，事件级相对特征 + HGB 的 OOF top-1 达 **64.5%**（211 事件）；但把同一模型迁移到 no-GT 1,200 候选（hard5 23 事件）时 top-1 仅 **1/23（4.3%）**。改用 no-GT 1,200 候选后，metadata-only verifier 在 shard A 170 事件 OOF top-1 仅 **22.4%**；训练 A、在完全未见的 shard B 170 事件上评估，top-1 **19.4%**、top-5 30.0%，commit precision 在 th=0.8 时 0.62（29 commits），th=0.9 时 0.80（20 commits）。**G2（top-1 ≥0.6×ceiling、commit precision ≥0.7、hard5 top-1 ≥9/23）未通过。**
3. **DINOv2 patch 特征**：在 hard5 23 事件/1,275 候选上，CLS/masked patch/4×4 grid/背景 ring 负原型的简单 cosine 融合最好 top-1 **6/23（26.1%）**，未超过第5轮 D8 的 7/23（30.4%）。raw patch 相似度不能直接解决“候选是否为目标”。

**结论**：候选生成可以 scale，且 no-GT 1,200 候选仍能保住约 63% 的全量 ceiling；但**身份验证/选择仍是硬瓶颈**。metadata-only 与 raw DINO patch 都不足以在 no-GT 候选上安全选择。按计划停止 Track A 的集成/valid 提交，保留 control **54.40**，把本轮定位为“候选生成 scale + GT-dedup 泄漏诊断 + no-GT 选择负结果”。

---

## 1. 背景与第6轮问题

### 1.1 五轮结论（简要）

- 第1轮 CIM：负原型 + 局部重检测在灾难 ID-switch 上有效（36cc 1.25→16.44；2bc0 +20.39），但全量开启伤健康拥挤视频（S1 dev −0.78）。
- 第2轮 TrustGate：视频级失败检测能止损（655 合并 67.318 vs B0 67.261），但 valid 54.07 < baseline 54.35。
- 第3轮 VeriMem v3：官方特征 IVer AUROC 0.855，但 valid 6 个切换净 −0.12；control 54.40。
- 第4轮 VeriMem-R：oracle per-object +10.55 / reappear +28.74，但可部署 A6 71.60（−0.49）、A7 71.08（−1.01）；候选生成是瓶颈。
- 第5轮 TRACE/GridVer：5 个困难视频事件级 ceiling 13.8%→约 70%，但最好 top-1 30.4%；选择/身份验证是新的硬瓶颈。

### 1.2 第6轮问题

1. 第5轮的 70% 能否 scale 到 S2 dev 340 事件？全量 no-GT 候选还能保留多少 ceiling？
2. 事件级相对特征 + 更强分类器能否在 **no-GT** 候选上把 top-1/commit precision 推过安全线？
3. DINOv2 patch-level 特征能否改善极小目标/相似干扰物的选择？

### 1.3 预注册判据（摘要）

- 主终点：S2 dev reappear J&F / 事件级 commit precision。
- G1：S2 dev 340 事件 any-correct ≥25%、hard5 ≥60%、default-failure ≥20%。
- G2：held-out top-1 ≥0.6×ceiling、top-5 ≥0.9×ceiling；hard5 top-1 ≥9/23、commit precision ≥0.7。
- 红线：不在 valid 上调阈值；G2 未过不集成/不提交；control 54.40 保底。

---

## 2. 方法

### 2.1 事件与数据

- 事件来自第4轮 `cim/results/v4/diag/s2dev_events.json`：**340 个 GT 重现事件 / 98 视频**；缺席长度、重现面积、baseline reappear IoU 均有记录。
- S2 dev 100 视频 / 218 目标 / 13,481 帧；hard5 5 视频 / 23 事件（0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186）。
- 事件级指标：trigger ±2 覆盖、any-correct（候选 IoU≥0.5）、default-failure 子集、按缺席长度/面积分层。

### 2.2 候选生成（batched）

- 三路候选：模板 NCC（灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4，6 尺度，top-3 峰）、全帧 dense point grid（stride 24，radius 200）、ROI crop grid（400→1024，stride 64）。
- 第5轮 `d3_candidate_bank.py` 逐点 `predictor.predict`，单事件 216s；第6轮新脚本 `build_candidate_bank_v6.py` 用 `_prep_prompts` + `_predict` 的 B=64 point batch，单事件 25–32s，候选源与 400 上限保持一致。
- 去重两种模式：
  - **GT-dedup**：`dedup(..., use_gt=True)`，保留所有正确候选 + pred/color 高分候选（诊断用，**不可部署**）。
  - **no-GT**：`--dedup-no-gt --max-keep 1200`，只按 pred/color/随机保留；hard5 完整池约 1,275/事件，去重后 907–1,200。
- 本报告明确区分两种口径；所有“可部署”结论只看 no-GT。

### 2.3 事件级 verifier

- 输入特征（全部 deployable，不含 GT IoU / GT 面积）：
  - 候选：pred_iou、color_sim、color_dist、area_ratio、log area、dist_norm、ncc、scale、source one-hot；
  - 事件内相对量：pred/color/dist/ncc/area_ratio 的 percentile rank、z-score、top1 margin、`pred/max_pred`、`color/max_color`、`area/median_area`；
  - 同 source 内 rank；事件候选数、缺席长度、事件内 pred/color 均值/方差/来源数。
- 模型：HistGradientBoostingClassifier（150–250 iter，lr 0.05，leaf 31，L2 1.0），正例 sample weight 6。
- 评估：GroupKFold by video（OOF）；top-1/top-5；commit precision 阈值扫描。另有 train/eval 视频级 held-out 迁移。

### 2.4 DINOv2 patch pilot

- DINOv2 ViT-S/14 `forward_features`：CLS、masked patch average、4×4 grid cosine、背景 ring 负原型。
- 候选来自 `d6_dino_rerank.gen_t`（逐点，非 batch），hard5 23 事件，每事件约 705–1,275 候选；用于验证 raw patch 相似度是否有选择信号。

---

## 3. 结果

### 3.1 E1：候选生成 scale（GT-dedup，部分 211/340 事件）

> **口径警告**：GT-dedup，仅作诊断上限；可部署数字见 3.2。

| 指标 | 数值 |
|---|---:|
| 事件 / 视频 | 211 / 72 |
| 事件级 any-correct | **142/211 = 67.3%** |
| default-failure any-correct | 52/98 = 53.1% |
| 平均候选数 | 407.6（400–979） |

按缺席长度：

| 缺席长度 | 事件数 | any-correct |
|---|---:|---:|
| 1 帧 | 59 | 78.0% |
| 2–4 帧 | 59 | 72.9% |
| 5–9 帧 | 32 | 75.0% |
| 10–29 帧 | 39 | 59.0% |
| ≥30 帧 | 22 | 27.3% |

按重现面积：

| 面积 | 事件数 | any-correct |
|---|---:|---:|
| <0.5% | 158 | 62.0% |
| 0.5–2% | 39 | 82.1% |
| ≥2% | 14 | 85.7% |

- G1 的 any-correct 门槛（25%）远被超过；候选生成在短/中缺席上足够。
- **长缺席（≥30 帧）和极小目标（<0.5%）仍是候选生成短板**；这与第4/5轮的“极小目标/遮挡”结论一致。

### 3.2 E1 可部署口径：no-GT 1,200 全量 340 事件

| 指标 | 数值 |
|---|---:|
| 事件 / 视频 | 340 / 98 |
| 事件级 any-correct | **213/340 = 62.6%** |
| default-failure any-correct | 85/180 = 47.2% |
| 平均候选数 | 1,128（857–1,200） |

按缺席长度：

| 缺席长度 | 事件数 | any-correct |
|---|---:|---:|
| 1 帧 | 81 | 72.8% |
| 2–4 帧 | 89 | 66.3% |
| 5–9 帧 | 45 | 71.1% |
| 10–29 帧 | 70 | 48.6% |
| ≥30 帧 | 55 | 52.7% |

按重现面积：

| 面积 | 事件数 | any-correct |
|---|---:|---:|
| <0.5% | 261 | 59.4% |
| 0.5–2% | 59 | 72.9% |
| ≥2% | 20 | 75.0% |

**hard5 对照：**

| 口径 | 事件 | any-correct | 总候选 | 正确候选 |
|---|---:|---:|---:|---:|
| GT-dedup 400 | 23 | 16/23（69.6%） | 9,200 | — |
| **no-GT 1,200** | 23 | **15/23（65.2%）** | 26,670 | 558（2.1%） |

- no-GT 1,200 只损失 1 个事件（0zp f226 的单个正确候选被丢）；400 候选 no-GT 在 0zp f56 等事件会丢正确候选（0 正确）。
- 结论：可部署候选生成应使用 **no-GT + max_keep ≥1,200**；G1 在 no-GT 口径下通过（62.6% ≥25%、hard5 65.2% ≥60%、default-failure 47.2% ≥20%）。候选生成不是主要瓶颈，选择才是。

### 3.3 GT-dedup 候选上的 verifier（诊断，非部署）

- 211 事件 / 86,000 候选 / 7,300 正例（8.5%）。
- OOF by video：
  - **top-1 136/211 = 64.5%**；top-5 139/211 = 65.9%；ceiling 142/211 = 67.3%；
  - commit precision：th=0.7 → 0.864（154 commits）；th=0.8 → 0.878（147）；th=0.9 → 0.912（137）。
- top-1 几乎等于 ceiling，说明 GT-dedup 候选让“正确候选”与“错误候选”高度可分；这是**候选选择泄漏**，不能作为可部署结果。

### 3.4 GT-dedup → no-GT 迁移（关键负结果）

- 训练：GT-dedup shard A 108 事件 / 44,658 候选 / 4,766 正例。
- 评估：hard5 no-GT 1,200 候选 / 23 事件 / 26,670 候选 / 558 正例。
- 结果：**top-1 1/23（4.3%）**；top-5 1/23；commit precision 0.05。
- 结论：GT-dedup 与 no-GT 的候选分布差异极大；GT-dedup 上的高分完全不可迁移。

### 3.5 no-GT 候选上的 metadata verifier（最终）

**训练集 shard A（170 事件 / 49 视频 / 192,186 候选 / 6,342 正例，3.3%）：**

- OOF by video：ceiling 117/170（68.8%）；**top-1 38/170（22.4%）**；top-5 43/170（25.3%）；
- commit precision：th=0.6 → 0.525（61 commits）、th=0.7 → 0.596（52）、th=0.8 → 0.644（45）、th=0.9 → 0.719（32）。

**训练 A → 评估 shard B（170 事件 / 49 视频，视频完全未见过）：**

- ceiling 96/170（56.5%）；**top-1 33/170（19.4%）**；top-5 51/170（30.0%）；
- commit precision：th=0.6 → 0.419（62 commits）、th=0.7 → 0.511（47）、th=0.8 → 0.621（29）、th=0.9 → 0.800（20）。
- 训练 A → hard5 no-GT（23 事件）：top-1 3/23（13.0%），top-5 6/23（26.1%）。

**对比：**

- GT-dedup 211 事件 OOF top-1 64.5%（泄漏）；
- no-GT 170 事件 OOF top-1 22.4%；A→B 迁移 19.4%；A→hard5 13.0%；
- DINO patch 简单融合 top-1 6/23（26.1%）；第5轮 D8 7/23（30.4%）。

- 结论：metadata-only 事件级相对特征在 no-GT 候选上**远不足以选择**；增加训练事件（53→170）没有提升 top-1（22.6%→22.4%），说明瓶颈是特征可分行性，而不是样本量。G2 未通过。

### 3.6 DINOv2 patch pilot（hard5 23 事件）

| 规则 | top-1 | top-5 |
|---|---:|---:|
| GridVer p | 5/23（21.7%） | 6/23（26.1%） |
| p + grid | **6/23（26.1%）** | 8/23（34.8%） |
| p + masked | 5/23（21.7%） | 8/23（34.8%） |
| CLS 单独 | 4/23（17.4%） | 7/23（30.4%） |
| masked 单独 | 4/23 | 5/23 |
| grid 单独 | 5/23 | 6/23 |

- ceiling 15/23（65.2%）。
- 结论：raw patch/CLS cosine 融合没有超过第5轮 D8（7/23）；DINO patch 可作为学习式 verifier 的输入，但不能直接作为 top-1 规则。

### 3.7 G2 判定

| 判据 | 要求 | 实测 | 判定 |
|---|---|---|---|
| held-out top-1 | ≥0.6×ceiling（B: ≈33.9%） | 19.4%（A→B） | 未过 |
| commit precision | ≥0.7 | 0.62 @ th=0.8（29 commits）；0.80 @ th=0.9（20 commits） | 未过/仅低覆盖 |
| hard5 top-1 | ≥9/23 | 3/23（A→hard5） | 未过 |

**G2 未通过。** 按计划停止 Track A 的集成/valid 提交；不运行 S2 dev 视频级；不提交 valid；control 54.40 保持。

---

## 4. 失败分析

### 4.1 GT-dedup 是最重要的实验陷阱

第4/5轮以及本轮早期的候选 bank 在去重时使用 GT IoU：

```text
correct = [c for c in cands if c["iou_gt"] >= 0.5]
rest = 其余按 pred_iou / color_sim / random 保留
return correct + top_pred + top_color + random
```

这会把每个事件的所有正确候选都保留下来（即使它的 pred/color 分数很低），而错误候选只保留高分/随机部分。于是：

- 事件级 ceiling 被抬高（400 候选即可 67–70%）；
- 正确候选与错误候选的可分性被人工放大，verifier 的 top-1 被显著高估（64.5% vs no-GT 19–22%）；
- 迁移到 no-GT 时分布完全变化，top-1 崩到 4–13%。

**建议**：后续所有“可部署”候选/verifier 评估必须使用 no-GT 去重；GT-dedup 只能用于诊断候选生成的理论上限，并在报告中明确标注。

### 4.2 候选生成：10–29 帧缺席与极小目标仍是短板

- no-GT 全量 340：1 帧 72.8%、2–4 66.3%、5–9 71.1%、**10–29 48.6%**、≥30 52.7%。
- <0.5% 面积 59.4%，0.5–2% 72.9%，≥2% 75.0%。
- 10–29 帧缺席最差（48.6%），与第4轮“10–29 帧缺席桶 IoU 最差”一致；极小目标仍是候选生成的主要失败源。
- 即使 no-GT 1,200，仍有约 1/3 的事件没有任何正确候选；oracle 上限 +10.55 无法转化为可部署收益。

### 4.3 选择：metadata 不足以区分“目标 vs 同类干扰物”

- no-GT 候选正例率仅 2–3%；正确候选的 pred_iou/color/area/dist 分布与高分干扰物大量重叠。
- 事件级 rank/z-score 能校正跨视频的绝对分差异，但不能创造新的身份信息；在 1,200 候选上，metadata 只能到 22.4% OOF / 19.4% 迁移。
- 增加训练事件（53→170）没有提升 top-1，说明特征可分行性已饱和。
- DINO CLS/patch 的简单 cosine 只有 26.1%；极小目标 crop 背景占比高，patch 特征被背景/上下文主导。
- 同类干扰物（同种动物、同色车辆、人群）在 RGB/DINO 空间非常接近；需要更强的 ReID/FPN/局部特征或轨迹级相对验证。

### 4.4 为什么“训练更多数据”不一定够

- no-GT shard A 170 事件 OOF top-1 22.4%，与 53 事件时的 22.6% 几乎相同；A→B 19.4%。
- GT-dedup 211 事件 top-1 64.5% 是“候选被筛过”的假象；no-GT 340 的最终 OOF 仍远低于 40%。
- 需要“更好的特征”（SAM2 FPN 1/4+1/8+1/16 描述子、DINO patch attention、ReID、外部 detector）而不是单纯更多 metadata 样本。

### 4.5 与第5轮负结果的关系

- 第5轮 D4/D5/D7 已证明 raw temporal IoU、颜色链、DINO 链平均不行；本轮进一步证明 raw DINO patch cosine 也不行。
- 第5轮 GridVer 在 image-grid 候选上 val top-1 26%、hard5 22%；本轮 no-GT 1,200 的 metadata 22.4% 与它量级一致。
- 说明：**选择瓶颈是稳定的、跨方法的**；不是某个阈值或某个模型的偶然失败。

---

## 5. 结论与建议

### 5.1 结论

1. 候选生成可以 scale：batch 化后 25–32s/事件；no-GT 1,200 全量 340 事件 any-correct **62.6%**，default-failure **47.2%**，hard5 **65.2%**。G1 通过；短/中缺席不再是瓶颈；10–29 帧缺席（48.6%）和 <0.5% 极小目标（59.4%）仍是。
2. GT-dedup 会严重高估候选 ceiling 与 verifier；迁移到 no-GT 后 top-1 从 64.5% 崩到 4–13%。后续必须使用 no-GT 口径。
3. no-GT 1,200 候选上，metadata-only verifier top-1 **22.4% OOF / 19.4% A→B**；DINO patch 简单融合 **26.1%**；均未达到 G2（top-1 ≥40%、commit precision ≥0.7）。
4. 因此本轮不集成 SAM2 推理器、不运行 S2 dev 视频级、不提交 valid；control **54.40** 保持。
5. 研究上的主要贡献是：**候选生成 scale + GT-dedup 泄漏的定量证据 + no-GT 选择的稳定负结果**。这比再提交一个负分 valid 更有价值。

### 5.2 下一步建议（按优先级）

1. **更强的身份描述子**：SAM2 FPN 1/4+1/8+1/16 多尺度描述子（IVer/GridVer 已在 400 候选上验证）、DINO patch-level attention/局部匹配、RGB ReID、外部 detector；重点提高极小目标的候选可验证性。
2. **更多 no-GT 训练事件**：从 train 628 pool 挖掘 1,000+ 事件，用 no-GT 1,200 候选训练 verifier；当前 170 事件已显示 metadata 饱和，需先解决特征可分行性。
3. **轨迹级相对验证**：W=3–6 影子传播 + 外观条件化轨迹分数 + 与默认轨迹相对比较；不要用 raw mask IoU（第5轮已证伪）。
4. **长缺席/极小目标专用策略**：10–29 帧缺席与 <0.5% 面积单独建桶，优先模板/ROI/AMG 候选；当前 any-correct 48.6%/59.4%，是最大候选缺口。
5. **安全提交/回滚**：只在轨迹确认后清理当前 object 记忆；raw repair 仍禁止。

### 5.3 对课程交付的建议

- 本轮不提交 valid，control 54.40 是最佳；报告把第6轮作为“候选生成 scale + 泄漏诊断 + 选择瓶颈负结果”章节，与第4/5轮形成完整的“oracle 上限—候选瓶颈—选择瓶颈”证据链。
- 不做课堂 deck（按用户要求）；研究报告与复现包作为主要交付。

---

## 6. 复现与资产

- 代码：`cim/experiments/v6/build_candidate_bank_v6.py`（batched 候选生成；`--dedup-no-gt --max-keep 1200`）；`/tmp/v6/train_verifier_v6c.py`、`train_verifier_v7.py`、`verifier_transfer.py`、`ceiling_stats.py`、`dino_patch_pilot.py`。
- 数据：`cim/results/v6/events/s2dev_events.json`（340 事件）；`cim/results/v6/candidates/`（shard A/B GT-dedup、no-GT、hard5 no-GT）；`cim/results/v6/patch_hard5.json`。
- 结果：`round6_experiment_log.md`；`decision_log_v6.md`；本报告。
- 环境：三机 m1/m2/m3；m1/m2 的 2000 端口 terminal 服务挂起，本轮改用 **7860 主应用 `/terminal` router** 与 **OpenCode 2004 `/pty` API** 控制；所有长任务用 `flock` + 日志，避免重复进程。
- 资产：第5轮 GridVer `cim/results/v5/gridver_v2.pt`；DINOv2 ViT-S/14 缓存；control zip `cim/results/v3/valid433_control.zip`。

---

## 7. 设备、分工与时间

| 角色 | 机器 | 职责 |
|---|---|---|
| A（主控/方法） | m1 | 候选生成 batch 化、verifier v6/v7、DINO patch pilot、报告 |
| B（数据/评测） | m2 | no-GT shard B、候选统计、GT-dedup/no-GT 对照 |
| C（交付/独立验证） | m3 | hard5 数据准备、DINO patch pilot、独立复跑与结果核对 |

- 时间：2026-12-14 03:00–06:30 CST（约 3.5h 有效实验；受平台 terminal 服务故障与旧进程清理影响）。
- 关键事件：03:00 G0；03:30 E1 batch 候选；04:00 GT-dedup 211 事件；04:20 no-GT hard5 65.2%；04:40 DINO patch 26.1%；04:50 no-GT 53 事件 22.6%/迁移 8.7%；05:30 no-GT 340 事件 ceiling 62.6%；06:00 A→B verifier 19.4%；06:10 G2 失败、转报告。

---

## 附录：关键数字速查

| 项目 | 数值 |
|---|---:|
| S2 dev 事件 / 视频 | 340 / 98 |
| GT-dedup 211 事件 any-correct | 67.3% |
| GT-dedup default-failure any-correct | 53.1% |
| GT-dedup ≥30 帧缺席 any-correct | 27.3% |
| GT-dedup <0.5% 面积 any-correct | 62.0% |
| **no-GT 340 any-correct** | **62.6%（213/340）** |
| **no-GT default-failure any-correct** | **47.2%（85/180）** |
| **no-GT hard5 any-correct** | **65.2%（15/23）** |
| GT-dedup verifier 211 OOF top-1 | 64.5% |
| GT-dedup → no-GT hard5 top-1 | 4.3%（1/23） |
| no-GT 170 OOF top-1 | 22.4% |
| no-GT A→B top-1 / top-5 | 19.4% / 30.0% |
| no-GT A→hard5 top-1 | 13.0%（3/23） |
| DINO patch 最好 top-1 | 26.1%（6/23） |
| 第5轮 D8 top-1 | 30.4%（7/23） |
| 最佳 valid | control 54.40（1104053） |
