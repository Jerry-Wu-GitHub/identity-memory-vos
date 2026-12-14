# 第7轮研究报告：BRIDGE —— 延迟锚点与双向修复的长期消失/重现诊断

> 日期：2026-12-14。作者：CV Group（单人操作 m1/m2/m3 三机）。
> 计划：`verimem_plan_v7.md`；实验记录：`round7_experiment_log.md`；决策：`decision_log_v7.md`；方法冻结：`method_freeze_v7.md`；复现：`v7_repro.md`。
> 性质：研究/诊断报告，不是期末课堂展示材料。官方 valid 仍保留 **control 54.40（submission 1104053）**，本轮不提交新的方法包。
> 设备：3 × NVIDIA L20 45GB，8 核 / 62GB 内存；数据/权重在 `/mnt/workspace`、临时数据在 `/tmp`。

---

## 摘要

第6轮（VERITAS）证明：在重现第一帧从 1,200 个 no-GT 候选中选 1 个是稳定的硬瓶颈（metadata top-1 19.4%，DINO patch 26.1%，v5 最好 30.4%）。第7轮（BRIDGE）换了一个问题表述：

> 不在信息量最低的“重现第一帧”做选择，而把重捕获推迟到目标更可见、更稳定的“延迟锚点” t_a，用少量身份条件化提案选锚点，再用反向传播把锚点桥接回重现帧。

本轮完成四组实验：

1. **E1 未来恢复诊断**：S2 dev 340 个重现事件中，重现帧 IoU<0.1 的 180 个事件里，**68 个（37.8%）** 在 20 帧内 baseline 自己恢复到 IoU≥0.5（hard5 7/15 = 46.7%）。D1 通过。
2. **E2 延迟锚点 oracle**：在延迟锚点 t_a 注入 GT mask，反向传播填回 [reappear, t_a]。S2 dev video-level J&F **72.09→77.57（+5.47）**、reappear **45.74→62.59（+16.85）**；object-level J&F 82.07→84.90（+2.83）、reappear 56.01→68.05（+12.04）；**90 胜/8 负/2 平**，无单视频跌幅 >2pt；最好 +36.43（l0ek62ei）、+27.46（uggvrwfr）、+27.23（czo7tdq5）。D2 通过：延迟锚点上限很强。
3. **E3 baseline 自锚点**：用 baseline 自己在 t_a 的 mask 做锚点（t_a 选 baseline IoU 最高且 ≥0.5 的帧，否则 skip）。S2 dev 223 事件修复、117 skip；video-level J&F **72.09→72.68（+0.59）**、reappear +1.76、disappear −0.16；45 胜/22 负/33 平，无 >2pt 跌幅；只保留约 **11%** 的 oracle 增益。hard5 J&F +0.12、disappear −2.38。D3 未通过：自锚点安全但增益太小，且缺少缺席守卫。
4. **E4a 身份条件化模板提案**：first-frame GT / last-seen 模板 + NCC + SAM2 mask/point prompt。hard5 weak 事件 6/9（66.7%）可达锚点 IoU≥0.5（小样本）；但 S2 dev 全量 340 事件中 baseline anchor≥0.5 为 223/340（65.59%），weak 117 事件的提案 oracle-best 仅 **9.4–12.0%**；用可部署脚本保存的 117 个 weak 提案锚点仅 **8 个（6.84%）** 达 IoU≥0.5（mean 0.0695）。D4 未通过：锚点身份/质量仍是硬瓶颈。

**结论**：延迟锚点 + 反向桥接的 oracle 上限很强（+5.47 video J&F / +16.85 reappear），且对 100 个视频中 90 个有正收益，验证了“换帧”的方向；但 baseline 自锚点和模板提案都无法提供足够高精度的锚点。按计划停止 Track A 集成/valid 提交，保留 control **54.40**。本轮主要贡献是**把长期消失/重现的瓶颈从“选候选”进一步精确定位到“延迟锚点的身份/质量生成”**，并给出了可复现的延迟锚点 oracle 上限与提案锚点精度证据。

---

## 1. 背景与第7轮问题

### 1.1 六轮结论（简要）

- 第1轮 CIM：负原型 + 局部重检测在灾难 ID-switch 上有效（36cc 1.25→16.44；2bc0 +20.39），但全量开启伤健康拥挤视频（S1 dev −0.78）。
- 第2轮 TrustGate：视频级失败检测能止损（655 合并 67.318 vs B0 67.261），但 valid 54.07 < baseline 54.35。
- 第3轮 VeriMem v3：官方特征 IVer AUROC 0.855，但 valid 6 个切换净 −0.12；control 54.40。
- 第4轮 VeriMem-R：oracle per-object +10.55 / reappear +28.74，但可部署 A6 71.60（−0.49）、A7 71.08（−1.01）；候选生成是瓶颈。
- 第5轮 TRACE/GridVer：5 个困难视频事件级 ceiling 13.8%→约 70%，但最好 top-1 30.4%；选择/身份验证是新的硬瓶颈。
- 第6轮 VERITAS：no-GT 1,200 全量 340 事件 any-correct 62.6%，但 no-GT 选择 top-1 19.4%、DINO patch 26.1%；GT-dedup 泄漏被定位；G2 未过。

### 1.2 第7轮问题

1. 把重捕获从“重现第一帧”推迟到“延迟锚点”后，oracle 上限还剩多少？
2. baseline 自己的后程恢复能否作为锚点，把多少 oracle 上限变成可部署收益？
3. 少量身份条件化模板提案（mask prompt/point）能否在 weak 事件上达到锚点 precision ≥0.7？

### 1.3 预注册判据（摘要）

- D1：失败事件 20 帧内恢复率 ≥30%。
- D2：延迟锚点 oracle S2 dev J&F ≥+3 或 reappear ≥+10。
- D3：baseline 自锚点 ≥+1.0 J&F 且保留 ≥1/3 的 D2 增益。
- D4：锚点 precision ≥0.70、coverage ≥30%。
- 红线：不提交未过 gate 的 valid；control 54.40 保底；不使用 GT-dedup。

---

## 2. 方法

### 2.1 事件与数据

- 事件：`s2dev_events.json`，340 个 GT 重现事件 / 98 视频；hard5 5 视频 / 23 事件。
- baseline 逐帧预测：`/tmp/v4/a3_s2dev`（A3 V-CIM 0 切换 = B0），100 视频；与事件 metadata 的 IoU 核对误差 0.0。
- GT：`/tmp/formal377/train/Annotations`；帧：`/tmp/formal377/train/JPEGImages`。

### 2.2 E1 未来恢复诊断

对每个事件，计算重现帧 IoU 与之后 20 帧 IoU；`recovered_k` = 重现帧 IoU<0.1 且 k 帧内任一帧 IoU≥0.5。

### 2.3 E2/E3 延迟锚点修复

- 锚点帧 t_a：在 [rf, rf+20] 内，取 baseline IoU 最高且 GT 面积 ≥0.2% 的帧（fallback 最大面积）。
- 锚点 mask：E2 用 GT；E3 用 t_a 的 baseline 预测，并要求 baseline anchor IoU ≥0.5，否则 skip。
- 反向传播：把 [rf, t_a] 的帧反转，以 t_a 锚点 mask 初始化 SAM2；反向传播回 rf。
- 合并：只替换目标 object 在 [rf, t_a] 的 mask；其他 object/帧保持 baseline。输出 100 视频齐全（无事件视频用 baseline symlink 补齐）。
- 未实现缺席守卫（本轮为诊断）；hard5 disappear 下降与此有关。

### 2.4 E4a 模板提案

- 模板：first-frame GT mask（one-shot 可用）和 last-seen GT / last-seen baseline pred mask。
- NCC：gray CCOEFF 0.6 + gradient CCOEFF 0.4；尺度 {0.5,0.75,1.0,1.33,1.77,2.0}；local radius 250；top-1 峰。
- 候选：把模板 mask 平移到峰位置（NCC mask）作为 prompt；SAM2 mask prompt + point 解码；point-only multimask。
- 选择：探针中每源按 NCC 取最佳尺度；最终 anchor 保存脚本在 first/lastpred 源间按 NCC 取 top-1；发现 SAM2 pred_iou 会在错误尺度上过自信，不能用于尺度/源选择。

---

## 3. 结果

### 3.1 E1（D1 通过）

| 指标 | 数值 |
|---|---:|
| 事件 / 视频 | 340 / 98 |
| 重现帧 IoU<0.1 | 180 |
| 5 / 10 / 20 帧内恢复 | 50（27.8%）/ 63（35.0%）/ **68（37.8%）** |
| hard5 失败 / 20 帧恢复 | 15 / 7（46.7%） |
| absent 10–29 失败 / 20 帧恢复 | 54 / 14（25.9%） |
| 面积 <0.5% 失败 / 20 帧恢复 | 154 / 61（39.6%） |

### 3.2 E2（D2 通过）

| 集合 | 口径 | J&F | reappear | disappear | 胜/负/平 |
|---|---|---:|---:|---:|---:|
| hard5（5 视频） | video | 59.51→60.60（+1.09） | 34.90→44.85（+9.95） | 69.03→65.81（−3.21） | 4/1/0 |
| S2 dev（100 视频） | video | 72.09→**77.57（+5.47）** | 45.74→**62.59（+16.85）** | 83.44→83.76（+0.33） | **90/8/2** |
| S2 dev（100 视频） | object | 82.07→84.90（+2.83） | 56.01→68.05（+12.04） | 88.37→88.58（+0.21） | — |

- hard5 事件级：15/23 改善、0 变差、8 持平；mean Δ gap +0.257。
- S2 dev 最好视频：l0ek62ei +36.43、uggvrwfr +27.46、czo7tdq5 +27.23、1wga7gtu +27.14、49s7f9p4 +25.46；最差 xzl5r5wi −1.77；无 >2pt 跌幅。

### 3.3 E3（D3 未通过）

| 集合 | 口径 | J&F | reappear | disappear | 胜/负/平 |
|---|---|---:|---:|---:|---:|
| S2 dev（100 视频） | video | 72.09→72.68（+0.59） | 45.74→47.50（+1.76） | 83.44→83.28（−0.16） | 45/22/33 |
| S2 dev（100 视频） | object | 82.07→82.38（+0.31） | 56.01→57.13（+1.12） | 88.37→88.31（−0.06） | — |
| hard5（5 视频） | video | 59.51→59.63（+0.12） | 34.90→34.45（−0.45） | 69.03→66.65（−2.38） | 2/2/1 |

- 223 repaired / 117 skipped；只保留 E2 oracle 的约 11% 增益。
- hard5 事件级：4 改善/0 变差/10 持平；mean Δ gap +0.0385。
- S2 dev 最好：1yywsruc +12.71、k8w3vjn1 +6.18、7jwolo4g +5.76、vr10gy9y +4.67、fom0ccgy +3.58；最差 xzl5r5wi −1.88。

### 3.4 E4a（D4 未通过）

| 指标 | hard5（23） | S2 dev（340） |
|---|---:|---:|
| baseline anchor IoU≥0.5 | 14/23（60.9%） | 223/340（65.59%） |
| baseline anchor mean IoU | 0.553 | 0.602 |
| weak 事件数（baseline<0.5） | 9 | 117 |
| weak 提案 oracle-best mask prompt ≥0.5 | 6/9（66.7%） | 11/117（9.4%） |
| weak 提案 oracle-best point any ≥0.5 | 6/9（66.7%） | 14/117（12.0%） |
| 全量 oracle-best mask prompt ≥0.5 | 43.5% | 20.88% |
| 全量 oracle-best point any ≥0.5 | 43.5% | 26.18% |
| 可部署保存脚本 weak anchor ≥0.5 | — | **8/117（6.84%）** |

- hard5 的 6/9 是小样本偏差，不能外推到全量；全量 weak 只有约 1/10 的提案锚点可用。
- 保存脚本（first-frame GT + last-seen baseline pred，NCC 选源/尺度，SAM2 mask prompt）117 weak 中 8 个 good：d7o12qjx、qmn6zqgq、0zp43ehc×3、ssi88irj、3k6x255n f485、hy97dn1d。
- 选择校准：`pred_mask≥0.8` 时 weak precision 仅 0.136（recall 1.0）；NCC good/bad mean 0.418/0.425，无可分性；SAM2 pred_iou 会在错误尺度上过自信（0zp：scale 0.5 pred 0.95/IoU 0；scale 1.33 pred 0.81/IoU 0.94）。

---

## 4. 失败分析

1. **延迟锚点方向是对的，但 GT 锚点不可部署**：E2 +5.47 video J&F 证明“如果在足够好的帧注入足够好的锚点，反向传播能修复大量重现帧”；问题在于如何得到足够好的锚点。
2. **self-anchor 只保留 11%**：E1 的 37.8% 恢复率说明 baseline 偶尔能恢复；但恢复帧的 mask 质量/稳定性不足，反向传播只能带来 +0.59；而且 117 个失败事件没有可用自锚点。
3. **模板提案在 hard5 上看起来有效，全量崩溃**：hard5 weak 6/9 是因为 0zp 等事件第一帧模板外观非常稳定；全量 S2 dev 的 117 weak 事件中，绝大多数存在严重形变/遮挡/极小目标/背景相似，模板 NCC + SAM2 mask prompt 无法定位或分割正确对象。
4. **SAM2 predicted IoU 不是可靠选择器**：在错误尺度上 pred_iou 可高达 0.95，而 mask IoU=0；选择尺度/源必须依赖模板 NCC/外观或更强的身份验证器。
5. **缺席守卫缺失**：E3 hard5 disappear −2.38 说明反向传播可能填补真实缺席帧；集成前必须加缺席守卫/存在性分类。
6. **覆盖不足**：即使有 117 个 weak 事件，提案只在 8 个上 IoU≥0.5；需要更强的检测/ReID/多模板/更高分辨率或外部先验，才能把 anchor precision 推到 0.7。

---

## 5. 结论与建议

### 5.1 结论

1. **D1 通过**：37.8% 的失败事件在 20 帧内 baseline 自恢复（hard5 46.7%）。
2. **D2 通过**：延迟锚点 oracle 在 S2 dev 上 video J&F **+5.47**、reappear **+16.85**，90/100 视频改善、无 >2pt 跌幅；延迟锚点 + 反向桥接是有效的上限方向。
3. **D3 未通过**：baseline 自锚点只有 +0.59 video J&F（~11% oracle）；hard5 disappear −2.38，缺少缺席守卫。
4. **D4 未通过**：S2 dev weak 事件（117）上模板/mask prompt 提案仅 8 个 anchor IoU≥0.5（6.84%），远低于 0.70；hard5 6/9 不可外推。
5. 按计划停止 Track A 集成/valid 提交；control **54.40（1104053）** 保持。

### 5.2 下一步建议（按优先级）

1. **锚点身份/质量生成**：first+last-seen 多模板 + 更高分辨率 ROI + 检测/ReID/外部先验；先把 weak 事件的 anchor precision 从 ~7% 提到 ≥40–50%（再谈 0.7）。
2. **更强验证器**：用 FPN 1/4+1/8+1/16 多尺度描述子 + DINO patch + 负原型训练 no-GT verifier（Track V）；但需要重新解码候选 mask，成本高；建议先在 hard5+S2 dev 200 事件上做 pilot。
3. **缺席守卫/安全集成**：任何反向修复都必须加 presence/absence guard，避免 disappear 下降；per-object 修复和 rollback 保留。
4. **如果继续有效**：过 D4/G3/G4 后再考虑 valid；否则把本轮诊断（延迟锚点 oracle 上限 + 自锚点保留比例 + 提案精度）作为期末报告/负结果章节。

---

## 6. 复现与资产

- 代码：`cim/experiments/v7/`（m1 `/tmp/v7/`）。
- 结果：`/mnt/workspace/cv_group/cim/results/v7/{diag,metrics,proposals}/`。
- 详细记录：`round7_experiment_log.md`、`decision_log_v7.md`、`method_freeze_v7.md`、`v7_repro.md`。
- 设备：3 × NVIDIA L20 45GB，8 核 / 62GB；m1 主实验，m2/m3 环境与后续分片备用。
- 本轮未运行 test/valid；valid 保留 control 54.40。
