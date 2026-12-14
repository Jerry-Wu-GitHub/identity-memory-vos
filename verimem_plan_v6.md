# 第6轮研究计划：VERITAS —— 验证优先的长期消失/重现重捕获（收口与交付轮）

> 输入：第1轮 `cim_memory_recovery_report.md`、第2轮 `trustgate_cim_v2_report.md`、第3轮 `verimem_experiment_report_v3.md`、第4轮 `round4_research_report.md` / `round4_experiment_log.md`、第5轮 `round5_research_report.md` / `round5_experiment_log.md`，以及 `decision_log_v5.md`、`method_freeze_v5.md`、`v5_repro.md`、`README.md`。
>
> 预算：**60 小时墙钟，3 × NVIDIA L20（45GB 显存，nvidia-smi 口径 48GB；8 核 / 62GB 内存；除 `/mnt/workspace` 外约 59GB 磁盘）**，通过 `host1/host2/host3` 的 2000（终端）/2001（文件）/2002（监控）端口统一操作。
>
> 纪律：本文件只写计划；执行期新增 `decision_log_v6.md`、`method_freeze_v6.md`、`v6_repro.md`、`round6_experiment_log.md`；任何阈值/结构改动必须登记并保留旧版本；valid 保留 **control 54.40（submission 1104053）** 作为保底最佳提交。
>
> 结论先行：第6轮不再扩大方法面，只做一件事——**把“候选存在”变成“身份可信的提交”**。如果做不到，回退到 TrustGate + CIM，保住 control 54.40，并把五轮负结果整理成可交付的期末报告与课堂展示。

---

## 0. 一页摘要

### 0.1 五轮走到哪里

| 轮次 | 方法 | 主要正信号 | 主要负信号 | 官方 valid |
|---|---|---|---|---|
| 第1轮 | CIM v1：负原型 + 局部重检测 | 36cc4055 1.25→16.44；2bc0bba4 +20.39；dev60 58.706（+0.276） | 健康拥挤视频误切换（S1 dev −0.78）；valid 53.58 | 53.58（1099256） |
| 第2轮 | TrustGate：视频级失败检测 | 655 合并 67.318 vs B0 67.261；S1 dev 恢复 51.011；valid 比 CIM 高 0.49 | 仍低于强 baseline 54.35；检测器精度有限 | 54.07（1102394） |
| 第3轮 | VeriMem v3：官方特征 IVer | 官方特征 IVer AUROC 0.855（零样本 0.849）；dev60 比 CIM 高 +0.013 | valid 上 6 个 verifier 切换净效果 −0.12 | 54.28（1104039）；control 54.40（1104053） |
| 第4轮 | VeriMem-R：长期消失/重现 | Oracle per-object **+10.55**（reappear +28.74）；多尺度候选把候选天花板 6.18%→11.51% | 可部署 A6 **71.60（−0.49）**；A7 **71.08（−1.01）**；保守 V-CIM 路径完全惰性 | 未提交；control 54.40 保持 |
| 第5轮 | TRACE/GridVer：候选生成 + 选择 | 5 个困难视频事件级候选 ceiling 13.8%→**约 70%**；DINO 融合 top-1 **30.4%**；DINO 融合 top-5 recall 72.7% | 选择/身份验证是硬瓶颈；top-1 未达 40%；学习式 reranker、时序/颜色/链平均均负 | 未提交；control 54.40 保持 |

**一句话总结**：负证据恢复（CIM）与视频级止损（TrustGate）已经有机制级正例；长期消失/重现的 oracle 上限很大（+10.55），候选生成已能从 13.8% 提到约 70%（5 个困难视频），但**“候选是否为目标”的身份验证/选择仍是未解瓶颈**。第6轮必须正面解决它，否则就收口交付。

### 0.2 第6轮要回答的三个问题

1. **候选生成能否 scale**：第5轮的 70% 只统计了 5 个困难视频/23 个事件；在 S2 dev 全部 340 个 GT 重现事件上，用同一套“模板 NCC + dense grid + ROI 放大”能到多少？如果全量仍 <25%，候选生成仍是主瓶颈；如果 ≥30%，则选择/验证就是主瓶颈。
2. **身份验证能否被“更强特征 + 更多训练事件 + 相对校准”推过安全线**：DINOv2 patch-level 特征、同视频硬负样本、事件级对比/排序损失、候选池内归一化，能否把 held-out top-1 提到候选 ceiling 的 60%、commit precision ≥0.7？
3. **轨迹级确认能否把候选变成安全视频收益**：W=3–4 影子传播 + 外观条件化轨迹分数 + 与默认轨迹的相对比较 + per-object 修复/回滚，能否在 S2 dev 上做到 reappear ≥B0+0.5、无单视频跌幅 >5pt，并至少修复 3 个典型视频？

### 0.3 目标与成功分层

| 层级 | 判据 |
|---|---|
| **最低成功（必须）** | 期末报告 / 课堂展示 / 复现包齐全；五轮结果与负结果如实披露；S1 dev、dev60 无实质回退；valid 保留 control **54.40**；至少 3 个典型场景有清晰定性对比（含失败案例） |
| **目标成功** | VERITAS 在 S2 dev：J&F ≥72.09、reappear ≥46.24、无单视频跌幅 >5pt；事件级 commit precision ≥0.7；至少 3 个 hard5 视频改善 ≥2pt；S1 dev/dev60 不回归 |
| **冲刺成功** | S2 dev reappear +1.0 以上；valid ≥54.40 并替换 control；至少 5 个典型场景出现可展示的正例；报告形成完整“诊断—方法—负结果—部署建议”闭环 |

> 命名约定：**Track A = 研究冲刺（VERITAS）**；**Track B = 交付（报告/展示/复现）**。角色 A/B/C（m1/m2/m3）是机器分工，不等同于 Track A/B。

### 0.4 主终点、红线与提交策略

- **主终点**：S2 dev 的 **reappear J&F**；并行主终点：事件级 **commit precision**（安全提交的精度）。
- **次要终点**：S2 dev 整体 J&F、S1 dev、dev60、hard5 case-level Δ、候选 ceiling、changed-frame rate。
- **红线**：
  - 不在 valid 上做阈值搜索；不为 leaderboard 反复试探。
  - G1/G2/G3 未通过不进入确认集/valid 方法包。
  - 不提交 raw repair；per-object 修复只在轨迹确认后启用。
  - 不做 SAM2 全量微调、RL 记忆控制器、多路径记忆树；不重复前人 crop/LoRA/多记忆槽路线。
  - valid 本轮最多 **1 次方法包提交**；只有 ≥54.40 才替换 control。
  - 所有 test 集只在冻结后评一次；S2 dev 只作 dev，不宣称无偏 test。
- **提交策略**：control **54.40（1104053）** 是保底；baseline **54.35（1102402）** 是第二保险。若 VERITAS 未过 G3/G4，不提交；最终报告把 VERITAS 作为诊断/负结果章节。

---

## 1. 五轮证据与第6轮判断

### 1.1 关键数字

**官方 valid（433 视频 / 66,526 帧）**

| 提交 | 方法 | J&F | 备注 |
|---|---|---:|---|
| 1099071 | 官方 Large + RCMS baseline | 54.33 | 管线正确性验证 |
| 1099256 | CIM v1（gate2） | 53.58 | −0.75 |
| 1102402 | baseline 重跑 | 54.35 | 第二保险 |
| 1102394 | TrustGate | 54.07 | 比 CIM 高 0.49，比 baseline 低 0.28 |
| 1104039 | v3 accept 0.5（6 切换） | 54.28 | 同 run 6 切换净 −0.12 |
| **1104053** | **control（同 run 6 切换换回 baseline）** | **54.40** | **最佳** |

valid 指标拆解（baseline）：J 52.38 / F_new 56.31 / disappear 66.90 / **reappear 33.26**。reappear 是最大指标缺口。

**S2 dev（100 视频 / 218 目标 / 13,481 帧）**

| 变体 | J&F | Δ | reappear | disappear | 胜/负/平 |
|---|---:|---:|---:|---:|---:|
| B0 | 72.09 | — | 45.74 | 83.44 | — |
| Oracle，all-object 清理 | 81.87 | +9.78 | 73.90 | 83.30 | 64/12/24 |
| **Oracle，per-object 清理** | **82.64** | **+10.55** | **74.48（+28.74）** | 83.81 | **70/5/25** |
| Oracle，per-object，仅缺席≥5 | 78.15 | +6.06 | 64.37 | 82.52 | 44/5/51 |
| 可部署 A6（多尺度+selector+W=3） | 71.60 | −0.49 | 45.06 | — | 1/5/94 |
| A7（A6 + raw repair） | 71.08 | −1.01 | — | — | 1/8/91 |

**重现事件与候选诊断**

| 指标 | 数值 |
|---|---:|
| S2 dev GT 重现事件数 | 340 |
| 缺席长度 mean / median / p90 / max | 15.2 / 4.5 / 55 / 114 帧 |
| 重现 GT 面积 mean / median / <0.5% 比例 | 0.53% / 0.13% / **76.8%** |
| 基线重现帧 IoU mean / median / <0.1 比例 | 0.383 / 0.00084 / **52.9%** |
| 基线缺席帧空率 | 88.2% |
| 1/16 单尺度候选：候选正确率 / 含正确候选 trigger | 3.53%（632/17,913）/ 6.18%（369/5,971） |
| 多尺度 1/16+1/8+1/4：候选正确率 / 含正确候选 trigger | 3.82%（3,421/89,565）/ **11.51%（687/5,971）** |
| 340 事件 ±2 帧事件级 any-correct | **13.8%**（default-failure 16.7%，32/192） |
| 5 个困难视频 23 事件：模板+grid+ROI ceiling | **16/23（69.6%）** |
| GridVer 验证 top-1 / top-5 | 26% / **73%** |
| GridVer hard5 迁移 top-1 / top-5 | 22% / 30% |
| 第5轮最好可部署 top-1（D8：stride24 + DINO 融合） | **7/23（30.4%）**，top-5 34.8% |
| D6 DINO 融合 top-5 recall | **8/11（72.7%）** |
| D9 pool 学习式 reranker | hard5 AUC 0.934/0.892，但 top-1 5–6/23 |

### 1.2 六条硬结论

1. **负证据是有效的，但收益稀疏**：去掉负原型后 36cc4055 的增益完全消失；CIM 的价值在“极端失败恢复”，不是普适提分器。
2. **TrustGate 能止损、不能提分**：655 合并 67.318 vs B0 67.261（+0.057，CI [−0.004,+0.147]）；valid 54.07 < 54.35。门控消除了 CIM 在健康视频上的净回退，但没把稀疏恢复变成平均增益。
3. **绝对单帧 verifier 不可靠**：v3 在 valid 上 6 个实际切换净 −0.12；GT visible mask 自身只有 50.7%/74.8% 能过 IVer 的 0.5 阈值；IVer-D 对 dense grid 候选 AUC 0.473（分布外）。
4. **Oracle 上限真实且大**：per-object 完美重捕获 +10.55 J&F / +28.74 reappear；all-object 清理只有 +9.78 且有 12 个负例，**per-object 修复是多目标不受伤的必要条件**。
5. **候选生成可改，但选择是新的硬瓶颈**：第5轮把 5 个困难视频的事件级 ceiling 从 13.8% 提到约 70%，但最好 top-1 只有 30.4%；raw temporal IoU、颜色链、DINO 链、pool 学习式 reranker 都没有把“候选存在”转成“安全 top-1”。
6. **交付欠账是最大评分风险**：课程评分中定性展示 20 分、期末报告 30 分，合计 50 分；valid 只占 10 分。第5轮按用户要求未做课堂 deck；虽然已有 `round5_research_report.md` 的五轮总结，但课堂展示素材、gallery 与复现包仍需整合。第6轮必须并行 Track B，不能再次只交机制验证。

### 1.3 第6轮假设与判定

| 编号 | 假设 | 对应实验 | 判定 / Gate |
|---|---|---|---|
| **H1** | 第5轮的模板+grid+ROI 候选生成能 scale 到 S2 dev 340 事件，事件级 any-correct ≥25%（目标 30–40%） | E1、D1 | 若 <20% → 候选生成++ 6h；若仍 <20% → 停止 Track A，转交付 |
| **H2** | DINOv2 patch-level + 同视频硬负样本 + 事件级对比/排序，能把 held-out top-1 提到 ceiling 的 60%、commit precision ≥0.7 | E2、E3、D2 | 若 top-1 <0.5×ceiling 或 commit precision <0.6 → 特征阶梯/校准 6h；若仍失败 → 停止 Track A |
| **H3** | W=3–4 影子轨迹 + 外观条件化轨迹分数 + 与默认轨迹相对比较，比单帧 verifier 的 top-1 提高 ≥5pt，并降低错误 commit | E4、D3 | 若没有提升 → 放弃轨迹层，改用单帧 verifier + 保守 commit + 视频级 abstain |
| **H4** | per-object 安全提交 + 回滚能把候选 ceiling 转成视频级收益：S2 dev J&F ≥72.09、reappear ≥46.24、无 >5pt 单视频跌幅、至少 3 个 hard5 视频 +2pt | E5、E6、D4 | 若有害 → 停止，保留 TrustGate+CIM；若安全但中性且有 ≥3 个 case 改善 → 只做定性交付，不提交 valid |
| **H5** | 上述收益能在 S1 dev/dev60/官方 valid 上至少不回归 | E7、E8、D5 | S1 dev ≥51.0、dev60 ≥58.4、无 >0.5 回归；valid ≥54.40 才替换 control |

> **分析预注册**：主终点为 S2 dev reappear J&F；安全指标为单视频 Δ<−5pt 的数量、changed-frame rate、commit precision、re-lost rate。所有阈值只在 train/val 或 S2 dev/S1 dev 上决定；test/valid 只评一次；报告全部结果（含负结果），不只报好结果。

---

## 2. 方法：VERITAS

### 2.1 总览

**VERITAS = Verification-first Event-level Re-acquisition with Identity-aware Trajectory And Selection**。它是第4/5轮“候选生成 + 选择”路线的直接延续，不改变 SAM2 主轨迹，只在事件级增加“候选生成 → 身份验证 → 轨迹确认 → 安全提交”。

```text
输入：视频 + 首帧 GT mask（多目标逐 object）
每帧 t、每个 object o：
  1) 默认 SAM2/RCMS 传播 → mask、object score、IVer v_def
  2) TrustGate 视频级失败检测（只在可能失败的视频上启用）
  3) 事件状态机：STABLE / SUSPECT / ABSENT / REACQUIRE / CONFIRM / ROLLBACK
  4) REACQUIRE：
     a) 模板 bank（首帧 GT、last-seen GT、长期 anchor）
     b) 模板 NCC + dense point grid + ROI crop → 候选（per-object 隔离）
     c) DINOv2 patch-level + SAM2 FPN 特征 → 候选描述子
     d) 事件级对比验证器 → top-k
  5) CONFIRM：
     a) top-k 候选各自 W=3–4 影子传播
     b) 外观条件化轨迹分数 + 与默认轨迹相对比较
     c) 通过 margin / 稳定性 / 存在性 → commit；否则 abstain
  6) commit：
     a) 回填确认 mask
     b) per-object 清理污染记忆（只清当前 object）
     c) 若 3 帧内分数下降 → rollback
  7) 更新模板 bank / 负原型 / anchor
```

设计原则：

- **候选生成已经够用**：第5轮证明模板+grid+ROI 能把 5 个困难视频的事件级 ceiling 提到约 70%，第6轮先把它在 340 事件/全量 S2 dev 上验证，不盲目换生成器。
- **身份验证是主攻**：单帧绝对分、颜色、形状、pred IoU、raw temporal IoU 都已被证伪；必须用**更强外观特征 + 事件级相对校准 + 轨迹级比较**。
- **安全优先**：不能确定就不切换；per-object 修复只在确认后启用；任何可疑提交都可回滚。
- **训练-free 主轨迹**：SAM2 权重不动；只离线训练轻量 verifier/ranker（<1M 参数），推理时可选关闭，关闭即逐位回退 B0。

### 2.2 M1：事件挖掘与候选 bank

#### 2.2.1 从 train 挖掘真实重现事件

第5轮的训练数据只有 628 pool 的 47 个视频 / 65,346 候选 / 1,164 正例（D9），正例率 1.8%，且 hard5 迁移失败。第6轮把训练事件扩大 20–30 倍：

- 在 MOSEv2 train（3,664 视频 / 7,629 目标 / 304,017 帧）上，对每个目标定义：
  - **presence**：GT mask 面积 > 0；
  - **absence interval**：连续 ≥5 帧无 GT（或面积小于极小阈值）；
  - **reappearance event**：缺席后第一个 GT 面积 > 0 的帧；
  - **last-seen frame**：缺席前最后一个可见帧；
  - **event window**：reappear ±2 帧。
- 分层采样：缺席长度 {5–9, 10–29, ≥30} × 重现面积 {<0.5%, 0.5–2%, ≥2%}；每视频最多 5 个事件；目标 **1,000 个 train 事件，来自 250–300 个视频**。
- 训练/验证拆分：按视频哈希 80/20；验证集只用于选阈值/早停，不参与训练。
- 额外保留 340 个 S2 dev 事件作为 **dev**（不训练）；hard5 23 事件作为 **stress test**（不调参）。

#### 2.2.2 默认轨迹缓存

为了让 verifier 看到“默认轨迹是否已经失败”的信号，需要在训练视频上缓存 B0 输出：

- 对 250–300 个训练视频跑零样本 SAM2.1-L（三机分片），保存逐帧 mask（RLE）、object score、空 mask 率、面积、IoU head；
- 对每个事件帧，默认 mask 与 GT 的 IoU 作为“default 是否正确”的标签；
- S2 dev 的 B0 输出可直接复用第4轮 `cim/results/v4/metrics/base_s2dev` 或第5轮缓存，避免重复计算。

#### 2.2.3 候选生成

沿用第5轮已经验证有效的三路候选，并加 per-object 隔离：

| 候选源 | 参数 | 作用 |
|---|---|---|
| 模板 NCC | 灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4；尺度 {0.5, 0.75, 1.0, 1.33, 1.77, 2.0}；last-seen / first-frame 模板 | 高精度定位（命中时 mask IoU 0.8+） |
| 全帧 dense point grid | stride 24（必要时 32）；局部 radius 200；point prompt 解码 multimask | 覆盖小目标/模板失败 |
| ROI crop grid | crop 400→1024；stride 64 | 极小目标（<0.5%） |
| 默认 refine | 默认 mask 作为 mask prompt 的 refine 候选 | 保留“默认已经对”的选项 |

后处理：

- 去重：mask IoU >0.7 视为重复，保留分数更高的；
- per-object 隔离：候选若与其他目标的当前/首帧 mask 重叠 >0.5，降权或删除；多目标视频按 object 独立生成候选，不共享候选池；
- **负证据只作软特征**：候选生成阶段只保留 object-presence 软门控，不沿用 CIM 的负证据/面积/运动硬门控。第4轮已出现正确候选因 `neg_redetect=0.713 > 0.60` 被提前拒绝（3k6x255n f102），因此负原型相似度、面积、运动只进入 verifier 的特征，不在候选生成阶段硬拒绝；
- 每事件保留 **top 200** 候选（按 source 配额 + pred IoU/面积/距离），存 RLE mask、bbox、面积、质心、source、pred IoU、object score、模板相似度、默认 IoU；
- 训练事件额外存 GT IoU（只用于训练/验证，不进入推理）。

#### 2.2.4 候选 ceiling 判定

在 S2 dev 340 事件上统计：

- trigger ±2 覆盖率（第5轮已 90.6%，不作为主攻）；
- 事件级 any-correct（IoU≥0.5）；
- default-failure 子集 any-correct；
- 按缺席长度/面积分层。

**Gate G1**：S2 dev any-correct ≥25%（目标 30–40%）、hard5 ≥60%、default-failure ≥20%。若 <25%，先做 6h 候选生成++（ROI 更细、AMG、模板多尺度）；仍 <20% 则停止 Track A。

### 2.3 M2：身份表征

#### 2.3.1 为什么需要 patch-level 特征

第5轮的 DINOv2 ViT-S/14 **CLS cosine** 只带来小幅正信号（融合 top-1 26.1%、top-5 72.7%）。原因：

- 重现目标 76.8% 面积 <0.5%，CLS token 被背景/上下文主导；
- 同类干扰物（同种动物、同色车辆、人群）在 CLS 空间非常接近；
- 目标形变后，全局外观变化大，但局部部件/纹理仍有稳定线索。

因此第6轮使用 **patch-level + 多模板 + 硬负样本**，而不是只换一个更大的 CLS 模型。

#### 2.3.2 DINOv2 patch-level 特征

- 模型：`dinov2_vits14`（已缓存，84MB）；若 G2 失败，按阶梯升级 `dinov2_vitb14` / `dinov2_vitl14` / `*_reg` 变体。
- 输入：目标 bbox crop（context ×1.2 和 ×1.5 两档）；候选 crop 背景置为前景均值（沿用第5轮 D6 的做法）。
- 特征：
  - CLS token（全局）；
  - mask 内 patch token 的 masked average / max；
  - 4×4 局部 patch 网格的均值描述子；
  - 多模板（首帧 GT、last-seen GT、长期 anchor）的逐块 cosine；
  - 双向匹配：候选→模板、模板→候选的 patch 最近邻相似度（抑制“候选只匹配到背景”的情况）；
  - 负原型相似度：同视频其他目标、背景 hard-negative、默认 mask（缺席时）的最大 cosine。
- 维度控制：所有特征先 L2 归一化，再拼接；总维度控制在 ~2,000 以内，避免小样本过拟合。

#### 2.3.3 SAM2 FPN 描述子

保留第2/3轮的 IVer 输入作为互补通道：

- 1/4（32ch）、1/8（64ch）、1/16（256ch）的 mask-mean / ring-mean / bbox-mean；
- 与首帧/ last-seen 模板的逐块 cosine；
- 几何：log 面积、面积比、bbox 宽高、质心位移、object score、IoU head；
- 负原型 max/top2。

DINO 与 SAM2 特征各自归一化后拼接；消融时分别去掉，验证互补性。

#### 2.3.4 特征阶梯与时间盒

| 阶梯 | 模型 | 触发条件 | 时间盒 |
|---|---|---|---|
| L0 | DINOv2 ViT-S/14 + SAM2 FPN | 默认 | 6h |
| L1 | DINOv2 ViT-B/14（86M） | G2 未过，top-1 <0.5×ceiling | +4h |
| L2 | DINOv2 ViT-L/14（304M）或 `_reg` 变体 | L1 仍不足，且 GPU/显存允许 | +4h |
| L3 | SAM3 concept/detection 特征（若 G0 探测可用）或 CLIP/ReID | 仅在有缓存权重时；SAM3 不进入主路径 | +4h |

不在特征阶梯上无限投入；G2 时间盒总计 ≤10h。

### 2.4 M3：事件级对比验证器

#### 2.4.1 输入与模型

- 输入：候选的 DINO patch 特征、SAM2 FPN 特征、几何特征、候选源 one-hot、默认轨迹特征（默认 mask 的 IoU/score/面积/空率）、事件上下文（缺席长度、面积桶、目标数）。
- 模型：2 层 MLP（256 hidden，GELU，dropout 0.2），输出 `p_correct`（候选 IoU≥0.5）与 `quality`（回归 IoU）；也保留 LogisticRegression 作为小样本对照。
- 事件级归一化：在每个事件的候选池内做 z-score / rank，把绝对分变成相对分；这是对 v3/v4“绝对阈值不适配”的直接修正。

#### 2.4.2 损失与硬负样本

- BCE：候选是否 IoU≥0.5；
- Pairwise ranking：同一事件内，正例分数 > 硬负例分数 + margin；
- 质量回归：辅助预测候选 mask IoU（只在训练时）；
- 硬负样本：
  - 同视频其他目标的候选；
  - 背景/静态大块候选（v5 中“稳定链”的主要来源）；
  - 默认 mask 在缺席时的输出；
  - 高 DINO/高 GridVer 但 IoU<0.1 的“自信错误”候选。

#### 2.4.3 阈值校准

不设置固定绝对阈值。用 held-out train 事件做 precision-recall 曲线：

- 选择使 **commit precision ≥0.7** 的最小阈值；
- 报告对应 coverage（覆盖的事件比例）；
- 若 coverage <10%，说明 verifier 仍不可用，不进入集成；
- 在 S2 dev 上只评估，不再调阈值；若 dev 分布差异大，宁可提高阈值/降低 coverage。

#### 2.4.4 与第3/4/5轮的区别

| 维度 | v3 VeriMem | v4 selector | v5 GridVer/DINO | 第6轮 VERITAS |
|---|---|---|---|---|
| 训练数据 | 628 pool，CIM 候选 | 189 视频，9k 候选 | 47 视频，65k 候选 | 250–300 视频，1,000 事件，~200k 候选 |
| 特征 | SAM2 FPN + 负原型 | 11 维手工 | IVer + pred/面积/DINO CLS | DINO patch-level + SAM2 FPN + 几何 + 默认特征 |
| 分数 | 绝对阈值 | 绝对阈值 | 绝对阈值/手工融合 | 事件级相对分 + 校准阈值 |
| 选择 | 单帧 | 单帧 | 单帧/链平均 | 单帧 + 轨迹级相对验证 |
| 安全 | 无 rollback | W=3 确认 | 无 | per-object commit + rollback + abstain |

### 2.5 M4：轨迹级相对验证

#### 2.5.1 影子传播

- 对每个事件的 top-k 候选（k=3–5），在事件帧注入候选 mask，做 W=3–4 帧的“影子传播”（不写主记忆、不影响默认轨迹）；
- 每帧记录：verifier 分数、DINO patch 与模板的相似度、面积、质心、object score；
- 默认轨迹同样取 W 帧，计算同一组分数，作为相对基线。

#### 2.5.2 轨迹分数

```text
track_score = w1 * mean(p_correct)
            + w2 * mean(dino_patch_template_sim)
            + w3 * mean(verifier_quality)
            + w4 * area_stability
            + w5 * motion_smoothness
            - w6 * mean(neg_prototype_sim)

commit if:
  track_score(candidate) - track_score(default) > δ
  and candidate track 在 ≥2/3 帧上 p_correct > p_default
  and top-1 候选与 top-2 的分数 margin > ε
```

关键点：

- **不用 raw mask IoU 作为轨迹质量分**：v5 D4/D5/D7 已证明静态背景候选的 IoU=1.0，是反判别；
- **必须与默认轨迹相对比较**：候选自身“稳定”不够，必须比默认轨迹更像目标；
- **外观条件化**：轨迹分数以 DINO patch/模板相似度为主，几何/稳定性只作弱正则；
- **专门针对持续性高置信误检**：v4 的 `ntx3bu3p`（−32.45）、`toff20or`（−13.66）和 v5 的 `5s7d1x2b`/`o5w9z7uf` 说明错误候选可以“持续且自信”地通过面积/质心一致性；VERITAS 要求候选轨迹在 W 帧上**持续优于默认轨迹**，且 DINO 外观与模板一致，否则即使轨迹稳定也拒绝。

#### 2.5.3 轨迹 ranker

- 在 train 事件上构造 (candidate track, default track) 对；
- 标签：W 帧平均 IoU（候选 track vs GT；默认 track vs GT）；
- 训练 pairwise ranker（Logistic/GBDT/小 MLP），特征为轨迹级统计；
- 在 S2 dev/hard5 上只评估一次；若没有比单帧 verifier 好 ≥5pt，放弃轨迹层，改用单帧 verifier + 保守策略。

### 2.6 M5：安全提交、per-object 修复与回滚

#### 2.6.1 提交条件

只有同时满足才 commit：

1. 事件级 `p_correct` ≥ 校准阈值；
2. top-1 与 top-2 的 margin ≥ ε；
3. 轨迹分数比默认轨迹高 ≥δ，且 ≥2/3 帧稳定；
4. 视频级 TrustGate 分数高（或默认轨迹已明显失败）；
5. 候选面积/位置与运动预测不冲突。

任一不满足 → **abstain**，保留默认输出。宁可少修，不可错修。

#### 2.6.2 per-object 修复

- commit 后，把确认 mask 注入当前 object 的记忆；
- 只清理当前 object 在 `[t-r, t+r]` 的非条件记忆（`r = num_maskmem * memory_temporal_stride`）；
- 不清空其他 object 的记忆；不删除首帧 anchor；
- 更新模板 bank（last-seen / anchor）与负原型（被替换的默认 mask 特征）。

#### 2.6.3 回滚

- commit 后监控 3 帧：若 verifier 分数低于默认轨迹、或 mask 变空、或面积突变 >3×，触发 rollback；
- rollback 恢复 commit 前的记忆状态与模板 bank，继续默认轨迹；
- 记录每次 commit/rollback 的事件日志，供失败分析。

#### 2.6.4 为什么不做 raw repair

第4轮 A7 已证明 raw repair 有害（`5s7d1x2b` 51.81→27.02、`o5w9z7uf` 95.98→70.53）：候选本身不完美时，清空记忆会同时删掉正确的旧记忆。VERITAS 只在**轨迹确认后**修复，且 per-object；这是与 A7 的关键区别。

### 2.7 与已有工作的关系

- **SAM2Long**：全视频多路径记忆树；VERITAS 不做树搜索，只在事件级做候选 + 轨迹确认，成本低、可解释。
- **DAM4SAM**：训练式干扰物感知记忆；VERITAS 主轨迹 training-free，只训练轻量 verifier。
- **OAMVOS / StreamDAM**：缺席/存在性状态机与流式记忆；VERITAS 增加身份验证、候选生成与 per-object 修复。
- **SAM2Dual**：双记忆/长时记忆；VERITAS 不重建记忆结构，只做事件级重捕获与安全写入。
- **Re-Prompting SAM3 / Competitive Memory Readout**：外部 detector/概念提示；VERITAS 使用 SAM2 自身多尺度特征 + DINOv2，不依赖 SAM3。
- **DINOv2 / ReID**：VERITAS 用 patch-level + 多模板 + 硬负样本，而不是只换 CLS backbone；这是第5轮 D6 的直接深化。
- **关于 SAM3**：本轮主基座仍是 SAM2.1，原因是 60h 内需要复用五轮的 CIM/TrustGate/候选/评测资产；SAM3 只做 E0 可行性探测与外部对照，不进入主路径。若探测显示 SAM3 可用且显著更强，报告会给出 SAM2 vs SAM3 的定性对比，并说明本文模块与基座无关；不会为了追新而重搭整条管线。

---

## 3. 实验设置

### 3.1 数据与划分

| 用途 | 集合 | 规模 | 说明 |
|---|---|---|---|
| train 事件挖掘 | MOSEv2 train | 3,664 视频 / 7,629 目标 / 304,017 帧 | 只用于训练/验证事件 |
| 训练池 | 628 pool（排除 655 评测视频） | 628 视频；verifier_train 439 / val 189 | 防泄漏；可复用第5轮候选 |
| 主 dev | S2 dev | 100 视频 / 218 目标 / 13,481 帧；340 事件 | 只作 dev，不训练 |
| 困难压力集 | hard5 | 5 视频 / 23 事件 | 只作 stress test，不调参 |
| 安全 dev | S1 dev / dev60 | 89 / 60 视频 | 拥挤/常规场景回归检查 |
| 确认集 | S1 test / S2 test / test60b / rand200 | 88 / 100 / 56 / 200 | 冻结后最多评一次 |
| 官方 | valid433 | 433 视频 / 66,526 帧 | 只首帧 GT；最多 1 次方法提交 |

**防泄漏**：

- 训练事件只来自 train split；628 pool 与 655 评测视频哈希不相交；
- S2 dev 只作 dev；S1 test/S2 test/test60b/rand200 只在 G3 通过后评一次；
- 所有阈值只在 train/val 或 S2 dev/S1 dev 上决定；
- valid 不在本地调阈值；只提交冻结包。

### 3.2 模型与推理协议

- train/dev 定量：零样本 SAM2.1-Large（`sam2.1_hiera_large.pt`），FP16，1024 输入，首帧 GT，非重叠；
- valid：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`，FP16，官方 RCMS/MQF；
- DINOv2：ViT-S/14 默认，224 输入，ImageNet 归一化；三机需有缓存；
- 事件/候选：stride 24/32、radius 200；ROI 400→1024、stride 64；模板尺度 {0.5,0.75,1.0,1.33,1.77,2.0}；
- 影子：W=3–4，不写主记忆；
- 确定性：`torch.use_deterministic_algorithms(True)`，固定 cuBLAS workspace；FP16；
- 指标：官方 `metricsv2`，首末帧不计；J、F_new、J&F_new、disappear/reappear。

### 3.3 指标

**事件级（主）**

- trigger ±2 recall；
- 事件级 any-correct（IoU≥0.5）；
- top-1 / top-5 precision、recall；
- commit precision（提交事件中候选 IoU≥0.5 的比例）；
- coverage（提交事件占 GT 事件比例）；
- top-1 / ceiling、top-5 / ceiling（避免 ceiling 低时误判）。

**视频级**

- J&F、reappear、disappear；
- Δ vs B0、胜/负/平；
- 配对 bootstrap 10,000 次（视频重采样，seed=42），95% CI；
- 分桶（基线 J&F <10、10–30、30–50、50–70、≥70）。

**安全**

- 单视频 Δ<−5pt 的数量；
- changed-frame rate；
- commit precision；
- re-lost rate（提交后 10 帧内再次丢失的比例）；
- 空 mask 率、灾难性 ID-switch 次数。

**定性**

- case-level J&F（整段 + 事件窗口）；
- mask 边界/身份/时序一致性；
- 与 baseline、CIM、TrustGate 的同帧对比。

### 3.4 基线与消融

**基线**

- B0：零样本 SAM2.1-L；
- CIM v1（gate2）；
- TrustGate；
- 第5轮最好可部署组合（GridVer + DINO `0.3p+dino`）；
- Oracle per-object（非部署上限，仅作参照）。

**VERITAS 消融**

| 消融 | 目的 |
|---|---|
| w/o DINO patch（仅 SAM2 FPN） | 验证 patch-level 外观特征的必要性 |
| w/o DINO CLS（仅 patch） | 验证局部 vs 全局 |
| w/o 同视频硬负样本 | 验证硬负样本训练 |
| w/o 事件级归一化（绝对阈值） | 验证相对校准 |
| w/o 轨迹确认（单帧 commit） | 验证轨迹层 |
| w/o 外观条件化（raw IoU 轨迹） | 复现第5轮负结果，作对照 |
| w/o per-object 隔离 | 验证多目标干扰 |
| w/o per-object 修复 | 验证修复必要性 |
| w/o rollback | 验证安全性 |
| w/o video-level abstain | 验证视频级门控 |
| ViT-S / ViT-B / ViT-L | 特征容量阶梯 |
| 候选源：template / grid / ROI / 全部 | 候选生成贡献 |

所有消融至少在 S2 dev 或 held-out train 事件上跑一次；重要的（DINO、轨迹、per-object repair）在 hard5 上也跑。

---

## 4. 实验矩阵

| ID | 实验 | 目的 / 假设 | 输入 → 输出 | 判定 | 主机器 |
|---|---|---|---|---|---|
| **E0** | 环境、资产、复现 | control/baseline 一致；DINO 缓存；无泄漏 | 三机环境 → 报告/哈希 | G0 | m1/m2/m3 |
| **E1** | 事件挖掘 + 候选 bank scale | H1：候选生成能否覆盖 340 事件 | train/S2 dev GT → events/candidates | G1 | m1/m2/m3 |
| **E2** | 身份特征提取 | DINO patch / SAM2 FPN 特征质量与吞吐 | candidates → features | 特征可用、吞吐达标 | m1/m2/m3 |
| **E3** | 事件级验证器训练 | H2：更强特征 + 硬负样本 + 相对校准 | features → verifier | G2 | m1 |
| **E4** | 轨迹级验证器 | H3：W=3–4 影子 + 相对轨迹分数 | top-k → tracks/ranker | G2.5 | m1/m2 |
| **E5** | 集成与 S2 dev | H4：安全提交能否转成视频收益 | verifier/ranker → SAM2 推理 | G3 | m1/m2/m3 |
| **E6** | 消融与失败分析 | 验证每个模块的必要性 | S2 dev/hard5 → ablations | 报告素材 | m2/m3 |
| **E7** | 确认集 | H5：S1 dev/dev60/test 是否回归 | 冻结方法 → 确认集 | G4 | m2/m3 |
| **E8** | 官方 valid | H5：能否 ≥54.40 | 冻结包 → valid433 | G4 | m1/m2/m3 |
| **E9** | 定性 / 展示 / 复现 | 交付 20+30 分 | 6 个 case → gallery/deck/report | G5 | m3 |

### E0：环境与复现（H0–4）

- 检查三机 GPU、磁盘、venv、数据/权重、DINO 缓存；
- 校验 control zip SHA `533bb42d…`，确认 54.40；baseline 54.35 作为第二保险；
- 跑 dev60 B0 smoke test，确认指标与历史一致（±0.05）；
- 检查 628 pool 与 655 评测视频哈希不相交；
- 检查 m1 的 `sam2` 实际导入路径（`/tmp/sam2_rcms_dev/sam2`），备份 `.orig_v6`；
- 可选：SAM3 可行性探测（≤1h）：若机器/公网已有 SAM3 代码与权重，跑一个视频 smoke test；否则关闭分支，不影响主线。

### E1：事件挖掘与候选 bank scale（H4–14）

- m1 写 `mine_events.py`，m2/m3 分片跑；
- m2/m3 对 250–300 个训练视频跑 B0 缓存（分片；每机 ~100 视频）；
- 三机分片生成训练事件候选（1,000 事件 × 200 候选）；
- m1/m2 生成 S2 dev 340 事件候选；
- 吞吐不足时优先保 S2 dev 340 事件（dev 完整性），训练事件可降到 500 事件/150 视频；不降低 hard5 压力集；
- 统计 ceiling、候选正确率、候选 mask IoU、按缺席长度/面积分层；
- **G1 判定**：S2 dev any-correct ≥25%、hard5 ≥60%、default-failure ≥20%。

### E2：身份特征提取（H10–18）

- 三机分片提取 DINO patch + SAM2 FPN 特征；
- 先做 50 事件的吞吐/质量 pilot，确认显存与速度；
- 输出 float16 特征，压缩 npz；
- 检查特征分布：正例/负例的 DINO patch 相似度是否可分（AUC 快速检查）；
- 若 DINO 缓存缺失，m1 复制 `torch.hub` 缓存到 m2/m3，或从 `dl.fbaipublicfiles.com` 下载；仍失败则退化为 SAM2 FPN + 手工特征。

### E3：事件级验证器训练（H14–24）

- 训练/验证按视频拆分；hard negative mining 在训练集内做；
- 先 LogisticRegression 基线，再 MLP；
- 事件级归一化；校准 commit precision；
- 评估：held-out train 事件、S2 dev 340、hard5 23；
- **G2 判定**：held-out top-1 ≥0.6×ceiling、top-5 ≥0.9×ceiling；hard5 top-1 ≥9/23（约 39%，压力集绝对门槛）、commit precision ≥0.7；S2 dev top-1 ≥0.5×ceiling。
- 若未过：按特征阶梯（ViT-B/L、patch 池化、per-event calibration）迭代 ≤6h；仍不过则停止 Track A。

### E4：轨迹级验证器（H20–28）

- 对 top-k 候选做 W=3–4 影子传播；默认轨迹同窗口取分数；
- 构造轨迹对，训练 pairwise ranker；
- 评估 top-1/commit precision/re-lost rate；
- **G2.5 判定**：比单帧 verifier top-1 +5pt、commit precision ≥0.75；否则放弃轨迹层。

### E5：集成与 S2 dev（H26–38）

- 在 `sam2_video_predictor.py` 增加 `veritas_*` 开关，默认关闭；关闭时逐位回退 B0；
- 实现事件状态机、候选生成、verifier、轨迹确认、per-object 修复、rollback；
- 三机按视频分片跑 S2 dev 100 视频；
- 与 B0/CIM/TrustGate/v5 best 对比；
- **G3 判定**：S2 dev J&F ≥72.09、reappear ≥46.24、无 >5pt 单视频跌幅、≤3 个 changed 视频、至少 3 个 hard5 视频 +2pt。
- 若有害：立即停止，保留 TrustGate+CIM；若安全但中性且 ≥3 个 case 改善：只做定性交付，不提交 valid。

### E6：消融与失败分析（H34–46）

- 按 3.4 的消融表跑 S2 dev/hard5；
- 重点分析：
  - 错误 commit 的候选长什么样（同视频干扰物、背景、形变）；
  - 正确候选为何被漏选（极小目标、遮挡、模板过期）；
  - 轨迹层是否真的挡住“稳定背景链”；
  - per-object 修复是否在多目标视频上有效；
  - rollback 是否触发、触发后是否恢复；
- 输出失败案例清单，进入报告/展示。

### E7：确认集（H38–44）

- 只在 G3 通过后跑；S1 dev 89、dev60 60；
- 可选：S2 test/S1 test/test60b/rand200 各评一次（不调参）；
- **G4 判定**：S1 dev ≥51.0、dev60 ≥58.4、无 >0.5 回归；若通过，准备 valid。

### E8：官方 valid（H42–47）

- 只在 G3/G4 通过后跑；valid433 一次（三机分片推理 + 打包）；
- 与 control 54.40 对比；
- 若 ≥54.40，提交并替换最佳；若 <54.40，保留 control，不重复提交；
- 记录 submission id、zip hash、逐项指标。

### E9：定性与交付（H30–60，Track B 全程并行）

- 6 个 case 的三联帧/GIF/时间线；
- 课堂 deck（8–10 分钟）；
- 期末报告；
- 复现包、资产哈希、README 更新；
- 最终审计。

---

## 5. 三机分工与 60 小时时间表

### 5.1 分工

本轮仍按 A/B/C 三角色组织；实际由单人操作三机，按“角色帽子”记录，保证报告中的分工真实。

| 角色 | 机器 | 职责 | 交付 |
|---|---|---|---|
| **A（主控/方法）** | m1 | 代码权威源；事件挖掘/验证器/轨迹 ranker 实现；SAM2 推理器集成；S2 dev 主实验；valid 推理；报告汇总 | 代码、模型、主结果、报告初稿 |
| **B（数据/评测）** | m2 | 数据引擎；训练事件候选 bank；B0 缓存；评测/统计/bootstrap；防泄漏审计；确认集复跑 | 数据、评测 CSV/JSON、审计记录 |
| **C（交付/独立验证）** | m3 | 候选生成分片；DINO 特征分片；独立抽检；定性素材/gallery；提交打包；复现记录 | gallery、deck、repro、提交包 |

协作约定：

- 三机 `/mnt/workspace` **不是共享存储**；代码/结果通过 2001 文件管理器同步，传输后核对 SHA；
- 长任务用 `bash -lc "<cmd>"` 创建 terminal，保留 Terminal ID；即使 WebSocket 断开，进程仍在跑，重连后可回放输出；
- 用 2002 监控 GPU/CPU/内存/磁盘；每 4h 检查一次磁盘，清理 `/tmp/v6` 的中间帧；
- 任何阈值/结构改动先写 `decision_log_v6.md`，再改代码；旧版本保留 `.orig_v6` 备份。

### 5.2 60 小时时间表

| 时间 | m1（A：方法/训练） | m2（B：数据/评测） | m3（C：交付/验证） | Gate |
|---|---|---|---|---|
| H0–2 | 环境/资产/control 校验；代码同步 | 环境/数据分片；B0 smoke | 环境/可视化模板；报告骨架 | — |
| H2–4 | DINO 缓存检查；SAM3 可行性（≤1h） | 628 pool/655 哈希审计；S2 dev 缓存检查 | 复现包目录；gallery 模板 | **G0（H4）** |
| H4–8 | `mine_events.py`；训练事件挖掘 | 训练视频 B0 缓存（分片） | CIM/TrustGate 旧素材整理 | — |
| H8–12 | 候选生成脚本；S2 dev 340 事件候选 | 训练事件候选 bank（分片） | 候选可视化 pilot | — |
| H12–14 | 候选 ceiling 统计；G1 判定 | 候选 ceiling 复核；分层统计 | 方法图/时间线草图 | **G1（H14）** |
| H14–18 | DINO/FPN 特征提取（分片） | 特征提取（分片）；数据 QC | 特征吞吐/质量抽检 | — |
| H18–22 | 验证器训练（LogReg → MLP） | held-out/S2 dev 评测 | 报告图表模板 | — |
| H22–24 | 验证器校准；G2 判定 | hard5 评测；错误分析 | 期中 gallery/演示草稿 | **G2（H24）** |
| H24–28 | 轨迹 shadow + ranker | shadow 数据生成（分片） | 独立抽检 shadow 结果 | — |
| H28–30 | 轨迹 ranker 评估；G2.5 | S2 dev 小规模验证 | 失败案例分析 | **G2.5（H30）** |
| H30–34 | 集成 `--veritas`；5 困难视频 smoke | S2 dev 分片推理 | 定性素材（hard5） | — |
| H34–38 | S2 dev 全量；消融 | 统计/bootstrap；安全指标 | gallery 更新；deck 初稿 | **G3（H38）** |
| H38–42 | 修复/回滚调优（只在 dev） | S1 dev/dev60 确认 | 独立复跑抽检 | — |
| H42–44 | valid 准备/推理（若通过） | 确认集统计；审计 | valid 打包/提交记录 | **G4（H44）** |
| H44–48 | valid 结果分析；失败分析 | 复现包/资产哈希 | 课堂 deck 完成 | — |
| H48–54 | 期末报告主体 | 报告数据核对 | gallery/GIF/视频录制 | — |
| H54–58 | 报告修订；方法冻结 | 最终审计 | 展示彩排 | — |
| H58–60 | 最终提交/归档 | 最终提交/归档 | 最终提交/归档 | **G5（H60）** |

> **硬停止**：H42 之后不再改方法；无论 Track A 是否成功，H42–60 全部用于交付。若 G1/G2/G3 任一失败，按第7节预案提前转交付。

### 5.3 并行与同步

- **分片规则**：按视频哈希 `hash(video) % 3` 分到 m1/m2/m3；每个分片输出独立 npz/json，最后在 m1 合并；
- **同步**：每完成一个分片，通过 2001 端口拉取到 m1；文件名带机器/时间戳，避免覆盖；
- **一致性**：所有实验固定模型、分辨率、FP16、确定性；同一配置在三机上跑 smoke test，确认指标一致；
- **终端**：长任务保留 Terminal ID；每 30–60 分钟用 2002 查看 GPU 利用率/显存/磁盘；OOM 时降 batch 或分片；
- **磁盘**：候选 mask 用 RLE；特征用 float16；预测 PNG 只保留关键 case；定期删除 `/tmp/v6` 的原始帧。

---

## 6. 资源预算

| 项目 | GPU-hours（估） | 说明 |
|---|---:|---|
| 训练视频 B0 缓存 | 5–8 | 250–300 视频，三机分片 |
| 事件候选生成（train 1,000 + dev 340） | 10–15 | 每事件先生成 ~1,600、去重后保留 200；模板/grid/ROI |
| DINO/FPN 特征提取 | 5–10 | ViT-S 默认；ViT-B/L 另计 |
| 验证器/ranker 训练 | 2–4 | 轻量模型，CPU/GPU 均可 |
| 轨迹 shadow | 3–5 | top-5 × W=3–4 × 1,000 事件 |
| S2 dev 全量（多配置） | 10–15 | 100 视频；三机分片 |
| S1 dev/dev60 确认 | 4–6 | 149 视频；三机分片 |
| valid 433 | 2–3 | 66,526 帧；三机分片 |
| 定性/复现 | 2–3 | 6 个 case 重跑/可视化 |
| **合计** | **43–69** | 3 × 60 = 180 GPU-h 可用；保留 ≥60% buffer |

- **磁盘**：候选 bank 约 20–30GB（RLE + float16）；特征 5–10GB；预测 30–50GB；每阶段结束清理 `/tmp`；
- **内存**：SAM2-L + DINO ViT-S/B < 20GB；ViT-L 需注意显存，必要时 batch=1；
- **网络**：DINO 权重从 `dl.fbaipublicfiles.com` 可用；HF 不通；m2/m3 需复制 m1 的 `torch.hub` 缓存；
- **数据**：MOSEv2 train/valid、官方权重在 `/mnt/workspace`；不随仓库分发。

---

## 7. 风险与预案

| 风险 | 概率 | 影响 | 预案 / 触发条件 |
|---|---|---|---|
| 候选 ceiling 在全量 340 事件上仍 <25% | 中 | 高 | 6h 候选生成++（ROI 更细/AMG/模板多尺度）；仍 <20% → 停止 Track A，转交付 |
| DINO patch 特征没有提升 | 中 | 高 | 特征阶梯 ViT-B/L、`_reg`、per-event calibration；≤10h；仍失败 → 只用 SAM2 FPN + 保守 commit |
| 验证器过拟合/commit precision <0.7 | 中 | 高 | 更多硬负样本、事件级归一化、降低 coverage；仍 <0.6 → 不集成 |
| 轨迹 shadow 太贵或无提升 | 中 | 中 | 放弃轨迹层；单帧 verifier + 视频级 abstain + 保守阈值 |
| per-object 修复有害 | 中 | 中 | 关闭修复；只 commit 不清理；或只清当前 object 的非条件记忆 |
| S2 dev 有收益但 valid 回退 | 中 | 中 | 保留 control 54.40；报告负结果；不重复提交 |
| 时间超支 | 高 | 高 | H42 硬停止 Track A；Track B 从 H0 并行；每周里程碑检查 |
| 环境/网络/磁盘故障 | 中 | 中 | 三机冗余；缓存权重；定期清理；m3 独立抽检 |
| SAM3 不可用 | 高 | 低 | 关闭分支；不影响主线；报告引用官方结果 |
| 多目标/极小目标仍失败 | 高 | 中 | 作为失败分析/局限性；不强行 commit；定性展示失败案例 |

**回退顺序**：

1. 轨迹层失败 → 单帧 verifier + 保守 commit；
2. verifier 失败 → TrustGate + CIM（control 54.40）；
3. 候选生成失败 → 不做重捕获，转交付；
4. 任何阶段出现 >5pt 单视频跌幅 → 立即停止该方法，回到上一安全版本。

---

## 8. 验收标准与交付物

### 8.1 Gates G0–G5

| Gate | 时间 | 判据 | 未通过动作 |
|---|---|---|---|
| **G0** | H4 | control SHA 正确；dev60 B0 复现 ±0.05；三机资产/缓存可用；无泄漏 | 修复环境；不进入 E1 |
| **G1** | H14 | S2 dev 340 事件 any-correct ≥25%（目标 30–40%）；hard5 ≥60%；default-failure ≥20% | 候选生成++ 6h；仍 <20% → 停止 Track A |
| **G2** | H24 | held-out top-1 ≥0.6×ceiling、top-5 ≥0.9×ceiling；hard5（压力集）top-1 ≥9/23、commit precision ≥0.7；S2 dev top-1 ≥0.5×ceiling | 特征阶梯/校准 ≤6h；仍失败 → 停止 Track A |
| **G2.5** | H30 | 轨迹层比单帧 top-1 +5pt、commit precision ≥0.75 | 放弃轨迹层，用单帧 + 保守 commit |
| **G3** | H38 | S2 dev J&F ≥72.09、reappear ≥46.24；无 >5pt 跌幅；≤3 changed 视频；≥3 个 hard5 视频 +2pt | 有害 → 停止；安全但中性且 ≥3 case 改善 → 只做定性交付，不提交 valid |
| **G4** | H44 | S1 dev ≥51.0、dev60 ≥58.4、无 >0.5 回归；valid ≥54.40 才替换 | 保留 control 54.40；报告负结果 |
| **G5** | H60 | 报告/展示/gallery/repro/资产哈希齐全；所有数字可复现；无泄漏 | 延期只做交付，不再做方法 |

### 8.2 交付物清单

| 文件/目录 | 内容 |
|---|---|
| `verimem_plan_v6.md` | 本计划 |
| `round6_experiment_log.md` | 逐项实验记录（命令、结果、异常） |
| `decision_log_v6.md` | D001–D0xx 决策与 Gate |
| `method_freeze_v6.md` | 第6轮方法冻结（是否用于 valid） |
| `v6_repro.md` | 复现步骤、脚本、资产、结果路径 |
| `round6_research_report.md` | 第6轮研究报告；可作为期末报告主体 |
| `presentation_outline_v6.md` | 课堂展示大纲（8–10 分钟） |
| `README.md` | 更新六轮索引、关键结果、快速复现 |
| `cim/experiments/v6/` | 新脚本：`mine_events.py`、`build_candidate_bank.py`、`extract_identity_features.py`、`train_verifier.py`、`train_track_ranker.py`、`run_veritas.py`、`eval_events.py` |
| `cim/results/v6/` | 事件、候选、特征、验证器、轨迹、评测、bootstrap |
| `cim/viz/v6/` | 6 个 case 的三联帧/GIF/时间线/gallery |
| `submission_log_v6.md` | valid 提交记录（若有）；否则记录“未提交”及原因 |
| 复现包 | 关键代码/配置/哈希；大文件不提交，目录内说明重建方式 |

### 8.3 最终系统与 fallback

- **若 Track A 成功**：最终系统 = `VERITAS + TrustGate + CIM`；valid 只在 ≥54.40 时替换 control；报告给出 S2 dev/S1 dev/dev60/valid 全表与 6 个定性 case。
- **若 Track A 部分成功**：保留 VERITAS 作为“可选重捕获层”，默认关闭；最终展示用 TrustGate + CIM 的安全组合；VERITAS 作为诊断/负结果章节。
- **若 Track A 失败**：最终系统 = `TrustGate + CIM`；control 54.40；报告把五轮负结果、候选/验证瓶颈、失败分析作为主要贡献；定性展示 36cc4055、2bc0bba4、qhykjzwc 等已有案例 + 第5轮候选/验证诊断。
- **无论成败**：不把失败方法包装成正结果；不删除负结果；不修改历史提交记录。

---

## 9. 期末报告与课堂展示大纲

### 9.1 报告结构（对齐评分细则）

| 评分项 | 分值 | 报告章节 | 关键证据 |
|---|---:|---|---|
| 模型正确实现 | 20 | 第3章 方法 + 第10章 复现 | SAM2.1 + RCMS 管线、CIM/TrustGate/VERITAS 实现、B0 复现 |
| 算法设计创新性&合理性 | 20 | 第1章 问题分析 + 第3章 方法 + 第4章 消融 | 五轮诊断链：负证据→门控→验证→候选→身份；VERITAS 的“相对验证 + 轨迹确认 + per-object 安全提交” |
| 典型场景定性效果 | 20 | 第5章 定性结果 + 第6章 失败分析 | 6 个 case 的 GT/B0/ours 对比；crowded/long disappearance；失败案例 |
| MOSEv2 验证集准确率 | 10 | 第4章 定量结果 | valid 表：control 54.40；方法包（若提交） |
| 期末报告撰写 | 30 | 全文 | 结构、图表、负结果、设备/分工/复现 |

**建议章节**：

1. 引言：任务、MOSEv2 复杂场景、为什么选 small & crowded / long disappearance。
2. 相关工作：SAM2/SAM3、VOS 记忆、ReID/身份验证、长时跟踪。
3. 方法：问题定义；CIM；TrustGate；VeriMem-R；TRACE；VERITAS（重点）。
4. 实验：数据/协议/指标；S2 dev；oracle 上限；候选 ceiling；验证器/轨迹；消融；负结果。
5. 定性结果：6 个 case；与 baseline 同帧对比；性能分析。
6. 失败分析：极小目标、同种干扰、持续性误检、repair 有害、valid 强基线。
7. 讨论：为什么身份验证难；什么条件下值得重捕获；部署建议。
8. 结论与展望。
9. 实验设备、成员分工、时间线。
10. 复现与资产。
11. 附录：提交历史、负结果清单、候选/验证统计。

### 9.2 课堂展示脚本（8–10 分钟）

| 时间 | 内容 | 素材 |
|---:|---|---|
| 0:00–1:00 | 任务与难点：MOSEv2、三类复杂场景；我们聚焦 crowded/similar + long disappearance | 任务图、MOSEv2 示例 |
| 1:00–2:00 | Baseline 失败：36cc4055 空输出；0zp43ehc 重现丢失；reappear 33.26 vs disappear 66.90 | 三联帧/GIF |
| 2:00–3:00 | 五轮路线：CIM → TrustGate → VeriMem → TRACE → VERITAS；每轮解决什么、留下什么 | 路线图 |
| 3:00–4:30 | 方法：事件级候选 → DINO patch 身份验证 → W 帧轨迹确认 → per-object 安全提交/回滚 | 方法图、候选示例 |
| 4:30–6:00 | 定量：S2 dev/S1 dev/dev60/valid 表；oracle vs deployable；候选 ceiling 13.8→70%；top-1/commit precision | 表格 |
| 6:00–7:30 | 定性：3 个成功 case（36cc、2bc0、0zp/3k6）+ 1 个失败 case；边界/身份/时序 | GIF/视频 |
| 7:30–8:30 | 失败分析与局限：极小目标、同种干扰、持续性误检、valid 强基线 | 失败案例 |
| 8:30–9:30 | 性能与复现：CIM 1.1–1.3×；VERITAS 事件级按需触发，候选/影子开销单独报告；三机 L20；代码/资产 | 性能表 |
| 9:30–10:00 | 结论：安全恢复系统 + 身份验证瓶颈；下一步 | 总结页 |

### 9.3 定性素材清单

| Case | 场景 | 展示重点 | 预期 |
|---|---|---|---|
| 36cc4055 | 多车手同框、ID-switch | B0 空输出 → CIM/TrustGate 恢复；负原型作用 | 已为正例；展示恢复链/时间线 |
| 2bc0bba4 | 单目标、小面积 | B0 丢失 → CIM 恢复（+20.39） | 已为正例；展示恢复前后 |
| 0zp43ehc | 长缺席、极小目标 | 模板/grid/ROI 候选；VERITAS 选择/轨迹确认 | 目标正例；若失败，展示候选与失败原因 |
| 3k6x255n | 极小目标、长缺席 | 候选 ceiling 高；选择难；commit precision | 目标正例/边界案例 |
| 5s7d1x2b 或 e3dcd186 | 重现、遮挡 | W 帧轨迹确认；避免持续性误检 | 目标正例/失败分析 |
| 3iu5qznd 或 5twvf4ju | 多目标（13/28 目标） | per-object 隔离；多目标修复不互相伤害 | 失败/局限性，展示 per-object 必要性 |

> 补充：**object deformation** 不作为本轮主赛道；但 DINO patch/多模板本身就是为形变设计的弱先验。E9 会选取 1–2 个形变案例做定性分析，说明方法的边界，而不是宣称解决形变。

每个 case 输出：

- 三联帧：GT | B0 | Ours（关键帧 3–4 个）；
- GIF/短视频：整段或事件窗口；
- 时间线：IoU/score/area/empty/verifier 分数随帧变化；
- 候选图：top-5 候选 + 分数 + 是否正确；
- 失败案例：失败帧、候选池、为什么选错/没选。

---

## 10. 参考文献（新增/重点）

1. Ravi et al. **SAM 2: Segment Anything in Images and Videos.** arXiv:2408.00714, 2024.
2. Meta AI. **SAM 3.** arXiv:2511.16719, 2025.
3. Ding et al. **MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2508.05630, 2025.
4. Ding et al. **MOSE: A New Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2302.01872, ICCV 2023.
5. FudanCVL. **MOSEv2 baseline / RCMS**（官方代码与权重）.
6. Yang et al. **SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree.** arXiv:2410.16268, 2024.
7. Vidović et al. **DAM4SAM: Distractor-Aware Memory for Visual Object Tracking with SAM2.** arXiv:2509.13864, 2025.
8. **Competitive Memory Readout**（SAM3 上的同类竞争记忆读出）.
9. **OAMVOS: Reliability-Aware State Machine and Branch Recovery for MOSE.**
10. **StreamDAM: Presence-Aware Streaming Memory.**
11. **SAM2Dual: Short-Term + Long-Term Memory with Text-Aware Memory.**
12. Cheng & Schwing. **XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model.** ECCV 2022.
13. Cheng et al. **Putting the Object Back into Video Object Segmentation (Cutie).** arXiv:2310.12982, 2023.
14. Oquab et al. **DINOv2: Learning Robust Visual Features without Supervision.** arXiv:2304.07193, 2023.
15. **Re-Prompting SAM 3 via Object Retrieval.** arXiv:2603.23788, 2026.
16. **Memory Specificity Audit.** arXiv:2609.12090, 2026.

---

## 11. 附录：关键资产、脚本与命令

### 11.1 现有资产

| 资产 | 路径 | 用途 |
|---|---|---|
| 零样本 SAM2.1-L | `/mnt/workspace/models/sam2/sam2.1_hiera_large.pt` | train/dev 推理 |
| 官方 MOSEv2 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | valid |
| IVer-D | `cim/results/v2/iver_d/iver.pt` | 对照/初始化 |
| 官方 IVer v3 | `cim/results/v3/iver_official/iver.pt` | 对照 |
| GridVer | `cim/results/v5/gridver_v2.pt` | 对照/初始化 |
| 第4轮 selector | `cim/results/v4/candidate_selector/selector.json` | 对照 |
| DINOv2 ViT-S/14 | `torch.hub` 缓存 `/root/.cache/torch/hub/facebookresearch_dinov2_main` | 特征 |
| control zip | `cim/results/v3/valid433_control.zip` | 保底 54.40 |
| 第4轮事件 | `cim/results/v4/diag/s2dev_events.json` | 340 事件 |
| 第5轮候选 | `cim/results/v5/image_grid_hard5`、`image_grid_dino_m1` | hard5/pool |
| S2 dev 基线 | `cim/results/v4/metrics/base_s2dev` | 默认轨迹 |

### 11.2 新脚本（计划）

| 脚本 | 用途 |
|---|---|
| `cim/experiments/v6/mine_events.py` | 从 train GT 挖掘重现事件；分层采样；输出 events.json |
| `cim/experiments/v6/build_candidate_bank.py` | 模板/grid/ROI 候选；per-object 隔离；RLE/特征 |
| `cim/experiments/v6/extract_identity_features.py` | DINO patch + SAM2 FPN 特征；float16 |
| `cim/experiments/v6/train_verifier.py` | 事件级对比/排序验证器；校准阈值 |
| `cim/experiments/v6/train_track_ranker.py` | W 帧轨迹 ranker |
| `cim/experiments/v6/run_veritas.py` | 集成推理：事件触发 → 候选 → 验证 → 轨迹 → commit/rollback |
| `cim/experiments/v6/eval_events.py` | 事件级/候选级指标；ceiling 归一化 |
| `cim/experiments/v6/eval_s2dev.py` | 视频级评测/统计/分桶 |
| `cim/experiments/v6/make_gallery.py` | 三联帧/GIF/时间线/gallery |

### 11.3 数据 schema（约定）

**events.json**

```json
{
  "video": "0zp43ehc",
  "object_id": 0,
  "absence_start": 214,
  "last_seen": 213,
  "reappear": 226,
  "absence_len": 12,
  "reappear_area": 0.00006,
  "template_frames": [0, 213],
  "split": "train"
}
```

**candidate npz**

```text
event_id, video, object_id, frame,
cand_id[N], source[N], bbox[N,4], area[N], cent[N,2],
mask_rle[N], pred_iou[N], obj_score[N], iou_head[N],
template_scores[N,T], dino_cls[N,D], dino_patch[N,P,D],
sam2_desc[N,1083], neg_sim[N], default_iou[N],
iou_gt[N]（仅 train/val）
```

**track json**

```text
event_id, cand_id, frames[W], scores[W], area[W], cent[W,2],
track_score, default_score, margin, committed, rollback,
mean_iou_gt（仅 train/val）
```

### 11.4 示例命令（m1）

```bash
cd /mnt/workspace/cv_group
source /tmp/venv-cim/bin/activate

# E1：挖掘 train 事件（分片）
python /tmp/v6/mine_events.py \
  --data-root /tmp/formal377/train \
  --out cim/results/v6/events/train_events_m1.json \
  --shard 1/3 --max-events-per-video 5

# E1：生成候选（S2 dev 340 事件）
python /tmp/v6/build_candidate_bank.py \
  --data-root /tmp/formal377/train \
  --events-json cim/results/v4/diag/s2dev_events.json \
  --videos 0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186 \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --stride 24 --radius 200 --roi --max-candidates 200 \
  --out-dir cim/results/v6/candidates/s2dev_hard5

# E2：提特征
python /tmp/v6/extract_identity_features.py \
  --cand-dir cim/results/v6/candidates/s2dev_hard5 \
  --out-dir cim/results/v6/features/s2dev_hard5 \
  --dino-model dinov2_vits14 --fp16

# E3：训练验证器
python /tmp/v6/train_verifier.py \
  --train-events cim/results/v6/events/train_events.json \
  --val-events cim/results/v6/events/val_events.json \
  --feat-dir cim/results/v6/features \
  --out cim/results/v6/verifier/verifier_v1.pt \
  --target-precision 0.7

# E5：集成推理（S2 dev 分片）
python /tmp/v6/run_veritas.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --data-root /tmp/formal377/train \
  --videos-json cim/data/splits/s2_dev.json \
  --verifier cim/results/v6/verifier/verifier_v1.pt \
  --track-ranker cim/results/v6/verifier/track_ranker.pt \
  --out-dir /tmp/v6/s2dev_veritas --shard 1/3 --fp16
```

### 11.5 决策日志模板

```text
## Dxxx（2026-12-xx）标题

- 背景/证据：
- 决策：
- 影响范围（代码/数据/阈值/提交）：
- 回滚方式：
- 关联文件：
```

---

## 12. 结语

第6轮是一次**有边界的收口冲刺**：候选生成已经从 13.8% 提到约 70%，oracle 上限是 +10.55，差距只剩“身份验证/选择”这一层。我们用一个可解释、可消融、可回退的 VERITAS 去正面解决它；如果解决不了，就用 TrustGate + CIM 的安全组合、control 54.40、完整的负结果与定性分析完成课程交付。无论结果如何，本轮都必须同时交付**研究报告、课堂展示、复现包**，不再把交付留到最后一刻。
