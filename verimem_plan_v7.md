# 第7轮研究计划：BRIDGE —— 延迟锚点、身份条件化提案与双向修复（长期消失/重现收口轮）

> 输入：第1轮 `cim_memory_recovery_report.md`、第2轮 `trustgate_cim_v2_report.md`、第3轮 `verimem_experiment_report_v3.md`、第4轮 `round4_research_report.md` / `round4_experiment_log.md`、第5轮 `round5_research_report.md` / `round5_experiment_log.md`、第6轮 `round6_research_report.md` / `round6_experiment_log.md`，以及 `decision_log_v5/v6.md`、`method_freeze_v5/v6.md`、`v5_repro.md`、`v6_repro.md`、`README.md`。
>
> 预算：**60 小时墙钟，3 × NVIDIA L20（45GB 显存，nvidia-smi 口径 48GB；8 核 / 62GB 内存；除 `/mnt/workspace` 外约 59GB 磁盘）**，通过 `host1/host2/host3` 的 7860 主应用 terminal router（2000 端口仅作备用）/2001 文件管理/2002 监控统一操作。
>
> 纪律：本文件只写计划；执行期新增 `round7_experiment_log.md`、`decision_log_v7.md`、`method_freeze_v7.md`、`v7_repro.md`、`round7_research_report.md`、`presentation_outline_v7.md`。任何阈值/结构改动必须登记并保留旧版本；valid 保留 **control 54.40（submission 1104053）** 作为保底最佳提交；**最多 1 次方法包 valid 提交，且只有 ≥54.40 才替换 control**。
>
> 结论先行：第7轮不再重复“在重现帧从 1,200 个候选里选 1 个”。第6轮已经证明这条路的选择瓶颈是稳定的、跨方法的（no-GT top-1 19.4%，DINO patch 26.1%，v5 最好 30.4%）。第7轮把问题重述为：**把重捕获推迟到目标更可见、更稳定的“延迟锚点”，只生成 3–5 个身份条件化提案，用相对外观验证选锚点，再用双向传播桥接缺口。** 如果延迟锚点的 oracle 上限不够，或锚点精度过不了 0.7，就按预案转向“外观验证器收口”或直接转交付；不再用 30 小时去训练另一个单帧 selector。

---

## 0. 一页摘要

### 0.1 六轮走到哪里

| 轮次 | 方法 | 主要正信号 | 主要负信号 | 官方 valid |
|---|---|---|---|---|
| 第1轮 | CIM v1：负原型 + 局部重检测 | 36cc4055 1.25→16.44；2bc0bba4 +20.39；dev60 58.706（+0.276） | 健康拥挤视频误切换（S1 dev −0.78）；valid 53.58 | 53.58（1099256） |
| 第2轮 | TrustGate：视频级失败检测 | 655 合并 67.318 vs B0 67.261（+0.057）；Gate−CIM +0.162；S1 dev 恢复 51.011 | 仍低于强 baseline 54.35；valid 54.07 | 54.07（1102394） |
| 第3轮 | VeriMem v3：官方特征 IVer | 官方特征 IVer AUROC 0.8553（零样本 0.8489）；dev60 比 CIM 高 +0.013 | valid 6 个 verifier 切换净效果 −0.12；绝对阈值不适配 | 54.28（1104039）；control 54.40（1104053） |
| 第4轮 | VeriMem-R：长期消失/重现 | Oracle per-object **+10.55 J&F / reappear +28.74**；多尺度候选把候选天花板 6.18%→11.51% | 可部署 A6 **71.60（−0.49）**；A7 **71.08（−1.01）**；保守 V-CIM 路径完全惰性 | 未提交；control 54.40 保持 |
| 第5轮 | TRACE/GridVer：候选生成 + 选择 | 5 个困难视频事件级候选 ceiling 13.8%→**约 70%**；DINO 融合 top-1 **30.4%**、top-5 recall 72.7% | 选择/身份验证是硬瓶颈；top-1 未达 40%；时序/颜色/链平均/学习式 reranker 均负 | 未提交；control 54.40 保持 |
| 第6轮 | VERITAS：候选 scale + no-GT 验证 | no-GT 1,200 全量 340 事件 any-correct **62.6%**；default-failure 47.2%；hard5 65.2%；batched 候选 25–32s/事件 | **GT-dedup 泄漏**：400 候选 top-1 64.5% 是假的；迁移 no-GT hard5 仅 4.3%；metadata verifier A→B top-1 **19.4%**；DINO patch 26.1%；G2 未过 | 未提交；control 54.40 保持 |

### 0.2 五条硬结论

1. **CIM + TrustGate 是“安全的重尾恢复系统”，不是普适提分器**：灾难 ID-switch 上数量级恢复，655 合并保持基线（+0.057），valid 54.07 < 54.35；最佳 valid 始终是 control 54.40。
2. **长期消失/重现是最大指标缺口**：valid baseline `reappear 33.26` vs `disappear 66.90`；S2 dev 340 事件中 52.9% 重现值 IoU<0.1，76.8% 重现面积 <0.5%；oracle per-object +10.55 证明“完美重捕获”价值巨大。
3. **候选生成已经不是主要瓶颈，选择是**：第6轮 no-GT 1,200 候选在全量 340 事件上保住 62.6% any-correct；但 no-GT verifier top-1 只有 19.4%（A→B），DINO patch 26.1%，第5轮最好 30.4%。metadata、颜色、NCC、pred IoU、raw DINO cosine 都已饱和。
4. **GT-dedup 是最重要的实验陷阱**：用 GT IoU 保留正确候选会把 ceiling 和 verifier 分数显著高估（64.5% vs 19–22%）；后续所有“可部署”结论必须使用 **no-GT** 候选。
5. **在“重现第一帧”做重捕获是错误的问题表述**：重现目标中位数面积仅 0.13%，第一帧往往最小、最模糊、最易被遮挡；在这个帧上从 1,200 个候选里选 1 个，等价于在信息量最低的观测上做最难的分类。

### 0.3 第7轮要回答的三个问题

1. **延迟锚点有没有上限**：如果把重捕获推迟到重现后 5–20 帧、目标更大/更稳定的帧，用 GT 锚点做双向修复，S2 dev 还能拿到多少 oracle 增益？（第4轮是在每个重现帧注入 GT；本轮是“延迟锚点” oracle。）
2. **baseline 自己的“后程恢复”能否当锚点**：很多事件在重现后几帧 baseline 会自己恢复；如果能可靠地找到“baseline 已经对了”的后程帧，用它做锚点、向前/向后桥接，能否把 oracle 的一部分变成可部署收益？
3. **3–5 个身份条件化提案 + 相对外观验证能否把锚点精度做到 ≥0.7**：不再从 1,200 个点提示候选里选，而是用 last-seen mask prompt、first-frame mask prompt、模板 NCC 峰、默认 mask refine 生成少量“带身份”的提案，做视频内相对排序，而不是绝对阈值。

### 0.4 目标与成功分层

| 层级 | 判据 |
|---|---|
| **最低成功（必须）** | 期末报告 / 课堂展示 / 复现包齐全；六轮结果与负结果如实披露；S1 dev、dev60 无实质回退；valid 保留 control **54.40**；至少 3 个典型场景有清晰定性对比（含失败案例） |
| **目标成功** | BRIDGE 在 S2 dev：J&F ≥72.09、reappear ≥46.24、无单视频跌幅 >5pt；至少 3 个 hard5 视频改善 ≥2pt；锚点 precision ≥0.7、coverage ≥30%；S1 dev/dev60 不回归 |
| **冲刺成功** | S2 dev reappear +1.5 以上；valid ≥54.40 并替换 control；至少 5 个典型场景出现可展示的正例；报告形成完整“诊断—方法—负结果—部署建议”闭环 |

> 命名约定：**Track A = 研究主线（BRIDGE）**；**Track V = 外观验证器收口（ contingency）**；**Track B = 交付（报告/展示/复现）**。角色 A/B/C（m1/m2/m3）是机器分工，不等同于 Track。

### 0.5 主终点、红线与提交策略

- **主终点**：S2 dev 的 **reappear J&F**；并行主终点：**锚点 precision / commit precision**（安全提交的精度）。
- **次要终点**：S2 dev 整体 J&F、S1 dev、dev60、hard5 case-level Δ、disappear 指标、changed-frame rate、re-lost rate。
- **红线**：
  - 不在 valid 上做阈值搜索；不为 leaderboard 反复试探；valid 最多 1 次方法包提交。
  - **禁止 GT-dedup 用于可部署评估**；GT 只用于训练标签、oracle 上限与评测。
  - 不做 raw repair（第4轮 A7 已证伪）；per-object 记忆清理只在锚点被确认后启用。
  - 不做 SAM2 全量微调、RL 记忆控制器、多路径记忆树；不重复前人 crop/LoRA/多记忆槽路线。
  - 任何阶段出现 >5pt 单视频跌幅 → 立即停止该方法，回到上一安全版本。
  - 所有 test/valid 集只在冻结后评一次；S2 dev 只作 dev，不宣称无偏 test。
- **提交策略**：control **54.40（1104053）** 是保底；baseline **54.35（1102402）** 是第二保险。若 BRIDGE 未过 G3/G4，不提交；最终报告把 BRIDGE 作为诊断/负结果章节。

---

## 1. 六轮证据与第7轮判断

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

valid 指标拆解（baseline）：J 52.38 / F_new 56.31 / disappear 66.90 / **reappear 33.26**。reappear 是最大缺口。

**S2 dev（100 视频 / 218 目标 / 13,481 帧 / 340 重现事件）**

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
| 1/16 单尺度候选：候选正确率 / 含正确候选 trigger | 3.53% / 6.18% |
| 多尺度 1/16+1/8+1/4：候选正确率 / 含正确候选 trigger | 3.82% / **11.51%** |
| 340 事件 ±2 帧事件级 any-correct | **13.8%**（default-failure 16.7%） |
| 5 个困难视频 23 事件 ceiling | **16/23（69.6%）** |
| no-GT 1,200 全量 340 事件 any-correct | **62.6%（213/340）** |
| no-GT default-failure any-correct | **47.2%（85/180）** |
| no-GT hard5 1,200 any-correct | **65.2%（15/23）** |
| GT-dedup 211 事件 verifier OOF top-1 | 64.5%（**泄漏，不可部署**） |
| GT-dedup → no-GT hard5 top-1 | 4.3%（1/23） |
| no-GT 170 事件 OOF top-1 | 22.4% |
| no-GT A→B top-1 / top-5 | 19.4% / 30.0% |
| no-GT A→hard5 top-1 | 13.0%（3/23） |
| DINO patch 最好 top-1 | 26.1%（6/23） |
| 第5轮 D8 最好 top-1 | 30.4%（7/23） |

### 1.2 为什么第7轮要换问题表述

第4–6轮的主线是“在重现帧生成候选 → 选候选 → 注入”。结果非常一致：

- **候选生成可以做得很好**：从 1/16 单尺度 6.18%，到多尺度 11.51%，到模板+grid+ROI 的 5 个困难视频约 70%，再到 no-GT 1,200 全量 62.6%。
- **选择始终上不去**：GT-dedup 上的 64.5% 是泄漏；no-GT 上 metadata 19.4%、DINO patch 26.1%、v5 最好 30.4%；提高阈值只降低 coverage，不提高 precision。
- **瓶颈是信息，不是模型**：重现第一帧的目标中位数面积 0.13%、76.8% 的事件 <0.5%；在这个帧上，候选 crop 大部分是背景，同类干扰物在 RGB/DINO 空间非常接近。换更大的分类器或更多 metadata 不能创造不存在的身份信息。

因此第7轮的核心判断是：

> **不是“候选不够多”，也不是“selector 不够强”，而是“问错了帧”。** 把重捕获推迟到目标重新变大、变清晰、运动稳定的帧，再用双向传播回填缺口，可以把“在 1,200 个极小候选里选 1 个”降级为“在 3–5 个身份条件化提案里选 1 个”，并且把绝对阈值降级为视频内相对比较。

这也解释了为什么第4轮 oracle 的 +10.55 一直没有变成可部署收益：oracle 是在**每个重现帧**注入 GT；可部署方法却在**信息量最低的重现帧**做最难的候选选择。延迟锚点把“选择”移到信息量更高的帧，把“回填”交给 SAM2 的传播能力。

### 1.3 第7轮假设与预注册判据

| 编号 | 假设 | 对应实验 | 判定 / Gate |
|---|---|---|---|
| **H1** | 失败事件中，baseline 在重现后 20 帧内自己恢复（IoU≥0.5）的比例 ≥30%；且延迟锚点 oracle 的增益 ≥+3.0 J&F / reappear ≥+10 | E1、E2 | 若 <30% 且 oracle <+2 → 延迟锚点上限不足，转 Track V 或交付 |
| **H2** | 用 baseline 自己的后程正确 mask 做锚点（oracle 选帧）能保留延迟锚点 oracle 的 ≥1/3 增益，且 ≥+1.0 J&F | E3 | 若 <+1.0 → 自锚点不足，必须有候选锚点 + 验证器 |
| **H3** | 3–5 个身份条件化提案 + 相对外观排序能在 S2 dev 上做到锚点 precision ≥0.70、coverage ≥30% | E4 | 若 precision <0.7 或 coverage <20% → 不集成；转 Track V 或交付 |
| **H4** | BRIDGE 集成后：S2 dev J&F ≥72.09、reappear ≥46.24、无 >5pt 单视频跌幅；S1 dev ≥51.0、dev60 ≥58.4；valid ≥54.40 才替换 control | E5、E6、E7 | 有害 → 停止；安全但中性且 ≥3 个 case 改善 → 只做定性交付，不提交 valid |

> **分析预注册**：主终点为 S2 dev reappear J&F；安全指标为单视频 Δ<−5pt 的数量、disappear Δ、changed-frame rate、锚点 precision、re-lost rate。所有阈值只在 train/val 或 S2 dev/S1 dev 上决定；test/valid 只评一次；报告全部结果（含负结果），不只报好结果。

---

## 2. 方法：BRIDGE

### 2.1 总览

**BRIDGE = Bidirectional Repair with Identity-Gated Evidence**。它是第4–6轮“长期消失/重现”路线的收口：不改变 SAM2 主轨迹，只在“缺席—重现”事件上增加“延迟锚点 → 少量身份条件化提案 → 相对验证 → 双向桥接 → 安全提交/回滚”。

```text
输入：视频 + 首帧 GT mask（多目标逐 object）
每帧 t、每个 object o：
  1) 默认 SAM2/RCMS 传播 → mask、object score、空 mask、面积、质心
  2) 状态机：STABLE / SUSPECT / ABSENT / REACQUIRE / REPAIR / COMMIT / ROLLBACK
  3) ABSENT：默认 mask 连续为空 ≥ k 帧；记录 last-seen 模板（最后一个高分可见帧）
  4) REACQUIRE（延迟锚点）：
     a) 在重现后窗口 [t0, t0+W] 内（W=15，可配 10–20）
     b) 逐帧计算锚点分数：面积增长、稳定性、相对外观、默认置信度
     c) 选择“目标更大、更稳定、更像 last-seen”的帧 t_a，而不是第一个重现帧
  5) PROPOSE（3–5 个身份条件化提案）：
     a) P0：t_a 的默认 mask（如果非空且稳定）
     b) P1：last-seen mask 经模板 NCC 平移/缩放后作为 mask prompt
     c) P2：first-frame mask 经同样变换后作为 mask prompt
     d) P3：模板 NCC 峰的点提示（top-1）
     e) P4：ROI crop 放大后的点/掩码提示（极小目标）
  6) VERIFY（相对外观验证）：
     a) SAM2 FPN 1/4+1/8+1/16 描述子（IVer v3 风格）+ DINOv2 patch/CLS
     b) 与 last-seen/first-frame 模板的逐块相似度、负原型相似度、几何、稳定性
     c) 视频内相对排序 + 事件级 margin；不用绝对阈值
  7) REPAIR：
     a) 在 t_a 注入锚点 mask；只清当前 object 在 [t_a-r, t_a+r] 的非条件记忆
     b) 以 t_a 为起点做前向 + 反向传播（反向用反转帧序列）
     c) 只在 [reappear, t_a] 内、且默认为空/低分的帧回填；缺席帧保持空
     d) 合并回 baseline 输出；其他 object 不变
  8) COMMIT / ROLLBACK：
     a) 提交后监控 3 帧；分数下降/空 mask/面积突变 → 回滚
     b) 不满足条件 → abstain，保留 baseline
```

设计原则：

- **换帧而不是换分类器**：第6轮证明 metadata/ DINO cosine 在重现第一帧上饱和；延迟锚点把选择移到信息量更高的帧。
- **少量提案而不是 1,200 候选**：P1/P2 是“带身份”的 mask prompt，候选空间从 1,200 降到 3–5；选择问题从“大海捞针”变成“少量比较”。
- **相对而不是绝对**：第3轮 absolute verifier 在 valid 上 6 个切换净 −0.12；本轮只在视频内/事件内比较，不把 0.5 这种绝对阈值搬到 valid。
- **传播而不是单帧注入**：单帧候选 mask IoU 约 0.7，直接注入会漂移；双向传播用多帧一致性平滑缺口，锚点只需“大致正确”。
- **安全优先**：不能确定就 abstain；per-object 清理；缺席帧保持空；可回滚；开关默认关闭，关闭即逐位回退 B0。

### 2.2 M1：缺席/重现状态机

- **STABLE**：默认 mask 非空、面积与上一帧比在 [0.5, 2]、IVer 分数高于视频内中位数。
- **SUSPECT**：默认 mask 面积突降 >50%，或 IVer 分数跌破视频内 20% 分位。
- **ABSENT**：默认 mask 连续为空 ≥2 帧，或面积 <极小阈值（如 0.01% 画面）连续 ≥3 帧；记录 last-seen 帧与 mask。
- **REACQUIRE**：缺席后出现非空默认 mask，或候选/提案在窗口内出现稳定峰；进入延迟锚点窗口。
- **REPAIR**：锚点确认后，双向传播；只改当前 object，不动其他 object。
- **COMMIT / ROLLBACK**：提交后 3 帧监控；异常回滚。

状态机只依赖默认输出与轻量分数，训练-free；所有阈值在 train/S2 dev 上冻结，不拿到 valid 上调。

### 2.3 M2：延迟锚点选择

对每个缺席事件，在窗口 `[t0, t0+W]`（`t0` = 首次非空/首次可疑重现帧，W=15）内逐帧打分：

```text
anchor_score(t) =
    w_a * area_rank(t)                  # 目标越大越好（相对窗口内）
  + w_s * stability(t)                  # 与 t-1/t+1 的 mask IoU、面积比
  + w_p * appearance(t)                 # 与 last-seen/first-frame 的相对外观相似度
  + w_d * default_conf(t)               # 默认 object score / IVer / IoU head
  - w_n * neg_sim(t)                    # 与其他 object/背景负原型的最大相似度
```

约束：

- 面积 ≥ `max(2 × area_at_reappear, 0.2% 画面)`（至少比第一帧大，避免在最小帧选锚点）；
- 稳定性 ≥3 帧（与前后帧 mask IoU ≥0.5，面积比 ∈[0.5, 2]）；
- 若窗口内没有满足约束的帧 → abstain，不做修复；
- 锚点帧不要求是“重现第一帧”；允许 `t_a = t0 + 3…15`。

**为什么不是直接用最后一个可见帧（last-seen）**：last-seen 在缺席前，目标可能已被遮挡/形变；延迟锚点在重现后，目标已经重新可见，外观更接近当前状态。两者都保留为模板，不互相替代。

### 2.4 M3：身份条件化提案

在锚点帧 `t_a` 生成 3–5 个提案，而不是全帧 1,200 个点：

| 提案 | 生成方式 | 作用 |
|---|---|---|
| **P0 默认** | `t_a` 的默认 SAM2 mask（若非空） | 保留“baseline 已经对了”的选项；质量最高时直接用 |
| **P1 last-seen mask prompt** | 用模板 NCC 估计 last-seen→t_a 的平移/缩放；把 last-seen mask 变换后作为 mask prompt 解码 3 个 multimask | 带目标形状/身份；对形变有一定容忍 |
| **P2 first-frame mask prompt** | 同上，用首帧 GT mask 变换后作为 mask prompt | 长期身份锚点；对颜色/纹理稳定目标有效 |
| **P3 模板 NCC 点提示** | 灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4，6 尺度，top-1 峰 → point prompt 解码 | 模板定位最准时的兜底 |
| **P4 ROI 点/掩码提示** | 以 NCC 峰为中心 crop 400→1024，stride 64 的少量点/掩码提示 | 极小目标（<0.5%）的最后手段 |

后处理：

- 按 mask IoU >0.7 去重；每个来源最多保留 2 个；
- 与其他 object 的当前 mask 重叠 >0.5 的提案降权（per-object 隔离）；
- 负原型相似度只作为 **软特征**，不在提案阶段硬拒绝（第4轮 3k6x255n f102 的正确候选被 `neg=0.713 > 0.60` 硬门控拒绝，是直接教训）；
- 提案 mask 用 RLE 存储；记录来源、pred IoU、面积、bbox、质心、模板分数。

### 2.5 M4：相对外观验证

#### 2.5.1 特征

- **SAM2 FPN 描述子**（IVer v3 风格）：1/4（32ch）、1/8（64ch）、1/16（256ch）的 mask-mean / ring-mean / bbox-mean；与 last-seen/first-frame 模板的逐块 cosine；共约 1,000 维。
- **DINOv2 patch/CLS**：ViT-S/14 默认（已缓存）；候选 bbox+20% crop，背景置前景均值；CLS cosine、mask 内 patch 平均、4×4 grid cosine、背景 ring 负原型；若时间允许升级 ViT-B/14。
- **几何**：log 面积、面积比、bbox 宽高、质心位移、默认 IoU、object score、IoU head。
- **负证据**：同视频其他 object 的 first-frame/当前 mask 特征、背景 hard-negative、默认 mask（缺席时）的 max/top2 cosine。
- **稳定性**：与 t_a±1 的提案 mask IoU、面积比、质心位移。

#### 2.5.2 模型与训练

- 轻量 pairwise/pointwise ranker：LogisticRegression / HistGradientBoosting / 2 层 MLP（256 hidden，dropout 0.2），输出 `p_anchor`（候选与 GT IoU≥0.5）。
- 训练事件：628 pool + train split 中挖掘的缺席/重现事件；目标 **1,000+ 事件**；按视频 80/20 拆分。
- 负样本：同事件其他提案、同视频其他 object、背景/静态大块、默认 mask（缺席时）、高模板分但 IoU<0.1 的“自信错误”。
- 损失：BCE + pairwise ranking（正例 > 硬负例 + margin）+ 质量回归（辅助预测 IoU）。
- 校准：在 held-out train 上选“precision ≥0.7 的最小阈值”；报告 coverage；**不在 valid 上调**。
- 事件级相对化：对每个事件的提案做 rank/z-score/margin，把绝对分变成相对分；这是对 v3/v4 “绝对阈值不适配”的直接修正。

#### 2.5.3 零样本 → 官方模型的迁移约束

BRIDGE 的锚点 ranker 在零样本 SAM2.1-L 特征上训练；官方 MOSEv2 模型的特征分布不同（第3轮官方特征 IVer 只提升 0.0064，且 TrustGate 迁移仍有分布差）。因此：

- **dev 主线**：ranker 在零样本特征上训练/评估，S2 dev/S1 dev 只评不调；
- **valid**：优先使用 **training-free 相对分数**（模板 NCC + P1/P2 mask prompt + FPN/DINO 视频内相对 rank），不直接把零样本 ranker 搬到官方模型；
- 若必须用 ranker，先在 official 特征上采集 100–200 个事件做校准/微调；校准后 commit precision <0.7 则不提交 valid；
- 这条约束是为了避免第3轮“零样本 verifier 迁移官方模型后净负”的重演。

#### 2.5.4 与第5/6轮 verifier 的区别

| 维度 | v5 GridVer | v6 metadata verifier | 第7轮 BRIDGE |
|---|---|---|---|
| 候选空间 | 1,200–1,600 全帧候选 | 1,200 no-GT 候选 | **3–5 身份条件化提案** |
| 查询帧 | 重现第一帧 | 重现第一帧 | **延迟锚点（更大/更稳）** |
| 特征 | IVer + pred/面积/DINO CLS | pred/color/NCC/面积/距离 | **FPN 多尺度 + DINO patch + 负原型 + 稳定性** |
| 分数 | 绝对/手工融合 | 事件级相对 + HGB | **视频内相对 + 事件级 margin + 校准** |
| 选择 | top-1 | top-1 | **top-1 提案 + 轨迹/传播确认** |

### 2.6 M5：双向修复

1. 在 `t_a` 注入锚点 mask（当前 object）；
2. 只清理当前 object 在 `[t_a-r, t_a+r]` 的非条件记忆，`r = num_maskmem × memory_temporal_stride`；不清其他 object、不删首帧 anchor；
3. **前向**：从 `t_a` 继续默认前向传播（或重新跑前向），得到 `t_a+1…`；
4. **反向**：把帧序列反转，以 `t_a` 的锚点 mask 作为“首帧”，反向传播到 `reappear`，得到缺口帧；
5. **合并**：只替换当前 object 在 `[reappear, t_a]` 的 mask；`t_a` 之后默认保留 baseline 前向输出（除非新前向在连续 3 帧上显著更优且稳定），避免大范围改动；
6. **缺席守卫**：如果某帧在默认中是空、且修复 mask 不稳定（与前后帧 IoU<0.5）或 presence 相对分低于视频内阈值，则保留空；**不允许在真实缺席段幻觉**；presence 用视频内相对分数/默认空率，不用绝对 IVer 阈值；
7. **多 object**：修复 pass 以 t_a 的所有 object 默认 mask 初始化，保证非重叠约束；最终只替换目标 object，其他 object 用 baseline 输出；
8. **回滚**：提交后 3 帧监控；若 `p_anchor` 下降 >0.2、mask 变空、面积突变 >3×、或与默认冲突，恢复 commit 前的记忆与输出。

### 2.7 M6：与 CIM/TrustGate 的组合

- 最终系统 = **TrustGate + CIM + BRIDGE（可选层）**：
  - TrustGate 先在视频级判断“轨迹是否已灾难性失败”；
  - CIM 负责灾难 ID-switch 的局部恢复（已有正例 36cc/2bc0）；
  - BRIDGE 负责长期消失/重现的延迟锚点桥接；
  - 三者不叠加在同一事件：CIM 的切换事件不再触发 BRIDGE；BRIDGE 的修复事件不再触发 CIM。
- `--bridge` 默认关闭；关闭时逐位回退 B0；
- 只在 TrustGate 标记的视频或长缺席事件上启用；健康视频不动；
- 记录每次 anchor/proposal/commit/rollback 的 JSONL，供失败分析。

### 2.8 与已有工作的关系

- **SAM2Long**：全视频多路径记忆树；BRIDGE 不做树搜索，只在缺席事件上做延迟锚点 + 双向修复，成本低、可解释。
- **DAM4SAM**：训练式干扰物感知记忆；BRIDGE 主轨迹 training-free，只训练轻量锚点 ranker。
- **OAMVOS / StreamDAM**：缺席/存在性状态机与流式记忆；BRIDGE 增加“延迟锚点 + 双向桥接 + 相对验证”。
- **XMem / Cutie**：长期记忆与对象记忆；BRIDGE 不重建记忆结构，只做事件级修复。
- **SAM2Dual**：双记忆/长时记忆；BRIDGE 不重复双记忆门控。
- **Re-Prompting SAM3 / Competitive Memory Readout**：外部 detector/概念提示；BRIDGE 使用 SAM2 自身 mask prompt 与模板，不依赖 SAM3。
- **DINOv2 / ReID**：BRIDGE 用 patch/CLS + 负原型 + 相对排序，而不是只换 CLS backbone；这是第5/6轮 DINO 负结果的直接深化。
- **关于 SAM3**：本轮主基座仍是 SAM2.1，原因是 60h 内需要复用六轮的 CIM/TrustGate/候选/评测资产；SAM3 只做 G0 可行性探测（≤1h）与定性对照，不进入主路径。若探测显示 SAM3 可用且显著更强，报告给出 SAM2 vs SAM3 的定性对比，并说明 BRIDGE 与基座无关。

---

## 3. 实验设置

### 3.1 数据与划分

| 用途 | 集合 | 规模 | 说明 |
|---|---|---|---|
| train 事件挖掘 | MOSEv2 train | 3,664 视频 / 7,629 目标 / 304,017 帧 | 只用于训练/验证锚点 ranker |
| 训练池 | 628 pool（排除 655 评测视频） | 628 视频；verifier_train 439 / val 189 | 防泄漏；复用第5/6轮事件与候选 |
| 主 dev | S2 dev | 100 视频 / 218 目标 / 13,481 帧；340 事件 | 只作 dev，不训练 |
| 困难压力集 | hard5 | 5 视频 / 23 事件（0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186） | 只作 stress test，不调参 |
| 安全 dev | S1 dev / dev60 | 89 / 60 视频 | 拥挤/常规场景回归检查 |
| 确认集 | S1 test / S2 test / test60b / rand200 | 88 / 100 / 56 / 200 | 冻结后最多评一次 |
| 官方 | valid433 | 433 视频 / 66,526 帧 | 只首帧 GT；最多 1 次方法提交 |

**防泄漏**：

- 训练事件只来自 train split；628 pool 与 655 评测视频哈希不相交；
- S2 dev 只作 dev；S1 test/S2 test/test60b/rand200 只在 G3 通过后评一次；
- 所有阈值只在 train/val 或 S2 dev/S1 dev 上决定；
- valid 不在本地调阈值；只提交冻结包；
- **禁止 GT-dedup**：所有可部署提案/锚点/候选评估必须使用 no-GT 或真实推理输出；GT 只用于标签、oracle 上限与评测。

### 3.2 模型与推理协议

- train/dev 定量：零样本 SAM2.1-Large（`sam2.1_hiera_large.pt`），FP16，1024 输入，首帧 GT，非重叠；
- valid：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`，FP16，官方 RCMS/MQF；
- 模板 NCC：灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4；尺度 {0.5, 0.75, 1.0, 1.33, 1.77, 2.0}；top-3 峰；
- mask prompt：last-seen/first-frame mask 经 NCC 平移/缩放后作为 prompt；解码 3 个 multimask；
- DINOv2：ViT-S/14 默认（已缓存），224；若 D4 不足，升级 ViT-B/14（时间盒 ≤4h）；
- 双向传播：前向用 `propagate_in_video`；反向用反转帧目录（symlink）与独立 predictor state；
- 确定性：`torch.use_deterministic_algorithms(True)`，固定 cuBLAS workspace；FP16；
- 指标：官方 `metricsv2`，首末帧不计；J、F_new、J&F_new、disappear/reappear。

### 3.3 指标

**事件级（主）**

- 延迟锚点窗口覆盖率（有满足约束的锚点帧的事件比例）；
- 锚点 precision（锚点 mask 与 GT IoU≥0.5 的事件比例）；
- 提案 top-1 / top-2 正确率；
- commit precision（提交事件中 mask IoU≥0.5 的比例）；
- coverage（提交事件占 GT 事件比例）；
- re-lost rate（提交后 10 帧内再次丢失的比例）；
- 按缺席长度/面积分层。

**视频级**

- J&F、reappear、disappear；
- Δ vs B0、胜/负/平；
- 配对 bootstrap 10,000 次（视频重采样，seed=42），95% CI；
- 分桶（基线 J&F <10、10–30、30–50、50–70、≥70）。

**安全**

- 单视频 Δ<−5pt 的数量；
- disappear Δ（修复是否在真实缺席段幻觉）；
- changed-frame rate；
- commit precision；
- re-lost rate；
- 空 mask 率、灾难性 ID-switch 次数。

**定性**

- case-level J&F（整段 + 事件窗口）；
- mask 边界/身份/时序一致性；
- 与 baseline、CIM、TrustGate 的同帧对比；
- 延迟锚点选择的时间线（为什么选 t_a，不选第一帧）。

### 3.4 基线与消融

**基线**

- B0：零样本 SAM2.1-L；
- CIM v1（gate2）；
- TrustGate；
- 第5轮最好可部署组合（GridVer + DINO `0.3p+dino`）；
- 第6轮 no-GT metadata verifier；
- Oracle per-object（非部署上限，仅作参照）；
- 第7轮新增：延迟锚点 oracle、baseline-self anchor repair。

**BRIDGE 消融**

| 消融 | 目的 |
|---|---|
| 修复发生在重现第一帧（t_a=t0） | 验证“延迟锚点”的必要性 |
| 只前向，不反向 | 验证双向桥接的必要性 |
| 只反向，不前向 | 验证方向贡献 |
| 默认 mask 锚点 only（P0） | 验证身份条件化提案的必要性 |
| P0+P3（无 mask prompt） | 验证 mask prompt 的贡献 |
| 无相对排序（绝对阈值） | 验证相对校准的必要性 |
| 无负原型特征 | 验证负证据 |
| 无稳定性约束 | 验证锚点稳定性 |
| 无缺席守卫 | 验证安全机制 |
| 无 per-object 隔离 | 验证多目标干扰 |
| 无 rollback | 验证安全性 |
| W ∈ {5, 10, 15, 20} | 延迟窗口敏感性 |
| 面积阈值 ∈ {0.1%, 0.2%, 0.5%} | 锚点大小敏感性 |
| DINO ViT-S / ViT-B | 特征容量 |
| 候选锚点（P1–P4）vs 仅 baseline 自锚点 | 提案贡献 |

---

## 4. 实验矩阵与 Gate

| ID | 实验 | 目的 / 假设 | 输入 → 输出 | 判定 | 主机器 |
|---|---|---|---|---|---|
| **E0** | 环境、资产、复现 | control/baseline 一致；终端/数据/权重可用；无泄漏 | 三机环境 → 报告/哈希 | **G0** | m1/m2/m3 |
| **E1** | 未来恢复诊断 | H1：失败事件中 baseline 后程恢复的比例；最佳延迟帧分布 | B0 逐帧 mask + GT → `future_recovery.json` | **D1** | m1 |
| **E2** | 延迟锚点 oracle | H1：延迟锚点 GT 修复的上限 | GT + 事件 → `oracle_delayed` | **D2** | m2/m3 |
| **E3** | baseline 自锚点修复 | H2：自锚点能保留多少 oracle 增益 | B0 mask + 事件 → `self_anchor` | **D3** | m2/m3 |
| **E4** | 身份条件化提案 + 相对验证 | H3：锚点 precision/coverage | 事件 + 模板 + FPN/DINO → ranker/anchors | **D4** | m1/m2 |
| **E5** | 集成与 S2 dev | H4：安全提交能否转成视频收益 | BRIDGE → SAM2 推理 → S2 dev | **G3** | m1/m2/m3 |
| **E6** | 安全/消融 | 验证每个模块；S1 dev/dev60 回归 | S2 dev/hard5/S1 dev/dev60 → 表 | **G4a** | m2/m3 |
| **E7** | 官方 valid | H4：能否 ≥54.40 | 冻结包 → valid433 | **G4b** | m1/m2/m3 |
| **E8** | 定性/失败分析 | 交付 20+30 分 | 6 个 case → gallery/report | 素材 | m3 |
| **E9** | 报告/展示/复现 | 交付 | 文档/包 → 最终 | **G5** | 全员 |
| **V1** | 外观验证器收口（ contingency） | 若 D2/D3 失败：FPN+DINO+负原型的 no-GT verifier 能否过线 | no-GT 候选 → verifier | **V1 Gate** | m1/m2 |

### E0：环境与复现（H0–4）

- 检查三机 GPU、磁盘、venv、数据/权重、DINO 缓存、模板 NCC/OpenCV；
- 校验 control zip SHA `533bb42d…`，确认 54.40；baseline 54.35 作为第二保险；
- 跑 dev60 B0 smoke test，确认指标与历史一致（±0.05）；
- 检查 628 pool 与 655 评测视频哈希不相交；
- 清理 m1/m2/m3 上第4–6轮遗留进程（`/tmp/v4`、`/tmp/v5`、`/tmp/v6`、`run_batch.py`、`make_image_grid*`、`dino_patch_pilot` 等）；确认 GPU 0MiB；
- 终端入口：优先 7860 `/terminal` router；2000 仅作备用；记录 Terminal ID；
- 可选 SAM3 可行性探测（≤1h）：若已有代码/权重，跑一个视频 smoke test；否则关闭分支；
- **G0 判定**：control/baseline 哈希正确；dev60 B0 复现 ±0.05；三机空闲；无泄漏。

### E1：未来恢复诊断（H2–6）

- 用现有 S2 dev B0 逐帧预测（`/tmp` 或 `cim/results/v4/metrics/base_s2dev`；若预测不在，重跑 100 视频约 1–1.5h）；
- 对 340 个事件，计算：
  - `iou_at_reappear`、`iou_at_t+k`（k=1..20）、`best_later_iou`、`best_later_frame`；
  - `recovered`：`iou_at_reappear < 0.1` 且 `best_later_iou ≥ 0.5`；
  - `area_at_reappear` / `area_at_best_later` / `area_growth`；
  - 按缺席长度、面积桶、hard5 分层。
- 输出 `future_recovery.json` + 报告表；
- **D1 判定**：失败事件中 `recovered` 比例 ≥30%（或 ≥50 事件）→ 自锚点有供给；否则自锚点路线弱，优先候选锚点/ Track V。

### E2：延迟锚点 oracle（H4–10）

- 实现 `oracle_delayed_anchor.py`（基于 `oracle_reinit.py`，但注入帧改为 `t_a`，并支持前向+反向）；
- 先在 hard5 23 事件做 pilot（1–2h）；若 hard5 延迟锚点 oracle ≥+3 J&F 或 ≥30% 事件改善，再跑 S2 dev 340 事件；
- oracle 选帧：在 `[t0, t0+20]` 内选 GT IoU 最高且面积 ≥0.2% 的帧；若没有，选面积最大帧；
- 对比：B0、第4轮 oracle（重现帧注入）、延迟锚点 oracle；
- 指标：S2 dev J&F/reappear/disappear、事件级改善、胜/负/平、bootstrap；
- **D2 判定**：延迟锚点 oracle ≥+3.0 J&F 或 reappear ≥+10；若 <+2 → 延迟锚点上限不足，停止 Track A，转 Track V/交付。

### E3：baseline 自锚点修复（H8–14）

- 用 baseline 自己的后程 mask 做锚点；锚点帧先用 **oracle 选帧**（只看 baseline mask 与 GT 的 IoU，用于测量“自锚点上限”，不是可部署）；
- 只对 `recovered` 事件做修复；对比 B0；
- 指标：J&F、reappear、事件级改善、保留 oracle 增益的比例；
- **D3 判定**：≥+1.0 J&F 且 ≥1/3 的 D2 增益 → 自锚点有希望；否则必须有候选锚点 + 验证器（E4 的 P1–P4）。

### E4：身份条件化提案 + 相对验证（H12–22）

分三步：

**E4-0 训练事件挖掘（H12–14，m2/m3 分片）**

- 用 `mine_events.py` 从 628 pool（必要时加 train split）挖掘缺席/重现事件：缺席 ≥2 帧、重现后窗口 ≥5 帧；按缺席长度 {2–4, 5–9, 10–29, ≥30} × 面积 {<0.5%, 0.5–2%, ≥2%} 分层；目标 **1,000+ 事件 / 250–300 视频**；
- 视频级 80/20 拆分；hard5 与 S2 dev 不进入训练；
- **关键防泄漏**：训练时的延迟锚点 `t_a` 必须用与推理相同的 heuristic 选择（面积/稳定性/默认分数），**不能用 GT 选帧**；GT 只用于提案标签（IoU≥0.5）与评测；
- 若挖掘耗时超预算，降到 500 事件/150 视频，但保持分层；不降低 hard5。

**E4a（hard5 pilot，2–3h）**

- 对 23 个事件，在延迟锚点生成 3–5 个提案（P0–P4）；
- 提取 FPN/DINO 特征；在 E4-0 训练事件上训练一个小 ranker，hard5 只评估；
- 统计锚点 precision、top-1、coverage、提案来源贡献；
- 若 hard5 锚点 precision <0.5，先检查提案质量（P1/P2 mask prompt 是否 IoU≥0.5），再决定是否升级特征。

**E4b（S2 dev 340 事件，6–8h）**

- 在 S2 dev 上只评估，不调参；所有阈值来自 train/val；
- 输出 `anchors_s2dev.json`：每事件 t_a、top-1 提案、分数、margin、是否正确（GT 仅评测）；
- **D4 判定**：锚点 precision ≥0.70、coverage ≥30%、top-1 ≥0.5×**提案集 ceiling**（提案集 ceiling = 至少一个 P0–P4 正确的比例，不是 1,200 候选 ceiling）；若 precision <0.7 或 coverage <20% → 不集成；转 Track V 或交付。

### E5：集成与 S2 dev（H20–32）

- 在 `sam2_video_predictor.py` 增加 `bridge_*` 开关，默认关闭；关闭时逐位回退 B0；
- 实现事件状态机、延迟锚点、提案、ranker、双向修复、per-object 清理、rollback；
- 三机按视频分片跑 S2 dev 100 视频；
- 与 B0/CIM/TrustGate/v5 best/v6 verifier 对比；
- **G3 判定**：S2 dev J&F ≥72.09、reappear ≥46.24、无 >5pt 单视频跌幅、≤3 个 changed 视频、至少 3 个 hard5 视频 +2pt；
- 若有害：立即停止，保留 TrustGate+CIM；若安全但中性且 ≥3 个 case 改善：只做定性交付，不提交 valid。

### E6：安全、消融与失败分析（H30–42）

- 按 3.4 的消融表跑 S2 dev/hard5；
- S1 dev 89、dev60 60 回归检查；
- 重点分析：
  - 延迟锚点选错的原因（目标太小、遮挡、模板过期、负原型误导）；
  - 提案 P1/P2 的 mask prompt 是否真的带身份；
  - 双向传播是否在真实缺席段幻觉；
  - 多目标视频是否互相伤害；
  - rollback 是否触发、触发后是否恢复；
- **G4a 判定**：S1 dev ≥51.0、dev60 ≥58.4、无 >0.5 回归；disappear 不下降 >1pt。

### E7：官方 valid（H38–44）

- 只在 G3/G4a 通过后跑；valid433 一次（三机分片推理 + 打包）；
- **先做 official 迁移检查**：在 official 特征上抽 100–200 个事件，比较 training-free 相对分数与零样本 ranker 的 commit precision；不过 0.7 就改用 training-free 锚点分数，或直接不提交；
- 与 control 54.40 对比；
- 若 ≥54.40，提交并替换最佳；若 <54.40，保留 control，不重复提交；
- 记录 submission id、zip hash、逐项指标；
- **G4b 判定**：valid ≥54.40 才替换；否则 control 保持。

### E8：定性与失败分析（H30–60，Track B 并行）

- 6 个 case 的三联帧/GIF/时间线；
- 课堂 deck（8–10 分钟）；
- 期末报告；
- 复现包、资产哈希、README 更新；
- 最终审计。

### V1：外观验证器收口（ contingency，H14–24，时间盒 10h）

若 D2/D3 失败（延迟锚点上限 <+2 或自锚点 <+1），启动 Track V：

- 用第6轮 no-GT 1,200 候选（已存在）；
- 提取 **SAM2 FPN 1/4+1/8+1/16 描述子（IVer v3 风格）+ DINOv2 patch/CLS**，加入负原型特征与事件级相对 rank；
- 训练 LogReg/HGB/MLP（视频级 GroupKFold；硬负样本）；
- 先在 hard5 23 事件评估，再在 no-GT shard A/B 170/170 事件上评估；
- **V1 Gate**：hard5 top-1 ≥9/23 或 S2 dev top-1 ≥0.5×ceiling；commit precision ≥0.7；否则停止 Track A/V，转交付；
- 若 V1 通过，把验证器用于候选锚点（P1–P4）或主重捕获；集成前仍过 G3/G4。

> Track V 是第6轮计划的“未完成部分”：第6轮最终 verifier 实际只用了 metadata，没有训练 FPN/DINO 外观验证器；本轮用 10h 时间盒补上这个缺口。若仍不过，说明在当前特征/数据下选择瓶颈不可解，报告如实收口。

---

## 5. 三机分工与 60 小时时间表

### 5.1 分工

本轮仍按 A/B/C 三角色组织；实际由单人操作三机，按“角色帽子”记录，保证报告中的分工真实。

| 角色 | 机器 | 职责 | 交付 |
|---|---|---|---|
| **A（主控/方法）** | m1 | 代码权威源；状态机/延迟锚点/ranker/双向修复实现；S2 dev 主实验；valid 推理；报告汇总 | 代码、模型、主结果、报告初稿 |
| **B（数据/评测）** | m2 | 数据引擎；B0 逐帧缓存；oracle/self-anchor 修复；评测/统计/bootstrap；防泄漏审计；确认集复跑 | 数据、评测 CSV/JSON、审计记录 |
| **C（交付/独立验证）** | m3 | 模板/mask prompt 提案；DINO/FPN 特征分片；独立抽检；定性素材/gallery；提交打包；复现记录 | gallery、deck、repro、提交包 |

协作约定：

- 三机 `/mnt/workspace` **不是共享存储**；代码/结果通过 2001 文件管理器同步，传输后核对 SHA；
- 长任务用 `bash -lc "<cmd>"` 创建 terminal，保留 Terminal ID；即使 WebSocket 断开，进程仍在跑，重连后可回放输出；
- 用 2002 监控 GPU/CPU/内存/磁盘；每 4h 检查一次磁盘，清理 `/tmp/v7` 的中间帧；
- 任何阈值/结构改动先写 `decision_log_v7.md`，再改代码；旧版本保留 `.orig_v7` 备份；
- 终端服务：优先 7860 `/terminal`；2000 挂起时按第6轮 D001 处理；所有长任务 `flock` + 日志，避免重复进程。

### 5.2 60 小时时间表

| 时间 | m1（A：方法/训练） | m2（B：数据/评测） | m3（C：交付/验证） | Gate |
|---|---|---|---|---|
| H0–2 | 环境/资产/control 校验；代码同步 | 环境/数据分片；B0 smoke | 环境/可视化模板；报告骨架 | — |
| H2–4 | E1 未来恢复诊断（B0 逐帧） | E1 数据/GT 对齐；哈希审计 | 复现包目录；gallery 模板 | **G0（H4）** |
| H4–10 | E2 延迟锚点 oracle（hard5 pilot→S2 dev） | E2 分片修复；评测 | 延迟锚点时间线草图 | **D1（H6）** |
| H8–14 | E3 自锚点修复；E4 提案代码 | E3 分片；oracle 对比；E2 统计 | 提案可视化 pilot | **D2（H10）** |
| H12–16 | E4a hard5 提案 + ranker | S2 dev 锚点复核 | P1/P2 mask prompt 抽检 | **D3（H14）** |
| H16–22 | E4b S2 dev 锚点评估 | E4 特征分片；评测 | 失败案例分析 | — |
| H20–24 | 集成 `--bridge`；5 困难视频 smoke | S2 dev 分片推理 | 定性素材（hard5） | **D4（H22）** |
| H24–28 | S2 dev 全量 | 统计/bootstrap；安全指标 | gallery 更新；deck 初稿 | — |
| H28–32 | S2 dev 消融 | S1 dev/dev60 分片 | 独立复跑抽检 | — |
| H32–36 | 修复/回滚调优（只在 dev） | S1/dev60 统计；审计 | 失败案例/边界案例 | **G3（H34）** |
| H36–40 | valid 准备/推理（若通过） | 确认集统计 | valid 打包/提交记录 | **G4a（H38）** |
| H40–44 | valid 结果分析；方法冻结 | 复现包/资产哈希 | 课堂 deck 完成 | **G4b（H44）** |
| H44–50 | 期末报告主体 | 报告数据核对 | gallery/GIF/视频录制 | — |
| H50–56 | 报告修订；负结果整理 | 最终审计 | 展示彩排 | — |
| H56–60 | 最终提交/归档 | 最终提交/归档 | 最终提交/归档 | **G5（H60）** |

> **硬停止**：H44 之后不再改方法；无论 Track A/V 是否成功，H44–60 全部用于交付。若 D1/D2/D3/D4/G3 任一失败，按第7节预案提前转交付。

### 5.3 并行与同步

- **分片规则**：按视频哈希 `hash(video) % 3` 分到 m1/m2/m3；每个分片输出独立 npz/json，最后在 m1 合并；
- **同步**：每完成一个分片，通过 2001 端口拉取到 m1；文件名带机器/时间戳，避免覆盖；
- **一致性**：所有实验固定模型、分辨率、FP16、确定性；同一配置在三机跑 smoke test，确认指标一致；
- **磁盘**：提案 mask 用 RLE；特征用 float16；预测 PNG 只保留关键 case；定期删除 `/tmp/v7` 的原始帧；
- **失败隔离**：任何单视频 >5pt 跌幅立即记录并停止该配置；不让坏配置进入确认集。

---

## 6. 资源预算

| 项目 | GPU-hours（估） | 说明 |
|---|---:|---|
| B0 逐帧缓存/复核（S2 dev + 训练池） | 4–6 | 复用第4/5轮缓存；缺失时重跑 |
| 训练事件挖掘 + 训练视频 B0 缓存 | 3–5 | 1,000 事件/250–300 视频；三机分片 |
| 延迟锚点 oracle（hard5 + S2 dev） | 4–6 | 每视频一次前向+反向；三机分片 |
| baseline 自锚点修复 | 4–6 | 只对 `recovered` 事件；三机分片 |
| 提案生成（340 事件 × 3–5 提案） | 2–4 | mask prompt/point prompt；batched |
| FPN/DINO 特征提取 | 2–4 | 1,700 提案；ViT-S；ViT-B 另计 |
| 锚点 ranker 训练 | 1–2 | 轻量模型，CPU/GPU 均可 |
| S2 dev 全量（多配置） | 8–12 | 100 视频；三机分片 |
| S1 dev/dev60 确认 | 4–6 | 149 视频；三机分片 |
| valid 433 | 2–3 | 66,526 帧；三机分片 |
| 消融/定性/复现 | 4–6 | 6 个 case 重跑/可视化 |
| **合计** | **38–60** | 3 × 60 = 180 GPU-h 可用；保留 ≥65% buffer |

- **磁盘**：提案/特征约 5–10GB；预测 20–40GB；每阶段结束清理 `/tmp/v7`；
- **内存**：SAM2-L + DINO ViT-S/B < 20GB；ViT-L 不进入主路径；
- **网络**：DINO 权重从 `dl.fbaipublicfiles.com` 可用；HF 不通；m2/m3 复用 m1 的 `torch.hub` 缓存；
- **数据**：MOSEv2 train/valid、官方权重在 `/mnt/workspace`；不随仓库分发。

---

## 7. 风险、回退与决策树

| 风险 | 概率 | 影响 | 预案 / 触发条件 |
|---|---|---|---|
| 失败事件后程恢复比例 <30% | 中 | 高 | D1 未过 → 自锚点供给不足；直接做 E4 候选锚点 + Track V；若 D2 也 <+2 → 转交付 |
| 延迟锚点 oracle <+2 J&F | 中 | 高 | 停止 Track A；转 Track V（10h 时间盒）；仍失败 → 交付 |
| 自锚点 <+1 J&F | 中 | 高 | 必须用候选锚点 P1–P4 + 验证器；不直接用 baseline 自锚点 |
| 锚点 precision <0.7 / coverage <20% | 中 | 高 | 降低 coverage（更保守）；若仍 <0.6 → 不集成，转 Track V/交付 |
| 双向修复在缺席段幻觉 | 中 | 中 | 加强缺席守卫：默认空 + 修复不稳定 → 保留空；评估 disappear Δ；>1pt 下降则关闭修复 |
| 多目标互相伤害 | 中 | 中 | per-object 隔离；修复 pass 以所有 object 初始化；只替换目标 object；必要时只做单目标视频 |
| rollback 频繁/无效 | 低 | 中 | 简化：不做 rollback，只做 commit 后 3 帧分数检查；仍无效则关闭该模块 |
| ranker 从零样本迁移官方模型差 | 中 | 中 | valid 用 training-free 相对分数；或在 official 特征上校准 100–200 事件；commit precision <0.7 则不提交 |
| S2 dev 有收益但 valid 回退 | 中 | 中 | 保留 control 54.40；不重复提交；报告负结果 |
| 时间超支 | 高 | 高 | H44 硬停止 Track A；Track B 从 H0 并行；每周里程碑检查 |
| 环境/终端/磁盘故障 | 中 | 中 | 三机冗余；7860/2000 双入口；缓存权重；定期清理；m3 独立抽检 |
| 训练事件不足/分布偏移 | 中 | 中 | 优先 628 pool + S2 dev dev；hard5 只作 stress；不把 S2 dev 当训练 |
| 外观验证器仍不过线 | 高 | 中 | 接受负结果；报告把“选择瓶颈”作为核心贡献；不做第3次尝试 |

**回退顺序**：

1. 延迟锚点/双向修复失败 → Track V 外观验证器（10h）；
2. 外观验证器失败 → 只做 TrustGate + CIM 的安全系统 + 定性交付；
3. 候选/锚点生成失败 → 不做重捕获，转交付；
4. 任何阶段出现 >5pt 单视频跌幅 → 立即停止该方法，回到上一安全版本；
5. valid <54.40 → 保留 control，不重复提交。

**决策树（简化）**：

```text
G0
├─ fail → 修复环境，不进入实验
└─ pass
   ├─ D1 后程恢复 ≥30%?
   │  ├─ yes → E2 延迟锚点 oracle
   │  │        ├─ D2 ≥+3 → E3 自锚点 → E4 提案
   │  │        └─ D2 <+2 → Track V / 交付
   │  └─ no  → E2 仍可做（候选锚点）；D2 <+2 → Track V / 交付
   ├─ D3 自锚点 ≥+1?
   │  ├─ yes → E4a/E4b 提案 + 相对验证
   │  └─ no  → E4 候选锚点 + 验证器（必须）
   ├─ D4 precision ≥0.7 & coverage ≥30%?
   │  ├─ yes → E5 集成 → G3
   │  └─ no  → Track V / 交付
   ├─ G3 S2 dev 安全且有收益?
   │  ├─ yes → E6/G4a → E7 valid
   │  ├─ 中性但有 ≥3 case 改善 → 只做定性交付，不提交 valid
   │  └─ 有害 → 停止，保留 TrustGate+CIM
   └─ G4b valid ≥54.40?
      ├─ yes → 替换 control
      └─ no  → 保留 control 54.40，报告负结果
```

---

## 8. 交付物与报告对齐

### 8.1 交付物清单

| 文件/目录 | 内容 |
|---|---|
| `verimem_plan_v7.md` | 本计划 |
| `round7_experiment_log.md` | 逐项实验记录（命令、结果、异常） |
| `decision_log_v7.md` | D001–D0xx 决策与 Gate |
| `method_freeze_v7.md` | 第7轮方法冻结（是否用于 valid） |
| `v7_repro.md` | 复现步骤、脚本、资产、结果路径 |
| `round7_research_report.md` | 第7轮研究报告；可作为期末报告主体 |
| `presentation_outline_v7.md` | 课堂展示大纲（8–10 分钟） |
| `README.md` | 更新七轮索引、关键结果、快速复现 |
| `cim/experiments/v7/` | 新脚本：`future_recovery.py`、`oracle_delayed_anchor.py`、`self_anchor_repair.py`、`build_anchor_proposals.py`、`train_anchor_ranker.py`、`run_bridge.py`、`eval_events.py`、`eval_s2dev.py`、`make_gallery.py` |
| `cim/results/v7/` | 事件、锚点、提案、特征、ranker、修复、评测、bootstrap |
| `cim/viz/v7/` | 6 个 case 的三联帧/GIF/时间线/gallery |
| `submission_log_v7.md` | valid 提交记录（若有）；否则记录“未提交”及原因 |
| 复现包 | 关键代码/配置/哈希；大文件不提交，目录内说明重建方式 |

### 8.2 期末报告结构（对齐评分细则）

| 评分项 | 分值 | 报告章节 | 关键证据 |
|---|---:|---|---|
| 模型正确实现 | 20 | 第3章 方法 + 第10章 复现 | SAM2.1 + RCMS 管线、CIM/TrustGate/BRIDGE 实现、B0 复现 |
| 算法设计创新性&合理性 | 20 | 第1章 问题分析 + 第3章 方法 + 第4章 消融 | 六轮诊断链：负证据→门控→验证→候选→身份→延迟锚点/双向修复；“换帧而不是换分类器”的设计理由 |
| 典型场景定性效果 | 20 | 第5章 定性结果 + 第6章 失败分析 | 6 个 case 的 GT/B0/ours 对比；crowded/long disappearance；失败案例 |
| MOSEv2 验证集准确率 | 10 | 第4章 定量结果 | valid 表：control 54.40；方法包（若提交） |
| 期末报告撰写 | 30 | 全文 | 结构、图表、负结果、设备/分工/复现 |

**建议章节**：

1. 引言：任务、MOSEv2 复杂场景、为什么选 small & crowded / long disappearance。
2. 相关工作：SAM2/SAM3、VOS 记忆、ReID/身份验证、长时跟踪、双向传播。
3. 方法：问题定义；CIM；TrustGate；VeriMem-R；TRACE；VERITAS；BRIDGE（重点）。
4. 实验：数据/协议/指标；S2 dev；oracle 上限；候选 ceiling；延迟锚点；自锚点；提案/验证；消融；负结果。
5. 定性结果：6 个 case；与 baseline 同帧对比；性能分析。
6. 失败分析：极小目标、同种干扰、持续性误检、repair 有害、valid 强基线、GT-dedup 陷阱。
7. 讨论：为什么身份验证难；什么条件下值得重捕获；延迟锚点的适用边界；部署建议。
8. 结论与展望。
9. 实验设备、成员分工、时间线。
10. 复现与资产。
11. 附录：提交历史、负结果清单、候选/验证/锚点统计。

### 8.3 课堂展示脚本（8–10 分钟）

| 时间 | 内容 | 素材 |
|---:|---|---|
| 0:00–1:00 | 任务与难点：MOSEv2、三类复杂场景；我们聚焦 crowded/similar + long disappearance | 任务图、MOSEv2 示例 |
| 1:00–2:00 | Baseline 失败：36cc4055 空输出；0zp43ehc 重现丢失；reappear 33.26 vs disappear 66.90 | 三联帧/GIF |
| 2:00–3:00 | 六轮路线：CIM → TrustGate → VeriMem → TRACE → VERITAS → BRIDGE；每轮解决什么、留下什么 | 路线图 |
| 3:00–4:30 | 方法：延迟锚点 → 3–5 个身份条件化提案 → 相对外观验证 → 双向桥接 → per-object 安全提交/回滚 | 方法图、锚点时间线、提案示例 |
| 4:30–6:00 | 定量：S2 dev/S1 dev/dev60/valid 表；oracle vs deployable；候选 ceiling 13.8→70→62.6%；锚点 precision/coverage | 表格 |
| 6:00–7:30 | 定性：3 个成功 case（36cc、2bc0、BRIDGE 长缺席）+ 1 个失败 case；边界/身份/时序 | GIF/视频 |
| 7:30–8:30 | 失败分析与局限：极小目标、同种干扰、持续性误检、valid 强基线、GT-dedup 陷阱 | 失败案例 |
| 8:30–9:30 | 性能与复现：CIM 1.1–1.3×；BRIDGE 事件级按需触发；三机 L20；代码/资产 | 性能表 |
| 9:30–10:00 | 结论：安全恢复系统 + 延迟锚点桥接；身份验证仍是长期瓶颈；下一步 | 总结页 |

### 8.4 定性素材清单

| Case | 场景 | 展示重点 | 预期 |
|---|---|---|---|
| 36cc4055 | 多车手同框、ID-switch | B0 空输出 → CIM/TrustGate 恢复；负原型作用 | 已为正例；展示恢复链/时间线 |
| 2bc0bba4 | 单目标、小面积 | B0 丢失 → CIM 恢复（+20.39） | 已为正例；展示恢复前后 |
| 0zp43ehc | 长缺席、极小目标 | 延迟锚点 t_a 的选择；P1/P2 mask prompt；双向回填 | 目标正例；若失败，展示候选与失败原因 |
| 3k6x255n | 极小目标、长缺席 | 候选 ceiling 高；选择难；锚点 precision | 目标正例/边界案例 |
| 5s7d1x2b 或 e3dcd186 | 重现、遮挡 | 双向桥接；缺席守卫；避免持续性误检 | 目标正例/失败分析 |
| 3iu5qznd 或 5twvf4ju | 多目标（13/28 目标） | per-object 隔离；多目标修复不互相伤害 | 失败/局限性，展示 per-object 必要性 |

> 补充：**object deformation** 不作为本轮主赛道；但 DINO patch/多模板/mask prompt 本身就是为形变设计的弱先验。E8 会选取 1–2 个形变案例做定性分析，说明方法的边界，而不是宣称解决形变。

每个 case 输出：

- 三联帧：GT | B0 | Ours（关键帧 3–4 个）；
- GIF/短视频：整段或事件窗口；
- 时间线：IoU/score/area/empty/锚点分数/提案分数随帧变化；
- 提案图：top-3 提案 + 分数 + 是否正确；
- 失败案例：失败帧、锚点窗口、为什么选错/没选。

---

## 9. 参考文献（新增/重点）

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
17. **Bidirectional / backward tracking for long-term VOS**（在线双向传播与后向修复的相关工作；执行期补充具体引用）.

---

## 10. 附录：关键资产、脚本与命令

### 10.1 现有资产

| 资产 | 路径 | 用途 |
|---|---|---|
| 零样本 SAM2.1-L | `/mnt/workspace/models/sam2/sam2.1_hiera_large.pt` | train/dev 推理 |
| 官方 MOSEv2 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | valid |
| IVer-D | `cim/results/v2/iver_d/iver.pt` | 对照/初始化 |
| 官方 IVer v3 | `cim/results/v3/iver_official/iver.pt` | 相对外观特征 |
| GridVer | `cim/results/v5/gridver_v2.pt` | 对照/初始化 |
| 第4轮 selector | `cim/results/v4/candidate_selector/selector.json` | 对照 |
| DINOv2 ViT-S/14 | `torch.hub` 缓存 `/root/.cache/torch/hub/facebookresearch_dinov2_main` | 特征 |
| control zip | `cim/results/v3/valid433_control.zip` | 保底 54.40 |
| 第4轮事件 | `cim/results/v4/diag/s2dev_events.json` | 340 事件 |
| 第6轮 no-GT 候选 | `cim/results/v6/candidates/` | Track V 备用 |
| 第5轮候选/特征 | `cim/results/v5/image_grid_hard5`、`image_grid_m1/m2` | hard5/pool |
| S2 dev 基线 | `cim/results/v4/metrics/base_s2dev` | 默认轨迹 |

### 10.2 新脚本（计划）

| 脚本 | 用途 |
|---|---|
| `cim/experiments/v7/future_recovery.py` | 未来恢复诊断（E1） |
| `cim/experiments/v7/mine_events.py` | 从 train/628 pool GT 挖掘缺席/重现事件；分层采样（E4） |
| `cim/experiments/v7/oracle_delayed_anchor.py` | 延迟锚点 oracle（E2；前向+反向） |
| `cim/experiments/v7/self_anchor_repair.py` | baseline 自锚点修复（E3） |
| `cim/experiments/v7/build_anchor_proposals.py` | P0–P4 提案生成（E4） |
| `cim/experiments/v7/extract_anchor_features.py` | FPN/DINO 特征（E4） |
| `cim/experiments/v7/train_anchor_ranker.py` | 相对锚点 ranker（E4） |
| `cim/experiments/v7/run_bridge.py` | 集成推理：状态机→锚点→提案→验证→修复→rollback（E5） |
| `cim/experiments/v7/eval_events.py` | 事件级/锚点级指标；ceiling 归一化 |
| `cim/experiments/v7/eval_s2dev.py` | 视频级评测/统计/分桶 |
| `cim/experiments/v7/make_gallery.py` | 三联帧/GIF/时间线/gallery |

### 10.3 数据 schema（约定）

**future_recovery.json**

```json
{
  "vid": "0zp43ehc",
  "oid": 1,
  "reappear_frame": 29,
  "absent_len": 10,
  "area_at_reappear": 0.0000439,
  "iou_at_reappear": 0.073,
  "best_later_frame": 41,
  "best_later_iou": 0.62,
  "area_at_best_later": 0.0018,
  "recovered": true
}
```

**anchor_proposal npz**

```text
event_id, video, object_id, anchor_frame, source[N], bbox[N,4],
area[N], cent[N,2], mask_rle[N], pred_iou[N], template_score[N],
dino_cls[N,D], dino_patch[N,P,D], fpn_desc[N,L],
neg_sim[N], stability[N], p_anchor[N],
anchor_correct（仅评测）
```

**repair json**

```text
event_id, video, object_id, reappear_frame, anchor_frame,
proposal_id, commit, rollback, gap_frames[], filled_frames[],
presence_guard_drops[], mean_iou_gt（仅评测）,
pre_iou_gt, post_iou_gt（仅评测）
```

### 10.4 示例命令（m1）

```bash
cd /mnt/workspace/cv_group
source /tmp/venv-cim/bin/activate

# E1：未来恢复诊断
python /tmp/v7/future_recovery.py \
  --data-root /tmp/formal377/train \
  --events cim/results/v4/diag/s2dev_events.json \
  --base-pred /tmp/v4/base_s2dev \
  --out cim/results/v7/diag/future_recovery.json

# E2：延迟锚点 oracle（hard5 pilot）
python /tmp/v7/oracle_delayed_anchor.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377/train/JPEGImages \
  --ann_dir /tmp/formal377/train/Annotations \
  --events cim/results/v4/diag/s2dev_events.json \
  --videos 0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186 \
  --out_dir /tmp/v7/oracle_delayed_hard5 --dtype fp16

# E4：提案 + 特征 + ranker
python /tmp/v7/build_anchor_proposals.py \
  --events cim/results/v7/anchors/s2dev_events.json \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --out_dir cim/results/v7/proposals/s2dev

python /tmp/v7/extract_anchor_features.py \
  --proposal-dir cim/results/v7/proposals/s2dev \
  --out-dir cim/results/v7/features/s2dev \
  --dino-model dinov2_vits14 --fp16

python /tmp/v7/train_anchor_ranker.py \
  --train-events cim/results/v7/events/train_events.json \
  --val-events cim/results/v7/events/val_events.json \
  --feat-dir cim/results/v7/features \
  --out cim/results/v7/ranker/anchor_ranker.pt \
  --target-precision 0.7

# E5：集成推理（S2 dev 分片）
python /tmp/v7/run_bridge.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --data-root /tmp/formal377/train \
  --videos-json cim/data/splits/s2_dev.json \
  --ranker cim/results/v7/ranker/anchor_ranker.pt \
  --out-dir /tmp/v7/s2dev_bridge --shard 1/3 --fp16
```

### 10.5 决策日志模板

```text
## Dxxx（2026-12-xx）标题

- 背景/证据：
- 决策：
- 影响范围（代码/数据/阈值/提交）：
- 回滚方式：
- 关联文件：
```

---

## 11. 结语

第7轮的目标不是“再赌一个 selector”，而是用前六轮的负结果把问题重新表述：**在信息量最低的重现第一帧做 1,200 选 1，是错误的问题；延迟到目标更可见的帧、只保留 3–5 个身份条件化提案、用相对外观验证选锚点、再用双向传播桥接缺口，才是有希望把 oracle +10.55 变成可部署收益的路径。**

如果 D2/D3 证明延迟锚点的上限不足，或 D4 证明锚点精度过不了 0.7，本轮会按预案转向 Track V 的外观验证器收口；如果 Track V 仍不过，就把“候选生成已解决、身份验证仍是硬瓶颈”的完整证据链作为期末报告的核心贡献，保留 **control 54.40** 作为最佳 valid，并用 CIM/TrustGate 的灾难恢复正例与 BRIDGE 的失败分析完成课堂展示。**不把负结果包装成正结果，不删除负结果，不重复无效路线。**
