# 第4轮研究报告：VeriMem-R —— 长期消失/重现的候选生成与验证瓶颈

> 作者：CV Group（单人执行，m1/m2/m3 三机）
> 日期：2026-12-13
> 数据：MOSEv2 S2 dev（100 视频 / 218 目标 / 13,481 帧）；官方 valid15 行为观察；valid433 未提交。
> 性质：技术研究报告，不是期末报告；不含课堂定性展示、成员分工与课程评分对齐。

---

## 摘要

前三轮把“极端 ID-switch 的恢复（CIM）→ 何时调用恢复（TrustGate）→ 模型对齐的身份验证（VeriMem v3）”推进到官方 valid 54.40（control）的强基线，但 valid 上的稀疏切换始终没有正收益。第4轮转向 **长期消失/重现（reappearance）**，并首次量化了“完美重捕获”的上限与“可部署重捕获”的差距。

主要发现：

1. **重现是明确短板**：S2 dev 的 340 个重现事件中，基线在重现帧的平均 IoU 仅 **0.383**，**52.9%** 的事件 IoU<0.1；**76.8%** 的重现目标面积<0.5%；基线在缺席帧输出为空的比例为 88.2%。
2. **Oracle 上限很大**：在 GT 重现帧注入 GT mask（per-object 记忆修复），S2 dev J&F 从 **72.09 提升到 82.64（+10.55）**，reappear 从 **45.74 提升到 74.48（+28.74）**；95% bootstrap CI [+7.41,+14.03]，70 胜/5 负。仅对缺席≥5 帧做同样操作仍有 **+6.06**。
3. **候选生成是硬瓶颈**：1/16 特征的 CIM 点提示候选在 S2 dev 上只有 **6.18%** 的 trigger 含至少一个正确候选（17,913 候选，3.53% 正确）；加入 1/8+1/4 多尺度候选后，任何正确候选的 trigger 比例升至 **11.51%**（89,565 候选，3.82% 正确）。**88.5% 的 trigger 中候选池根本没有正确候选。**
4. **可部署变体仍为负**：多尺度候选 + candidate selector + W=3 时序确认在 S2 dev 为 **71.60（−0.49）**，95% CI [−1.31,+0.000004]，1 胜/5 负/94 平；加 per-object raw repair 后降至 **71.08（−1.01）**。保守 V-CIM 路径在 τ=0.5 下完全惰性（A3/A4/A5/A8/A9 均为 **72.09，0 切换**）。
5. **失败原因可定位**：候选基础 precision 过低；验证器的绝对分数不适配候选（GT visible mask 自身仅 50.7%/74.8% 过 0.5）；CIM 的负证据/面积/运动门控会在候选进入 verifier 前拒绝正确候选；高置信错误候选可持续 3 个以上 redetect 事件，W=3 挡不住；per-object repair 在 raw 路径会删掉有用记忆而变差。

本轮没有产生可提交的 valid 方法；control **54.40（1104053）** 保持最佳，baseline 54.35 为第二保险。

---

## 1. 引言

### 1.1 三轮背景

| 轮次 | 方法 | 关键结论 | 官方 valid |
|---|---|---|---|
| 第1轮 | CIM v1（负原型 + 局部重检测） | 灾难 ID-switch 上有数量级收益（36cc 1.25→16.44；2bc0 +20.39），但全量开启在健康拥挤视频上误切换（S1 dev −0.78） | 53.58 |
| 第2轮 | TrustGate（视频级失败检测） | 门控把 655 合并从 CIM 67.156 提升到 67.318，valid 从 53.58 收窄到 54.07；仍低于 baseline 54.35 | 54.07 |
| 第3轮 | VeriMem v3（官方特征 IVer） | 官方特征 IVer AUROC 0.855；valid 上 6 个实际切换净效果 −0.12（v3 54.28，同 run control 54.40） | 54.40（control） |

第3轮的负结果说明：在官方强 baseline 上，靠“稀疏、单帧、绝对阈值”的切换无法稳定提分。第4轮因此不再问“怎么再换一个恢复规则”，而问：

> **当目标真的消失时，记忆该写什么、何时停写、重现时如何重新取得，以及提交后如何修复/回滚？**

### 1.2 为什么选长期消失/重现

- valid 上 **reappear J&F 33.26 vs disappear 66.90**，是最大指标缺口；
- S2 dev baseline reappear 45.74%，25/100 视频 <0.1（按逐视频 eval CSV），13 个接近 0；
- 官方 RCMS 只在消失时做一次 recent-frame promotion（`_disappear_detected` + `num_prev_frames_to_promote=4`），没有重现检测、全局重捕获、提交验证与记忆修复；
- 该场景与“相似物干扰/小目标”互补，且更容易做机制级定量分析。

### 1.3 本轮贡献

1. 给出 S2 dev 上“完美重捕获”的 oracle 上限（+10.55 / reappear +28.74），并证明 **per-object 记忆修复** 是多目标视频不受伤的必要条件（all-object 清理时 oracle 只有 +9.78，12 个负例；per-object 后 +10.55，5 个负例）。
2. 系统量化候选生成的天花板：1/16 单尺度 → 1/16+1/8+1/4 多尺度，把含正确候选的 trigger 从 6.18% 提到 11.51%（全量 S2 dev）；5 个困难视频从 16.1% 提到 34.1%。
3. 训练 candidate selector（11 维 Logistic），在多尺度候选上把 5 个困难视频的 trigger precision 提到 55.9%/61.5%（t=0.8/0.9），但全量仍不足以安全切换。
4. 完整跑通 S2 dev 消融 A3–A9：保守 V-CIM 路径惰性（72.09，0 切换）；唯一会切换的 A6 为 −0.49；A7 raw repair 为 −1.01；给出负结果与失败机制。

---

## 2. 方法

### 2.1 任务与基线

半监督 one-shot VOS：输入首帧 GT mask，输出整段视频逐帧 mask。train 定量用零样本 SAM2.1-Large（FP16，1024，首帧 GT，非重叠）；valid 观察用官方 Large MSS-LVT16 + RCMS/MQF。评价为官方 J/F_new/J&F_new、disappear/reappear。

### 2.2 多尺度候选生成

CIM 原实现只用 1/16 FPN 特征做正/负原型相关，取单峰后 point prompt 解码 3 个候选。对小目标（<0.5% 面积）1/16 特征图上不足 1–2 个格子，峰与候选都不可靠。

本轮在 `sam2_video_predictor.py` 增加 `cim_multiscale_candidate`：

- 首帧 mask 在 1/16、1/8、1/4 三个层级分别池化出正原型 `pos_lvls`；
- 每层在当前帧特征图上做相关，取 top-2 峰；
- 每个峰转换成 1024 坐标的 point prompt，解码 3 个 multimask 候选；
- 与原 1/16 的 3 个候选拼接，最多 **15 个候选/trigger**；
- 候选交给 IVer/candidate selector 统一打分。

多尺度候选只改变“候选从哪来”，不改变 SAM2 主轨迹；开销约为每 trigger 多 4 次 mask decoder 调用。

### 2.3 Candidate selector

IVer-D 原本在 default 样本上训练，对 candidate 的排序好但绝对分数校准差。本轮训练一个轻量 candidate selector：

- 数据：628 pool 的 `verifier_val` 189 视频，按哈希拆 133（train）/56（val）；只使用 `stype=5`（CIM 候选）样本；train 9,348 个候选、257 正例（2.75%）；val 3,918 个、114 正例（2.91%）。
- 标签：候选 mask 与 GT 的 IoU ≥0.5。
- 特征（11 维）：IVer-D 分数、log 面积比、|log 面积比|、log10 面积、object score、IoU 头、p0 余弦、负原型最大相似度、bbox 宽/高、质心位移。
- 模型：class-balanced LogisticRegression（标准化后），输出候选正确概率。
- 结果：val AUC **0.868**（IVer-D 0.837）；top-1 precision **3.83%**（IVer 3.06%），top-1 recall **61.7%**（IVer 49.4%）。

selector 只做重排序，不产生新候选；它的上限由候选池的正例率决定。

### 2.4 原始候选模式

CIM 的默认切换有面积、运动、负证据门控（`cim_redetect_max_neg=0.60` 等）。分析发现这些门控会在正确候选进入 verifier 前把它拒绝（例如 3k6x255n 帧 102 的正确候选 `neg_redetect=0.713 > 0.60`，`score_redetect=-1e4`）。

本轮增加 `cim_raw_candidates`：候选只保留 object-presence gate，绕过面积/负证据/运动门控，交给 selector 用 `cim_selector_tau` 做最终接受/拒绝。这是一个“precision-first”的折中：门控放宽后候选更多，但 selector 负责安全。

### 2.5 W=3 时序确认

单帧候选即使 verifier 分数高，也可能是瞬时误检。本轮增加 `cim_confirm_w=3`：

- 记录最近一次通过 selector 的候选（frame、面积、质心）；
- 只有连续 3 个 redetect 事件满足：frame gap ≤4、面积比 ∈[0.5,2]、质心位移 ≤0.2，才真正提交；
- 否则保持 baseline 输出，等待下一次确认。

5 个困难视频上 W=3 完全挡住了无确认时的误切换（5s7 −13.7、zlxq −16.8、e3dcd −8.9）。

### 2.6 Per-object 记忆修复

Oracle 实验发现：在重现帧注入 GT 后，如果清空**所有目标**的非条件记忆，多目标视频会互相伤害；只清空**当前目标**的记忆则损失基本消失。本轮在 V-CIM 路径和 raw A7 中实现 per-object 清理：

```text
提交帧 fi，半径 r = num_maskmem * memory_temporal_stride
for t in [fi-r, fi+r]: pop 当前目标 non_cond_frame_outputs[t]
```

A7 的 raw 版本把同样的清理用在 raw 提交后；结果见 4.6（repair 反而变差）。

### 2.7 V-CIM 消融路径

保守 V-CIM 路径（`vcim_tau_hi=0.5`、`delta=0.15`、stride 5）在缺席时触发 `_vcim_recover`，用 IVer 分数接受/拒绝候选；A3–A5/A8/A9 在这条路径上分别测试单帧恢复、写冻结、全局 anchor、去负原型、首帧 anchor-only。该路径在 S2 dev 上完全惰性（0 切换），作为“安全但无收益”的对照。

### 2.8 与已有工作的关系

- 与 DAM4SAM/OAMVOS/StreamDAM 的区别：本轮 training-free、不重建记忆结构，重点是“缺席候选生成 + selector + 时序确认 + per-object 修复”的组合；
- 与 SAM2Long 的区别：不做全视频多路径，只在 redetect 候选上做 W=3 确认；
- 与 Re-Prompting SAM3 的区别：不需要外部 detector/DINOv3，使用 SAM2 自身多尺度特征与负原型；
- 与 Competitive Memory Readout 的区别：在 SAM2 上做候选级负证据与多尺度提案，而不是 SAM3 的概念/竞争读取。

---

## 3. 实验设置

### 3.1 数据

| 用途 | 集合 | 说明 |
|---|---|---|
| 主 dev | S2 dev（100 视频/218 目标/13,481 帧） | 第2轮曾为一次性 test；本轮明确作为 dev，结论只作 dev |
| Oracle/诊断 | S2 dev GT | 只在 train 数据上使用逐帧 GT |
| 候选统计 | S2 dev collect（1/16 与多尺度各一次） | 100 视频，stride=1 |
| 官方行为 | valid15（15 视频） | 仅首帧 GT；官方模型行为观察 |
| test/valid | S2/S1 test、test60b、rand200、valid433 | **未运行**（见 3.4 Gate） |

### 3.2 模型与协议

- train 定量：零样本 SAM2.1-Large，FP16，1024，首帧 GT，非重叠；`torch.use_deterministic_algorithms(True)`。
- valid 观察：官方 Large MSS-LVT16 + RCMS/MQF；只做 `vcim_stats_only` 行为统计，不提交。
- 候选 collect：`--cim 1 --redetect 1 --collect 1 --collect_candidates 1 --collect_no_switch 1 --collect_stride 1`；多尺度版加 `--cim_multiscale_candidate 1`。
- Oracle：在每个 GT 重现帧 `add_new_mask` 注入 GT，继续传播；per-object 清理；min_absent 可配。

### 3.3 指标与诊断

- 官方：J、F_new、J&F_new、disappear/reappear。
- 候选级：候选正确（IoU≥0.5）比例、含正确候选的 trigger 比例（候选天花板）、top-1 precision/recall、候选 AUC。
- 可部署：视频级 J&F、Δ vs B0、胜/负/平、配对 bootstrap（10,000 次，seed=42）。
- 诊断：基线缺席空率、重现帧 IoU、长缺席桶、官方 valid15 空率/最长空段。

### 3.4 Gate 与范围

计划中的 Gate-2/Gate-3 要求 S2 dev 不劣于 B0 且有正向信号。实测 A6 为 −0.49（CI 上界≈0），未通过。按计划 Gate-3/Gate-4：

- **不运行** S2/S1 test、test60b、rand200；
- **不提交** valid433；
- 保留 control 54.40 为最佳。

因此本报告的所有“可部署”结论都是 **S2 dev 开发结果**，不是 test/valid 结论。

---

## 4. 结果

### 4.1 重现统计（D1/D4）

S2 dev 共 340 个重现事件：

| 指标 | 值 |
|---|---:|
| 有重现事件的视频 | 98 / 100 |
| 缺席长度 mean / median / p90 / max | 15.2 / 4.5 / 55 / 114 帧 |
| 重现 GT 面积 mean / median / <0.5% 比例 | 0.53% / 0.13% / 76.8% |
| 基线重现帧 IoU mean / median | 0.383 / 0.00084 |
| 基线重现帧 IoU<0.1 比例 | 52.9% |
| 基线缺席帧空率 | 88.2% |

按缺席长度分桶的基线重现 IoU：

| 缺席长度 | 事件数 | IoU mean | IoU<0.1 |
|---|---:|---:|---:|
| 1 | 81 | 0.442 | 43.2% |
| 2–4 | 89 | 0.355 | 55.1% |
| 5–9 | 45 | 0.473 | 44.4% |
| 10–29 | 70 | 0.197 | 77.1% |
| ≥30 | 55 | 0.506 | 40.0% |

10–29 帧缺席桶最差；重现目标以极小目标为主。

### 4.2 Oracle 上限（D2）

| 变体 | J&F | Δ | reappear | Δ | disappear | 胜/负/平 |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 72.09 | — | 45.74 | — | 83.44 | — |
| Oracle，all-object 清理 | 81.87 | +9.78 | 73.90 | +28.16 | 83.30 | 64/12/24 |
| **Oracle，per-object 清理** | **82.64** | **+10.55** | **74.48** | **+28.74** | 83.81 | **70/5/25** |
| Oracle，per-object，仅缺席≥5 | 78.15 | +6.06 | 64.37 | +18.62 | 82.52 | 44/5/51 |

- per-object 修复把多目标损失基本消除（6da 61.29→86.17、51befc 70.33→81.81、2b0e 65.76→74.92、61403519 51.59→75.12；zlxq 仍 −5.7）。
- 长缺席（≥5）贡献约 57% 的 oracle 增益；短 1–4 帧闪烁贡献约 4.5 点（其中 w9mb9sv4 一例 +72.4）。
- Bootstrap：+10.55，95% CI [+7.41,+14.03]，p<1e-4，89 胜/9 负/2 平，sign p≈1e-17。

### 4.3 官方模型 valid15 行为（D5）

官方 Large + RCMS 在 valid15 上 `vcim_stats_only`（无逐帧 GT）：

- `amfdu83t` 空率 95.7%，最长连续空 22 帧；
- `c8lutf29` 空率 97.8%，最长连续空 45 帧；
- `r13u5z4y` 空率 88.6%，最长连续空 39 帧；
- `msinig6m` 3 目标空率 66.2%/72.2%/77.4%，最长连续空 68/76/87 帧；
- `4f98052b` obj1 空率 67.4%，最长连续空 49 帧；
- `pe0d85lk` obj1 空率 67.2%，最长连续空 18 帧；
- `q0sizv6m` obj2 空率 95.1%，最长连续空 39 帧。

这些视频的 `mean_v_def` 多在 0.11–0.32、`need_rate` 0.68–0.98；官方模型在长缺席段大量输出空 mask。该证据支持“长消失/重现”是实际短板，但由于 valid 无逐帧 GT，只作行为证据，不进入定量结论。

### 4.4 候选级分析（D3）

**单视频（0zp43ehc / 3k6x255n）**：

| 视频 | 候选数 | 正确数 | 候选 AUC | GT visible >0.5 | t=0.5 precision/recall | t=0.2 precision/recall |
|---|---:|---:|---:|---:|---:|---:|
| 0zp43ehc | 309 | 4 (1.3%) | 0.972 | 50.7% | 25.0% / 75% | 13.6% / 75% |
| 3k6x255n | 309 | 4 (1.3%) | 0.995 | 74.8% | 44.4% / 100% | 44.4% / 100% |

即使 GT visible mask 自身，IVer-D 也只有 50.7%/74.8% 的分数 >0.5；绝对阈值 0.5 不适配长缺席候选。

**全量 S2 dev 候选天花板**：

| 候选生成 | 候选数 | 正确数 | 基础正确率 | trigger 数 | 含正确候选的 trigger | 天花板 |
|---|---:|---:|---:|---:|---:|---:|
| 1/16 单尺度 | 17,913 | 632 | 3.53% | 5,971 | 369 | 6.18% |
| 多尺度 1/16+1/8+1/4 | 89,565 | 3,421 | 3.82% | 5,971 | 687 | **11.51%** |

- 多尺度把候选天花板接近翻倍，但全量仍有 **88.5%** 的 trigger 没有任何正确候选。
- 5 个困难视频（0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186）：候选 969→4,845，any-correct trigger 从 16.1%→34.1%；selector trigger precision at t=0.5/0.8/0.9 = 48.4%/55.9%/61.5%，recall 40.9%/30.0%/21.8%。

### 4.5 可部署变体

| 变体 | S2 dev J&F | Δ | 胜/负/平 | 说明 |
|---|---:|---:|---:|---|
| B0 | 72.09 | — | — | 零样本 L |
| raw-only，IVer τ=0.5 | 70.19 | −1.90 | 2/25/73 | 原始 CIM 候选 + IVer |
| raw+refine+template，τ=0.5 | 70.99 | −1.10 | 4/7/89 | 加 mask-prompt refine + 首帧模板候选 |
| raw-only，τ=0.8 | 71.51 | −0.58 | 0/10/90 | 提高阈值只止损 |
| raw+refine+template，τ=0.8 | 71.94 | −0.15 | 0/2/98 | 接近中性 |
| **A6：多尺度 + selector + W=3** | **71.60** | **−0.49** | 1/5/94 | CI [−1.31,+0.000004]，p=0.051 |
| A7：A6 + raw repair | 71.08 | −1.01 | 1/8/91 | repair 伤 5s7/o5w9z7uf |
| Oracle per-object | 82.64 | +10.55 | 70/5/25 | 非部署上限 |

5 个困难视频的 W=3 效果：

| 变体 | 0zp | 3k6 | 5s7 | zlxq | e3dcd | 均值 |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 49.44 | 72.90 | 51.38 | 45.48 | 78.35 | 59.51 |
| 多尺度+selector，无确认 | 49.20 | 72.59 | 37.66 | 28.65 | 69.44 | 51.51 |
| 多尺度+selector+W=3 | 49.44 | 72.90 | 51.81 | 45.48 | 78.33 | **59.59** |

W=3 在 5 个困难视频上完全挡住瞬时误检；但在全量 S2 dev 上，`ntx3bu3p`（−32.45）与 `toff20or`（−13.66）的持续性误检连续 3 个事件都通过面积/质心一致性，W=3 无效。

### 4.6 消融矩阵（S2 dev）

| 变体 | 配置 | J&F | Δ | 说明 |
|---|---|---|---:|---|
| B0 | 零样本 L | 72.09 | — | — |
| A3 | V-CIM 单帧 verified recovery，τ_hi=0.5，δ=0.15 | 72.09 | 0.00 | 0 切换 |
| A4 | A3 + 缺席写冻结 | 72.09 | 0.00 | 0 切换 |
| A5 | A4 + global anchor | 72.09 | 0.00 | 0 切换 |
| A8 | A5 − 负原型 | 72.09 | 0.00 | 0 切换 |
| A9 | A5 + 首帧 anchor only | 72.09 | 0.00 | 抽样 PNG 与 B0 逐字节一致 |
| A6 | 多尺度 + selector + W=3 | 71.60 | −0.49 | 唯一会切换的路径 |
| A7 | A6 + raw per-object repair | 71.08 | −1.01 | repair 反而变差 |
| A10 | 1/8/1/4 | — | — | 已含在多尺度 A6，未单独拆出 |
| Oracle | per-object GT re-init | 82.64 | +10.55 | 上限 |

关键结论：保守 V-CIM 路径（A3/A4/A5/A8/A9）在 τ=0.5 下完全惰性；唯一会切换的 A6 为负；A7 的 repair 进一步变差。**候选/验证的 precision 是瓶颈，不是“缺少某个阈值”。**

### 4.7 统计

| 对比 | Δ J&F | 95% CI | p（bootstrap） | 胜/负/平 |
|---|---:|---:|---:|---:|
| B0 vs Oracle per-object | +10.55 | [+7.41,+14.03] | <1e-4 | 89/9/2 |
| B0 vs A6 | −0.49 | [−1.31,+0.000004] | 0.051 | 9/11/80 |

A6 的点估计为负但 CI 上界≈0，符号检验 p=0.82；属于“未显著变差、也未变好”的安全负结果。Oracle 增益显著。

---

## 5. 失败分析

### 5.1 候选天花板

全量 S2 dev 中 88.5% 的 trigger 没有任何正确候选。任何 selector/verifier 只能在剩余 11.5% 的 trigger 上有机会；且其中还有 20–40% 的 top-1 选择错误。候选生成的基础 precision 是本轮所有可部署变体的硬上限。

### 5.2 负证据门控与绝对阈值

- 3k6x255n 帧 102 的正确候选（IoU 0.69）因 `neg_redetect=0.713 > max_neg=0.60` 被 CIM 门控拒绝，`score_redetect=-1e4`，IVer 从未被调用。
- 降低 IVer 阈值到 0.30：0zp43ehc 接受 2 个错误候选，J&F 49.44→26.71（−22.7）。
- GT visible mask 自身只有 50.7%/74.8% 过 0.5；绝对 0.5 不是安全阈值。
- 结论：负证据在抑制干扰物的同时会拒绝正确候选；绝对阈值没有跨视频校准。

### 5.3 持续性高置信误检

- `5s7d1x2b` 帧 2 的错误候选 `v_cand=0.8555`；`o5w9z7uf` 帧 10 的错误候选 `v_cand=0.8662`。
- `ntx3bu3p`/`toff20or` 的错误候选连续多个 redetect 事件都通过面积/质心一致性；W=3 无法过滤。
- 结论：错误候选可以“持续且自信”，单帧/短时序 verifier 都不够；需要轨迹级、跨段的确认或更强 verifier。

### 5.4 repair 有害

A7 在 raw 提交后清空当前目标附近的非条件记忆，`5s7d1x2b` 51.81→27.02、`o5w9z7uf` 95.98→70.53；整体 71.60→71.08。原因：raw 提交本身可能是不完美候选，清空记忆会同时删掉正确的旧记忆；V-CIM 路径的 per-object 清理之所以在 oracle 中有效，是因为注入的是精确 GT mask，而不是可错的候选。

### 5.5 多目标与极小目标

- 多目标 oracle 的修复验证了“只清当前目标”的必要性；
- 极小目标（76.8% 重现事件面积<0.5%）仍是候选生成的主要失败源；1/8/1/4 多尺度有帮助，但基础正确率仍只有 3.82%；
- 3iu5qznd（28 目标）、5twvf4ju（13 目标）等多目标视频候选极多但几乎无正确候选；验证器/selector 无法从大量错误候选中创造正确解。

---

## 6. 讨论：为什么 oracle 的 +10.55 没有变成部署收益

Oracle 用 **GT mask** 在重现帧注入；可部署方法用 **候选 mask**。两者的差距有两个来源：

1. **候选是否存在**：oracle 在每个重现帧都有精确 GT；候选池只有 11.51% 的 trigger 含正确候选。仅这一项就把可得增益压到约 1/8。
2. **候选是否精确**：即使候选存在，点提示候选的 mask IoU 约 0.7；从 0.7 的 mask 传播会漂移，而 GT mask 不会。3k6x255n 上接受帧 102/186 的正确事件后 J&F 只有 72.73–72.85（baseline 72.90，oracle 76.58），说明“事件对”不等于“mask 对”。

因此，本轮的核心结论不是“某个阈值没调好”，而是：

> **长期消失/重现的瓶颈在候选生成与候选质量；在候选天花板 11.5%、候选 IoU≈0.7 的条件下，任何单帧 verifier 或阈值都无法把 oracle 上限转化为安全收益。**

---

## 7. 限制

1. **S2 dev 作为开发集**：第2轮曾作为一次性 test；本轮明确改为 dev，所有数字都是开发结果，不是 test 结论。
2. **test/valid 未运行**：按 Gate-3/Gate-4，未消耗 S2/S1 test、test60b、rand200，未提交 valid433；control 54.40 保持。
3. **Selector 训练分布**：selector 在 1/16 候选上训练，用于多尺度候选；分布不完全一致，可能低估 selector 潜力。
4. **多尺度候选只在 zero-shot SAM2.1-L 上验证**：官方模型 valid15 只做行为观察，未做候选统计。
5. **完整状态机/rollback 未实现**：M1 的 STABLE/SUSPECT/ABSENT/REACQUIRE/CONFIRM 只实现了缺席触发与确认；rollback 未实现。A7 的 repair 已证明有害。
6. **小目标/多目标**：3iu5qznd 等多目标视频的候选噪声极大；本轮没有专门的 per-object 候选隔离。

---

## 8. 结论与下一步

### 结论

1. 长期消失/重现是 MOSEv2 的真实短板；oracle 完美重捕获有 **+10.55 J&F / +28.74 reappear** 的上限，且 per-object 记忆修复是必要条件。
2. 1/16 单尺度候选的天花板只有 6.18%；多尺度（1/16+1/8+1/4）把它提到 11.51%（全量）和 34.1%（5 个困难视频），是有效但不足的候选生成改进。
3. 可部署变体（多尺度 + selector + W=3）在 S2 dev 为 **71.60（−0.49）**，A7 repair 为 **71.08（−1.01）**；保守 V-CIM 路径完全惰性（72.09，0 切换）。本轮没有可提交的 valid 方法，control 54.40 保留。
4. 失败原因已定位：候选基础 precision 低、绝对 verifier 不适配候选、负证据门控误拒正确候选、持续性高置信误检、raw repair 删掉有用记忆。

### 下一步（按优先级）

1. **候选生成**：首帧 mask 模板 warping（多尺度）、更高分辨率（1/4 局部 patch）、或外部 detector/重提示；目标是把 any-correct trigger 从 11.5% 提到 30–50%。
2. **候选专用 verifier**：用多尺度候选重新训练/校准 selector；加入轨迹级特征（连续帧一致性、候选与默认的 IoU 变化、长期 anchor 命中），而不是只做单帧打分。
3. **轨迹级确认**：W 帧影子跟踪 + 逐帧 verifier + 离线回填；对持续性误检，要求候选在 W 帧内持续优于默认轨迹，而不是只要求面积/质心一致。
4. **安全写入/修复**：只在候选被轨迹确认后清理记忆；raw repair 应保留，但必须与“精确候选”绑定，否则有害。
5. **不要在 valid 上继续扫阈值**：本轮的负结果说明单帧阈值不是瓶颈；valid 保留 control 54.40。

---

## 附录 A：复现与资产

- 代码：`cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py`（`verimem_*`、`cim_multiscale_candidate`、`cim_selector_*`、`cim_confirm_*`、`cim_raw_repair`）、`run_batch.py`。
- 结果：`cim/results/v4/metrics/`（base_s2dev、oracle_perobj、oracle_min5、raw_only、raw_full、a3、a4、a5、a7、ms_sel_full）；`cim/results/v4/diag/`（事件、oracle 分析、候选统计、selector、bootstrap、D5）。
- 资产：IVer-D `cim/results/v2/iver_d/iver.pt`；官方 IVer v3 `cim/results/v3/iver_official/iver.pt`；selector `cim/results/v4/candidate_selector/selector.json`；control zip `cim/results/v3/valid433_control.zip`。
- 详细命令见 `method_freeze_v4.md`、`v4_repro.md`；实验日志见 `round4_experiment_log.md`；决策见 `decision_log_v4.md`。

## 附录 B：关键文件索引

| 文件 | 内容 |
|---|---|
| `round4_experiment_log.md` | 第4轮逐项实验记录（含 A3–A9、D5、统计） |
| `decision_log_v4.md` | D001–D012 决策与 Gate |
| `method_freeze_v4.md` | 第4轮方法冻结（诊断性，不用于 valid） |
| `v4_repro.md` | 复现命令与资产 |
| `verimem_plan_v4.md` | 第4轮计划 |
| `cim/results/v4/diag/bootstrap_ms_sel_full.json` | A6 配对 bootstrap |
| `cim/results/v4/diag/bootstrap_oracle_perobj.json` | Oracle 配对 bootstrap |
| `cim/results/v4/diag/s2dev_candidate_ceiling.json` | 1/16 候选天花板 |
| `cim/results/v4/diag/s2dev_multiscale_ceiling.json` | 多尺度候选天花板 |
| `cim/results/v4/diag/d5_valid15_behavior.json` | 官方 valid15 行为 |
