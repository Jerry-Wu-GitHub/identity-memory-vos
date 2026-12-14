# 第5轮研究计划：TRACE —— 模板候选与轨迹级确认的长期消失/重现重捕获（收口轮）

> 输入：第1轮 `cim_memory_recovery_report.md`、第2轮 `trustgate_cim_v2_report.md`、第3轮 `verimem_experiment_report_v3.md`、第4轮 `round4_research_report.md` / `round4_experiment_log.md`，以及 `decision_log_v4.md`、`method_freeze_v4.md`、`v4_repro.md`、`README.md`。
> 预算：**60 小时墙钟，3 × NVIDIA L20（45GB 显存，nvidia-smi 口径 48GB；8 核 / 62GB 内存）**，通过 `host1/host2/host3` 的 2000（终端）/2001（文件）/2002（监控）端口统一操作。
> 纪律：本文件只写计划；执行期新增 `decision_log_v5.md`、`method_freeze_v5.md`、`v5_repro.md`、`round5_experiment_log.md`；任何阈值/结构改动必须登记并保留旧版本；valid 保留 **control 54.40（submission 1104053）** 作为保底最佳提交。
>
> 执行更新（2026-12-13）：按用户要求**不做课堂 deck**；期末报告与定性 gallery 照常。

---

## 0. 一页摘要

### 0.1 四轮走到哪里

| 轮次 | 方法 | 主要正信号 | 主要负信号 | 官方 valid |
|---|---|---|---|---|
| 第1轮 | CIM v1：负原型 + 局部重检测 | 灾难 ID-switch 数量级恢复（36cc4055 1.25→16.44；2bc0bba4 +20.39）；dev60 58.706（+0.276） | 健康拥挤视频误切换（S1 dev −0.78）；valid 低于 baseline | 53.58（1099256） |
| 第2轮 | TrustGate：视频级失败检测 | 655 合并 67.318 vs B0 67.261；健康集合恢复基线；valid 比 CIM 高 0.49 | 仍低于强 baseline 54.35；检测器精度有限 | 54.07（1102394） |
| 第3轮 | VeriMem v3：官方特征 IVer | 官方特征 IVer AUROC 0.855；dev60 比 CIM 高 +0.013 | valid 上 6 个 verifier 切换净效果 −0.12 | 54.28（1104039）；control 54.40（1104053） |
| 第4轮 | VeriMem-R：长期消失/重现 | Oracle per-object **+10.55**（reappear +28.74）；多尺度候选把候选天花板 6.18%→11.51% | 可部署 A6 **71.60（−0.49）**；A7 **71.08（−1.01）**；保守 V-CIM 路径完全惰性 | 未提交；control 54.40 保持 |

### 0.2 第5轮要回答的问题

第4轮给出了一个明确的“上限—可部署”断层：**S2 dev 上完美重捕获（oracle per-object）可 +10.55，但可部署变体是 −0.49**。本轮不再重复“换一个恢复规则”，而是只回答三个可判定问题：

1. **候选到底缺在哪一层**：第4轮的 11.51% 是在全部 5,971 个 redetect trigger 上统计的，其中大量 trigger 并不对应 GT 重现事件。真正需要回答的是：在 340 个 GT 重现事件上，**trigger 是否在正确时刻触发（trigger recall）**、**候选池是否含正确候选（event-level ceiling）**、**候选 mask 是否足够精确（IoU）**。这三个数决定瓶颈是“触发时机”“候选生成”还是“验证/提交”。
2. **图像分辨率模板 + mask prompt 能否补上候选质量**：1/16 FPN 对 0.13% 中位面积的目标不足 1–2 个格子；改用首帧/最后可信帧模板的多尺度 masked NCC 定位，再用 mask prompt + ROI-AMG 解码，能否把事件级 any-correct 提到 ≥50%、候选 mask IoU 提到 ≥0.8。
3. **轨迹级相对验证能否把候选变成安全提交**：单帧绝对分数已被证伪；改为候选影子轨迹与默认轨迹在 W=6 帧上的**相对分数 + 稳定性 + 存在性**比较，能否把 commit precision 提到 ≥0.7，并把“持续性高置信误检”挡在提交前。

### 0.3 两个目标与成功分层

本轮是**收口轮**：课程评分中定性展示 20 分、期末报告 30 分，合计 50 分，不能再次只交机制验证。因此并行两条轨道：

- **Track A（研究）**：TRACE（Template-guided Re-Acquisition with Trajectory-level Confirmation and Exact repair）——只做一个有边界的机制冲刺；
- **Track B（交付）**：期末报告、课堂 deck、定性 gallery、复现包、成员分工与设备说明，从 H0 启动，不受 Track A 成败影响。

| 层级 | 判据 |
|---|---|
| **最低成功（必须）** | 报告/展示/复现齐全；S2 dev、S1 dev、dev60 不出现实质回退；valid 保留 control **54.40**；所有负结果与使用历史如实披露 |
| **目标成功** | TRACE 在 S2 dev 整体 ≥ B0、reappear ≥ B0+0.5；事件级 any-correct ≥50%；commit precision ≥0.7；冻结后确认集方向一致；valid ≥54.40 才替换 |
| **冲刺成功** | S2 dev reappear +1.0 以上；valid ≥54.5；至少 3 个典型场景出现清晰、可展示的正例 |

> 若 Track A 在 G2 失败，最终系统回退为 **TrustGate + CIM 的安全组合**（control 54.40 + 按需灾难恢复）；报告把 VeriMem-R/TRACE 作为诊断与负结果章节，不把失败方法包装成正结果。研究上的负结果 + 机制分析本身也是课程报告的重要素材。

### 0.4 主终点、红线与提交策略

- **主终点**：S2 dev 的 **reappear J&F**；次要终点：S2 dev 整体 J&F、S1 dev、dev60、候选事件级指标、commit precision。
- **红线**：
  - 不在 valid 上做阈值搜索；不为 leaderboard 反复试探；
  - **G2 未通过不进入确认集/valid 方法包**；
  - 不提交 raw repair；per-object 修复只在轨迹确认后启用；
  - 不做 SAM2 全量微调、RL 记忆控制器、多路径记忆树；
  - valid 本轮最多 2 次提交（方法包 1 次、TTA/保底 1 次），只在 ≥54.40 时替换最佳。

---

## 1. 四轮证据与第5轮判断

### 1.1 关键数字

- official valid（433）：baseline J&F 54.35（1102402）、CIM 53.58（1099256）、TrustGate 54.07（1102394）、v3 accept 0.5 54.28（1104039）、**control 54.40（1104053，最佳）**；指标拆解：baseline J 52.38 / F_new 56.31 / disappear 66.90 / **reappear 33.26**；control J 52.43 / F 56.36 / disappear 66.52 / reappear 32.93。
- S2 dev（100 视频 / 218 目标 / 13,481 帧）：B0 J&F 72.09、reappear 45.74、disappear 83.44。
- 重现事件（340 个）：缺席长度 mean/median/p90/max = 15.2 / 4.5 / 55 / 114 帧；重现面积 mean 0.53%、median 0.13%、**76.8% <0.5%**；基线重现帧 IoU mean 0.383、median 0.00084、**52.9% <0.1**；缺席帧空率 88.2%。10–29 帧缺席桶最差（IoU mean 0.197、77.1% <0.1）。
- Oracle：per-object 82.64（+10.55，70 胜/5 负）、reappear 74.48（+28.74）；all-object 81.87（+9.78，12 负）；仅缺席≥5 帧 +6.06（44 胜/5 负）。
- 候选：1/16 单尺度 17,913 候选 / 632 正确（3.53%）/ 5,971 trigger / 369 含正确（6.18%）；多尺度 89,565 / 3,421（3.82%）/ 687（**11.51%**）；5 个困难视频 trigger 323、any-correct 34.1%。
- 可部署：A6（多尺度 + selector + W=3）71.60（−0.49，1/5/94）；A7（+raw repair）71.08（−1.01，1/8/91）；A3/A4/A5/A8/A9 全部 72.09、0 切换。
- 失败机制：候选基础 precision 低；IVer 绝对分不适配候选（GT visible mask 自身仅 50.7%/74.8% 过 0.5）；负证据门控误拒正确候选（3k6x255n f102 `neg=0.713 > 0.60`）；持续性高置信误检（`ntx3bu3p` −32.45、`toff20or` −13.66）连续通过面积/质心一致性；raw repair 删掉有用记忆（`5s7d1x2b` 51.81→27.02）。

### 1.2 六条硬结论

1. **负证据是有效的，但收益稀疏**：去掉负原型后 36cc 的增益完全消失；CIM 的价值在“极端失败恢复”，不是普适提分器。
2. **官方 valid 是强 baseline**：四轮所有稀疏切换都没有超过 control 54.40；valid 只占 10 分，继续“挤”边际收益不划算，必须把重心放回机制合理性、典型场景定性和期末报告。
3. **长期消失/重现是真实短板**：valid reappear（32.9–33.3）与 disappear（66.5–66.9）差距最大；S2 dev 的 52.9% 重现事件 IoU<0.1、76.8% 面积<0.5%。
4. **oracle 上限真实且大**：per-object 完美重捕获 +10.55 / reappear +28.74；per-object 记忆修复是多目标不受伤的必要条件；仅长缺席（≥5 帧）也有 +6.06。
5. **可部署断层在候选与验证**：多尺度候选把 any-correct trigger 翻倍到 11.51%，但该统计未按 GT 重现事件分层；点提示候选 mask IoU 约 0.7；单帧绝对阈值不可靠；持续性误检可连续 3 个事件通过 W=3；raw repair 有害。
6. **交付欠账是最大的评分风险**：第3轮明确未做定性，第4轮也未产出最终 gallery/deck/report；课程 20（定性）+30（报告）分必须在第5轮补齐。

### 1.3 第5轮假设与判定

| 编号 | 假设 | 对应实验 | 判定 |
|---|---|---|---|
| H1 | 第4轮的 11.51% 主要被“非重现事件的 trigger”稀释；在 340 个 GT 重现事件上，事件级候选可用率显著更高（≥50%） | D1 | 若 ≥50% → 主攻 trigger 与影子验证；若 <30% → 主攻模板/ROI-AMG 候选生成 |
| H2 | 图像分辨率模板（masked NCC）+ mask prompt + ROI-AMG 能把事件级 any-correct 提到 ≥50%，命中候选 mask IoU ≥0.8 | D2、D3、E1 | 5 个困难视频 top-3 any-correct ≥60%；全量事件级 ≥50% |
| H3 | 候选影子轨迹与默认轨迹的 W=6 帧相对分能区分正确/错误候选，明显优于单帧绝对分 | D4、E3 | 影子 Δ 的 AUC ≥0.85；commit precision ≥0.7 |
| H4 | 确认后 per-object 修复 + 回滚能在 S2 dev 上转为正收益且不制造新灾难 | E4、E5 | S2 dev 整体 ≥B0+0.1、reappear ≥B0+0.5；无单视频跌幅 >5pt |
| H5 | 上述收益能在官方模型/valid 上至少不回归 | E6、G4 | valid ≥54.40 才替换；否则保留 control |

> 预先登记主终点：**S2 dev reappear J&F**。安全指标：单视频跌幅 >5pt 的数量、changed-frame rate、commit precision、re-lost rate。候选指标：事件级 trigger recall、any-correct@k、候选 mask IoU。所有阈值只在 S2 dev/S1 dev 上决定。

---

## 2. 方法：TRACE

### 2.1 总览

```text
每帧 t、每个目标 o：
  1) 默认 SAM2/RCMS 传播 → mask、object score、IVer v_def
  2) 事件门控：STABLE / SUSPECT / ABSENT / REACQUIRE / CONFIRM / ROLLBACK
  3) 若 REACQUIRE：
       a) 模板 bank（首帧 GT、最后可信帧、长期 anchor）
       b) 多尺度 masked NCC → top-k 峰
       c) 峰处 mask prompt 解码 + mask-prompt refine
       d) ROI-AMG（局部高分辨率 proposal）补充候选
       e) 候选集去重 → selector 排序 → top-k
  4) 影子轨迹：candidate track vs default track，W=6 帧
       → 相对 IVer 分 + 稳定性 + 存在性 → commit / abort
  5) commit：回填 W 帧 → per-object 清理污染记忆 → 注入确认 mask
       → 继续主轨迹；5 帧内失败则回滚
  6) 更新模板 bank、负原型、长期 anchor
```

TRACE 不修改 SAM2 权重，只改推理器的记忆读写与候选生成；所有开关关闭时逐位回退 B0。

### 2.2 M1：重现事件门控（trigger recall 优先）

第4轮的 V-CIM 路径在 τ=0.5 下 0 切换，说明“缺席触发”没有被校准到真实事件。本轮先把触发做对：

| 状态 | 进入条件 | 动作 |
|---|---|---|
| `STABLE` | 默认 mask 非空、object score >0、`v_def ≥ τ_lo` | 正常写记忆；高质量帧进模板 bank/V-Store |
| `SUSPECT` | 连续 1–2 帧空/低 object score/`v_def` 低 | 暂不改写，继续观察 |
| `ABSENT` | 连续 N=3 帧确认缺席 | 停写非空记忆；每 2 帧计算一次**廉价存在性线索** |
| `REACQUIRE` | 存在性线索超阈值，或默认轨迹连续 M 帧低 `v_def` | 运行完整候选生成 + 影子确认 |
| `CONFIRM` | 影子轨迹通过 | 回填、修复、注入；监控 5 帧 |
| `ROLLBACK` | 提交后 5 帧内 `v_def` 崩溃/空 | 回到提交前快照，标记事件失败 |

**廉价存在性线索**（ABSENT 期每 2 帧，目标 ≤30ms）：
- 最后可信模板在低分辨率（长边 384）上的 masked NCC 峰值；
- 默认轨迹 object score 的回升；
- 默认 mask 从空变为非空（若发生，立即进入 REACQUIRE）。
- 触发的第一优先级是 **trigger recall**：在 D1 中按 GT 重现事件统计“事件帧 ±2 帧内是否触发”，目标 ≥0.9；若低于 0.8，宁可降低阈值/提高触发频率，也不先做复杂候选。

**关键设计**：触发只在“缺席后可能重现”或“默认轨迹持续低可信”时发生，而不是每帧无条件 redetect；这既降低计算，也避免第4轮“在健康帧上错误改选”的问题。

### 2.3 M2：模板候选生成（图像分辨率 + mask prompt + ROI-AMG）

**模板 bank**（每个目标独立）：
- `T0`：首帧 GT mask + RGB patch；
- `T1`：缺席前最后可信帧（`v_def` 最高、面积稳定）的 mask + RGB patch；
- `T2/T3`：最多 2 个长期 anchor（高 `v_def`、描述子多样）；
- 每个模板记录：mask、RGB crop、面积、质心、FPN 描述子、RGB 颜色直方图。

> 与第4轮 `cim_template_candidate` 的区别：第4轮只是把 anchor mask 平移到点提示峰的位置，没有模板搜索、没有尺度变化；本轮是真正的多模板、多尺度、图像分辨率 masked NCC 定位，并用 mask prompt 解码。

**多尺度 masked NCC**：
- 在长边 768/1024 的当前帧上，对每个模板做尺度 {0.75, 1.0, 1.33}（按面积漂移可再加 {0.5, 2.0}）的 masked normalized cross-correlation；使用模板 mask 去掉背景，避免背景主导；
- 每个模板取 top-3 峰，跨模板做 NMS（IoU>0.5 或峰距 < 目标半径）；
- 记录峰位置、尺度、NCC 分数、颜色直方图相似度；
- 对小于 0.5% 面积的目标，NCC 在 1024 分辨率上做，不降采样。

**峰 → 候选 mask**：
1. 把模板 mask 按峰尺度平移到峰位置，得到 mask prompt（256×256 低分辨率）；
2. 同时给一个正点（mask 质心）作为辅助；
3. 调用 `_forward_sam_heads`，`mask_inputs=prompt`，`multimask_output=False`；
4. 再做一次 mask-prompt refine（把输出 mask 作为输入再解码一次），取 refine 后 mask；
5. 记录预测 IoU、稳定性、面积比、负原型相似度、与模板的 NCC/颜色相似度。

**ROI-AMG（局部高分辨率 proposal）**：
- 只在 top-2 峰周围裁剪 256×256 区域（按目标 bbox 的 2–3 倍），上采样到 1024；
- 运行 `SAM2AutomaticMaskGenerator`：`points_per_side=32`、`pred_iou_thresh=0.75`、`stability_score_thresh=0.85`、`crop_n_layers=0/1`；
- 复用 `cim/mining/amg_cache.py` 的 AMG 调用与描述子池化代码，改为 ROI 模式；
- 把 mask 映射回原图，按 NCC、颜色直方图、面积合理性、与峰的距离排序，每个 ROI 取 top-2；
- AMG 只在模板候选不足或分数接近时启用，控制成本（目标 ≤0.3s/事件）。

**候选集**：每个事件 ≤12 个候选，带来源标签（template / amg / fpn），按 IoU>0.8 去重。候选必须同时保留“好 mask”和“可解释的分数”，供 selector 与影子轨迹使用。

### 2.4 M3：候选选择器（在 628 pool 上重训，不使用 S2 dev 调参）

第4轮的 selector 在 1/16 候选上训练、用于多尺度候选，分布不一致。本轮重训：

- **数据**：628 pool 的 `verifier_val` 189 视频，按哈希拆 133（train）/56（val）；只使用触发事件候选；标签 = 候选 mask 与 GT IoU ≥0.5。
- **候选生成**：在 133/56 视频上运行与推理一致的模板 + ROI-AMG 候选生成（只对触发帧，成本可控）；若时间不足，先在 56+56 视频上做，剩余用 1/16 多尺度候选补足，并在报告中注明。
- **特征（约 16 维）**：候选来源 one-hot、模板 NCC、颜色直方图相似度、IVer 分数、预测 IoU、稳定性、log 面积、log 面积比、|log 面积比|、object score、p0 余弦、负原型最大相似度、bbox 宽高、质心位移、与默认 mask 的 IoU、帧内候选排名/分位数。
- **模型**：class-balanced LogisticRegression（标准化）为主，若数据足够再试 2 层 MLP；输出 `p_correct`。
- **校准**：绝对分数不可跨视频比较，改用**事件内相对排名 + 分位数**；阈值在 S2 dev 上按“高 precision 工作点”选择，目标 top-1 precision ≥0.7、recall ≥0.5。
- **评估**：事件级 top-1 precision/recall、AUC、按面积/缺席长度分桶；与 IVer 单分、第4轮 selector 对比。

### 2.5 M4：轨迹级影子确认（相对分，而非绝对分）

单帧 verifier 的根本问题是“不知道默认轨迹是否更好”。本轮在提交前做影子跟踪：

```text
在事件帧 t 得到 top-1 候选 m_c；
用 m_c 初始化一个独立的影子 inference_state（不写主记忆）；
影子轨迹传播 W=6 帧（t..t+W-1）；
主轨迹在同一区间继续，记录默认 mask 与 v_def；
逐帧计算：
  v_shadow(t), v_def(t), object score, 面积、质心、非空率；
提交条件（全部满足）：
  mean(v_shadow) - mean(v_def) >= margin（默认 0.10）
  min(v_shadow) >= τ_lo（默认 0.45）
  影子非空帧数 >= W-1
  面积比 ∈ [0.5, 2]，质心位移 <= 0.2（相对目标尺寸）
  候选 mask 的预测 IoU >= 0.75
否则 abort，默认轨迹继续。
```

- **为什么相对分**：IVer 的绝对分在不同视频/目标上校准差（GT visible mask 自身也只有 50.7%/74.8% 过 0.5）；但同视频同区间的默认/候选相对高低更有意义。
- **持续性误检**：候选必须在 6 帧内持续优于默认，而不是只要求 3 个 redetect 事件的面积/质心一致；这直接针对第4轮 `ntx3bu3p` / `toff20or` 的问题。
- **成本**：每个确认事件最多 6 帧影子推理；若 S2 dev 有 500–1,000 个候选事件，约 3k–6k 帧，L20 上 10–20 分钟；可接受。
- **多目标**：逐目标串行创建影子，避免显存峰值；影子状态用完立即释放。

### 2.6 M5：安全的 per-object 修复与回滚

- 只有影子确认通过后才提交；
- 提交时，只清空**当前目标**在 `[t-r, t+W]` 内的非条件记忆（`r = num_maskmem * memory_temporal_stride`），不碰其他目标；
- 把影子轨迹的 mask 回填到输出，并在 `t+W` 注入为条件帧；
- 提交后 5 帧监控：若 `v_def` 低于 τ_lo 或 mask 再次为空，回滚到提交前快照，标记该事件失败；
- **禁止**第4轮 A7 的 raw repair：候选未确认时不清记忆；该消融保留为负结果对照。

### 2.7 与已有工作的关系

- 与 **SAM2Long**：不做全视频多路径记忆树，只在少量候选事件上做 W=6 影子轨迹；
- 与 **DAM4SAM / OAMVOS / StreamDAM**：不做训练式干扰物记忆或完整状态机重建，重点是“图像分辨率模板候选 + 轨迹级相对验证 + per-object 修复”；
- 与 **Re-Prompting SAM3**：不依赖外部 detector/DINOv3，使用 SAM2 自身 decoder 与 RGB 模板；
- 与 **Competitive Memory Readout**：在 SAM2 上做候选级负证据与局部提案，而不是 SAM3 的概念/竞争读取；
- 与前人 crop/LoRA/双记忆/多记忆槽：不重复已证明收益有限或失败的路线。

### 2.8 代码触点与开关

| 文件 | 改动 |
|---|---|
| `cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py` | 新增 `trace_*`：模板 bank、masked NCC、mask-prompt 候选、ROI-AMG 钩子、影子轨迹、commit/rollback；复用 `_vcim_*`、`_clear_non_cond_mem_around_input` |
| `cim/core/run_batch.py` | 新增 `--trace_template`、`--trace_amg`、`--trace_event_gate`、`--trace_shadow_w`、`--trace_commit_margin`、`--trace_repair`、`--trace_rollback`、`--trace_selector_json`、`--trace_selector_tau`、`--trace_stats_only` |
| `cim/core/trace/`（新） | `template.py`、`roi_amg.py`、`shadow.py`、`selector.py`、`events.py` |
| `cim/experiments/v5/`（新） | `diag_events.py`、`eval_candidates.py`、`shadow_offline.py`、`run_trace.sh` |
| `cim/eval/` | 增加事件级 trigger recall、any-correct@k、commit precision、re-lost rate 字段 |
| `cim/results/v5/` | `diag/`、`metrics/`、`candidates/`、`shadow/`、`report_figs/`；不覆盖 v1–v4 |
| `cim/viz/v5/` | 定性三联帧、GIF、IoU 曲线、候选/记忆时间线、`gallery.html` |

> 所有开关默认关闭；关闭时用 5 视频 smoke 验证与 B0 逐字节一致（除 GPU 非确定性像素抖动）。

---

## 3. 实验协议

### 3.1 数据与划分（冻结）

| 用途 | 集合 | 规模 | 本轮用法 |
|---|---|---|---|
| 主 dev | S2 dev | 100 视频 / 218 目标 / 13,481 帧 | 所有阈值、消融、主终点 |
| 安全 dev | S1 dev | 89 视频 | 只做安全/方向检查，不调参 |
| 安全 dev | dev60 | 60 视频 | 灾难恢复与健康视频回归检查 |
| 确认集 | S2 test | 100 视频 | G2 通过后只评一次（历史已用过，披露） |
| 确认集 | S1 test | 88 视频 | 同上 |
| 确认集 | test60b | 56 视频 | 同上 |
| 确认集 | rand200 | 200 视频 | 同上 |
| 官方 | valid433 | 433 视频 / 66,526 帧 | 仅 G3/G4 通过后；最多 2 次提交 |
| 训练池 | 628 pool | 628 视频（排除 655 评测视频） | selector/verifier 训练与校准 |

> **诚实声明**：S1 dev/S1 test/S2 dev/S2 test/test60b/rand200 在第1/2/4轮都已被使用过，本轮不存在严格意义上的“未触碰 test”。本轮纪律是“冻结后只评一次”，并把所有使用历史写进报告；结论以 S2 dev 为主，确认集只用于方向一致性，不宣称无偏泛化。

### 3.2 模型与推理协议

- train 定量：零样本 SAM2.1-Large（FP16，1024，首帧 GT，非重叠）；
- valid：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`（FP16，官方 RCMS/MQF）；
- 评价：官方 `metricsv2`；首末帧不计；J、F_new、J&F_new、disappear、reappear；
- 固定 `torch.use_deterministic_algorithms(True)`、固定 cuBLAS workspace；同表比较固定 dtype、分辨率、阈值、视频顺序；
- selector/verifier 训练只使用 628 pool；S2 dev 只用于阈值与结构选择，不进入训练。

### 3.3 指标

**主指标**
- 视频级 J&F、reappear J&F、disappear J&F；
- 与 B0 的逐视频 Δ、胜/负/平（±0.5pt）、配对 bootstrap 95% CI。

**候选/事件指标（本轮新增，必须报告）**
- **trigger recall**：GT 重现事件帧 ±2 帧内是否触发；
- **event-level any-correct@k**：事件帧候选池是否含 IoU≥0.5 的候选；
- 候选 mask IoU 分布（命中候选）；
- top-1 precision/recall、候选 AUC、按面积/缺席长度分桶。

**提交/安全指标**
- commit precision（提交事件中正确事件比例）；
- re-lost rate（提交后 5 帧内再次丢失的比例）；
- changed-frame rate（相对 B0 实际改动的帧比例）；
- 单视频跌幅 >5pt 的数量；每视频最多提交次数。

**性能指标**
- 每视频/每帧耗时、峰值显存、AMG 调用次数、影子帧数；
- 与 B0/CIM/TrustGate 的 frames/s 与额外开销对比（用于课堂“性能分析”）。

### 3.4 消融矩阵（S2 dev）

| 编号 | 配置 | 目的 |
|---|---|---|
| A0 | B0 零样本 L | 基线 |
| A1 | 仅事件门控 + 缺席停写（无候选） | 验证 M1 是否伤/益 |
| A2 | 事件门控 + 1/16+1/8+1/4 FPN 候选 + selector（第4轮多尺度候选，不含 W=3） | 对照旧候选 |
| A3 | A2 + 模板候选（mask prompt） | 验证 M2 模板 |
| A4 | A3 + ROI-AMG | 验证高分辨率 proposal |
| A5 | A4 + 影子 W=3 | 短确认 |
| A6 | A4 + 影子 W=6（完整 TRACE） | 主方法 |
| A7 | A6 + per-object repair | 验证 M5 |
| A8 | A7 + rollback | 完整版 |
| A9 | A6 去掉模板（只 AMG+FPN） | 隔离模板贡献 |
| Oracle | GT per-object re-init | 上限参照（非部署） |

> 所有消融在 S2 dev 上报告整体、reappear、事件级候选指标、commit precision、单视频跌幅；A5/A6 额外报告影子成本。

### 3.5 统计与判定

- 配对 bootstrap 10,000 次（视频重采样，seed=42），报告 Δ 与 95% CI；
- 符号检验/胜平负计数；
- 分桶：按 B0 J&F（[0,10)、[10,30)、[30,50)、[50,70)、≥70）与缺席长度（1、2–4、5–9、10–29、≥30）；
- 预注册判定：G2 要求 S2 dev 整体 ≥B0−0.05（目标 ≥B0）、reappear ≥B0+0.5、commit precision ≥0.7、无单视频 >5pt 新灾难；G3 要求确认集方向一致（S2 test reappear ≥B0+0.5、整体 ≥B0；S1 test ≥B0−0.1；rand200/test60b ≥B0−0.1）。

### 3.6 防泄漏与一次性纪律

- 冻结 S2 dev/test、S1 dev/test、test60b、rand200 清单哈希，实验前记录；
- selector/verifier 只在 628 pool 上训练；S2 dev 只做结构/阈值选择；
- G2 通过后才运行确认集，且只运行一次；确认集结果不回流调参；
- valid15 只做行为/人工抽检，不用 GT（无 GT）；
- valid433 仅在 G3/G4 通过后提交；提交包、SHA256、submission id 全部记录；
- 报告中披露：S2 dev 在第2轮曾作为 test、第4轮作为 dev；S1/S2 test 在第1/2轮已评估；valid 已多次提交；本轮不再宣称“首次/无偏”。

---

## 4. 分阶段实验与 Gate

### 4.1 角色与机器分工

按第1轮 A/B/C 三轨组织；若实际单人操作，按同一角色帽子记录工作量，报告如实说明。

| 角色 | 机器 | 职责 | 产物 |
|---|---|---|---|
| A（主控/方法） | m1 | 代码唯一权威源；TRACE 核心实现；IVer/selector 训练；主实验；valid 推理；报告汇总 | `sam2_video_predictor.py`、`run_batch.py`、`results/v5/**`、valid 包 |
| B（实验/评测） | m2 | S2 dev 候选 collect；事件级诊断；评测/统计/bootstrap；防泄漏审计；确认集复跑 | `experiments/v5/**`、`results/v5/metrics/**`、审计记录 |
| C（交付/定性） | m3 | ROI-AMG 与模板原型；定性素材（三联帧/GIF/时间线/gallery）；deck/报告排版；提交打包与哈希；独立抽检 | `viz/v5/**`、`gallery.html`、deck、`v5_repro.md` |

**协作协议**（多 agent 执行时）：
- 建群 `cv-round5`，A/B/C 入群并保存 token；
- 每个 Gate 在群内发一条状态（通过/失败/证据路径）；
- 代码以 m1 为唯一权威源，m2/m3 拉取后记录 commit/tar 哈希；
- 大文件走 2001 端口；结果先落盘 `/mnt/workspace/cv_group/cim/results/v5/`，再发群；
- 断连后用 Terminal ID 重连；长任务 `nohup` 后台化，日志每 10 分钟落盘。

### 4.2 时间表（H = 小时，H0 = 开工时刻）

| 时段 | 里程碑/Gate | m1（A） | m2（B） | m3（C） |
|---|---|---|---|---|
| H0–4 | **G0 环境与资产** | venv/权重/control 包/smoke；同步代码 | 校验 S2 dev/test 清单与评测脚本；复算 B0 | 校验 valid15/valid433 资产；gallery 骨架；提交链路冒烟 |
| H4–10 | **D1–D3 诊断** | D1 事件级候选再分析（复用 `/tmp/v4` 日志或重跑 collect） | D1 统计/对齐；D2 模板 recall；评测流水线 | D3 ROI-AMG 原型；定性样张；报告提纲 |
| H10–14 | **G1 方向判定** | 根据 D1–D3 选主线（trigger vs 候选 vs 验证）；实现 TRACE 核心与影子原型 | 准备 E1–E4 运行脚本；冻结评测口径 | 模板/AMG 组件联调；deck 结构 |
| H14–22 | **D4 + E1–E4 消融** | D4 影子可分性（H14–18）；A2–A6 实现与 S2 dev 跑通；训练 selector | 全量 S2 dev 评测；事件级指标；bootstrap | 定性素材批量生成；报告初稿（方法/实验设置） |
| H22–28 | **E5–E6 全量与安全** | A6/A7/A8 全量 S2 dev；dev60/S1 dev | 统计/分桶/失败分析；防泄漏审计 | gallery 完成第一版；性能表 |
| H28–32 | **G2 主判定** | 冻结方法；若通过，准备确认集 | 确认集排队；CI/胜负表 | 确认集可视化预案；提交包脚本 |
| H32–36 | **G3 确认集** | 运行 S2 test/S1 test（并行分片） | rand200/test60b；合并统计 | 若 G3 通过，准备 valid15 |
| H36–44 | **G4 valid** | valid15 行为检查；valid433 方法包（仅 G3 通过） | 打包校验 433/66,526；哈希；提交记录 | 提交/回滚；定性对比 valid15 |
| H44–52 | **交付冲刺** | 报告定稿（四轮+本轮）；结果表 | 复现抽检；指标口径复核 | deck 定稿；gallery 终版；演示脚本 |
| H52–58 | **G5 交付审计** | 代码/权重/结果/报告哈希；5 视频复跑 | 防泄漏/资产审计 | 展示彩排；提交记录归档 |
| H58–60 | **G6 缓冲** | 修复/补交 |  |  |

> 调度原则：三张 L20 尽量同时有任务；GPU 长任务（全量推理/AMG）优先放 m2/m3，m1 保留给代码与 valid；任何 Gate 失败立即切换到降级路线，不拖到最后一刻。

### 4.3 Gate 与降级路线

| Gate | 时间 | 通过条件 | 失败降级 |
|---|---|---|---|
| **G0** | H4 | 三机 smoke 通过；B0 复算在像素抖动范围；control zip SHA 正确；清单冻结 | 修复环境/资产；最多 2h，之后降级为只做报告/定性 |
| **G1** | H10 | D1 给出明确瓶颈；D2 模板 top-3 any-correct ≥60%（困难事件）或事件级 any-correct 已有 ≥50%；D3 ROI-AMG 增益仅作为加分项 | 若事件级 any-correct <30% 且模板/AMG 无增益：停止候选主线，转“验证-focused + 定性 + 报告”；若 trigger recall <0.6：先只改事件门控 6h 再复判；D4 影子可分性在 H18 前完成，作为 G2 的前置证据 |
| **G2** | H28 | S2 dev 整体 ≥B0−0.05（目标 ≥B0）、reappear ≥B0+0.5；commit precision ≥0.7；无单视频 >5pt 新灾难；dev60/S1 dev ≥B0−0.1 | 依次降级：①去 ROI-AMG；②去 repair；③影子 W=6→W=4；④退回“事件门控 + 模板候选 + 影子”最小版；仍失败则停止确认集/valid，转交付 + Plan B |
| **G3** | H36 | S2 test reappear ≥B0+0.5、整体 ≥B0；S1 test ≥B0−0.1；rand200/test60b ≥B0−0.1；方向与 S2 dev 一致 | 判为不迁移；不跑 valid 方法包；保留 control；把确认集负结果写进报告 |
| **G4** | H44 | valid 方法包 ≥54.40 才替换；否则保留 control；提交记录/SHA 完整 | 保留 control；报告如实说明；不反复提交 |
| **G5** | H52 | gallery + deck + 报告初稿 + 复现包齐全；至少 4 个正例 + 2 个失败案例；性能表完整 | 砍可选实验（AMG/TTA/rollback），优先补交付 |
| **G6** | H58 | 代码/权重/结果/报告/提交记录齐全；5 视频复跑通过 | 用缓冲修复；不可修复的项在报告中标注 |

---

## 5. 诊断与原型（H2–H18，先做，决定主攻方向）

### D0 环境与资产复检

- 三机 GPU/磁盘/端口；`/tmp` 余量；venv；官方/零样本权重；`/tmp/v4`、`/tmp/v3`、`/tmp/formal377*` 是否仍在；
- control zip `533bb42d…` 校验；baseline 54.35 作为第二保险；
- 5 视频 smoke（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`）与历史一致；
- 冻结清单哈希；写 D001–D003。

### D1 事件级候选天花板再分析（本轮最关键，go/no-go）

**问题**：第4轮 11.51% 是“全部 trigger”口径；340 个 GT 重现事件上到底怎样？

**做法**：
1. 优先复用 `/tmp/v4` 的 collect 日志（若含 video/obj/frame/候选 mask/IVer 分）；否则重跑 S2 dev collect（stride=1，1/16 与多尺度各一次，m2/m3 分片）。
2. 从 `s2dev_events.json` 或 GT 重新生成 340 个事件帧（按 GT 可见性：t−1 不可见、t 可见）。
3. 对齐：
   - **trigger recall**：事件帧 ±2 帧内是否有 trigger；
   - **event-level any-correct**：事件帧候选池是否含 IoU≥0.5 候选；
   - 候选 mask IoU 分布、top-1 precision/recall；
   - 按面积（<0.5%、0.5–2%、>2%）与缺席长度（1、2–4、5–9、10–29、≥30）分桶。
4. 输出 `cim/results/v5/diag/event_ceiling.json` 与图。

**判定**：
- trigger recall ≥0.9 且 event-level any-correct ≥50% → 瓶颈主要在**验证/提交**，主攻影子轨迹 + selector；
- trigger recall <0.6 → 瓶颈在**触发时机**，先修 M1（廉价存在性线索/触发频率）；
- event-level any-correct <30% → 瓶颈在**候选生成**，主攻模板 + ROI-AMG；
- 三种情况都可能同时存在，按短板优先，不做“全都做”。

### D2 模板候选 recall@k 与 mask IoU

- 5 个困难视频（0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186）+ 20 个随机事件；
- 用最后可信帧模板做多尺度 masked NCC；top-k 峰；mask prompt 解码 + refine；
- 统计：峰命中率（峰在 GT mask 内）、候选 any-correct@1/@3、命中候选 mask IoU；
- 分桶：面积、缺席长度、模板来源（首帧 vs 最后可信 vs anchor）。
- **判据**：困难事件 top-3 any-correct ≥60%；命中候选 mask IoU median ≥0.8；若 <0.6，改 ROI-AMG/多模板，仍失败则走 G1 降级。

### D3 ROI-AMG 候选可用性

- 在 D2 的 top-2 峰周围 256×256 裁剪，上采样 1024，跑 AMG；
- 统计：新增 any-correct、mask IoU、每事件耗时、显存峰值；
- 与纯模板候选对比；只在增益 ≥10pt 且成本 ≤0.3s/事件时纳入主线；否则仅作为可选分支。

### D4 影子轨迹可分性（H14–18，离线/小规模）

- 在 50–100 个事件上，取正确/错误候选各若干，运行 W=6 影子轨迹与默认轨迹；
- 计算 `Δ = mean(v_shadow) − mean(v_def)`、稳定性、非空率；
- 统计正确 vs 错误候选的 Δ 分布、AUC；选择 W 与 margin；
- **判据**：AUC ≥0.85；在选定工作点 commit precision ≥0.7；否则增加 W 或改相对特征（如候选/默认的 mask IoU 变化、颜色一致性）。

### D5 官方模型 valid15 行为与候选可用性

- 用官方 Large + RCMS 在 valid15 上跑 `--trace_stats_only`；
- 记录：空率、最长连续空、事件门控触发次数、候选生成次数、top 候选 NCC/IVer 分、影子决策；
- 人工抽检 top 10 事件的三联帧（无 GT，只看是否合理）；
- **判据**：无 OOM；候选生成时间可接受；不出现明显“每帧都触发”的失控；否则调整门控阈值。

---

## 6. 主实验（H14–H28）

### E1 候选生成消融（S2 dev，事件级）

- A2（FPN 多尺度）vs A3（+模板）vs A4（+ROI-AMG）；
- 报告：event-level any-correct、trigger recall、候选数、mask IoU、每事件耗时；
- 重点看 76.8% 的极小目标（<0.5%）桶是否提升。

### E2 selector 消融

- IVer 单分 vs 第4轮 selector vs 本轮重训 selector；
- 报告：事件级 top-1 precision/recall、AUC、按面积/缺席长度分桶；
- 选择高 precision 工作点（目标 ≥0.7），并把 recall 作为次要指标。

### E3 影子确认消融

- A4（单帧提交）vs A5（W=3）vs A6（W=6）；
- 报告：commit precision、re-lost rate、S2 dev J&F/reappear、错误提交案例；
- 重点验证：`ntx3bu3p`、`toff20or`、`5s7d1x2b`、`o5w9z7uf` 等历史负例是否被挡住。

### E4 repair/rollback 消融

- A6（无 repair）vs A7（+per-object repair）vs A8（+rollback）；
- 报告：整体/reappear、单视频跌幅、repair 前后记忆变化；
- 若 repair 仍有害，关闭并保留负结果分析；不重复 A7 raw repair。

### E5 全量 S2 dev

- 最终 TRACE（A6/A7/A8 中通过 Gate 的版本）vs B0；
- 主表：整体、reappear、disappear、胜/负/平、bootstrap CI；
- 分桶：B0 J&F、缺席长度、面积；
- 报告“oracle 差距闭合率”：`(TRACE−B0)/(Oracle−B0)`，目标 ≥10–15%。

### E6 安全集合 dev60 / S1 dev

- 只做安全与方向检查，不调参；
- 判据：不低于 B0−0.1；无单视频 >5pt 新灾难；
- 若 S1 dev 回退，分析是 trigger 误触发还是候选误提交；优先保守化。

---

## 7. 确认集与 valid

### 7.1 G3 确认集（仅 G2 通过后）

- S2 test（100）：reappear ≥B0+0.5、整体 ≥B0；
- S1 test（88）：≥B0−0.1；
- rand200（200）、test60b（56）：≥B0−0.1；
- 只评一次，不做阈值回落；结果与 S2 dev 方向不一致则判“不迁移”，不跑 valid 方法包。

### 7.2 valid15 / valid433（仅 G3 通过后）

1. valid15（15 视频，无 GT）：`--trace_stats_only` + 人工抽检；确认无 OOM、无明显误触发；
2. valid432（排除历史 OOM 的 `fii86rku`）+ 补回 `fii86rku`；
3. 使用官方 IVer v3 + 官方 gate；零样本 selector 只做候选排序，最终由影子相对分决定；
4. 打包 433 视频 / 66,526 PNG，校验无 `_trace_logs/` 等临时目录；
5. 提交；**只有 ≥54.40 才替换最佳**；否则保留 control；
6. 记录 submission id、五项分数、zip SHA256。

### 7.3 提交预算与保底

- 保底：control **54.40（1104053）**；第二保险 baseline 54.35（1102402）；
- Codabench：competition **10062** / phase **16401**；提交前确认 Force_Best 仍为 control；
- 本轮最多 2 次新提交：TRACE 方法包 1 次；TTA/边界细化或补包 1 次；
- 不提交“仅换了阈值”的包；不重复试探 leaderboard；
- 若 `fii86rku` 2440 帧 OOM，优先分块推理，失败则用官方参考 baseline 补齐并记录。

### 7.4 Plan B：TTA / 边界细化（可选，≤6h）

只在以下情况启动：G2 失败（主线停止）或交付提前完成、GPU 空闲。

- **候选方案**：水平翻转 TTA（baseline + flip，logit/mask 融合）或 mask-prompt 自 refine（每帧一次，门控 IoU/object score）；
- **验证**：S2 dev + S1 dev；要求整体 Δ ≥+0.1、无单视频 >2pt 回退、F_new 不下降；
- **应用**：只对 control 包做一次重跑；valid 方法包最多 1 次；
- **判据**：valid ≥54.40 才替换；否则保留 control；
- 若主线 G2 通过，则优先把时间给 TRACE 与交付，不做 TTA。

---

## 8. 定性展示与期末报告（与实验并行，从 H0 启动）

### 8.1 案例清单（8–10 个）

| 类型 | 案例 | 展示点 |
|---|---|---|
| 灾难恢复（正例） | 36cc4055、2bc0bba4 | B0 空/丢失 → CIM/TrustGate 恢复；逐帧 IoU 从 1.25→16.44、+20.39 |
| 重现重捕获（正例/上限） | 0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186 | B0 重现后仍空/错 → TRACE 候选/影子；与 oracle per-object 对比，解释差距 |
| 误切换抑制（正例） | qhykjzwc、w17yj4f5 | CIM 会伤 → TrustGate/TRACE 拒绝；门控分数曲线 |
| 持续性误检（失败） | ntx3bu3p、toff20or | 候选连续高置信、影子仍误提交；说明验证器局限 |
| 极小目标/多目标（失败） | 4sjypulp、3iu5qznd、5twvf4ju | 1/16/1/4 特征与 AMG 的极限；诚实失败案例 |
| 官方 valid15（行为） | amfdu83t、c8lutf29、msinig6m、4vznweiu | 长空段/重现失败；官方模型上的保守差异 |

每个案例包含：GT | B0 | 本方法 三联帧、左右对比 GIF、逐帧 IoU/J&F 曲线、候选/记忆状态时间线；至少 4 个正例、2 个失败案例。

### 8.2 gallery 规范

- 离线单文件 `gallery.html`，不依赖网络；
- 每个案例：三联帧（PNG）、GIF（≤10MB）、IoU 曲线（SVG/PNG）、候选分数表；
- 统一标注：模型、dtype、分辨率、阈值、视频 id、帧号、目标 id；
- 附“性能分析”页：B0 / CIM / TrustGate / TRACE 的 frames/s、峰值显存、额外开销、触发/提交次数。

### 8.3 deck 结构（15–20 分钟）

1. 任务与 MOSEv2 难点（1 页）；
2. 前四轮故事：CIM → TrustGate → VeriMem v3 → VeriMem-R（3–4 页，含负结果）；
3. 第5轮方法：事件门控 + 模板候选 + 影子确认 + 安全修复（4 页）；
4. 定量：S2 dev/确认集/S1/655/valid（3 页，含 CI 与分桶）；
5. 定性：4–6 个案例 + GIF（4 页）；
6. 失败分析与局限（2 页）；
7. 设备、数据、分工、复现（1 页）。

### 8.4 期末报告章节

1. 引言与任务定义；
2. 相关工作与 SAM2 记忆缺陷；
3. 五轮方法演进：CIM、TrustGate、VeriMem v3、VeriMem-R、TRACE（或最终系统）；
4. 实验设置：数据、模型、指标、设备（3 × L20 45GB、MOSEv2 train 3664 视频、valid 433）；
5. 定量结果：dev/确认集/655/valid、消融、CI、分桶；
6. 定性结果：典型场景对比、记忆/候选时间线、失败案例；
7. 失败分析与局限（所有负结果如实写）；
8. 复现与资产（代码、权重、哈希、命令）；
9. 成员分工与时间线（按实际执行记录，不虚构）；
10. 结论与展望。

### 8.5 评分对齐

| 评分项 | 分值 | 本轮交付 |
|---|---|---|
| 模型正确实现 | 20 | 关闭开关逐位回退 B0；CIM/TrustGate/VeriMem/TRACE 全可消融；官方 valid 管线复用 |
| 算法设计创新性&合理性 | 20 | “事件门控 + 图像分辨率模板候选 + 轨迹级相对验证 + per-object 修复”补齐 read-after-write；与 DAM4SAM/OAMVOS/StreamDAM/SAM2Long 明确区分 |
| 典型场景定性 | 20 | 灾难恢复 + 长消失重现 + 误切换抑制 + 失败案例；与 B0 同帧对比 + 性能分析 |
| MOSEv2 valid | 10 | control 54.40 保底；TRACE 只在 G3 通过后提交；Plan B 只在门控通过后提交 |
| 期末报告 | 30 | 五轮完整故事、消融、失败分析、设备、数据、分工、复现 |

---

## 9. 资源预算

### 9.1 GPU 时间估算

| 任务 | 单次时间 | 机器 | 备注 |
|---|---|---|---|
| S2 dev B0（100 视频/13,481 帧） | 15–25 min | m1/m2 | FP16，1024 |
| S2 dev collect（stride=1，含候选记录） | 40–60 min | m2 | 若 `/tmp/v4` 日志可用则免跑 |
| TRACE 全量 S2 dev（含模板/AMG/影子） | 1–1.5 h | m1/m2 | 触发稀疏时接近基线 |
| selector 候选生成（133+56 pool 视频） | 2–3 h | m2/m3 | 只对触发帧；可降级为 56+56 |
| S2 dev 消融 A2–A8 | 4–6 h | m1/m2 | 并行分片 |
| dev60 + S1 dev 安全集 | 1–1.5 h | m1 | 复用 |
| 确认集（S2 test/S1 test/test60b/rand200） | 2–4 h | 三机 | 只在 G2 后 |
| valid15 | 5–10 min | m1 | 官方模型 |
| valid433（含 TRACE） | 1.5–2.5 h | m1/m2 | 分片/合并 |
| 定性渲染/gallery | 2–3 h | m3 | CPU/GPU 混合 |
| 报告/复现审计 | 3–5 h | 三机 | 人力为主 |
| **合计** | **约 20–35 GPU·h** | 3 × L20 | 60h 墙钟内充裕，瓶颈在实现与协调 |

> 资源不是瓶颈；严格执行 Gate 与时间盒，避免在无效路径上反复扫阈值。

### 9.2 磁盘与数据

- `/mnt/workspace`：数据集、权重、仓库；`/tmp`：帧、预测、AMG 缓存；
- 预测/中间数据预估 <20GB；valid zip ~74–200MB；gallery/GIF <500MB；
- 所有结果按 tag 落盘，不覆盖 v1–v4；大文件不提交仓库，README 说明重建方式。

### 9.3 并行调度

- m1：主实验 + selector 训练 + valid；m2：S2 dev/确认集 + 评测；m3：AMG/模板原型 + 定性 + 打包；
- 长任务 `nohup`，日志落盘；每 10 分钟检查 GPU/进度；断连用 Terminal ID 重连；
- 任何 Gate 失败立即停掉对应 GPU 任务，避免浪费。

---

## 10. 风险与预案

| 风险 | 概率/影响 | 预案 |
|---|---|---|
| 事件级 any-correct 仍低（候选生成无解） | 中/高 | G1 转向“验证-focused + 定性 + 报告”；不把 60h 耗在候选上 |
| 模板匹配对长缺席外观变化失效 | 中/高 | 多模板（首帧/最后可信/anchor）+ 多尺度 + ROI-AMG；仍失败则用 FPN 候选 + 影子验证 |
| 影子轨迹 OOM/漂移 | 中 | W=6、逐目标串行、用完释放；降级 W=4；单视频最多 2 条影子 |
| 持续性高置信误检仍通过影子 | 中 | 提高相对 margin、要求 min v_shadow、增加颜色/面积一致性；仍失败则限制每视频提交次数（≤3）并保留失败分析 |
| per-object repair 仍有害 | 中 | repair 设为可选；A7 消融；默认关闭；只在确认后启用 |
| 事件门控误触发/漏触发 | 中 | D1 校准；ABSENT 期每 2 帧廉价线索；置信度低时宁可漏报不误报 |
| 官方模型迁移差 | 中/高 | valid15 行为检查；selector 只排序、影子相对分主导；不达 54.40 保留 control |
| 确认集方向不一致 | 中 | 判“不迁移”；不跑 valid 方法包；报告负结果；保留 control |
| 60h 超时 | 中 | Gate 失败即砍 AMG/TTA/rollback；优先 gallery/deck/report；最低成功必须保住 |
| Codabench 上传慢/超时 | 中 | 本地 curl PUT；提前打包；保留 zip SHA；Force_Best |
| 历史使用导致结论不严谨 | 高/中 | 报告中披露所有集合使用历史；不宣称无偏 test；主结论以 S2 dev + 机制一致性为准 |

---

## 11. 交付物清单

1. **代码**：`cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py` 的 `trace_*`；`cim/core/trace/`；`run_batch.py` 开关；关闭时逐位回退。
2. **权重/资产**：复用 IVer-D、官方 IVer v3、gate_final、selector；新增 selector（<5MB）；SHA256。
3. **诊断**：D1–D5 的 JSON/CSV/图；事件级 trigger recall/any-correct、候选 IoU、影子可分性。
4. **结果**：S2 dev、S1 dev、dev60、确认集、655 合并、bootstrap CI、消融 A0–A9；逐视频 CSV/JSON。
5. **valid**：valid15 输出；valid433 方法包/control；Codabench 提交记录（id/分数/SHA256）；最多 2 次新提交。
6. **定性**：`cim/viz/v5/report_figs/gallery.html`；8–10 个案例三联帧/GIF/IoU 曲线/候选与记忆时间线；性能分析表。
7. **报告/展示**：期末报告、15–20 分钟 deck、讲稿；五轮完整故事。
8. **复现**：`v5_repro.md`、`method_freeze_v5.md`、`decision_log_v5.md`、`round5_experiment_log.md`、资产哈希、5 视频复跑记录。
9. **管理**：提交日志、防泄漏审计、成员分工与工时记录。

---

## 12. 不做的事 / 非目标

- 不再在 valid 上做大规模阈值搜索；valid 只作为加分项与迁移检验；
- 不做 SAM2 全量微调、RL 记忆控制器、多路径记忆树；
- 不重复 crop / LoRA / 双记忆 / 多记忆槽等已证明收益有限或失败的路线；
- 不把 SAM3 作为主方法依赖（机器无 SAM3 权重；只保留 ≤2h 可用性检查，不进入主线）；
- 不做物体形变的 LVLM/几何大模型方案（60h 内成本/幻觉风险高）；
- 不做 raw repair；不在候选未确认时清记忆；
- 不以单例、短视频或 test/valid 分数做方法选择；
- 不删除/覆盖 v1–v4 的代码、结果、报告与提交记录。

---

## 附录 A：开工前 3 小时 checklist

1. 三机 `curl -s https://hostN:2002/api/v1/performance/gpu` 确认 GPU 空闲；`df -h /tmp` 记录余量。
2. m1：确认 `/tmp/v3`、`/tmp/v4`、`/tmp/valid_all`、`/tmp/venv-cim`、`/tmp/formal377` 仍在；若重启丢失，按 `v4_repro.md` / `v2_repro.md` 重建。
3. 同步仓库到 m1；确认 `iver_official/iver.pt`、`gate_final/detector.json`、`candidate_selector/selector.json`、`iver_cache_official` 可用。
4. 校验 control zip `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`；baseline 54.35 作为第二保险。
5. 5 视频 smoke（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`）：FP16 与历史一致；官方模型与参考 zip 抽视频逐 mask 对齐。
6. 冻结 S2 dev/test、S1 dev/test、test60b、rand200 清单哈希；写 D001–D003（环境、集合使用历史、事件定义）。
7. 检查 `/tmp/v4` 是否保留 collect 候选日志（含 frame/候选/IoU）；若有，D1 直接复用；否则准备重跑 collect。
8. 建立 `cim/results/v5/`、`cim/viz/v5/`、`cim/experiments/v5/` 目录；记录 Terminal ID 与日志路径。

## 附录 B：代码触点与命令草案

| 文件 | 改动 |
|---|---|
| `sam2_video_predictor.py` | `_trace_init_state`、`_trace_event_step`、`_trace_template_candidates`、`_trace_roi_amg`、`_trace_shadow`、`_trace_commit`、`_trace_rollback`；复用 `_vcim_*`、`_clear_non_cond_mem_around_input` |
| `run_batch.py` | `--trace_template`、`--trace_amg`、`--trace_event_gate`、`--trace_shadow_w`、`--trace_commit_margin`、`--trace_repair`、`--trace_rollback`、`--trace_selector_json`、`--trace_selector_tau`、`--trace_stats_only` |
| `cim/core/trace/template.py` | 模板 bank、masked NCC、多尺度峰、NMS |
| `cim/core/trace/roi_amg.py` | ROI 裁剪、AMG 参数、mask 映射、排序 |
| `cim/core/trace/shadow.py` | 影子 state、W 帧传播、相对分 |
| `cim/core/trace/selector.py` | 特征、训练、校准、推理 |
| `cim/experiments/v5/` | `diag_events.py`、`eval_candidates.py`、`shadow_offline.py`、`run_trace.sh` |

命令草案（从 `cim/core` 运行）：

```bash
# D1：事件级候选再分析（若 /tmp/v4 日志可用，优先复用）
python ../experiments/v5/diag_events.py \
  --events ../results/v4/diag/s2dev_events.json \
  --candidates /tmp/v4/collect_candidates.jsonl \
  --out ../results/v5/diag/event_ceiling.json

# E5：全量 S2 dev（TRACE 完整版）
python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377/train/JPEGImages \
  --ann_dir /tmp/formal377/train/Annotations \
  --out_dir /tmp/v5/trace_s2dev \
  --video_list ../data/splits/s2_dev.json --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 \
  --trace_event_gate 1 --trace_template 1 --trace_amg 1 \
  --trace_shadow_w 6 --trace_commit_margin 0.10 \
  --trace_repair 1 --trace_rollback 1 \
  --trace_selector_json ../results/v5/selector/selector.json \
  --trace_selector_tau 0.7 --save_masks 1

# 评测
python ../eval/run_eval.py --tag v5_s2dev --pred-root /tmp/v5/trace_s2dev \
  --ann-root /tmp/formal377/train/Annotations --videos ../data/splits/s2_dev.json \
  --data-root /tmp/formal377/train \
  --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
  --out ../results/v5/eval_s2dev --workers 5
```

## 附录 C：资产清单与哈希

| 资产 | 路径 | 状态 |
|---|---|---|
| 官方微调 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | 已存在 |
| 零样本 L | `/mnt/workspace/models/sam2/sam2.1_hiera_large.pt` | 已存在 |
| IVer-D | `cim/results/v2/iver_d/iver.pt` | 已存在；SHA `cb1b318d…` |
| 官方 IVer v3 | `cim/results/v3/iver_official/iver.pt` | 已存在；AUROC 0.8553 |
| TrustGate 检测器 | `cim/results/v2/gate_final/detector.json` | 已存在；SHA `a0deeeeb…` |
| 第4轮 selector | `cim/results/v4/candidate_selector/selector.json` | 已存在 |
| control 包 | `cim/results/v3/valid433_control.zip` | SHA `533bb42d…`；54.40 |
| baseline 包 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` | 54.35 |
| 628 pool 缓存 | `cim/data/iver_cache*`、`iver_neg*` | m1 已存在 |
| S2 dev/test 清单 | `cim/data/splits/s2_{dev,test}.json` | 冻结 |
| valid15 | `lan/valid15/`、`/mnt/workspace/12_3_class/homework.zip` | 已存在 |

## 附录 D：决策日志/实验记录模板

| 编号 | 日期 | 决策 | 证据 | 影响 | SHA256 |
|---|---|---|---|---|---|
| D001 | 2026-12-13 | 环境/资产复检通过 | GPU、venv、5 视频 smoke | 启动实验 | — |
| D002 | 2026-12-13 | 集合使用历史声明；S2 dev 为开发集 | 第2/4轮历史 | 结论口径 | 清单哈希 |
| D003 | 2026-12-13 | 事件定义/缺席 N=3/触发规则 | D1 | M1 | — |
| D004 | 2026-12-14 | 候选主线（trigger/候选/验证） | D1–D4 | 方法结构 | — |
| D005 | 2026-12-14 | 模板/AMG 参数冻结 | D2/D3 | M2 | — |
| D006 | 2026-12-15 | selector 特征/阈值冻结 | E2 | M3 | — |
| D007 | 2026-12-15 | 影子 W/margin 冻结 | D4/E3 | M4 | — |
| D008 | 2026-12-15 | G2 判定与方法冻结 | E5/E6 | 是否进确认集 | — |
| D009 | 2026-12-16 | 确认集结果 | G3 | 是否 valid | — |
| D010 | 2026-12-16 | valid 提交/保底 | G4 | leaderboard | zip SHA |

> 执行期在 `round5_experiment_log.md` 中逐项追加：命令、时间、GPU、结果路径、异常、结论；任何与计划的偏差都要写清原因。
