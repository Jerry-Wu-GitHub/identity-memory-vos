# 第4轮研究计划：VeriMem-R —— 长期消失/重现的可验证记忆生命周期

> 输入：第1轮报告 `cim_memory_recovery_report.md`、第2轮报告 `trustgate_cim_v2_report.md`、第3轮报告 `verimem_experiment_report_v3.md`，以及 `verimem_plan_v3.md`、`decision_log_v2.md`、`method_freeze_v2.md`、`cim/docs/eval_protocol.md`、三机资产与 GPU 抽查（2026-12-12）。
> 预算：**60 小时，3 × NVIDIA L20（48GB，8 核 / 62GB）**，通过 `host1/host2/host3` 的 2000（终端）/2001（文件）/2002（监控）端口统一操作。
> 纪律：本文件只写计划；执行期新增 `decision_log_v4.md`、`method_freeze_v4.md`、`v4_repro.md`；任何阈值/结构改动必须登记并保留旧版本；S2 test / S1 test / test60b / rand200 冻结后只评一次；valid 保留 **control 54.40（submission 1104053）** 作为保底最佳提交。

---

## 0. 一页摘要

前三轮已经把“恢复机制 → 调用门控 → 模型对齐验证”这条主线推进到当前最好成绩：

- **第1轮 CIM v1**：负证据 + 局部重检测在灾难性 ID-switch 上有数量级收益（36cc4055 1.25→16.44；2bc0bba4 +20.39），但全量开启会在健康拥挤视频上误切换（S1 dev −0.78、valid −0.75）。
- **第2轮 TrustGate**：视频级失败检测把 CIM 的负回退基本消除（655 合并 67.318 vs B0 67.261、CIM 67.156），valid 从 CIM 的 53.58 收窄到 54.07，但仍低于强 baseline 54.35。
- **第3轮 VeriMem**：官方特征 IVer 达到 AUROC 0.855，但 valid 上 6 个实际切换净效果 **−0.12**（v3 accept 0.5 = 54.28，同 run control = 54.40）；最优仍是 control 54.40。

**第4轮要回答的问题不再是“怎么再换一个恢复规则”，而是：**

> **当目标真的消失时，记忆该写什么、何时停写、重现时如何重新取得，以及提交后如何修复/回滚？**

主场景改为**长期消失/重现（long disappearance / reappearance）**，理由是：

1. valid 上 **reappear J&F 33.26 vs disappear 66.90**，差距最大，且现有方法没有针对性处理；
2. S2 dev（100 视频 / 218 目标 / 13,481 帧）baseline reappear J&F 仅 **45.9%**，其中 **25/100 视频 <0.1、13 个接近 0**，长尾明显；
3. 官方 RCMS 管线只在消失时做一次“最近帧提升为条件记忆”（`_disappear_detected` + `num_prev_frames_to_promote=4`），**没有重现检测、全局重捕获、提交验证与记忆修复**；
4. 代码中已有可复用的 V-CIM 脚手架（`_vcim_init_state`、`_vcim_recover`、anchor bank、`_verimem_skip_write`、`_clear_non_cond_mem_around_input`），第4轮不需要从零重写。

方法名 **VeriMem-R（Reappearance-aware Verified Memory）**，四个部件：

- **M1 缺席感知状态机与写入冻结**：`STABLE / SUSPECT / ABSENT / REACQUIRE / CONFIRM`，只在确认缺席时停写，避免污染；
- **M2 多尺度锚点重捕获**：首帧 GT + 已验证长期锚点 + 负原型，局部搜索失败后在 `ABSENT` 期做周期性全局搜索；
- **M3 W 帧影子确认与离线回填**：候选不是单帧提交，而是先跟踪 W=3 帧并用 IVer/一致性复核，通过后回填输出；
- **M4 记忆修复与回滚**：提交时清除污染段非条件记忆、注入验证掩码，提交后短窗内失败则回滚到缺席前快照。

**主终点**：S2 dev reappear J&F 相对 B0 至少 **+0.5 point**（目标 +1.0～2.0），整体 S2 dev 不低于 B0；dev60/S1 dev 不出现实质回退。
**红线**：valid 不达 control 54.40 就保留 control；不追着 leaderboard 调阈值；不把 test 用作调参。
**交付重点**：除实验外，本轮必须补齐**定性展示**与**期末报告**两条轨道（课程评分 20 + 30 分），不再像第3轮那样只交机制验证。

---

## 1. 前三轮证据与第4轮判断

### 1.1 三轮结果总表

| 轮次 | 方法 | 关键机制 | dev 结果 | 官方 valid | 结论 |
|---|---|---|---|---|---|
| 第1轮 | CIM v1 | 负原型 + 局部重检测 + 保守门控 | dev60 58.706（B0 +0.276）；S1 dev 50.236（B0 −0.78） | 53.58（1099256） | 灾难恢复有效，全量开启会误切换 |
| 第2轮 | TrustGate | IVer-D + 视频级失败检测 | dev60 58.709；S1 dev 51.011；655 合并 67.318 | 54.07（1102394） | 门控止损有效，valid 仍低于 baseline |
| 第3轮 | VeriMem v3 | 官方特征 IVer + gate + 绝对接受阈值 | dev60 58.719（CIM +0.013） | 54.28（1104039）；control 54.40（1104053） | valid 上 6 个切换净 −0.12，负结果 |

补充数字：

- 655 合并：B0 67.261 / CIM 67.156 / TrustGate 67.318；Gate−B0 = +0.057（95% CI [−0.004,+0.147]），Gate−CIM = +0.162（CI [+0.062,+0.283]）。
- valid 指标拆解：baseline J 52.38 / F_new 56.31 / disappear 66.90 / **reappear 33.26**；control J 52.43 / F 56.36 / disappear 66.52 / reappear 32.93。
- S2 dev baseline：J&F 72.093、reappear 45.9%；S2 test baseline：J&F 70.723、reappear 45.0%。
- IVer v3 官方特征：AUROC 0.8553（default 0.8553、tiny 0.8757、jf<30 0.8142、jf30–50 0.8878）；IVer v2 v1b：总体 0.937、default 0.848、candidate 0.943。
- 官方 gate detector：val AUROC 0.7629（旧 gate 0.7504）、AUPRC 0.3868（旧 0.2756）。
- 口径备注：`split_stats.json` 中 S2 dev 的 `baseline_JF_mean` 为 71.91，72.093 为第1/2轮 eval 报告口径；两者差异来自聚合/版本，最终表格必须注明口径。

### 1.2 三条硬结论

1. **负证据是有效的**：去掉负原型后 CIM 的所有切换被拒，36cc 的增益完全消失。保留 CIM 的竞争图和负原型作为候选生成器。
2. **单帧身份分不足以安全切换**：36cc 默认分 0.711、正确候选 0.716；f415/2461/v0tdsk 的候选分都在 0.14–0.16，无法用单帧阈值区分。必须做轨迹级/多帧验证。
3. **官方 valid 是一个很强的 baseline**：三轮的所有稀疏切换都没有超过 control 54.40；继续在 valid 上“挤”边际收益不再划算。valid 分数只占 10 分，而定性效果 20 分、报告 30 分，第4轮必须把重心放回“机制合理性 + 典型场景定性”。

### 1.3 为什么第4轮选“长期消失/重现”

| 证据 | 含义 |
|---|---|
| valid reappear 33.26，disappear 66.90 | 消失段模型还能维持，重现段是最大短板；提升空间大 |
| S2 dev reappear 45.9%，25/100 视频 <0.1，13 个 ≈0 | 长尾集中，少量视频的大幅改善即可带来可见的整体收益 |
| 现有 RCMS 只做一次 recent-frame promotion | 没有“重现检测 + 重捕获 + 提交验证 + 记忆修复”的闭环 |
| CIM 的局部窗口以“上一帧质心 + 速度”为中心 | 长期消失后速度外推没有意义，必须全局搜索 + 长期锚点 |
| V-CIM 已有 anchor bank、IVer 评分、`_verimem_skip_write` | 第4轮是“补全生命周期”，不是重造轮子；实现风险可控 |
| 文献空白 | 记忆“读取后验证 / 写入后修复 / 未来价值”仍是开放问题；与 OAMVOS、StreamDAM、SAM2Long、SAM2Dual 有明确差异 |

### 1.4 第4轮假设与判定

| 编号 | 假设 | 对应实验 | 判定（在 S2 dev / dev60 / S1 dev 上） |
|---|---|---|---|
| H1 | 只在确认缺席时停写，能减少污染且不伤健康视频 | A4 vs A3 | S2 dev reappear ≥ B0 +0.2；dev60/S1 dev ≥ B0 −0.1 |
| H2 | 长期锚点 + 负原型的全局搜索能在重现时找到目标 | D3、A5 | 重现事件 candidate recall@1 ≥0.5；S2 dev reappear ≥ B0 +0.3 |
| H3 | W 帧影子确认比单帧提交更准 | A6 vs A5 | commit precision ≥0.7；re-loss rate <0.2 |
| H4 | 提交后清除污染记忆能减少二次丢失 | A7 vs A6 | S2 dev reappear 再 +0.2；无单视频 >5pt 新灾难 |
| H5 | 该方法能迁移到官方模型/valid，至少不伤害 | valid15、valid433 | valid 不低于 control 54.40 才替换；否则保留 control，如实报告 |

> 预先登记主终点：**S2 dev reappear J&F**。次要终点：S2 dev 整体、S1 dev、dev60、655 合并、valid433。安全指标：单视频跌幅 >5pt 的数量、changed-frame rate、commit precision、re-loss rate。

---

## 2. 方法：VeriMem-R

### 2.1 总览

```text
每帧 t、每个目标 o：
  1) 默认传播（SAM2/RCMS）→ mask、object score、IoU 头、面积、运动
  2) IVer 评分 → v_t（身份正确概率）；负原型相似度 neg_t
  3) 状态机：
       STABLE     : 正常写 FIFO；高可信帧进 V-Store
       SUSPECT    : 连续 1–2 帧空/低 object score/低 v_t；暂不改写
       ABSENT     : 连续 N 帧确认缺席 → 停写非空记忆；周期性全局重捕获
       REACQUIRE  : 找到候选 → 影子跟踪 W 帧；不写原生记忆
       CONFIRM    : W 帧全部通过 → 提交（回填、注入、修复）；否则丢弃
  4) 提交后 5 帧内 v_t 再次崩溃 → 回滚到缺席前快照，回到 SUSPECT
```

### 2.2 M1：缺席感知状态机与写入冻结

**状态定义**

| 状态 | 进入条件 | 动作 | 退出 |
|---|---|---|---|
| `STABLE` | 默认 mask 非空且 `object_score > 0`，`v_t ≥ τ_lo` | 正常写原生记忆；`v_t ≥ τ_anchor` 且描述子多样 → 加入 V-Store | 连续 1–2 帧异常 → `SUSPECT`；直接确认缺席 → `ABSENT` |
| `SUSPECT` | 空 mask / `object_score ≤ 0` / `v_t` 低于阈值，连续 1–2 帧 | 不改写；继续观察 | 恢复 → `STABLE`；连续 N 帧仍异常 → `ABSENT` |
| `ABSENT` | 连续 N=3–5 帧空/低 object score（目标确认不在场） | **停写非空原生记忆**（空 mask 的 no-object 语义按原生管线保留）；保留首帧记忆与 V-Store；每 5 帧做一次全局重捕获 | 找到候选 → `REACQUIRE`；目标恢复 → `STABLE` |
| `REACQUIRE` | 候选通过初筛（面积/负证据/运动/IVer） | 影子跟踪 W=3 帧，不写原生记忆 | 通过 → `CONFIRM`；失败 → `ABSENT` |
| `CONFIRM` | W 帧 v_cand 均值/最小值/一致性全部达标 | 提交：回填 W 帧输出、注入掩码、清理污染段、写验证记忆与锚点 | 提交后 5 帧验证；失败 → 回滚 |

**关键设计**

- **只在“确认缺席”时停写**，而不是像 v3 的 write gate 那样在“有 mask 但身份分低”时停写。v3 的 write gate 已在 dev60 上判负（58.430）；本轮把写入控制限定在“目标真的不在场”的语义上，避免重蹈覆辙。
- **复用官方 RCMS 的缺席信号**：优先把 `_disappear_detected`（`object_score_logits <= 0`）作为候选缺席信号，但要求连续 N 帧确认；官方分支只在第一次触发时做 recent-frame promotion，本模块在其后接管“停写 + 重捕获 + 修复”。D5 先确认官方参数（`num_prev_frames_to_promote=4`、`low_quality_threshold=0.6`）与触发行为，避免重复实现已有功能。
- **区分“真缺席”与“暂时看不见”**：`SUSPECT` 不改写，`ABSENT` 才停写；连续 N 帧的门限在 dev 上校准。对严重遮挡但仍有部分 mask 的帧，保持默认写入，避免伤 disappear 指标。
- **停写不等于清空记忆**：保留首帧条件记忆与 V-Store；只是不再把可能的幻觉 mask 写入 FIFO。
- **无对象记忆**：如果 SAM2 在缺席时已经输出空 mask / no-object pointer，则沿用其原生语义；本模块只拦截“非空但不可信”的污染写入。

### 2.3 M2：多尺度锚点重捕获

**V-Store**

- **正锚点**：首帧 GT 描述子 + `STABLE` 状态下 `v_t ≥ τ_anchor` 且与现有锚点余弦 <0.95 的帧；最多 16 个；保存面积、帧号、描述子（FPN 1/4/1/8/1/16 的 mask/ring/bbox 池化，1056 维）。
- **负锚点**：首帧网格 hard-negative + 同帧其他实例 + 被拒绝的候选/被判错的默认 mask；最多 16 个；沿用 CIM 的负原型库。
- **与 v3 的区别**：v3 的 anchors 只在 recovery 成功后追加；本轮在 `STABLE` 阶段就主动积累“验证过的正锚点”，并在缺席期用全部锚点做全局搜索。

**候选生成**

1. **局部阶段**（刚消失的 1–2 个检查点）：沿用 CIM 的运动窗口（半径 8），用 `map_pos − λ·map_neg` 取峰；这能覆盖“短时遮挡/刚消失又在附近出现”。
2. **全局阶段**（`ABSENT` 持续）：每 5 帧在整张 1/16 特征图上计算
   `score = max_a cos(f, a) − λ_neg · max_n cos(f, n)`
   取 top-3 峰；对每个峰做 point prompt 解码 3 个 multimask 候选。
3. **小目标增强（可选 A10）**：对面积 <0.5% 的目标，在 1/8 特征图上以峰为中心做局部相关，减少 1/16 特征“不到一个格子”的失真；只在 S1 dev 上验证，不进入主线除非有正收益。

**候选初筛**

- 面积比相对最后可信面积在 [0.5, 2.0]（缺席很久时放宽到 [0.3, 3.0]）；
- 候选与默认 mask 的 IoU <0.8（确保不是同一个物体）；
- 负原型相似度低；
- IVer 候选分 `v_cand` 高于阈值；
- 运动/位置合理性（局部阶段用速度，全局阶段只做软约束）。

### 2.4 M3：W 帧影子确认与离线回填

- 候选不是立刻提交，而是用 point prompt 在后续 W=3 帧上做“影子跟踪”：不写原生记忆、不改主状态，只记录每帧的 `v_cand`、面积、与默认 mask 的 IoU。
- 提交条件（全部满足）：
  - `mean(v_cand) ≥ τ_hi`；
  - `min(v_cand) ≥ τ_lo`；
  - `mean(v_cand) − mean(v_def) ≥ δ`；
  - 面积稳定（相对标准差 <0.5）；
  - 候选与默认不是同一物体（IoU <0.6）。
- 通过后**离线回填** W 帧输出（VOS 本身就是逐视频离线推理，回填不增加额外约束），再把 W 帧的验证掩码写入记忆。
- 最多 2 条影子轨迹、每视频最多 10 次提交；避免在长视频上失控。

### 2.5 M4：记忆修复与回滚

- **提交时**：
  - 用 `add_new_mask` 在提交帧注入候选掩码（或直接设置 cond output）；
  - 调用 `_clear_non_cond_mem_around_input` 清除切换点附近 `W+2` 帧的非条件记忆，去掉污染段；
  - 把验证掩码写入原生记忆；把被替换的默认描述子加入负库；
  - 把候选描述子加入 V-Store（需过 `τ_anchor` 且多样）。
- **回滚**：
  - 在进入 `ABSENT` 前保存记忆快照（最近 K 帧的 maskmem features、object pointer、条件帧索引；显存开销很小）；
  - 提交后 5 帧内若 `v_t` 再次低于 `τ_lo`，恢复快照，撤销提交段写入，回到 `SUSPECT`；
  - 回滚只影响当前目标，不影响其他目标。
- **记忆纯度指标**（离线、train 专用）：
  - 每个时刻非条件记忆条目中“mask 与 GT IoU>0.5”的比例；
  - 污染率、平均记忆年龄、跳过写入率、锚点命中率；
  - 用于验证 H1/H4，不作为在线调参目标。

### 2.6 与已有工作的区别

| 工作 | 设定 | 与 VeriMem-R 的区别 |
|---|---|---|
| CIM v1（本组第1轮） | SAM2，负原型 + 局部单帧重检测 | 本轮升级为缺席状态机 + 全局重捕获 + W 帧提交 + 记忆修复 |
| TrustGate（本组第2轮） | 视频级失败门控 | 本轮是目标级、缺席段级，不再整视频开关 |
| VeriMem v3（本组第3轮） | 模型对齐 IVer + 单帧接受阈值 | 本轮补上 v3 计划中未实现的写入/状态机/影子/修复部分 |
| DAM4SAM | VOT，训练式干扰物感知记忆 | 本轮 training-free、面向 VOS 长视频，重点是缺席生命周期与负证据 |
| OAMVOS | 可靠性状态机 + 延迟 DRM 提升 + 分支恢复 | 本轮在 SAM2/RCMS 上做“缺席停写 + 锚点全局重捕获 + 回滚”，并显式使用负证据 |
| StreamDAM | presence 信号统一控制写入/回读/弃权/重检测 | 本轮不依赖学习式 presence，而用 SAM2 object score + IVer + 负原型组合；面向离线 VOS |
| SAM2Long | 多路径记忆树搜索 | 本轮不做全视频多路径，只在失败段做 2 条影子轨迹，成本可控 |
| SAM2Dual | 短期 + 长期双记忆 + 文本感知 | 本轮不重建双记忆结构，只增加“验证过的长期锚点库 + 写入/修复” |
| Re-Prompting SAM3 | detector + DINOv3 检索 anchor | 本轮不需要外部 detector/DINOv3；用 SAM2 自身特征 + 负原型，轻量可复现 |

---

## 3. 实验协议

### 3.1 数据与划分（冻结，除新增说明外不改）

| 用途 | 集合 | 说明 |
|---|---|---|
| 主 dev（第4轮） | **S2 dev（100 视频 / 218 目标 / 13,481 帧）** | 第2轮曾作为一次性 test；本轮明确改为 dev，用于调参与消融；结论只作为 dev 结果 |
| 安全 dev | dev60（60）、S1 dev（89） | 检查健康/拥挤场景不回退；沿用既有清单 |
| 一次性 test | **S2 test（100）**、S1 test（88）、test60b（56）、rand200（200） | 方法冻结后只评一次；第2轮曾评过 TrustGate，本轮是新方法的一次性 test，报告中披露暴露历史 |
| 官方 valid | valid 433 / 66,526 帧 | 仅首帧 GT；Codabench 提交 |
| 定性 | 36cc4055、2bc0bba4、qhykjzwc、w17yj4f5、4sjypulp、S2 长消失样本、valid15 | 同帧对比 + 记忆状态时间线 |

**防泄漏**：

- 训练/校准只用 train 逐帧 GT；推理目录只允许首帧 GT；valid 不使用任何逐帧 GT。
- pool 628 与 655 评测视频哈希不相交（沿用 `train_pool_manifest.json` 的 `eval_union_sorted_sha256`）。
- S2 dev 作为第4轮 dev 的“暴露历史”写入 `decision_log_v4.md` D002；S2 test 只评一次，任何 test 异常不得回炉调参。
- 所有结果注明 split、聚合口径、模型 tag、dtype、视频数。

### 3.2 模型与推理协议

- **train 定量**：零样本 SAM2.1-Large，FP16，1024，首帧 GT，非重叠约束；禁止官方微调权重用于 train 评测。
- **valid**：官方 Large MSS-LVT16 + RCMS/MQF，FP16，官方颜色映射与提交格式；`fii86rku`（2440 帧）OOM 时用分块推理或官方参考 baseline 补齐并记录。
- **verifier**：零样本 dev/test 用 IVer-D（`cim/results/v2/iver_d/iver.pt`，default AUROC 0.849）；官方 valid 用 IVer v3（`cim/results/v3/iver_official/iver.pt`，AUROC 0.8553）；两者不可混用。
- **确定性**：`torch.use_deterministic_algorithms(True)` + 固定 cuBLAS workspace；跨机对比前先复算 5 视频；同一张表 dtype/分辨率/阈值一致。

### 3.3 基线

| tag | 含义 |
|---|---|
| A0 | B0 零样本 SAM2.1-L / 官方 Large baseline（valid） |
| A1 | CIM v1 gate2 |
| A2 | TrustGate v2 |
| A3 | V-CIM v3 单帧 verified recovery（accept gate） |
| A4–A10 | 本轮消融（见 3.5） |

### 3.4 指标

- 官方：J、F_new、J&F_new、disappear/reappear J&F；视频级与目标级都报。
- 重捕获：attempt 数、commit 数、commit precision、re-loss rate、time-to-reacquire（GT 重现到首个正确 mask 的帧数）、changed-frame rate。
- 记忆：memory purity、pollution rate、平均记忆年龄、跳过写入率、锚点命中率。
- 效率：每帧额外 ms、显存峰值、相对 B0 倍数。
- 统计：配对 bootstrap 10,000 次（视频重采样，seed=42），95% CI；逐视频胜负 + 符号检验；按基线 J&F 分桶（<10 / 10–30 / 30–50 / 50–70 / ≥70）。

### 3.5 消融矩阵

| 编号 | 配置 | 目的 |
|---|---|---|
| A0 | B0 | 基线 |
| A1 | CIM v1 | 第1轮 |
| A2 | TrustGate | 第2轮 |
| A3 | V-CIM v3 | 第3轮 |
| A4 | A3 + 缺席停写（M1） | 写入污染是否关键 |
| A5 | A4 + 全局锚点重捕获（M2） | 长期锚点是否有效 |
| A6 | A5 + W 帧影子确认（M3） | 轨迹级验证是否加分 |
| A7 | A6 + 记忆修复/回滚（M4） | 修复模块贡献 |
| A8 | A7 − 负原型 | 负证据是否仍是必要条件 |
| A9 | A7 − V-Store（只用首帧） | 长期锚点贡献 |
| A10 | A7 + 小目标 1/8 局部峰（可选） | 小目标是否额外受益 |

dev 上只跑 A3–A10；A7 冻结后才进 test；A10 只在 S1 dev 有正收益才保留。

> 运行方式：**A7 默认全量运行，不套 TrustGate 视频级门控**，这样健康视频只受“缺席状态机”影响，便于隔离机制；TrustGate 只作为 A2 对比与降级路线。若 A7 在安全 dev 上出现回退，再考虑用 TrustGate 作为外层保险（记为 A2+A7，不进入主方法）。

### 3.6 统计与判定

- 主终点：S2 dev reappear；次要：S2 dev 整体、S1 dev、dev60、655 合并、valid433。
- 最低成功：S2 dev reappear ≥ B0 +0.5 point、整体 ≥ B0 +0.1；dev60/S1 dev ≥ B0 −0.1；无单视频 >5pt 新灾难。
- 目标：S2 dev reappear +1.0～2.0、整体 +0.3；655 合并 ≥ 67.318。
- 所有“提升/回退”必须给出 CI；不以单例或短视频下结论。

---

## 4. 分阶段实验与 Gate

### 4.1 三机角色

| 机器 | 资源 | 第4轮职责 |
|---|---|---|
| **m1（主控）** | `/tmp/v3`、`/tmp/valid_all`、`/tmp/sam2_rcms_dev`、`/tmp/venv-cim` 已存在；官方模型、628 pool、valid15 | 权威代码；状态机/影子/修复实现；S2 dev 调参；valid 打包与提交；报告汇总 |
| **m2（算力）** | `/tmp/mose_train_pool`、`/tmp/v3`；GPU 空闲 | 诊断实验（oracle、候选 recall、记忆纯度）；S2 test / S1 test / test60b / rand200 推理；bootstrap 与审计 |
| **m3（交付）** | valid15；按第3轮记录约有 24G 空闲（开工时复核） | 定性渲染（三联帧/GIF/时间线/画廊）；valid15 与官方模型运行；独立复算与提交校验 |

**调度原则**：三张 L20 同时有任务；长任务 `nohup` 后台化；每 20 视频/每轮原子写 `/mnt/workspace`；m1 是代码与结果唯一权威源；固定 terminal ID `v4-m1/v4-m2/v4-m3`，断连不杀进程；结果写文件用 2001 读取，不依赖终端回显。

### 4.2 时间表（H = 小时，从 2026-12-13 00:00 起算）

| 时段 | 里程碑 | m1 | m2 | m3 |
|---|---|---|---|---|
| H0–3 | **G0 环境与资产** | 校验 venv/代码/权重/628/655；5 视频 smoke；control zip SHA | 重建/校验 venv、评测脚本、历史指标 | 校验 valid15/homework；Codabench 链路；GPU/磁盘 |
| H3–10 | **G1 诊断与 oracle 上限** | 缺席/重现统计；GT re-init oracle | 候选峰 recall@k；写入污染/记忆纯度 | baseline 重现失败案例录制；官方 valid15 行为观察 |
| H10–20 | **G2 核心实现 + dev** | M1 状态机、M2 全局重捕获、M3 影子、M4 修复 | A4/A5/A6/A7 并行跑；统计/CI；防泄漏审计 | 定性调试工具；5 视频逐帧对比；速度/显存 |
| H20–26 | **G3 冻结与消融** | 冻结 A7；写 method freeze | A8/A9/A10 消融；分桶/胜负表 | 失败案例、状态时间线、gallery 初版 |
| H26–34 | **G4 一次性 test** | S2 test 推理 | S1 test / test60b / rand200；合并 655 | 批量可视化；误切换/长消失案例 |
| H34–42 | **G5 valid 与提交** | valid15 → valid433；打包 | 433/66,526/0 error 校验；zip SHA | 提交 Codabench；控制提交次数；记录 |
| H42–52 | **G6 定性 + 报告** | 方法/实验/消融/失败分析；最终报告整合 | 统计章节、审计记录、数据表 | 展示 deck、gallery、演示脚本 |
| H52–57 | **G7 复现包与冻结** | 代码/权重/结果哈希；复现脚本 | 复现性抽检；README/资产清单 | 提交记录归档；最终检查 |
| H57–60 | 缓冲 | 备用实验/修复 | — | — |

### 4.3 Gate 与降级路线

| Gate | 判据 | 不通过时的动作 |
|---|---|---|
| **G0（H3）** | 三机 GPU 空闲；venv 可用；5 视频 FP16 与历史一致（抖动内）；official smoke 正常；control zip `533bb42d…` 可复算 | 先修环境，不启动实验 |
| **G1（H10）** | Oracle GT re-init 在 S2 dev 整体 ≥ +0.2 或 reappear ≥ +2.0；候选 recall@1 ≥0.4；写入污染可测 | 若 oracle 上限 <+0.2：**转“分析 + 定性”模式**，不再实现新机制；若 recall 低：先做 6h 多尺度/全局搜索，再复判 |
| **G2（H20）** | A7：S2 dev reappear ≥ B0+0.5、整体 ≥ B0+0.1；dev60/S1 dev ≥ B0−0.1；无 >5pt 新灾难；commit precision ≥0.7 | 按序降级：①去 M4 回滚；②去 M3 影子（单帧严格）；③去 M2 全局（只保留停写）；④退回 A4/A3 |
| **G3（H26）** | 目标 reappear +1.0、整体 +0.3；消融方向一致；方法冻结 | 保留“最低成功”版本进 test；不再调参 |
| **G4（H32）** | S2 test reappear ≥ B0+0.5；S2 test 整体 ≥ B0；S1 test ≥ B0−0.1；655 合并 ≥ 67.318 | 判为负结果；不跑 valid 方法包；保留 control；转报告/定性 |
| **G5（H42）** | valid 方法 ≥ control 54.40 才替换；否则保留 control；提交记录/哈希完整 | 保留 control 为最佳；报告如实说明 |
| **G6（H52）** | gallery + deck + 报告初稿齐全；至少 4 个清晰正例 + 2 个失败案例 | 砍掉可选实验，优先补交付 |
| **G7（H57）** | 代码/权重/结果/报告/展示/提交记录齐全；复现抽检通过 | 用缓冲时间修复 |

> 注：655 合并包含 dev 集合（S1 dev、S2 dev、dev60），只作为与 TrustGate 的**同口径对照**和报告数字，不作为唯一 test 判据；一次性 test 的判据以 S2 test / S1 test / test60b / rand200 为准。

---

## 5. 诊断实验（H3–10，先做，决定是否继续）

### D1 重现事件统计

- 在 S2 dev 上按 GT 可见性统计：每个视频的 disappear/reappear 事件数、缺席长度分布、重现时目标面积分布、重现前最后可信帧。
- 输出：`/mnt/workspace/cv_group/cim/results/v4/diag/s2dev_events.json`；用于确定 `N_absent`、`global_stride`、`max_recoveries`。

### D2 Oracle GT re-init 上限（最关键）

- 在 S2 dev 上，在每个 GT 重现帧用 `add_new_mask` 注入 GT 掩码、清除非条件记忆，然后继续传播；评测整体与 reappear J&F。
- 目的：回答“如果重现时能完美重捕获，能涨多少”。这是本轮的 go/no-go 依据。
- 判据：整体 ≥ +0.2 或 reappear ≥ +2.0 才继续主方法；否则转“分析 + 定性”。

### D3 候选峰 recall@k

- 在重现帧上，用 V-Store 正锚点 − 负原型的相关图取 top-k 峰，检查峰是否落在 GT 目标上（point prompt 解码后与 GT IoU>0.5 视为命中）。
- 输出：recall@1/@3、按面积桶（<0.5%、0.5–2%、>2%）和缺席长度分桶。
- 判据：recall@1 ≥0.4 才值得做全局重捕获；否则先改候选生成（1/8 局部峰/多锚点）。

### D4 写入污染与记忆纯度

- 在 S2 dev 上统计：缺席期间默认 mask 非空的比例、这些 mask 与 GT 的 IoU、被写入 FIFO 的污染条目比例；对比“停写”与“不停写”。
- 输出：memory purity / pollution rate / 跳过写入率；用于 H1 和报告图。

### D5 官方模型 valid15 行为观察

- 用官方 Large + RCMS 在 valid15 上记录：空输出段、object score、`_disappear_detected` 触发、promotion 帧、重现后前 5 帧的 mask 变化；无 GT，只做行为观察和可视化。
- 目的：确认官方管线的缺席处理现状，避免“重复实现 RCMS 已有功能”。

> G1 决策：D2 通过且 D3 recall≥0.4 → 进入 G2；D2 通过但 D3 低 → 先做 6h 候选生成改进；D2 不通过 → 停止新机制，转“分析 + 定性 + 报告”，用已有 CIM/TrustGate/control 做展示。

---

## 6. valid 与提交策略

- **保底**：control 54.40（1104053）保持 Force_Best；baseline 54.35（1102402）作为第二保险。
- **顺序**：valid15（15 视频，无 GT）→ 目视/像素 diff/状态时间线检查 → 若 G4 通过且 valid15 变化合理，再跑 valid433 → 提交方法包；若 G4 未过，不跑方法包，只保留 control。
- **提交次数**：本轮最多 3 次（方法 1 次、可能的保守变体 1 次、控制/补包 1 次）；每次记录 submission id、五项分数、zip SHA256。
- **判定**：方法 ≥54.40 才替换最佳；否则保留 control，报告中把 valid 作为“未超过强 baseline 的负结果/迁移分析”，不作为主卖点。
- **`fii86rku`**：2440 帧 OOM；优先分块推理，失败则用官方参考 baseline 补齐，并在报告中记录。

---

## 7. 定性展示与期末报告轨道（与实验并行，从 H0 启动）

### 7.1 展示素材（至少 8 个案例）

| 类型 | 案例 | 展示点 |
|---|---|---|
| 灾难恢复 | 36cc4055、2bc0bba4 | B0 空/丢失 → CIM/TrustGate/VeriMem-R 恢复；记忆时间线 |
| 长期消失重现 | S2 dev/test 中 reappear 最低的 2–3 个视频 | B0 重现后仍错/空 → 本方法重捕获；anchor/negative 热图 |
| 误切换抑制 | qhykjzwc、w17yj4f5 | CIM 会伤 → TrustGate/本方法拒绝；门控分数曲线 |
| 小目标/拥挤失败 | 4sjypulp、8jsm23a7 | 诚实失败案例；解释 1/16 特征与高分辨率限制 |
| 官方 valid15 | 4vznweiu 等 | 官方模型上的边界级差异与保守性 |

每个案例包含：GT | B0 | 本方法 三联帧、左右对比 GIF、逐帧 IoU/J&F 曲线、记忆状态/锚点时间线；至少 4 个正例、2 个失败案例。

### 7.2 展示 deck（15–20 分钟）

1. 任务与 MOSEv2 难点（1 页）；
2. 三轮故事：CIM → TrustGate → VeriMem v3（3 页，含负结果）；
3. 第4轮方法：缺席状态机 + 锚点重捕获 + 影子提交 + 记忆修复（4 页）；
4. 定量：S2 dev/test、S1、655、valid（3 页，含 CI 与分桶）；
5. 定性：4–6 个案例 + GIF（4 页）；
6. 失败分析与局限（2 页）；
7. 设备、数据、分工、复现（1 页）。

### 7.3 期末报告章节

1. 引言与任务定义；
2. 相关工作和 SAM2 记忆缺陷（复用 `memory_mechanism.md` 的 D1–D15）；
3. 三轮方法演进：CIM、TrustGate、VeriMem v3、VeriMem-R；
4. 实验设置：数据、模型、指标、设备（3×L20 48GB、MOSEv2 train 3664 视频、valid 433）；
5. 定量结果：dev/test/655/valid、消融、CI、分桶；
6. 定性结果：典型场景对比、记忆时间线、失败案例；
7. 失败分析与局限；
8. 复现与资产；
9. 成员分工与时间线；
10. 结论与展望。

### 7.4 评分对齐

| 评分项 | 分值 | 本轮交付 |
|---|---|---|
| 模型正确实现 | 20 | 关闭开关逐位回退 B0/CIM/TrustGate；官方 valid 管线复用；所有模块可消融 |
| 算法创新性&合理性 | 20 | “缺席停写 + 负证据锚点重捕获 + W 帧提交 + 记忆修复”补齐 read-after-write 空白；与 DAM4SAM/OAMVOS/StreamDAM/SAM2Long 明确区分 |
| 典型场景定性 | 20 | 灾难恢复 + 长消失重现 + 误切换抑制 + 失败案例；与 B0 同帧对比 |
| MOSEv2 valid | 10 | control 54.40 保底；方法只在 G4 通过后提交 |
| 期末报告 | 30 | 四轮完整故事、消融、失败分析、设备、数据、分工、复现 |

---

## 8. 风险与预案

| 风险 | 概率/影响 | 预案 |
|---|---|---|
| Oracle 上限不足（重现时完美重捕获也涨不动） | 中/高 | G1 立即转“分析 + 定性”；不把时间耗在无效机制上 |
| 官方 RCMS 已覆盖缺席处理，方法无增量 | 中/高 | D5 先观察；只在官方模型上做“停写 + 修复”的最小改动；valid 不达 control 就保留 |
| 停写伤 disappear 指标 | 中 | 只在 `ABSENT` 停写；`SUSPECT` 不停；A4 单独消融；dev 上分桶检查 |
| 全局搜索误检/慢 | 中 | 只在缺席期每 5 帧搜索；top-3 + 面积/负证据/IVer 初筛；最多 10 次提交 |
| 影子跟踪漂移/成本高 | 中 | W=3、最多 2 条轨迹；候选一致性门控；超限回退单帧严格版 |
| 记忆快照/回滚引入新错误 | 中 | 只保存最近 K 帧；提交后 5 帧验证；失败恢复快照；A7 vs A6 消融 |
| 60h 超时 | 中 | 砍 A10、可选小目标分支、全局搜索；保底“停写 + 局部重捕获 + 定性 + 报告” |
| test 暴露历史影响严谨性 | 低/中 | 在报告中披露 S2 dev/S2 test 的使用历史；S2 test 只评一次；不按 test 调参 |
| Codabench 上传慢/超时 | 中 | 本地 curl PUT；提前打包；保留 zip SHA；Force_Best |

---

## 9. 交付物清单

1. **代码**：`cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py` 新增/完善 `_verimem_*` 状态机、影子、修复、回滚；`run_batch.py` 新增 `--verimem_*` 开关；关闭开关逐位回退。
2. **权重**：复用 IVer-D、IVer v3、gate_final；不新增 >20MB 权重；SHA256。
3. **诊断**：D1–D5 的 JSON/CSV/图；oracle 上限、候选 recall、记忆纯度。
4. **结果**：S2 dev/test、S1 dev/test、dev60、test60b、rand200 的逐视频 CSV/JSON；655 合并；bootstrap CI；消融；切换级/重捕获指标。
5. **valid**：valid15 输出；valid433 方法/控制包；Codabench 提交记录（id/分数/SHA256）。
6. **定性**：`gallery.html` + 8–10 个案例三联帧/GIF/记忆时间线/失败案例。
7. **报告**：期末报告（四轮整合）、课堂 deck、讲稿。
8. **复现**：`v4_repro.md`、代码/权重/结果哈希、资产清单、防泄漏审计记录。
9. **管理**：`decision_log_v4.md`、`method_freeze_v4.md`、提交日志更新。

---

## 10. 不做的事 / 非目标

- 不再在 valid 上做大规模阈值搜索；valid 只作为加分项和迁移检验。
- 不做 SAM2 全量微调、RL 记忆控制器、多路径记忆树。
- 不重复 crop / LoRA / 双记忆 / 多记忆槽等已证明收益有限或失败的路线。
- 不把 SAM3 作为主方法依赖（当前机器无 SAM3 权重；只保留 2h 可用性检查，不进入主线）。
- 不做物体形变的 LVLM/几何大模型方案（60h 内成本/幻觉风险高）。
- 不以单例、短视频或 test 分数做方法选择。

---

## 附录 A：开工前 3 小时 checklist

1. 三机 `curl -s https://hostN:2002/api/v1/performance/gpu` 确认 GPU 空闲；`df -h /tmp` 记录余量。
2. m1：确认 `/tmp/v3`、`/tmp/valid_all`、`/tmp/sam2_rcms_dev`、`/tmp/venv-cim` 仍在；若重启丢失，按 `v2_repro.md` 重建。
3. 同步本地仓库到 m1；确认 `run_gated_v3.sh`、`iver_official/iver.pt`、`gate_final/detector.json`、`iver_cache_official`、`iver_neg_official_m1` 可用。
4. 5 视频 smoke（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`）：FP16 与历史一致；官方模型与参考 zip 抽视频逐 mask 对齐。
5. 校验 control zip `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`；baseline 54.35 作为第二保险。
6. 冻结 S2 dev/test、S1 dev/test、test60b、rand200 清单哈希；写 D001–D003（环境、S2 dev 暴露声明、缺席定义）。
7. 检查 `_disappear_detected` / `num_prev_frames_to_promote` / `low_quality_threshold` 在官方配置中的实际取值；记录 D004。

## 附录 B：代码触点与命令草案

| 文件 | 改动 |
|---|---|
| `cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py` | 新增 `_verimem_init_state`、`_verimem_state_step`、`_verimem_global_recover`、`_verimem_shadow`、`_verimem_commit`、`_verimem_rollback`；复用 `_vcim_*`、`_verimem_skip_write`、`_clear_non_cond_mem_around_input` |
| `cim/core/sam2_rcms_cim/sam2/modeling/sam2_base.py` | 仅在必要时过滤未信任记忆；默认关闭 |
| `cim/core/run_batch.py` | 新增 `--verimem_state`、`--verimem_absent_n`、`--verimem_global_stride`、`--verimem_shadow_w`、`--verimem_repair`、`--verimem_rollback`、`--verimem_anchor_max` |
| `cim/core/iver/` | `run_verimem.sh`；`oracle_reinit.py`；`candidate_recall.py`；`memory_purity.py` |
| `cim/eval/` | `metrics.py` 增加 re-acquisition / memory purity 字段；`run_eval.py` 复用 |
| `cim/data/splits/` | 复用 S1/S2/dev60/test60b/rand200；不新增泄漏清单 |
| `cim/results/v4/` | 所有结果按 tag 落盘；不覆盖 v1/v2/v3 |

命令草案（从 `cim/core` 运行）：

```bash
# 诊断：GT re-init oracle（S2 dev）
python iver/oracle_reinit.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --data-root /tmp/mose_train_pool --videos ../data/splits/s2_dev.json \
  --out /mnt/workspace/cv_group/cim/results/v4/diag/oracle_s2dev --dtype fp16

# 诊断：候选 recall（S2 dev）
python iver/candidate_recall.py --cfg ... --ckpt ... --videos ../data/splits/s2_dev.json \
  --iver ../results/v2/iver_d/iver.pt --neg-dir ../data/iver_neg \
  --out ../results/v4/diag/recall_s2dev.json

# 第4轮推理（train 集合；A7 全量运行，不套 TrustGate；detector 参数仅用于 A2 对比）
bash iver/run_verimem.sh s2dev <cfg> <L-ckpt> /tmp/mose_train_pool ../data/splits/s2_dev.json \
  /tmp/v4/s2dev ../results/v2/iver_d/iver.pt \
  --verimem_state 1 --verimem_absent_n 3 --verimem_global_stride 5 --verimem_shadow_w 3

# 评测（复用）
python ../eval/run_eval.py --tag v4_s2dev --pred-root /tmp/v4/s2dev \
  --ann-root /tmp/mose_train_pool/Annotations --videos ../data/splits/s2_dev.json \
  --data-root /tmp/mose_train_pool --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
  --out ../results/v4/eval_s2dev --workers 5

# valid433（官方模型；仅在 G4 通过后）
bash iver/run_verimem.sh valid432 <official-cfg> <official-ckpt> /tmp/valid_all \
  /tmp/v3/valid432.json /tmp/v4/valid432 ../results/v3/iver_official/iver.pt \
  --verimem_state 1 --verimem_absent_n 3 --verimem_global_stride 5 --verimem_shadow_w 3
```

## 附录 C：资产清单与哈希

| 资产 | 路径 | 状态 |
|---|---|---|
| 官方微调 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | 已存在 |
| 零样本 L / S | `/mnt/workspace/models/sam2/sam2.1_hiera_{large,small}.pt` | 已存在 |
| 628 pool 缓存 | `cim/data/iver_cache`、`iver_cache_official`、`iver_neg`、`iver_neg_official_m1` | m1 已存在 |
| IVer-D | `cim/results/v2/iver_d/iver.pt` | SHA `cb1b318d…` |
| IVer v3 | `cim/results/v3/iver_official/iver.pt` | m1 已存在；AUROC 0.8553 |
| TrustGate 检测器 | `cim/results/v2/gate_final/detector.json` | SHA `a0deeeeb…` |
| control 包 | `cim/results/v3/valid433_control.zip` | SHA `533bb42d…`，54.40 |
| baseline 包 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` | 54.35 |
| S2 dev/test 清单 | `cim/data/splits/s2_{dev,test}.json` | 冻结 |
| valid15 | `lan/valid15/`、`/mnt/workspace/12_3_class/homework.zip` | 已存在 |

## 附录 D：决策日志模板（执行期追加）

| 编号 | 日期 | 决策 | 证据 | 影响 | SHA256 |
|---|---|---|---|---|---|
| D001 | 2026-12-13 | 环境/资产复检通过 | GPU、venv、5 视频 smoke | 启动实验 | — |
| D002 | 2026-12-13 | S2 dev 作为第4轮 dev；S2 test 为一次性 test | 第2轮暴露历史；本轮不再调 test | 影响全部结论口径 | 清单哈希 |
| D003 | 2026-12-13 | 缺席定义 N=3–5、停写策略 | D1/D4 诊断 | M1 | — |
| D004 | 2026-12-13 | 官方 RCMS promotion 参数确认 | D5 | M1 不重复实现 | — |
| D005 | 2026-12-14 | V-Store 规则/阈值 | D3 + verifier-val | M2 | — |
| D006 | 2026-12-14 | W 帧影子提交规则 | A5/A6 | M3 | — |
| D007 | 2026-12-15 | 方法冻结 A7 | G3 | 进 test | — |
| D008 | 2026-12-15 | test 一次性结果 | G4 | 决定是否 valid | — |
| D009 | 2026-12-16 | valid 提交/保留 control | G5 | 最终分数 | zip SHA |
