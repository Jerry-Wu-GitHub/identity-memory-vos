# 第3轮研究计划：VeriMem —— 面向遮挡与长期消失的可验证记忆写入

> 输入：第1轮报告 `cim_memory_recovery_report.md`（CIM v1）、第2轮报告 `trustgate_cim_v2_report.md`（TrustGate）、`v-cim_plan.md`、`decision_log_v2.md`、`method_freeze_v2.md`。
> 预算：**60 小时，3 × NVIDIA L20（显存实测 48GB，8 核 / 62GB 内存）**，单人通过三机的 2000/2001/2002 端口统一操作。
> 纪律：本文件只写计划；实验期间新增 `decision_log_v3.md`、`method_freeze_v3.md`，任何阈值/结构改动必须登记并保留旧版本；test 集合冻结后只评一次；valid 保留 baseline 54.35 作为保底最佳提交。

---

## 0. 一页摘要

前两轮已经把问题从“有没有恢复机制”推进到“何时调用恢复”：

- **第1轮 CIM v1**：负证据 + 局部重检测能在灾难性 ID-switch 上产生数量级收益（36cc4055 1.25→16.44；2bc0bba4 +20.39），但默认开启会在健康拥挤视频上误切换（S1 dev −0.78、valid −0.75、655 合并 −0.10）。
- **第2轮 TrustGate**：IVer 身份校验 + 视频级失败检测器，把 CIM 的负回退基本消除（655 合并 67.318 vs B0 67.261、CIM 67.156），valid 把 CIM 的 −0.75 收窄到 −0.28，但仍未超过强 baseline 54.35；根因被定位为**零样本特征到官方微调模型的特征漂移**、**单帧身份不可分**、**视频级门控过粗**，以及**原生记忆写入仍会污染**。

第3轮的主问题因此改为：

> **不是“再换一个恢复规则”，而是让记忆在写入前就可验证、在轨迹级上可确认、在长时消失后可重新取得。**

方法名 **VeriMem（Verified Memory）**，由四个部件组成：

1. **Verifier v3**：模型对齐（零样本 + 官方微调特征分别采集/联合训练）+ RGB crop ReID 分支，解决极小目标与跨模型漂移；
2. **时序失败检测与信任状态机**：逐帧失败概率 + 短时序模型，状态为 `STABLE / SUSPECT / RECOVERING / LOST`，把“视频级开关”升级为“失败段定位”；
3. **影子轨迹恢复（shadow-track recovery）**：候选不是单帧切换，而是先以无记忆点提示跟踪 W 帧，用 Verifier 与默认轨迹逐帧比较，确认后才提交；失败可回滚；
4. **可验证写入与记忆修复**：只写可信帧；疑似帧进入待定缓冲；提交后清除污染段记忆并注入验证过的正锚点；长时消失时用 **V-Store**（验证过的正/负锚点库）做全局重捕获。

预期交付与红线：

- **主目标**：S2 reappear J&F 相对 B0 提升 ≥ +0.3～0.5；S1 crowded 不回退（≥ −0.1）；655 合并 ≥ TrustGate 67.318；valid 433 ≥ 54.35。
- **保底目标**：若主目标未达，保留 baseline 为最佳 valid，交付“模型对齐 + 失败段定位 + 安全写入”的负结果/机制分析 + 完整定性对比；valid 至少不低于 TrustGate 54.07。
- **非目标**：不做 SAM2 全量微调、不做 RL、不重复 crop/LoRA/双记忆/多记忆槽等已证明收益有限或失败的路线；SAM3 只做低成本可用性 pilot，不进入主方法依赖。

---

## 1. 前两轮证据与第3轮假设

### 1.1 已确立的事实（全部来自前两轮报告）

| 事实 | 关键证据 | 对第3轮的含义 |
|---|---|---|
| 负证据有效 | 去掉负原型后所有切换被拒，36cc 增益消失 | 保留 CIM 竞争图作为候选生成器与负证据来源 |
| 单帧身份不可分 | 36cc 默认 0.711 / 正确候选 0.716；f415 等候选分 0.14–0.16 | 不能再用逐帧硬门控；必须做轨迹级证据累积 |
| 视频级门控能止损 | 655 合并 Gate 67.318 vs CIM 67.156；S1 test 恢复到 B0 | 第3轮保留“只在失败处动手”的原则，但改为失败段级 |
| 收益重尾 | CIM 在基线 J&F<10% 桶 +0.47；[50,70) 桶 −0.46 | 优先服务灾难样本；健康视频必须零改动或近零改动 |
| 小目标瓶颈在特征分辨率 | rand200 26 次切换 9 对/12 错/5 中性；错误集中在面积 0.02%–0.05% | Verifier 必须引入 1/4/1/8 高层特征 + RGB crop，而非只靠 1/16 |
| 官方模型迁移失败 | valid 433 baseline 54.35 / TrustGate 54.07 / CIM 53.58；valid reappear 仅 33.26 | 需要模型对齐的 Verifier 与无标签分位校准 |
| 写入污染未处理 | 前两轮只改读出/恢复，未改 `_encode_memory_in_output` 的贪心写入 | 第3轮把“写什么、何时写、是否回滚”作为核心机制 |
| 长时消失是薄弱点 | valid disappear 66.90 但 reappear 33.26；S2 近中性 | V-Store + 全局重捕获是本轮最可能产生增量之处 |

### 1.2 第3轮假设与判定

| 编号 | 假设 | 对应实验 | 主要指标 |
|---|---|---|---|
| H1 | 零样本→官方微调模型的特征漂移是 valid 门控失准的主因 | 模型对齐 Verifier（零样本/官方联合训练 + 分位校准） | valid flagged 数、valid J&F、verifier AUROC |
| H2 | 单帧身份分不足以安全切换，W 帧影子轨迹能提高切换精度 | shadow-track recovery vs 单帧提交 | 切换 precision/recall、recovery re-loss rate |
| H3 | 原生记忆被“自信但错误”的帧污染，是遮挡/重现失败的主要原因 | 写入门控 + 提交后清除污染段 + 记忆纯度指标 | S2 reappear J&F、memory purity、pollution rate |
| H4 | 视频级门控过粗，失败段级修复能保留健康段 | 时序失败检测 + 段级修复 vs TrustGate | S1/S2 Δ、changed-frame rate |
| H5 | 验证过的长期锚点能支持长时间消失后的重捕获 | V-Store 正/负锚点 + LOST 全局搜索 | reappear J&F、time-to-reacquire |

---

## 2. 研究定位与评分对齐

| 评分项 | 第3轮交付 |
|---|---|
| 模型正确实现（20） | VeriMem 关闭时逐位回退到 B0 / CIM v1 / TrustGate；official valid 管线复用；所有开关可消融 |
| 算法设计创新性&合理性（20） | “写入前验证 + 轨迹级提交 + 记忆修复”补齐 read-after-write 空白；与 DAM4SAM/OAMVOS/StreamDAM/SAM2Long 明确区分 |
| 典型场景定性（20） | 灾难恢复（36cc/2bc0）+ 误切换抑制（qhy/w17）+ 长时消失重捕获 + 记忆库时间线；与 B0/CIM/TrustGate 同帧对比 |
| MOSEv2 valid（10） | baseline 54.35 保底；VeriMem 全 433 提交，目标 ≥54.35；不达则保留 baseline |
| 期末报告（30） | 三轮完整故事：负结果 → 根因 → 门控 → 写入验证 → 消融/失败分析 → 设备与分工 |

**定位一句话**：第1轮学“目标不是什么”，第2轮学“何时相信读出”，第3轮学“什么才配写进记忆”。

---

## 3. 方法：VeriMem

### 3.1 总览

```
每帧 t、每个目标 o：
  1) 默认传播（SAM2/RCMS）→ mask m_t、object score、IoU 头、面积、运动
  2) Verifier v3 → v_t（身份正确概率）、p_absent（目标不在场概率）
  3) 时序失败检测 → f_t（默认轨迹失败概率）
  4) 信任状态机：
       STABLE     : v_t 高、f_t 低 → 正常写原生记忆；高分帧进 V-Store
       SUSPECT    : f_t 连续高 / 默认空 → 停写原生记忆；启动候选搜索
       RECOVERING : 影子轨迹跟踪 W 帧；逐帧 Verifier + 一致性比较
       LOST       : 长时间空/低 object score → 停写；等重现线索或周期性全局搜索
  5) 提交：候选轨迹在 W 帧上显著优于默认 → 回填缓冲输出、注入 mask prompt、
           清除污染段记忆、写入验证记忆与锚点；否则丢弃并保持默认
  6) 回滚：提交后短窗内 v_t 再次崩溃 → 撤销该段记忆、恢复最后可信锚点、回到 SUSPECT
```

### 3.2 Verifier v3：模型对齐 + RGB ReID

**输入描述子**

- 保留第2轮 1056 维：FPN 1/4(32)、1/8(64)、1/16(256) 的 mask/ring/bbox 均值，逐块 L2；
- 新增 **RGB crop 分支**：以 mask 外接框 1.5–2× 上下文裁剪，letterbox 到 128×128，过冻结的 DINOv2-small 或 ImageNet ResNet-18，取 384 维全局特征，L2 后与首帧锚点/已验证锚点做余弦；再用一个 128 维投影头做对比学习；
- 几何 10 维（log 面积、面积比、bbox、质心、object score、IoU 头）+ 负原型 3 维，沿用第2轮定义；
- 模型条件：对零样本 SAM2.1-L 与官方 MSS-LVT16 分别采集描述子；训练时加入 2 维 model-id one-hot，或训练两个头后在 verifier-val 上选择；推理时按当前模型选择对应头。

**训练数据**

- 复用第2轮 628 视频训练池与 655 视频排除清单；不改划分；
- 样本类型：默认 mask、GT mask、同帧其他 GT 实例、默认 mask 平移负样本、CIM 重检测候选；
- 新增：官方模型的同构采集缓存（`iver_cache_official_*`）与 RGB crop 缓存；RGB 正样本为同目标不同帧，负样本为其他实例/背景/平移；
- 标签：与目标 GT 的 IoU；`p_correct` 用 IoU≥0.5 为主标签，IoU∈(0.1,0.5) 作为软标签或忽略；小目标（面积<0.5%）过采样 2×，默认失败样本过采样 2×，候选正例过采样 3×；
- 划分：沿用视频级 70/30（verifier-train 439 / verifier-val 189），早停与温度标定只看 val；
- 迁移校准：对官方模型，在 valid 433 上只使用**无标签分数分位数**做 quantile matching，保持触发率/写入率与零样本 pool 同量级；不使用任何逐帧 GT。

**输出与阈值**

- `v_t = P(identity correct)`；`p_absent = P(target absent)`（可用 object score + 空 mask + 负证据训练一个辅助头）；
- 在 verifier-val 上校准：`τ_lo`（进入 SUSPECT 的假触发率 ≤5%）、`τ_hi`/`δ`（候选接受精度 ≥0.9）、`τ_w`（误跳过写入率 ≤5%）、`τ_anchor`（锚点入库精度 ≥0.95）。

### 3.3 时序失败检测与信任状态机

**逐帧特征**

`v_t`、`p_absent`、面积、面积比、object score、IoU 头、负原型最大相似度、mask 质心运动残差、连续空帧长度、候选峰值差。

**检测器**

- 轻量因果 1D-CNN 或 GRU（窗口 9 帧，2 层，<100k 参数），输出 `f_t = P(默认 mask 与 GT IoU < 0.3)`；
- 训练标签来自 pool 的逐帧 GT IoU；视频级划分；类别平衡；在 verifier-val 上校准阈值；
- 后处理：`f_t > τ_f` 连续 L=3 帧才进入 SUSPECT；连续 M=3 帧低于阈值才回 STABLE；失败段长度 <3 帧不修复，避免抖动。

**状态机**

| 状态 | 进入条件 | 动作 |
|---|---|---|
| `STABLE` | `v_t ≥ τ_lo` 且 `f_t < τ_f` | 正常写原生记忆；`v_t ≥ τ_anchor` 且描述子多样 → 入 V-Store |
| `SUSPECT` | `f_t` 连续 L 帧高，或默认空且 object score 足够 | 停写原生记忆；局部候选搜索；启动影子轨迹 |
| `RECOVERING` | 找到 ≥1 个通过初筛的候选 | 影子轨迹跟踪 W 帧；不写原生记忆；候选记忆进待定区 |
| `LOST` | 空/低 object score 连续 N 帧 | 停写；保留 V-Store；周期性全局搜索，等待重现 |

每个目标每视频最多 `max_recoveries=10` 次提交，最多 3 条影子轨迹，W=3～5，避免失控。

### 3.4 影子轨迹恢复（核心）

**候选生成**

- 局部：沿用 CIM 的 `map_pos − λ·map_neg` 相关图，在运动预测窗口（半径 8，必要时 16）内取 top-K 峰；
- 全局：`LOST` 或重现期，用 V-Store 中所有正锚点的最大响应减负锚点响应，全图取峰；这对应“长时间消失后重新出现”；
- 每个峰转成 1024 坐标的 point prompt，解码 3 个 multimask 候选；用面积比、运动距离、负相似度、Verifier 初筛；保留最多 2 条影子轨迹。

**W 帧验证（不是单帧）**

- 影子轨迹用点提示逐帧跟踪（不写记忆，不改变主状态）；更新位置用相关峰或运动预测；
- 每帧计算 `v_cand`、候选 mask 面积稳定性、候选与默认 mask 的 IoU（确保不是同一物体）；
- 比较窗口内的 `mean(v_cand)` 与 `mean(v_def)`：
  - 提交条件：`mean(v_cand) − mean(v_def) ≥ δ_track`、`min(v_cand) ≥ τ_hi`、`neg_sim` 低、面积比在 [0.5, 2]、候选/默认 IoU <0.6；
  - 否则丢弃，主轨迹保持默认。
- **离线回填**：提交时把 W 帧的输出替换为候选 mask；在线版可延迟 W 帧输出。VOS 本来就是离线逐视频推理，回填不增加额外约束。

**提交与记忆修复**

- 提交时用 `add_new_mask` 把候选 mask 注入当前帧，清空切换点附近 `W+2` 帧的非条件记忆（复用 `_clear_non_cond_mem_around_input`），写入候选记忆；
- 把候选描述子加入 V-Store 正锚点（需过 `τ_anchor` 且与现有锚点余弦 <0.95，保持多样性）；
- 把被替换的默认描述子加入负库（延迟负证据巩固）；
- 提交后 5 帧内若 `v_t` 再次低于 `τ_lo`，触发回滚：撤销提交段写入的记忆，恢复最后可信锚点，重新进入 SUSPECT。

### 3.5 可验证写入与记忆修复

**写入规则**

- `STABLE` 且 `v_t ≥ τ_w`：正常写原生 FIFO 记忆；
- `STABLE` 但 `p_absent` 高且 object score 低：写原生 no-object 记忆（保留 SAM2 的“目标不在场”语义，不能一律跳过）；
- `SUSPECT / RECOVERING`：**不写原生记忆**；候选记忆进 `pending` 缓冲，只有提交后才转正；
- `LOST`：不写；保留首帧记忆与 V-Store。

**记忆纯度指标**

在 train 上可离线计算：每个时刻原生记忆库中“mask 与 GT IoU>0.5”的条目比例（memory purity）、被污染条目比例（pollution rate）、记忆平均年龄。用于验证 H3，并作为写入门控的早停/阈值选择依据。

**V-Store**

- 正锚点：首帧 GT + 提交/验证过的高分帧，最多 16 个；带面积、帧号、RGB embedding；
- 负锚点：首帧网格 hard-negative + 同帧其他实例 + 被拒绝候选，最多 16 个；
- 用途：长时间消失后的全局重捕获、候选初筛、写入可靠性判断；
- 与第1轮 anchors 的区别：第1轮 anchors 仅 1/16 EMA 且未与验证绑定，本版是多级 + RGB + 只在验证后入库。

### 3.6 长时消失与重现

- `LOST` 判定：空 mask 或 object score < 阈值连续 N 帧；
- 在 `LOST` 期间每 5 帧做一次全局峰搜索（V-Store 正锚点 − 负锚点），找到候选后进入 `RECOVERING`；
- 重现候选必须通过 W 帧影子验证才提交；
- 提交后把重现帧加入 V-Store，并重置运动状态，避免用消失前的速度外推。

### 3.7 与已有工作的区别

| 工作 | 设定 | 与 VeriMem 的区别 |
|---|---|---|
| CIM v1（本轮前作） | SAM2，负原型 + 局部单帧重检测 | 本轮把恢复升级为 W 帧轨迹验证，并加入写入控制 |
| TrustGate v2（本轮前作） | 视频级失败门控 | 本轮改为失败段级 + 状态机，不再整视频开关 |
| DAM4SAM | VOT，训练式干扰物感知记忆 | 本轮训练-free 插件、面向 VOS 长视频，重点是写入验证与回滚 |
| OAMVOS / StreamDAM | 存在性状态机 / 延迟记忆提升 | 本轮在 SAM2/RCMS 上把“身份验证 + 轨迹级提交 + 记忆修复”统一到一个轻量框架 |
| SAM2Long | 多路径记忆树搜索 | 本轮不做全视频多路径，只在失败段做 2 条影子轨迹，成本可控 |
| SAM2Dual / XMem | 双记忆/分层长期记忆 | 本轮不重建记忆结构，只增加验证过的长期锚点库与写入门控 |

### 3.8 Plan B：可信基线选择（valid 保底/加分）

如果 VeriMem 在 dev 上没有正增量，启动一个低成本并行实验：

- 用官方模型跑 3 个 baseline 变体（`memory_temporal_stride_for_eval` / `num_maskmem` / RCMS `low_quality_threshold` 各改一档）；
- 用 VeriMem 的视频级统计（`v_t` 分位数、空率、负证据、时序稳定性）给每个视频选一个变体，不使用 GT；
- 先在 dev60 + S1 dev 上验证“选择是否优于最佳单变体”；若 ≥ +0.2，再用于 valid 433；
- 这是无训练、无泄漏的测试时模型选择，作为 valid 的 Plan B，不替代主方法叙事。

---

## 4. 实验协议

### 4.1 数据与划分（沿用并冻结）

| 用途 | 集合 | 说明 |
|---|---|---|
| Verifier 训练 | 628 视频 pool（train 70%） | 排除 655 评测视频；零样本 + 官方特征 + RGB |
| Verifier 校准/早停 | pool 30% | 只用于模型选择与阈值 |
| 方法调参 | dev60 + S1 dev（149） | 只看 dev；≤10 组配置 |
| 一次性测试 | S1 test 88、S2 dev/test 100/100、test60b 56、rand200 200 | 冻结后只评一次 |
| 官方 valid | valid 433 / 66,526 帧 | 仅首帧 GT；Codabench 提交 |
| 课堂展示 | 36cc4055、2bc0bba4、qhykjzwc、w17yj4f5、4sjypulp、S2 长消失样本 | 同帧对比 + 记忆库时间线 |

### 4.2 模型与运行协议

- train 定量：零样本 SAM2.1-L，FP16，1024，首帧 GT，非重叠约束；禁止官方微调权重用于 train 评测；
- valid：官方 Large MSS-LVT16 + RCMS/MQF，FP16，官方颜色映射与提交格式；
- 确定性：`torch.use_deterministic_algorithms(True)`、固定 cuBLAS workspace；跨机对比前先复算 5 视频；
- `fii86rku`（2440 帧）若 OOM，使用分块推理或官方参考 baseline 补齐，并在报告中记录。

### 4.3 指标

- 官方：J、F_new、J&F_new、disappear/reappear J&F；
- Verifier：AUROC / AUPRC / Brier / ECE，按面积桶与 J&F 桶分别报；
- 检测器：帧级 AUROC/AUPRC，失败段 precision/recall，误触发率；
- 切换级：precision/recall、提交次数、回滚次数、time-to-recover、re-loss rate；
- 记忆：memory purity、pollution rate、平均记忆年龄、跳过写入率、锚点命中率；
- 效率：每帧额外 ms、显存峰值、相对 B0 倍数、changed-frame rate。

### 4.4 消融矩阵

| 编号 | 配置 | 目的 |
|---|---|---|
| A0 | B0 零样本 L | 基线 |
| A1 | CIM v1 gate2 | 第1轮 |
| A2 | TrustGate v2 | 第2轮 |
| A3 | VeriMem-ZS（零样本 Verifier + 影子轨迹 + 写入门控） | 隔离模型对齐贡献 |
| A4 | VeriMem-MM（模型对齐 Verifier，无 RGB） | 隔离 RGB 贡献 |
| A5 | **VeriMem 全量（MM + RGB + 影子轨迹 + 写入/修复 + V-Store）** | 主方法 |
| A6 | A5 − 写入门控 | 写入控制是否加分 |
| A7 | A5 − 影子轨迹（单帧提交） | 轨迹级验证是否加分 |
| A8 | A5 − V-Store / 全局重捕获 | 长时消失模块贡献 |
| A9 | A5 − 记忆修复/回滚 | 修复模块贡献 |
| A10 | A5 + Plan B 基线选择 | valid 保底/加分 |

dev 上只跑 A3–A9；A10 只在 dev 验证选择规则；A5 冻结后才进 test。

### 4.5 统计

- 以视频为重采样单位，配对 bootstrap 10,000 次（seed=42），报告 B0−A5、A2−A5 的 95% CI；
- 按基线 J&F 分桶（<10 / 10–30 / 30–50 / 50–70 / ≥70），重点看 <30 桶是否保住收益、50–70 桶是否零回退；
- 逐视频胜负表 + 符号检验；所有数字注明 split、聚合口径、模型 tag、dtype；
- 预先登记主终点：S2 reappear、S1 crowded、655 合并、valid 433；其余为次要终点，避免事后挑选。

### 4.6 防泄漏与审计

- pool 628 与 655 评测视频哈希不相交（沿用 `train_pool_manifest.json` 的 `eval_union_sorted_sha256`）；
- 训练/校准只使用 train 逐帧 GT；推理目录只允许首帧 GT；审计脚本检查无逐帧 GT 进入推理；
- test 集合只评一次；任何阈值调整只能来自 dev/verifier-val；
- valid 的模型对齐只使用无标签分数分位，不使用逐帧 GT；提交记录保留 submission id 与 zip SHA256。

---

## 5. 三机执行方案与时间表

### 5.1 三机角色

| 机器 | 资源 | 第3轮职责 |
|---|---|---|
| **m1（主控）** | 数据分卷、权重、628 pool、valid15、已有 dev/test 结果 | 权威代码；Verifier/状态机/影子轨迹实现；dev 调参与冻结；valid 打包与提交；报告汇总 |
| **m2（算力）** | train 分卷、pool 分片、55G 空闲 | 官方模型 collect 分片；评测/统计/审计；写入门控与记忆修复的对照实验 |
| **m3（交付）** | valid.tar.gz、24G 空闲 | RGB ReID 采集/训练；Plan B 基线变体；定性素材；valid 提交包校验 |

调度原则：三张 L20 同时有任务；长任务 `nohup` 后台化；每 20 个视频/每轮消融原子写 `/mnt/workspace`；m1 是代码与结果的唯一权威源。

### 5.2 单人操作协议

1. 每机固定 Terminal ID（`plan-m1/m2/m3`），断连不杀进程；
2. 结果一律写文件，用 2001 文件 API 读取，不依赖终端回显；
3. 命令 base64 注入 `.sh`，末尾写 `EXIT:<code>`；
4. 长任务 `nohup ... > run.log 2>&1 &`，每 1–5 分钟轮询 status/log；
5. 代码/缓存/结果落 `/mnt/workspace`；`/tmp` 只放临时帧；
6. 机间用 2001 的 `upload` / `download-zip` 同步；大预测包只在需要时回传。

### 5.3 时间表（H = 小时；按 Gate 推进）

| 时段 | 里程碑/Gate | m1（主控） | m2（算力） | m3（交付） |
|---|---|---|---|---|
| H0–3 | **Gate-0 环境与资产** | 校验 venv、代码、权重、628/655 清单；5 视频 smoke；官方模型 smoke | 重建 venv；校验评测脚本；核对历史指标 | 校验 valid15/hw15；Codabench token 与提交链路冒烟；检查 DINO/ResNet/SAM3 可用性 |
| H3–12 | **Gate-1 数据引擎 + Verifier v3** | 实现 `collect_rgb`；零样本 Verifier v3 训练；视频级失败检测器 | 官方模型 collect 分片（pool_m1/m2）；负原型采集 | RGB crop/embedding 采集；官方特征 Verifier 训练；小目标桶评估 |
| H12–22 | 实现 VeriMem 核心 | 状态机、影子轨迹、提交/回滚；`run_batch.py` 开关 | 记忆写入过滤、`pending` 缓冲、清除污染段；单元测试 | 定性调试工具；5 视频逐帧对比；速度/显存基准 |
| H22–30 | **Gate-2 dev 冻结** | dev60 + S1 dev 上 A3–A7；≤10 组配置 | A8/A9 消融；统计/CI；防泄漏审计 | A10 Plan B；失败案例与记忆库时间线 |
| H30–38 | **Gate-3 一次性测试** | S1 test、S2 test、test60b、rand200（A5 冻结） | 合并 655、分桶、bootstrap、胜负表 | 可视化批量生成；误切换修复/长消失案例 |
| H38–44 | valid 与提交 | valid 433 VeriMem 推理（可 m1/m2 分片）；baseline 复用 | 校验 433/66,526/0 error；zip SHA | 打包并提交 Codabench；保留 baseline 54.35 为 Force_Best；交 15 视频作业输出 |
| H44–52 | 报告 v3 + 课堂材料 | 方法/实验/消融/失败分析；最终报告整合 | 统计章节、审计记录、数据表 | 展示 deck、gallery、演示脚本 |
| H52–57 | 复现包与冻结 | 代码/权重/结果哈希；复现脚本 | 复现性抽检；README/资产清单 | 提交记录归档；最终检查 |
| H57–60 | 缓冲 | 备用实验/修复 | — | — |

### 5.4 关键 Gate 与降级路线

- **Gate-0（H3）**：三机 GPU 空闲、venv 可用、5 视频 FP16 结果与历史一致（抖动范围内）；official smoke 正常；数据/权重齐全。否则先修复环境，不启动训练。
- **Gate-1（H12）**：Verifier v3 总体 AUROC ≥0.90、默认 ≥0.85、极小目标 ≥0.88；官方特征 Verifier ≥0.88；失败段检测器帧 AUC ≥0.80、段 precision ≥0.75（阈值在 val 选）。RGB 分支在极小目标桶至少 +0.02。不达则回退到第2轮 IVer-D + 模型对齐，不强行上 RGB。
- **Gate-2（H30）**：dev 上 A5 ≥ B0（配对 CI 下界 ≥ −0.1）且 ≥ TrustGate；S2 dev reappear ≥ B0+0.3；memory purity 提升 ≥10%；无单视频 >5pt 的新灾难。否则按以下顺序降级：
  1. 去掉写入门控，只保留模型对齐 + 影子轨迹（A6 反向）；
  2. 去掉 V-Store/全局搜索，只保留局部影子轨迹；
  3. 退回“TrustGate + 模型对齐 Verifier”的安全版，把写入/轨迹作为负结果分析。
- **Gate-3（H38）**：S1 test ≥ B0−0.1；S2 test ≥ B0；rand200/test60b ≥ B0−0.05；655 合并 ≥ TrustGate 67.318。通过才跑 valid A5；否则只跑安全版 valid。
- **Gate-4（H44）**：valid 433 ≥ 54.35 才替换最佳；否则保留 baseline 54.35，并在报告中如实说明。若安全版高于 54.07 但低于 54.35，也保留 baseline 为最佳。
- **Gate-5（H57）**：代码/权重/结果/报告/展示/提交记录齐全，复现抽检通过。

---

## 6. 资源预算

| 项目 | 估算 | 说明 |
|---|---|---|
| 官方模型 collect | 59k 帧，约 1–1.5 GPU·h；两机分片约 0.6–0.8h 墙钟 | 复用 628 pool；只采描述子/候选，不保存逐帧 mask |
| RGB crop/embedding | 60k crops，约 0.2–0.4 GPU·h | 冻结 DINOv2-small/ResNet-18；可离线 |
| Verifier v3 训练 | <0.5 GPU·h | 轻量 MLP/对比头；CPU 数据加载 |
| 失败段检测器 | <0.2 GPU·h | 1D-CNN/GRU，小模型 |
| dev 调参+消融 | 约 5–8 GPU·h | dev60 5–7 min/次；S1 dev ~15 min/次 |
| 一次性测试 | 约 3–4 GPU·h | S1/S2 test、test60b、rand200 |
| valid 433 | 1.5–2 GPU·h/次；3 机分片 | baseline 复用；VeriMem + Plan B 各 1 次 |
| 定性/报表 | CPU 为主 | 30–90 min |
| 存储 | <10GB | 描述子/RGB 缓存 <3GB；预测/素材按需 |

总计 GPU 工作量 <30 GPU·h；60h 墙钟主要留给实现、排队、Codabench 与报告。

---

## 7. 风险与预案

| 风险 | 概率/影响 | 预案 |
|---|---|---|
| 官方模型 collect 分布与 valid 仍不一致 | 中/高 | 零样本/官方联合训练 + 无标签分位校准；RGB 分支模型无关；安全版兜底 |
| 写入门控伤消失段指标 | 中/高 | 区分“目标不在场”与“身份不确定”；只在后者跳过；写入率阈值保守；A6 消融，必要时关闭 |
| 影子轨迹漂移/成本高 | 中 | 只对失败段、最多 2 条轨迹、W=3；候选一致性门控；超限回退默认 |
| 记忆修复引入新错误 | 中 | 只在提交后 5 帧验证失败时回滚；保留最后可信锚点；A9 消融 |
| Plan B 选择过拟合 dev | 中 | 只在 dev 验证规则；test 一次；valid 无标签；不达则不用 |
| valid 仍低于 54.35 | 中 | 保留 baseline 为最佳；报告完整负结果与机制分析；valid 只作为加分项 |
| `fii86rku` OOM | 中 | 分块推理/官方参考 baseline 补齐；记录 |
| Codabench 上传慢/超时 | 中 | 本地 curl PUT；提前提交；保留 zip SHA；Force_Best |
| 60h 超时 | 低 | 砍掉 Plan B、V-Store 全局搜索，保底“模型对齐 + 安全写入 + 定量结果” |

---

## 8. 定性展示（本轮不做）

按用户要求，本轮不执行定性展示方案，不产出案例三联帧、GIF、记忆时间线或 `gallery.html`。时间全部投入机制验证、dev/valid 实验、提交包与定量报告。

---

## 9. 交付物清单

1. 代码：`cim/core` 新增 `verimem/`（Verifier v3、失败段检测、状态机、影子轨迹、写入控制、V-Store）；`run_batch.py` 新增开关；关闭开关时逐位回退 B0/CIM/TrustGate。
2. 权重：Verifier v3、失败段检测器、RGB 投影头、Plan B 选择器；<20MB；SHA256。
3. 数据：628 pool 的官方特征/RGB 缓存重建脚本；训练/校准清单；不提交大缓存。
4. 结果：dev/test 全量逐视频 CSV/JSON、655 合并、bootstrap CI、分桶、消融、切换级/记忆指标。
5. 定性：按用户要求本轮不做。
6. valid：433 预测包校验记录、Codabench 提交记录（baseline/VeriMem/Plan B）、15 个作业视频输出。
7. 报告：第3轮报告 + 三轮整合的期末报告（方法/消融/失败分析/设备/数据/分工/复现）。
8. 管理：`decision_log_v3.md`、`method_freeze_v3.md`、`v3_repro.md`、防泄漏审计记录。

---

## 10. 不在本轮主线内 / 长期方向

- **SAM3**：Gate-0 只做可用性检查；若有官方权重/代码且 1–2h 内能跑通 20 视频，作为附加 baseline 参考；不进入主方法依赖（生态/权重风险）。
- **物体形变 + 多模态大模型先验**：任务提示可用 MLLM；60h 内数据/延迟/幻觉风险高，列为下一阶段。VeriMem 的 RGB ReID 只能部分缓解外观漂移，不作为形变主方案。
- **SAM2 全量微调 / RL 记忆控制器**：训练成本与泄漏风险高；本轮保持 training-free 插件。
- **全视频多路径记忆树**：SAM2Long 已覆盖；本轮只在失败段做 2 条影子轨迹。

---

## 附录 A：开工前 3 小时 checklist

1. 三机 `curl -s https://hostN:2002/api/v1/performance/gpu` 确认 GPU 空闲；`df -h /tmp /mnt/workspace` 记录余量。
2. m1：确认 `/mnt/workspace/datasets/MOSEv2`、`/mnt/workspace/models/sam2`、`/mnt/workspace/12_3_class/models`、`cim/`、`lan/` 存在；第2轮文档以本仓库根目录为准，先同步到 m1。
3. 三机：重建 `/tmp/venv-cim`（torch 2.10.0+cu128）；`pip install -e ./sam2_rcms_cim`；`py_compile` 全部改动。
4. 5 视频 smoke（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`）：B0 结果与历史 FP16 一致；官方模型与参考 zip 抽视频逐 mask 对齐。
5. 确认 628 pool 缓存与 655 排除清单哈希；确认 test 冻结；写 D001–D003（模型对齐 collect、RGB 缓存、写入门控协议）。
6. 检查 DINOv2-small/ResNet-18 权重是否可获取；若不能，RGB 分支回退为 SAM2 1/4 特征 + HSV 颜色直方图，并在报告中注明。

## 附录 B：代码触点与命令草案

| 文件 | 改动 |
|---|---|
| `cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py` | 新增 `_verimem_init_state`、`_verimem_score`、`_verimem_state_step`、`_verimem_shadow_track`、`_verimem_commit/rollback`、`_verimem_write_gate` |
| `cim/core/sam2_rcms_cim/sam2/modeling/sam2_base.py` | `_prepare_memory_conditioned_features` 过滤未信任记忆；`_encode_memory_in_output` 支持跳过/待定 |
| `cim/core/run_batch.py` | 新增 `--verimem`、`--verimem_ckpt`、`--segdet_ckpt`、`--write_gate`、`--shadow_w`、`--vstore`、`--collect_rgb` |
| `cim/core/iver/` | `train_iver_v3.py`、`train_segment_detector.py`、`rgb_reid.py`、`run_verimem.sh`、`collect_negs.py` 扩展 |
| `cim/eval/` | `metrics.py` 增加 memory purity / switch-level / recovery latency；`run_eval.py` 复用 |
| `cim/data/splits/` | 复用 `train_pool_628.json`、`train_pool_split.json`、`train_pool_manifest.json`、S1/S2 冻结清单 |
| `cim/results/v3/` | 所有结果按 tag 落盘；不覆盖 v1/v2 |

命令草案（从 `cim/core` 运行）：

```bash
# 官方模型描述子采集（m1/m2 分片）
python run_batch.py --cfg <official_cfg> --ckpt <official_ckpt> \
  --video_dir /tmp/mose_train_pool/JPEGImages --ann_dir /tmp/mose_train_pool/Annotations \
  --out_dir /tmp/v3/collect_official --video_list ../data/splits/pool_m1.json --dtype fp16 \
  --cim 1 --redetect 1 --collect 1 --collect_candidates 1 --collect_no_switch 1 \
  --collect_stride 2 --collect_dir /mnt/workspace/cv_group/cim/data/iver_cache_official_m1 \
  --collect_rgb 1 --save_masks 0

# Verifier v3
python iver/train_iver_v3.py --cache-zs ../data/iver_cache --cache-official ../data/iver_cache_official \
  --rgb ../data/rgb_cache --neg ../data/iver_neg --split ../data/splits/train_pool_split.json \
  --manifest ../data/splits/train_pool_manifest.json --out ../results/v3/iver_v3

# 失败段检测器
python iver/train_segment_detector.py --stats ../results/v3/pool_stats.jsonl \
  --split ../data/splits/train_pool_split.json --out ../results/v3/segdet

# VeriMem 推理
bash iver/run_verimem.sh <SET> <cfg> <ckpt> <data_root> <videos.json> <out_dir> \
  ../results/v3/iver_v3/iver.pt ../results/v3/segdet/segdet.pt 0.55

# 评测
python ../eval/run_eval.py --tag <tag> --pred-root <out> --ann-root <Ann> \
  --videos <videos.json> --data-root <data> --meta <meta_train.json> --out <eval_dir> --workers 5
```

## 附录 C：资产清单（开工核对）

| 资产 | 路径 |
|---|---|
| MOSEv2 数据 | `/mnt/workspace/datasets/MOSEv2/{parts,valid_parts,meta_train.json,meta_valid.json}` |
| SAM2.1 L/S | `/mnt/workspace/models/sam2/sam2.1_hiera_{large,small}.pt` |
| 官方微调 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` |
| 官方配置/RCMS 代码 | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l.yaml`、`/mnt/workspace/12_3_class/sam2_rcms_code` |
| 628 pool / 655 排除 | `cim/data/splits/train_pool_*.json` |
| S1/S2 冻结清单 | `cim/data/splits/s1_{dev,test}.json`、`s2_{dev,test}.json` |
| 第1/2轮结果 | `lan/dev60_results/`、`cim/results/v2/`、`lan/trustgate_v2_20261212.tar.gz` |
| 历史逐视频指标 | `cim/results/history_baseline/video_metrics.jsonl` |
| 第2轮权重 | `cim/results/v2/iver_d/iver.pt`、`cim/results/v2/gate_final/detector.json` |
| 提交参考 | `cim/submissions/submission_log.md`、`submission_log_v2.md` |
| 作业 valid15 | `lan/valid15/`、`/mnt/workspace/12_3_class/homework.zip` |

> 备注：m1 的 `/mnt/workspace/cv_group/docs` 目前只含第1轮文档；第2轮文档与代码以本仓库根目录为准，开工第一步同步，避免用旧版本文档做决策。
