# CIM 实验总方案（16 小时 / 3 台 L20）

> 任务来源：`task.md`（复杂场景视频目标分割，MOSEv2）。
> 本文件是总方案；各 Agent 的任务书见 `task_agent_a.md`、`task_agent_b.md`、`task_agent_c.md`。
> 本方案不含任何 token/密钥；Codabench 账号与提交记录只在运行时使用，不写入仓库。
> 路径约定：文中 `/mnt/workspace/...` 为原实验机器路径；本仓库代码在 `cim/`，资产/结果数据在 `lan/` 与本目录 `.md`。

---

## 0. 目标与定位

- 以 **SAM 2.1** 为基线，只针对一处典型场景做**方法上说得清、定性上看得见**的改进：
  **small & crowded / 相似物干扰（ID switch），兼顾遮挡后重现**。
- 评分导向（task.md）：实现正确性 20 + 创新性/合理性 20 + 典型场景定性 20 + MOSEv2 验证集 10 + 报告 30。
- 因此优先级：**机制合理 + 消融完整 + 定性对比 > 盲目刷分**；valid 提分作为加分项，但不为核心风险。

## 1. 选题依据（全部有本机证据）

1. **待推 valid 子集与场景高度吻合**：
   - 作业包 `/mnt/workspace/12_3_class/homework.zip` 中 15 个待推视频（`1qlssuz2, 2smf7uq9, 3epdtmyr, 4f98052b, 4vznweiu, 8jsm23a7, amfdu83t, c8lutf29, jadgtmfl, lcgc29va, msinig6m, pe0d85lk, q0sizv6m, r13u5z4y, z6dx46qr`）共 1004 帧，内容包括火烈鸟群、狮群、斗牛、考拉帽人群、豚鼠群、车站人流、高速车流、珊瑚礁、麻将牌+手、切草莓的手等，绝大多数是**密集同类/小目标/手部遮挡**。
   - 作业榜上 418 个视频是教师提供的 B+ 输出（与 `homework/output` 逐字节一致），只有 15 个视频可变；当前账号最好成绩 43.28（混合提交）。
2. **本地有干净、可复用的量化基线**：
   - train split 完整 GT：3664 视频 / 7629 目标 / 304,017 帧（`/mnt/workspace/datasets/MOSEv2`）。
   - SAM2.1-Large 零样本：目标级 J&F 79.08；SAM2.1-Small：77.13；**重现段只有 52–54**；小目标、拥挤、空输出是主要失败源。
   - 逐视频分数、worst50、montage、评测脚本都在 `/mnt/workspace/sam2_baseline` 与 `/mnt/workspace/sam21_small_baseline`。
3. **文献空白明确**：
   - Competitive Memory Readout 只在 SAM3 上验证；DAM4SAM 面向 VOT；SAM2 上的“负记忆/竞争性读出”仍是空白。
   - 前人 handoff 明确记录“**没有实际运行完整负记忆竞争**”；dual-memory、crop、LoRA、pointer、多记忆槽均已试过，收益 ≤0.5 或失败，不再重复。
4. **本机有官方强基线资产**：
   - 官方 MOSEv2 微调权重 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt`（README 报 valid 54.4）与 RCMS/MQF 推理代码 `/mnt/workspace/12_3_class/sam2_rcms_code`。
   - 官方 full-433 提交参考 zip，可用于验证本地推理管线是否逐 mask 对齐。
5. **不选的方向**：SAM3（权重/生态风险）、再训练/RL（16h 不现实）、纯双记忆门控（SAM2Dual 先例）、继续 crop/LoRA（前人已到瓶颈）。

## 2. 方法：CIM（Competition-aware Identity Memory）

Training-free、可插拔，在官方 `sam2_rcms_code` 的视频推理器上增加三个模块。

### M1. 在线竞争者挖掘（无 GT）

- 首帧：用 SAM2 图像 AMG（`points_per_side≈32`）生成类无关提案；对每个目标保留 K=4–8 个竞争候选，条件：
  - 与目标 mask 的 IoU < 0.1；
  - 面积比在 [0.25, 4]；
  - 与目标记忆/首帧特征的余弦相似度高（取 top-k）。
- 多目标视频：其他实例的首帧 GT mask 直接入池（首帧全实例标注属于合法输入）。
- 跟踪中：利用 mask decoder 的 3 个多掩码候选、低 IoU 分数帧的 AMG 候选，经“连续 ≥2 帧一致”门控后加入候选池。
- 竞争原型：用同一 memory encoder 对竞争 mask 编码，维护容量 ≤8 的负面 FIFO。

### M2. 竞争性读出（改 mask 选择，不改权重）

对每个候选 mask `m`，用当前帧图像特征池化出 `f(m)`：

- 正证据：`s+(m) = cos(f(m), P+)`（目标记忆/首帧锚点）
- 负证据：`s-(m) = max_c cos(f(m), P_c)`
- 综合分：`S(m) = s_base(IoU 头) + λ1 * s+(m) - λ2 * s-(m)`

**自适应恢复**：当 `max s+ - max s- > τ_pos` 或目标证据本身很强时，回退到原生选择，避免抑制弱目标/重现目标。
**存在性门控**：当基础分与面积比同时极低时输出空 mask（只作为消融项，不作为核心卖点）。

### M3. 延迟写入 + 身份锚点提升

- 竞争原型必须稳定命中 N 帧才写入，防止遮挡物瞬时污染；
- 高质量帧（质量分高、正负 margin 大、面积合理）提升为长期正锚点，用于长时间消失后的恢复；
- 把“当前质量”换成“身份区分价值”，对应调研中的空白点（memory future value）。

### 可选扩展（仅在 H8 前有富余时间时）

低置信、且随后分数回升的重现帧，用 AMG 候选做一次 re-prompt 恢复（训练-free 的 anchor retrieval）。

### 与已有工作的区别（报告必须写清）

| 工作 | 设定 | 与 CIM 的区别 |
|---|---|---|
| Competitive Memory Readout | SAM3，同类竞争者 | CIM 在 SAM2 上做原型级负记忆 |
| DAM4SAM | VOT，训练式 drop-in 记忆 | CIM 无训练、服务于 VOS 长视频 |
| OAMVOS / StreamDAM | 只做消失/存在性 | CIM 的核心是“目标不是什么”的竞争证据 |
| SAM2Dual | 短+长双记忆门控 | 不采用双记忆结构 |

## 3. 数据与评测协议

### 3.1 本地定量（train split，唯一可本地算分的部分）

- valid 只有首帧 GT，不能本地打分；官方分只能通过 Codabench 获得。
- train 评测算分使用**零样本 SAM2.1-Large**（官方 MSS-LVT16 在 train 上训练过，禁止用于 train 评测）。
- 复用官方 `metricsv2`、首末帧不计、J/F/Ḟ/J&F、disappear/reappear 区间定义。

### 3.2 子集与划分

- S1 拥挤/小目标：多目标、平均目标面积 <3%、长度 40–200、基线低分视频，再用 AMG 同类提案数过滤；约 120–200 个。
- S2 重现：含 reappear 事件、长度 ≥50，抽样约 150 个。
- 按视频哈希固定 dev/test 各半（`seed=42`），清单带 SHA256 冻结；**决策只看 dev，test 只跑一次**。

### 3.3 指标

- J&F、J、Ḟ；disappear J&F、reappear J&F；
- 新增 **ID-switch 率**：多目标视频中，预测 mask 与“其他同类 GT 实例”匹配的帧占比，以及发生身份切换的视频比例；
- 视频级 bootstrap 95% CI + 配对检验（B2 vs B1）。

### 3.4 基线

- B0：SAM2.1-L 零样本；
- B1：B0 + RCMS（官方消失/重现记忆提升）；
- B2：B1 + CIM；
- 消融：负记忆开/关、AMG vs 仅首帧实例、延迟写入开/关、自适应恢复开/关、锚点提升开/关。

### 3.5 valid 官方分

- 全 433 自推（66,526 帧），用官方 Large MSS-LVT16 + RCMS/MQF，**FP16**（不用 BF16），约 1–1.5 h/次；
- 先交 baseline（O0），再交 CIM（O1）；
- 另保留“418 教师输出 + 15 自推”的混合提交作为作业保险；
- Codabench 每天上限 20 次，自动取最高分；记录每次 submission id 与分数；
- MSS 的 memory sigmoid 需按官方 config 覆盖（7.5 / −4），并用官方 full-433 参考 zip 抽视频逐 mask 对齐验证。

### 3.6 定性案例

- train：`k7l5g03n`（火烈鸟）、`f415f9ad`/`v8gcabcj`/`rmdhyrrm`（兔群/红熊猫/雁群）、`36cc4055`（越野摩托）、`dc2c570d`（车群）、`uwietoz7`（球场远景）；
- valid：`2smf7uq9`（火烈鸟）、`c8lutf29`（斗牛）、`msinig6m`（考拉帽人群）、`8jsm23a7`（麻将+手）、`q0sizv6m`（豚鼠）、`lcgc29va`（车站）；
- 展示形式：GT | baseline | ours 三联帧、竞争原型叠加、score/margin 曲线、记忆库随时间变化。

## 4. 共享资产、路径与接口

### 4.1 资产路径

| 资产 | 路径 |
|---|---|
| train 分卷 | `/mnt/workspace/datasets/MOSEv2/parts/train.tar.gz.{aa,ab,ac}` |
| valid 分卷 | `/mnt/workspace/datasets/MOSEv2/valid_parts/valid.tar.gz.{aa,ab,ac}` |
| meta | `/mnt/workspace/datasets/MOSEv2/meta_{train,valid}.json` |
| SAM2.1 Small / Large | `/mnt/workspace/models/sam2/` |
| 官方 MOSEv2 微调 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` |
| 官方 Large config | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l.yaml` |
| RCMS 代码 | `/mnt/workspace/12_3_class/sam2_rcms_code` |
| 官方 full-433 参考提交 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` |
| 作业包（15 valid + 418 output） | `/mnt/workspace/12_3_class/homework.zip` |
| Large 基线结果/脚本 | `/mnt/workspace/sam2_baseline` |
| Small 基线结果/脚本 | `/mnt/workspace/sam21_small_baseline` |
| 前人交付与坑记录 | `sam21_small_handoff` |
| 论文调研 | `tried_ideas` |

### 4.2 代码仓库与目录

- 共享仓库：`cim`
- 目录约定：
  - `core/`：A 负责（预测器改造、CIM 模块、配置）
  - `eval/`：B 负责（评测、指标、统计）
  - `mining/`、`viz/`：C 负责（AMG、竞争原型、可视化、提交打包）
  - `cim/data/splits/`：B 维护的冻结清单
  - `results/`：逐视频指标 jsonl、汇总 json、表格
  - `submissions/`：valid 预测与 zip（大文件同步到 `/mnt/workspace`）
  - ``：实验记录、决策日志
- venv 放 `/tmp/venv-cim`（重启会丢，保留 `requirements.lock` 一键重建）。
- 数据解压、推理中间图像放 `/tmp/mose_work`；重要结果每 20 个视频原子同步到 `/mnt/workspace`。

### 4.3 接口约定

- `core` 暴露 `CIMConfig` / `apply_cim(predictor, frame, ...)`；配置项全部可开关，用于消融。
- `mining` 产出 `competitors/<video_id>.json`：每目标的首帧/关键帧竞争 mask（RLE 或 PNG 路径）+ 图像嵌入 `.npy`；格式在 H2 前冻结。
- `eval` 读取逐视频 `results/<tag>/video_metrics.jsonl`，字段与现有基线脚本保持一致，新增 `id_switch_rate`、`margin_mean`。
- 任何方法版本都用 `tag` 命名（如 `b0_zs_l`、`b1_rcms`、`b2_cim_v1`），结果目录与提交记录一一对应。

## 5. 三机分工

| Agent | 角色 | 核心职责 | 主要产物 |
|---|---|---|---|
| A（本机） | 核心算法 | RCMS 管线复现与 MSS 配置；M1/M2/M3 实现；dev 调参；valid 全量推理 | 代码、配置、valid 预测 |
| B | 评测与统计 | S1/S2 与 dev/test 冻结；评测脚本扩展；B0/B1/B2 与消融；CI/显著性；泄漏审计 | 指标 jsonl、对比表、CI、审计记录 |
| C | 挖掘与展示 | AMG 提案与缓存；首帧实例库；原型/银行可视化；定性资产；提交打包与 Codabench | 提案缓存、GIF/HTML、提交记录 |

详细任务见三份任务书。

## 6. 16 小时时间表

| 时间 | 里程碑 | A | B | C |
|---|---|---|---|---|
| H0–1.5 | 管线打通（Gate-1） | RCMS+MSS 配置、FP16、3 个视频对齐官方 mask（IoU≥0.98） | 环境/脚本校验、集合清单 v0 | 提取 15 valid 与候选 train 视频、AMG 缓存 |
| H1.5–4 | 基线+模块 v0 | M1/M2 代码 | B0/B1 在 dev 上跑分 | 首帧竞争库、可视化原型 |
| H4–6 | 集成 v1 | 端到端 30 视频调试 | 指标流水线、ID-switch 定义 | 训练侧候选/银行日志 |
| H6–8 | dev 调参+消融（Gate-2 冻结方法） | 4–6 组消融 | 自动汇总+CI | 失败案例挖掘 |
| H8–10.5 | test 评测+valid 基线 | valid 433 baseline 推理 | test B0/B1/B2 全量+统计 | 打包 baseline 提交 Codabench |
| H10.5–12 | valid 正式+CIM 提交（Gate-3） | valid 433 CIM 推理 | 结果复核/显著性 | 提交 CIM/混合版并记录分数 |
| H12–14 | 定性 demo+报告主体 | 方法/实验章节 | 表格/统计章节 | 视频、记忆库时间线、HTML gallery |
| H14–15.5 | 报告定稿+复现包 | 代码冻结、复现脚本 | 数据/指标校验 | 提交记录、资产归档 |
| H15.5–16 | 缓冲 | — | — | — |

## 7. 资源预算

- GPU：3 × L20 45GB；valid 全量 3 次约 4.5 GPU·h；dev/test 约 20 次 × 5–30 min，合计 <10 GPU·h/机。
- CPU：官方 metricsv2 为瓶颈，5 worker 与 GPU 推理重叠；8 核足够。
- 存储：代码/权重/结果在 `/mnt/workspace`；解压与中间图像在 `/tmp`；预测 PNG 与 demo 资产控制在 ~5GB 内。

## 8. 风险与预案（来自本机前人记录）

1. **BF16 数值分叉**：`k7l5g03n` 上 BF16=6.9 vs FP16/FP32=42.7。所有最终实验统一 **FP16**，固定 dtype；跨机比较前先核对。
2. **RCMS 异步读掩码竞态**：质量分必须在 GPU logits 上算完再同步 CPU。
3. **checkpoint RNG 坑**：本方案不做训练，规避；如临时训练必须显式传 CUDA 张量位置。
4. **ossfs 高延迟**：代码/权重/结果留 `/mnt/workspace`，解压/中间图像放 `/tmp`；每 20 个视频原子同步；`/opt` 可能被外部清空。
5. **防泄漏**：train 评测只用零样本模型；valid 用官方微调模型；首帧其他实例 mask 合法，逐帧 GT 绝不进推理。
6. **降级路线**：
   - H8 dev 无正向收益 → 冻结为“负记忆挖掘 + 失败分析 + 存在性门控”的较小贡献，重心转向定性展示与报告；
   - RCMS 复现失败 → 在零样本 SAM2.1-L 上完成全流程与 valid 提交，并如实说明 baseline 协议。
7. **平台冻结/重启**：支持断点续推；所有关键结果落 `/mnt/workspace`；提交前校验 zip 完整性。

## 9. 验收标准

- Gate-1（H1.5）：本地 RCMS baseline 在 3 个 valid 视频上与官方参考 mask 平均 IoU ≥0.98，端到端可复现。
- Gate-2（H8）：dev 上 B2 相对 B1 的目标级 J&F ≥ +1.0，或 ID-switch 率相对下降 ≥20%，且消融方向自洽；否则启动降级路线。
- Gate-3（H12）：valid 官方分至少不低于 baseline；若未提升，提交 baseline 并在报告中保留完整负结果分析与定性对比。
- 最终：可复现代码 + 指标表（含 CI）+ 6–10 组定性对比 + 报告（方法/消融/失败分析/设备/分工）+ Codabench 记录。

## 10. 交付物清单

1. `cim/` 代码与配置（含复现脚本）；
2. train 子集与 valid 的逐视频指标、汇总表、bootstrap CI；
3. 定性 demo：三联帧、竞争原型、记忆库时间线、HTML gallery；
4. Codabench 提交记录（baseline / CIM / 混合保险）；
5. 期末报告（含设备、数据、三 Agent 分工）。
