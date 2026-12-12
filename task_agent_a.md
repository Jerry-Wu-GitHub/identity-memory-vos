# Agent A 任务书：核心算法（CIM 实现 + valid 推理）

> 总方案：`experiment_plan.md`。你的角色是**核心算法负责人**：把 CIM（Competition-aware Identity Memory）实现进官方 RCMS/MQF 视频推理器，并在 dev 上调参、冻结、完成 valid 全量推理。
> 机器：1 × L20 45GB / 8 核 / 62GB；总实验时长 16h。

---

## 1. 职责边界

你负责：

- `cim/core/`：视频预测器改造、CIM 模块、配置系统；
- RCMS/MQF 官方管线复现与 MSS 配置对齐；
- dev 调参与消融配置；
- valid 433 全量推理（baseline 与 CIM 各一次）；
- 方法章节与消融表的初稿。

你不负责：

- 数据子集/评测统计（Agent B）；
- AMG 提案、可视化、提交打包（Agent C）；
- 对外提交 Codabench（Agent C 执行，你提供预测）。

## 2. 关键资产

| 资产 | 路径 |
|---|---|
| RCMS 代码 | `/mnt/workspace/12_3_class/sam2_rcms_code` |
| 官方微调 Large 权重 | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` |
| 官方 config | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l.yaml` |
| 官方 full-433 参考提交 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` |
| SAM2.1 Large/Small 权重 | `/mnt/workspace/models/sam2/` |
| 基线脚本（参考） | `/mnt/workspace/sam2_baseline/scripts`、`/mnt/workspace/sam21_small_baseline/scripts` |
| 前人踩坑 | `sam21_small_handoff/06_RESULTS_VALIDITY_AND_BUGS.md` |

## 3. 任务清单与时间

### H0–1.5（Gate-1：管线打通）

1. 建仓库 `cim`，拷贝 RCMS 代码到 `core/` 做成可编辑安装（venv 在 `/tmp/venv-cim`，保留 `requirements.lock`）。
2. 确认 MSS 配置：mask downsampler 的 sigmoid 改回官方训练设置（7.5 / −4，若官方 config 如此），`num_maskmem=7`（权重 `maskmem_tpos_enc` 形状已确认是 7）。
3. 用官方 Large 权重在 3 个 valid 视频上跑推理，与官方参考 zip 逐 mask 对齐，平均 IoU ≥0.98；记录 dtype=FP16、分辨率 1024、首帧 GT、非重叠约束等协议。
4. 输出 `decision_log.md` 第一条：管线是否可信、与官方差异来源。

**验收**：3 个视频对齐通过；单视频推理命令可复现；日志记录环境与 SHA256。

### H1.5–4（模块 v0）

1. 定义 `CIMConfig`（所有开关默认关闭，保证可回退）：
   - `enable_negative_memory`、`enable_competitive_readout`、`enable_delayed_write`、`enable_anchor_promotion`、`enable_presence_gate`；
   - 超参：`K_neg`、`lambda_pos`、`lambda_neg`、`tau_pos`、`tau_abs`、`N_confirm`、`anchor_budget`、`refresh_interval`。
2. 实现 M1 的接口对接：从 Agent C 的 `competitors/<video_id>.json` 读取首帧/关键帧竞争候选（mask + embedding），在预测器中维护负面原型 FIFO。
3. 实现 M2：在 mask 选择阶段对 3 个多掩码候选做正/负相似度打分，支持 `adaptive restoration`；先只做“首帧实例 + AMG 提案”的静态竞争原型，不做在线竞争跟踪，控制成本。
4. 实现 M3：延迟写入与锚点提升（锚点作为额外正记忆槽或只在读出打分中使用，二选一，先做后者）。
5. 与 B/C 对齐接口后，在 10–30 个 dev 视频上端到端跑通。

**验收**：单开关可回退到原始 SAM2/RCMS；config 关闭时分数与 baseline 一致（逐位或 <1e-4）。

### H4–6（集成 v1）

- 与 B 的评测流水线联调；与 C 的原型日志联调。
- 30 视频端到端；确认无 GT 泄漏（只有首帧 GT、其他实例首帧 mask 合法）。
- 记录每视频耗时；CIM 额外开销控制在 baseline 的 1.3× 以内（valid 全量 ≤2h）。

### H6–8（dev 调参 + 消融，Gate-2 冻结）

- 在 B 提供的 dev 清单上跑：
  1. B1（RCMS）；
  2. B2（CIM 全开）；
  3. 消融：仅负记忆、仅读出、去延迟写入、去自适应恢复、去锚点提升；
  4. 超参小网格（K_neg、λ2、τ_pos，各 2–3 值）。
- 只依据 dev 结果定最终配置，**不看 test**。
- 写 `method_freeze.md`：最终配置、每个消融的 dev 数字、失败案例。
- Gate-2 判定：B2 相对 B1 目标级 J&F ≥ +1.0，或 ID-switch 率相对下降 ≥20%，否则与 B 商量启动降级路线。

**验收**：方法冻结，配置可一键复现；决策日志完整。

### H8–10.5（valid baseline）

- 全 433 推理（FP16，66,526 帧），产出 433 视频逐帧 PNG，按 `video_name/frame.png` 组织；与官方参考 zip 抽 5–10 个视频复核 mask IoU。
- 交付给 C 打包提交（tag：`valid_o0_rcms_l`）。
- 同时支持断点续推（每 20 视频原子同步）。

### H10.5–12（valid CIM，Gate-3）

- 用冻结配置跑全 433 CIM，交付 C 提交（tag：`valid_o1_cim`）。
- 若 leaderboard 显示下降，分析 15 个待推视频上的差异；若 2h 内无法修正，接受负结果并保留分析（Gate-3 允许提交 baseline 为最好成绩）。

### H12–14（报告）

- 写“方法”与“实验/消融”两章：问题定义、机制图、公式、实现细节、消融表、失败分析、计算开销。
- 配合 C 的定性素材，给出“为什么有效”的机制解释。

### H14–15.5（复现包）

- 冻结代码、配置、权重 SHA、推理命令；在干净 venv 中从零跑通 3 个视频。

## 4. 技术要点（避免踩坑）

1. **dtype**：统一 FP16，不要 BF16；`k7l5g03n` 的 BF16/FP16 会分叉（6.9 vs 42.7）。
2. **RCMS 质量分**：在 GPU logits 上计算完再同步 CPU，避免异步读竞态。
3. **AMG 成本**：只跑首帧与少量关键帧；嵌入缓存在 Agent C 侧，推理时只读。
4. **不要用官方微调模型做 train 评测**：它在 MOSEv2 train 上训练过；train 只用零样本 SAM2.1-L。
5. **不训练**：本方案不改权重；任何“临时训练”都需要 A/B 共同批准并单独计时。
6. **接口隔离**：CIM 代码不得依赖 `eval/` 与 `mining/` 的内部实现，只通过约定文件/API 交互。

## 5. 交付物

- `cim/core/` 完整代码、配置、`requirements.lock`；
- `method_freeze.md`、`decision_log.md`；
- dev 消融配置与结果索引；
- valid O0/O1 预测目录（PNG）与 SHA256 清单；
- 报告“方法 + 实验”章节初稿。

## 6. 完成标准

- 关闭所有 CIM 开关时与 baseline 数值一致；
- dev 上达到 Gate-2 指标（或触发降级并记录原因）；
- valid 全量两次推理在预算内完成、可复现；
- 所有关键决策有日志、所有结果有 tag。
