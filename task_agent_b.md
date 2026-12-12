# Agent B 任务书：评测、子集与统计

> 总方案：`experiment_plan.md`。你的角色是**评测与统计负责人**：构造场景子集、冻结 dev/test、维护官方协议评测、给出可信的对比与显著性，并守住“无泄漏”底线。
> 机器：1 × L20 45GB / 8 核 / 62GB；总实验时长 16h。

---

## 1. 职责边界

你负责：

- `cim/eval/`：推理封装、逐视频指标、汇总、统计；
- `cim/data/splits/`：S1/S2 与 dev/test 冻结清单；
- B0/B1/B2 与消融的批量评测；
- ID-switch 指标、bootstrap CI、配对检验；
- 防泄漏审计与结果可信度核查。

你不负责：

- CIM 核心实现（Agent A）；
- AMG 提案与可视化提交（Agent C）；
- 方法选型决策（你提供数据，A 决定）。

## 2. 关键资产

| 资产 | 路径 |
|---|---|
| Large 基线脚本/结果 | `/mnt/workspace/sam2_baseline`（`scripts/eval_video.py`、`scripts/metricsv2.py`、`results/video_metrics.jsonl`） |
| Small 基线脚本/结果 | `/mnt/workspace/sam21_small_baseline` |
| 官方指标实现 | `scripts/metricsv2.py`、`scripts/score_mose_official.py` |
| train/valid 数据 | `/mnt/workspace/datasets/MOSEv2`（分卷） |
| meta | `datasets/MOSEv2/meta_train.json`、`meta_valid.json` |
| 作业包 | `/mnt/workspace/12_3_class/homework.zip` |
| RCMS 代码 | `/mnt/workspace/12_3_class/sam2_rcms_code` |

## 3. 评测协议（必须严格遵守）

1. **train split** 是唯一可本地定量的部分；valid 只有首帧 GT，本地不评分，官方分通过 Codabench。
2. train 定量只用**零样本 SAM2.1-Large/Small**；官方微调 Large 在 train 上训练过，禁止用于 train 评测。
3. 官方协议：只给第 0 帧 GT mask；逐帧输出；评测排除首帧和末帧；J、Ḟ（`bound_th=0.1`，area 模式）、J&F、disappear/reappear 区间与 `score.py` 一致。
4. 同一比较必须固定：模型、输入分辨率、dtype（FP16）、阈值、非重叠约束、视频顺序。
5. 所有数字注明口径：目标级 / 视频级 / 子集 / 样本量。

## 4. 任务清单与时间

### H0–1.5（Gate-1 配套）

1. 校验现有评测脚本可复跑：从 `video_metrics.jsonl` 任取 5 个视频，重算 J/F 与汇总，误差 <1e-6。
2. 写 `eval_protocol.md`：数据、模型、指标、排除规则、dtype、命令。
3. 与 A/C 对齐结果目录与 `tag` 命名。

**验收**：5 个视频重算一致；协议文档可被他人照做。

### H1.5–4（子集与基线）

1. 从 `/mnt/workspace/sam2_baseline/report_assets/all_video_scores.csv` 与 `video_metrics.jsonl` 构造候选池：
   - S1 拥挤/小目标：`num_objects ≥ 2`、平均目标面积 <3%、长度 40–200、基线低分；
   - S2 重现：`reappear_events > 0`、长度 ≥50；
   - 叠加 C 提供的 AMG 拥挤度（同类提案数）。
2. 按视频名 SHA256(seed=42) 对半划分 dev/test；生成：
   - `cim/data/splits/s1_dev.json`、`s1_test.json`、`s2_dev.json`、`s2_test.json`；
   - 全量清单 SHA256 与统计表（视频数/目标数/帧数/基线分数）。
3. 冻结后任何修改必须写进 `decision_log.md`，并说明原因。
4. 在 dev 上跑 B0（零样本 SAM2.1-L）与 B1（+RCMS），产出逐视频指标。

**验收**：dev/test 无交集且覆盖两个场景；B0 与历史基线在共同视频上差异 <0.05 分。

### H4–6（评测流水线）

1. 封装 `eval/run_eval.py`：输入预测目录 + 视频清单 → 逐视频/逐目标指标 → `results/<tag>/video_metrics.jsonl`。
2. 新增字段：
   - `id_switch_rate`：多目标视频中，预测 mask 与“其他同类 GT 实例”的 IoU 超过目标本身 IoU 的帧占比；
   - `margin_mean`：CIM 的正负 margin 均值（从 A 的调试日志读取，可选）；
   - `empty_pred_rate`、`pred_on_invisible_rate` 沿用现有定义。
3. 汇总脚本：目标级/视频级、总表、S1/S2 分表、消融表。
4. 与 A 联调 30 视频端到端。

**验收**：一条命令产出 markdown 表；字段与历史基线兼容。

### H6–8（dev 调参与消融统计）

1. 对 A 的每组配置跑 dev，自动汇总并维护内部排行榜（`results/dev_leaderboard.md`）。
2. 配对 bootstrap（10,000 次，按视频重采样）给出 B2−B1 的 95% CI；同时报告逐视频胜负数。
3. 消融表：负记忆、读出、延迟写入、自适应恢复、锚点提升各自贡献。
4. 与 A 共同判定 Gate-2。

**验收**：结论有 CI，不以单例/短视频噪声下结论；消融方向自洽。

### H8–10.5（test 一次性评测）

1. 用 H8 冻结的配置重跑 B1/B2（以及必要的 B0）于 test；
2. 产出最终主表：
   - S1、S2、整体：J&F、J、Ḟ、reappear J&F、ID-switch 率；
   - B2−B1 的 CI 与显著性；
   - 逐视频 delta 列表与 top 改进/退化案例（交 C 做定性）。
3. 与 A 的 valid 推理并行，不占用 GPU 冲突（用另一台或排队）。

**验收**：test 只跑一次；主表可直接进报告。

### H10.5–12（valid 结果复核）

1. 校验 C 的 valid 提交包：433 个视频、帧名与输入一致、PNG 可解码、无缺失；
2. 记录 Codabench 返回的 J&F、J、Ḟ、disappear/reappear 分；
3. 与 baseline 对比，判断是否需要回滚/重交。

### H12–14（报告统计章节）

1. 写“实验设置、指标、主结果、消融、统计显著性、失败分析”；
2. 所有表格由脚本生成，不手抄；
3. 附复现命令与环境快照。

### H14–15.5（审计）

1. 防泄漏审计：确认推理时只读首帧 GT、未读逐帧 GT、未用 test 调参；
2. 随机抽查 5 个视频的指标重算；
3. 输出 `eval_audit.md`。

## 5. 防泄漏与可信度清单

- [ ] train 只用零样本模型；
- [ ] 逐帧 GT 只出现在评测阶段，不出现在推理目录；
- [ ] 任何“其他实例”信息只取首帧；
- [ ] dev 调参、test 只评价一次；
- [ ] 同一表格内 dtype/分辨率/协议一致；
- [ ] 短视频/零面积样本单独标注，不混入结论；
- [ ] 报告里区分“本地 train 分数”与“官方 valid 分数”。

## 6. 交付物

- 冻结的 S1/S2 dev/test 清单与统计；
- `results/<tag>/video_metrics.jsonl`、汇总 json/markdown；
- 主表、消融表、bootstrap CI、胜负分析；
- `eval_protocol.md`、`eval_audit.md`；
- 报告“实验与统计”章节初稿。
