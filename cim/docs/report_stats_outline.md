# 报告「实验与统计」章节提纲（初稿，B 负责，交给 A 汇总）

> 所有表格由 `cim/eval/` 脚本生成（`aggregate.py`、`bootstrap.py`、`leaderboard.py`），不手抄。
> 数字口径：train split 本地分数 vs valid 官方分数分开表述；object-level 与 video-level 分开。

## 1. 实验设置

- 硬件：3 × NVIDIA L20（45GB 显存）/ 8 核 / 62GB 内存；磁盘与 ossfs 说明。
- 数据：MOSEv2 train 3664 视频 / 7629 目标 / 304,017 帧（本地定量）；valid 433 视频 / 66,526 帧（仅首帧 GT，官方评分）。
- 模型：SAM2.1-Large 零样本（train 定量）；官方 MOSEv2 微调 Large MSS-LVT16（valid 提交）。
- 推理契约：只给第 0 帧 GT；逐帧 palette PNG；FP16；mask logits>0；多目标非重叠约束；原分辨率。
- 评测协议：官方 `metricsv2/score.py`，排除首末帧，J、Ḟ（bound_th=0.1，area 模式）、J&F；disappear/reappear 区间按 GT 可见性划分；证据：`docs/eval_protocol.md`。

## 2. 指标与子集

- 指标定义表（J、Ḟ、J&F、J&F_d、J&F_r、empty_pred_rate、pred_on_invisible_rate、id_switch_rate、margin_mean）。
- S1（small&crowded）与 S2（reappear）构造规则与冻结统计（见 `data/splits/split_stats.json`，SHA256）。
- 划分方式：按难度分层 + 哈希分半；dev 调参、test 单次评价。

## 3. 主结果（表 T1）

| 子集 | 方法 | J | Ḟ | J&F | J&F_d | J&F_r | id_switch 率 | empty_pred_rate |
|---|---|---|---|---|---|---|---|---|
| S1 dev | B0 | | | | | | | |
| S1 dev | B1 | | | | | | | |
| S1 dev | B2 | | | | | | | |
| S2 dev | B0/B1/B2 | | | | | | | |
| S1 test | B0/B1/B2 | | | | | | | |
| S2 test | B0/B1/B2 | | | | | | | |

- 每个数字附样本量（视频/目标）与口径（object-level）。
- test 表只在方法冻结后生成一次。

## 4. 消融（表 T2）

- 负记忆：开/关；AMG 候选：网格 vs 网格+AMG；延迟写入：开/关；自适应恢复：开/关；锚点提升：开/关。
- 同时报告：J&F、id_switch_rate、误切换帧（定性案例）。

## 5. 统计显著性（表 T3）

- 配对 bootstrap（视频级重采样 10,000 次，seed=42）：B2−B1 的 95% CI、p 值、逐视频胜/负/平。
- 符号检验作为稳健性补充。
- 不以单例/短视频下结论；<10 目标的子集单独标注。

## 6. 失败分析

- 长度分桶（≤30/31–60/61–100/101–200/201+）、目标数分桶、目标面积四分位上的 J&F。
- reappear 目标占比与重现段分数；empty_pred / pred_on_invisible 与 J&F 的 Spearman 相关。
- 典型失败案例（定性）：A/C 提供三联帧与记忆库时间线，B 提供对应逐视频 delta。

## 7. valid 官方结果

- Codabench 提交记录表：submission id、时间、J、Ḟ、J&F、J&F_d、J&F_r、提交标签（baseline/CIM/混合保险）。
- 与本地 train 结论的一致性讨论；Gate-3 判定。

## 8. 可信度与防泄漏

- 防泄漏清单（`eval_protocol.md` 第 8 节）+ 审计报告 `docs/eval_audit.md`（split SHA 校验、首帧输入 sanity、随机抽查复算误差）。
- 跨机一致性：B 端复跑 A 的 5 视频包，逐帧 IoU ≥0.999，指标差异 ≤0.03pt。
- dtype 记录：统一 FP16；BF16 历史结果单独标注。

## 附：待填清单（B 在 H12–14 提供）

- [ ] T1/T2/T3 最终数值与 CI
- [ ] 失败分析表与 top 改进/退化视频列表
- [ ] 审计报告
- [ ] 复现命令与环境快照
