# 决策日志 v8（第8轮：FINALIZE 收口与交付）

> 规范：任何方法/阈值/划分/交付范围变更追加一条；记录日期、决策、证据、影响范围。
> 关联：`verimem_plan_v8.md`、`round8_research_report.md`、`round8_experiment_log.md`、`method_freeze_v8.md`、`v8_repro.md`。

## D001（2026-12-14）停止方法优化，第8轮转为 FINALIZE

- **决策**：停止“在固定 SAM2.1 + RCMS 上，用 training-free 记忆/候选/轻量验证模块把长期消失/重现 oracle 上限转化为可部署 valid 收益”的优化路线；第8轮不做新候选生成、selector、verifier、模板/ROI、训练或新 valid 提交。
- **证据**：
  1. 第4轮：Oracle per-object S2 dev +10.55 / reappear +28.74，但可部署 A6 71.60（−0.49）、A7 71.08（−1.01）；候选 ceiling 11.51%。
  2. 第5轮：困难视频候选 ceiling 约 70%，但最好 top-1 30.4%；GridVer val top-1 26%、hard5 22%；时序/颜色/DINO 链均负。
  3. 第6轮：no-GT 1,200 全量 340 事件 any-correct 62.6%，但 GT-dedup 泄漏（64.5%→no-GT hard5 4.3%）；no-GT metadata A→B top-1 19.4%、DINO patch 26.1%；增加训练事件（53→170）top-1 不变（22.6%→22.4%）。
  4. 第7轮：延迟锚点 oracle video J&F +5.47 / reappear +16.85（90/8/2）；self-anchor 仅 +0.59（约 11% oracle）；weak 117 事件可部署提案锚点仅 8/117=6.84%（oracle-best 9.4–12.0%），D3/D4 未通过。
  5. 官方 valid 自第3轮起最佳始终为 control 54.40（1104053）；CIM 53.58、TrustGate 54.07、v3 54.28 均未超过；任务评分 valid 仅 10 分，报告/展示/实现/创新占 90 分。
- **影响范围**：第8轮范围锁定为 canonical 重算与审计、定确定性素材、最终报告、复现包、展示准备；不再改变模型/阈值/数据划分。

## D002（2026-12-14）第8轮交付范围与红线

- **必须交付**：`round8_research_report.md`、`verimem_plan_v8.md`、`round8_experiment_log.md`、`decision_log_v8.md`、`method_freeze_v8.md`、`v8_repro.md`、`round8_audit.md`、`presentation_outline_v8.md`、`cim/viz/v8_final/`、`cim/results/v8/summary/`、README 更新。
- **红线**：
  - 不做新算法实验/不训练/不重跑 valid433/不提交新 valid 包；
  - control zip 保持只读，SHA256 必须为 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`；
  - 所有数字以 `cim/results/v8/summary/canonical_summary.json` 为准；v6 数字标注 report-sourced；
  - 定性素材必须标注 deployable 或 ORACLE DIAGNOSTIC，禁止把 GT-dedup 结果当可部署；
  - 所有展示数字必须能与报告/canonical 表互相追溯。

## D003（2026-12-14）canonical 审计与最终冻结

- **决策**：冻结 v8 交付物；新增审计脚本 `cim/experiments/v8/build_summary.py` 与 `make_tables.py`，从原始结果重算关键数字。
- **结果**：15 项检查全部 PASS（v7 E1 68/180、E2 +5.475/+16.845 与 90/8/2、E3 +0.586 与 45/22/33、E4a 8/117、E2/E3 诊断 223/117、v4 B0 72.09 / oracle 82.64 / A6 71.60 / A7 71.08、merged 655 gated 67.318 与规则 655/655 等）。详见 `cim/results/v8/summary/key_tables.md` 第 8 节与 `round8_audit.md`。
- **最终冻结口径**：官方 valid 最佳 = **control 54.40（submission 1104053）**；第二保险 baseline 54.35（submissions 1102402 / v3 a0.7 1104065）；不提交新 valid。
- **后续**：除非出现新外部资产（SAM3 权重/代码、强 ReID/检测/VLM、额外标注/训练预算）或评测目标改变，否则不再立项第9轮优化。
