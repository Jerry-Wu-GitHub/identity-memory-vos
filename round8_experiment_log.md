# 第8轮实验记录（FINALIZE：收口与交付）

> 日期：2026-12-14。性质：收口与交付轮；**无新算法实验、无新模型训练、无新 valid 提交**。
> 计划：`verimem_plan_v8.md`。最终最佳 valid：control **54.40（1104053）**，保持冻结。

## 0. 范围与红线

- 本轮仅执行交付工作：资产核对、canonical 结果重算与审计、最终定性素材与 gallery、最终报告、复现说明、展示大纲、冻结记录。
- 红线执行情况：未修改模型/阈值/数据划分；未运行推理/训练；未产生/提交新 valid 包；control zip 仅做 SHA256 校验（只读）。

## 1. E0：资产与状态核对（本地仓库）

- 核对 control zip：`cim/results/v3/valid433_control.zip` 大小 76,869,304 bytes，SHA256 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`，与历史一致；`valid433_v3.zip` SHA `a9ab6d4b...`、`valid433_v3_t070.zip` SHA `24a6fdae...` 与 v3 报告一致。
- 关键结果文件存在：`cim/results/v2/merged/merged_655_rows.jsonl`（655 行）、`cim/results/v4/metrics/*.jsonl`（14 个变体）、`cim/results/v4/diag/`、`cim/results/v5/diag/`、`cim/results/v7/{diag,metrics,proposals}/`、`cim/submissions/records/`。
- 说明：
  - v6 候选/verifier 原始 JSONL 不随仓库分发（仅 `cim/results/v6/README.md`），第6轮数字在 canonical 表中标注 report-sourced；
  - `cim/submissions/records/submit_1102351.json` 是 TrustGate 的一次早期 Submitting 记录；各报告/提交日志中的最终 TrustGate 官方 id 为 1102394（54.07），以报告/提交日志为准（审计表已注明）。
- 既有定性素材存在：`cim/viz/report_figs/`（fig0–fig14、gallery.html）、`cim/viz/v2_demo/`（36cc/2bc0/qhy/w17 三联帧与 GIF、buckets.png、gallery.html）。

## 2. E1：canonical 重算与审计（G1 通过）

- 新增脚本：
  - `cim/experiments/v8/build_summary.py`：从原始 JSONL/JSON 重算全部关键指标，写出 canonical 表与哈希；
  - `cim/experiments/v8/make_tables.py`：渲染可读 Markdown 表。
- 输出：`cim/results/v8/summary/{canonical_summary.json,key_tables.md,metrics_table.csv,asset_hashes.json}`。
- 审计检查 15/15 PASS：
  - v7 E1 recovered_20 = 68/180（37.8%）；
  - v7 E2 video J&F Δ +5.475、reappear Δ +16.845、90/8/2；E2 diag 340/340 repaired；
  - v7 E3 video J&F Δ +0.586、45/22/33；diag repaired/skipped 223/117；
  - v7 E4a saved anchor 8/117（6.84%）、mean IoU 0.0695；probe weak oracle-best mask 9.4% / point 12.0%；
  - v4 B0 72.09、Oracle per-object 82.64、A6 71.60、A7 71.08；bootstrap 原始 JSON 核对；
  - merged 655：B0 67.261 / CIM 67.156 / Gate 67.318；门控规则与 flags 655/655 一致。
- 口径说明核对：v4 与 v7 object-level 数字区分（v4 oracle object 87.38/77.61；v7 delayed oracle object 84.90/68.05；self-anchor object 82.38/57.13）；所有 oracle/GT-dedup 已标注，不得作为可部署结果。

## 3. E2：最终定性素材（G2 通过）

- 新增脚本 `cim/experiments/v8/make_final_viz.py`，生成 6 张汇总/诊断图到 `cim/viz/v8_final/`：
  - `fig_v8_valid_trajectory.png`
  - `fig_v8_oracle_vs_deployable.png`
  - `fig_v8_bottleneck.png`
  - `fig_v8_anchor_quality.png`
  - `fig_v8_gate_decisions.png`
  - `fig_v8_future_recovery.png`
- 新增 `cim/viz/v8_final/captions.md`（完整图注与口径）、`cim/viz/v8_final/gallery.html`（离线单文件，引用新建图与第1/2轮关键三联帧/GIF）。
- 覆盖案例：
  - 正例：36cc4055（GT/B0/CIM 三联帧 + 时间线 + GIF）；2bc0bba4（三联帧 + GIF）；
  - TrustGate 止损：qhykjzwc、w17yj4f5（三联帧 + 门控决策图）；
  - 失败/边界：f415f9ad（非空≠身份正确）、4sjypulp（极小目标+遮挡）；
  - 长期消失/重现诊断：E2 oracle（+5.47/+16.85）、E3 self-anchor（+0.59，hard5 disappear −2.38）、E1 future recovery、E4a 锚点质量（8/117）；
  - 整体结果：valid 轨迹、655 合并 buckets、$\Delta$J&F 分布。
- 所有图/表标题标注 deployable vs ORACLE DIAGNOSTIC；未把 oracle 作为可部署结果展示。

## 4. E3–E5：报告、复现包与展示（G3/G4/G5）

- `round8_research_report.md`：期末最终报告（任务、方法八轮、实验设置、定量、定性、失败分析、结论、设备/分工/时间线、复现与资产、参考文献、负结果清单）。
- `v8_repro.md`：八轮复现总入口与 v8 重算/出图命令。
- `method_freeze_v8.md`：最终冻结系统/参数/资产/结论。
- `decision_log_v8.md`：D001 停止优化、D002 交付范围与红线、D003 审计与冻结。
- `presentation_outline_v8.md`：8–10 分钟课堂展示大纲、讲稿、Q&A 备忘。
- `README.md`：更新八轮总览、v8 文件索引与最终结论。

## 5. E6：最终审计与冻结（G6）

- 独立审计记录 `round8_audit.md`：数字重算 15/15 PASS、哈希核对、链接/路径检查、口径检查、无新 valid 提交确认、遗留差异说明（v6 report-sourced、TrustGate record 1102351 vs report 1102394）。
- 最终冻结：`cim/results/v8/summary/asset_hashes.json` 记录关键资产与全部 v8 交付文档哈希；control zip 保持 `533bb42d...`。
- 最终结论：**best valid = control 54.40（1104053）；停止方法优化；交付报告/定性/复现/展示。**
