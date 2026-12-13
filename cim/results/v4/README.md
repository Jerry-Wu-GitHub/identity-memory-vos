# v4 results（VeriMem-R 诊断）

本目录只包含第4轮的**指标/诊断 JSON**，不包含逐帧预测 PNG 与提交 zip；预测目录在实验机的 `/tmp/v4`，可按 `v4_repro.md` 重建。

## metrics/

| 文件 | 内容 |
|---|---|
| `base_s2dev.jsonl` | S2 dev 基线（零样本 SAM2.1-L）逐视频/目标指标 |
| `oracle_perobj.jsonl` | per-object GT re-init oracle（+10.55） |
| `oracle_min5.jsonl` | 仅缺席≥5 帧的 per-object oracle（+6.06） |
| `oracle_allevent_allobj.jsonl` | 旧 all-object 清理 oracle（+9.78） |
| `raw_only.jsonl` / `raw_full.jsonl` | raw 候选 + IVer，τ=0.5 |
| `raw_only_t08.jsonl` / `raw_full_t08.jsonl` | raw 候选 + IVer，τ=0.8 |
| `ms_sel_full.jsonl` | 多尺度 + selector + W=3（A6，−0.49） |
| `a3_s2dev.jsonl` / `a4_s2dev.jsonl` / `a5_s2dev.jsonl` / `a7_s2dev.jsonl` / `a8_s2dev.jsonl` | S2 dev 消融 A3/A4/A5/A7/A8 |

> A9（首帧 anchor only）无逐视频 eval：0 切换，抽样 PNG 与 B0 逐字节一致；见 `a9_s2dev_note.md`。
> 所有指标为 video-level 汇总，口径与 `eval_protocol.md` 一致；详细数字见 `round4_research_report.md`。

## diag/

- `s2dev_events.json` / `s2dev_reappear_*_worst.json`：重现事件与最差案例；
- `oracle_*_analysis.json`：oracle 聚合/分桶/胜负；
- `candidate_stats.json`：单视频候选 precision/recall；
- `s2dev_candidate_ceiling.json` / `s2dev_multiscale_ceiling.json`：全量候选天花板；
- `ms5_*`：5 个困难视频的多尺度/selector 统计；
- `bootstrap_*.json`：配对 bootstrap；
- `d5_valid15_behavior.json`：官方 valid15 行为；
- `a7_analysis.json`、`ms_sel_full_analysis.json`：可部署变体分析。

## 关键结论

- Oracle per-object：**82.64（+10.55）**，reappear **74.48（+28.74）**。
- 候选天花板：1/16 **6.18%** → 多尺度 **11.51%**（全量 S2 dev）。
- A6 多尺度+selector+W=3：**71.60（−0.49）**；A7 +repair：**71.08（−1.01）**。
- 保守 V-CIM（A3/A4/A5/A8/A9）：**72.09，0 切换**。
- 最佳 valid 仍为 **control 54.40（1104053）**；本轮未提交 valid。
