# v8 最终定性素材说明（captions）

> 第8轮收口交付素材索引，配合 `cim/viz/v8_final/gallery.html`、`round8_research_report.md` 和课堂展示使用。
>
> 口径纪律：每张图/每个数字均标注 **deployable**（可部署推理结果）或 **ORACLE DIAGNOSTIC**（使用 GT 的诊断上限，非可部署方法）。所有数字以 `cim/results/v8/summary/canonical_summary.json` / `key_tables.md` 为准。

## A. 核心系统与整体结果

| ID | 文件 | 类型 | 内容 | 关键数字（已审计） |
|---|---|---|---|---|
| A1 | `../report_figs/fig0_method.png` | 方法框架 | CIM：正/负原型挖掘 + 竞争感知恢复 + 延迟负证据 | CIM v1 gate2 |
| A2 | `fig_v8_valid_trajectory.png` | 汇总图 | 7 次官方 valid 提交轨迹 | 最佳 control **54.40**（1104053）；baseline 54.35（1102402）；CIM 53.58；TrustGate 54.07；v3 a0.5 54.28；v3 a0.7 54.35 |
| A3 | `../report_figs/fig14_results_overview.png` | 汇总图 | 第1轮工作一页总览 | dev60 +0.28；test60b −0.03；S1 crowded dev −0.78；S2 reappear dev −0.08；rand200 +0.07 |
| A4 | `fig_v8_oracle_vs_deployable.png` | 汇总图 | S2 dev oracle 上限 vs 可部署变体 | B0 72.09；Oracle per-obj 82.64（+10.55）；Oracle delayed 77.57（+5.47）；self-anchor 72.68（+0.59）；A6 71.60（−0.49）；A7 71.08（−1.01） |
| A5 | `fig_v8_bottleneck.png` | 汇总图 | 候选天花板 vs 选择/锚点精度 | no-GT ceiling 62.6%；GT-dedup OOF 64.5%（泄漏）；v5 D8 30.4%；v6 DINO patch 26.1%；v6 metadata A→B 19.4%；v7 weak anchor 6.84%；门槛线 70% / 40% |
| A6 | `fig_v8_anchor_quality.png` | 诊断图 | v7 117 个 weak 事件可部署提案锚点 IoU 分布 | 仅 **8/117 = 6.84%** ≥0.5；mean IoU 0.0695 |
| A7 | `fig_v8_future_recovery.png` | 诊断图 | E1：180 个失败事件 baseline 后程恢复 | 5/10/20 帧内 50（27.8%）/63（35.0%）/68（37.8%）；hard5 7/15=46.7% |

## B. 典型场景定性展示（与 baseline 同帧对比）

| ID | 场景 / case | 文件 | 类型 | 说明与一句话结论 |
|---|---|---|---|---|
| B1 | 灾难 ID-switch 恢复正例：`36cc4055`（越野摩托群，目标极小） | `../report_figs/fig3_recovery_36cc4055.png`、`../report_figs/fig4_timeline_36cc4055.png`、`../v2_demo/36cc_compare.gif` | deployable（CIM） | B0 第 5–49 帧近全空；CIM 第 20 帧局部重检测恢复，J&F **1.25→16.44（+15.19）**；消融去负原型后增益完全消失，证明负证据是切换生效的必要条件 |
| B2 | 灾难恢复第二例：`2bc0bba4`（猴群，单目标，rand200） | `../report_figs/fig12_2bc0bba4_three.png`、`../report_figs/fig13_2bc0bba4_compare.gif`、`../v2_demo/2bc0_compare.gif` | deployable（CIM） | B0 30.04→CIM **50.43（+20.39）**；f4–f21 由 IoU 0.01–0.05 恢复至 0.61–0.86；后期仍存在误切换，收益重尾 |
| B3 | TrustGate 止损：`qhykjzwc`、`w17yj4f5` | `../v2_demo/qhykjzwc_three.png`、`../v2_demo/w17yj4f5_three.png`、`fig_v8_gate_decisions.png` | deployable（TrustGate） | CIM 全量开启在这两例分别回退（66.28→44.72、76.29→64.89）；TrustGate p=0.205/0.127 未标记，保留基线；655 合并 Gate 67.318 vs B0 67.261（+0.057），Gate−CIM +0.162 |
| B4 | “非空 ≠ 身份正确”失败案例：`f415f9ad`（兔群） | `../report_figs/fig6_f415f9ad_empty_vs_identity.png` | deployable（CIM） | 空预测率 0.98→0.18，但除 f2 外多数非空 mask 与 GT IoU≈0；J&F 仅 1.60→3.17；说明点 prompt 只能保证“分割出物体”，不能保证“是目标” |
| B5 | 极小目标 + 手遮挡失败案例：`4sjypulp` | `../report_figs/fig5_failure_4sjypulp.png` | 失败分析 | 目标面积约 0.4%，1/16 特征上不足 1–2 格；gate2 收紧门控后与 baseline 一致；代表 76.8% 重现面积 <0.5% 的困难来源 |
| B6 | 长期消失/重现上限：E2 延迟锚点 oracle（`l0ek62ei`、`uggvrwfr`、`czo7tdq5`） | `fig_v8_oracle_vs_deployable.png` + `cim/results/v7/metrics/oracle_delayed_s2dev.jsonl`（数据） | **ORACLE DIAGNOSTIC（非部署）** | S2 dev video J&F 72.09→**77.57（+5.47）**，reappear 45.74→**62.59（+16.85）**，90 胜/8 负/2 平，无 >2pt 跌幅；最好视频 l0ek62ei +36.43、uggvrwfr +27.46、czo7tdq5 +27.23 |
| B7 | 长期消失/重现可部署诊断：self-anchor（`1yywsruc` 最好 +12.71） | `fig_v8_future_recovery.png` + `cim/results/v7/metrics/self_anchor_s2dev.jsonl`（数据） | deployable diagnostic | S2 dev J&F 72.09→**72.68（+0.59，约 11% oracle）**，reappear +1.76，45/22/33；hard5 disappear **−2.38**，说明无缺席守卫时反向修复有幻觉风险 |
| B8 | 候选/身份瓶颈失败证据：0zp43ehc 尺度错误过自信 | `fig_v8_bottleneck.png`、`fig_v8_anchor_quality.png` 及 `round7_experiment_log.md` | 失败分析 | 模板提案中 SAM2 pred_iou 在错误尺度上可高达 0.95 而 IoU=0；pred_mask≥0.8 的 59 个 weak 提案仅 8 个 good（precision 0.136）；尺度/源选择不可用 pred_iou |
| B9 | 误切换与健康视频分布 | `../report_figs/fig7_delta_dev60_gate2.png`、`../report_figs/fig11_rand200_delta.png`、`../v2_demo/buckets.png` | deployable diagnostic | CIM 在 655 合并的分桶：<10% 桶 +0.47、[50,70) 桶 −0.46；TrustGate 将中高分段回退归零；收益集中、重尾 |

## C. 数据与口径索引

- Canonical 汇总：`cim/results/v8/summary/canonical_summary.json`
- 可读表格：`cim/results/v8/summary/key_tables.md`
- 审计记录：`round8_audit.md`
- 原始结果：`cim/results/v2/merged/`、`cim/results/v4/`、`cim/results/v5/diag/`、`cim/results/v7/`、第6轮远程路径见 `cim/results/v6/README.md`
- 第1/2轮定性原始 gallery：`../report_figs/gallery.html`、`../v2_demo/gallery.html`（离线单文件，可作为备份展示素材）
