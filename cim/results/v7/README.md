# 第7轮（BRIDGE）结果目录

> 对应 `verimem_plan_v7.md`、`round7_experiment_log.md`、`round7_research_report.md`。
> 本轮为诊断性实验，不用于 valid 提交；control **54.40（1104053）** 保持。
> 逐帧预测（`/tmp/v7/*`）与大体积中间数据不随仓库分发；可由 `v7_repro.md` 中的命令重建。

## 目录

| 路径 | 内容 |
|---|---|
| `diag/future_recovery.json` | E1：340 事件逐帧 IoU、20 帧内恢复、按缺席/面积分层汇总 |
| `diag/oracle_delayed_s2dev.jsonl` | E2：340 事件延迟锚点 t_a、anchor IoU、修复状态 |
| `diag/self_anchor_s2dev.jsonl` | E3：340 事件自锚点选择/跳过记录 |
| `diag/oracle_delayed_hard5.jsonl` / `self_anchor_hard5.jsonl` | hard5 pilot 记录 |
| `diag/gain_oracle_hard5.json` / `gain_self_hard5.json` | hard5 事件级增益分析 |
| `metrics/oracle_delayed_s2dev.jsonl` | E2 S2 dev 100 视频官方指标（object/video 明细） |
| `metrics/self_anchor_s2dev.jsonl` | E3 S2 dev 100 视频官方指标 |
| `metrics/oracle_delayed_hard5.jsonl` / `self_anchor_hard5.jsonl` / `base_hard5.jsonl` | hard5 指标 |
| `metrics/summary_*.json` | `aggregate.py` 汇总（object_level / video_level） |
| `metrics/comparison_summary.json` | 本轮关键对比数字（由 `compare_eval.py` 输出整理） |
| `proposals/proposal_probe_s2dev.json` / `proposal_probe_hard5.json` | E4a 模板提案逐事件 IoU/分数（oracle-best 上限） |
| `proposals/proposal_anchors_first_s2dev.json` | E4a 可部署保存脚本的 117 weak 锚点元数据 |
| `proposals/anchors_first/*.png` | E4a 117 个 weak 事件锚点 mask（诊断，不用于 valid） |
| `proposals/*.log` | 提案 probe / 保存脚本日志 |

## 关键数字

- E1：失败事件 20 帧内恢复 68/180（37.8%）；hard5 7/15（46.7%）。
- E2：S2 dev video J&F 72.09→77.57（+5.47），reappear 45.74→62.59（+16.85）；object J&F 82.07→84.90（+2.83），reappear 56.01→68.05（+12.04）；90 胜/8 负/2 平；无 >2pt 跌幅。
- E3：S2 dev video J&F 72.09→72.68（+0.59，约 11% oracle）；hard5 J&F +0.12、disappear −2.38；223 repaired / 117 skipped。
- E4a：baseline anchor≥0.5 223/340（65.59%）；weak 117 事件中可部署提案 anchor≥0.5 仅 8/117（6.84%）；oracle-best 提案上限 9.4–12.0%。
