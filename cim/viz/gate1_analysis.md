# dev60 cim_gate1 机制分析（C 从 A 的 `/tmp/dev60/cim_gate1/_cim_logs` + eval CSV 统计）

- 60 视频里 51 个触发过 redetect；总事件数远超切换数：**16 次 accepted switch**（score_redetect − score_default > switch_margin 0.15）。
- 全局：base_det J&F_new 0.5843 → gate1 0.5858（+0.0015）；有事件视频 mean +0.0018，无事件视频 0。
- 事件/切换分布（delta = gate1 − base_det J&F_new）：

| 视频 | ΔJ&F | redetect 事件 | accepted | empty(base→cim) |
|---|---|---|---|---|
| 36cc4055 | **+0.152** | 6 | 2 | 0.02→0.00 |
| f415f9ad | +0.016 | 5 | 1 | 0.98→0.18 |
| 098iji80 | +0.001 | 1 | 1 | 0.12→0.00 |
| 2461z6fp | +0.009 | - | - | - |
| 4sjypulp | **−0.063** | 9 | 2 | 0.14→0.10 |
| v0tdsk6c | −0.010 | 32 | 2 | 0.71→0.69 |
| 62c501f8 | −0.005 | 20 | 1 | 0.13→0.13 |
| 其余 | ~0 | 0–7 | 0–1 | - |

- 观察：
  1. redetect 触发很频繁（v0tdsk6c 32 次、62c501f8 20 次），但 switch_margin 把绝大多数拒掉了——保守策略有效，误切换只发生在极小目标/遮挡场景（4sjypulp、v0tdsk6c）。
  2. 收益高度集中：36cc4055 一个视频贡献 +0.152，其余正收益 ≤0.016。Gate-2 若看全体均值会被少数回退抵消。
  3. 日志在 `_cim_redetect` 里先 append 后判断 switch_margin，**event 不等于 accepted**；建议日志加 `"accepted": bool`（以及 n_neg / neg 来源），否则外部无法区分"触发"和"切换"。
- 可试的门控（只用无 GT 信号，阈值可用 dev60 扫）：
  - 提高小目标（last_area 小）时的 switch_margin；或要求 redetect 的 `p0_redetect − p0_default > δ` 与 `map_peak − map_default > δ2` 同时成立；
  - 要求 `empty_run > 0` 或默认 mask 的 `obj_score` 低于阈值才允许切换（36cc 的恢复正是 empty-run/低 obj_score 场景）；
  - 对 `area_ratio` 收紧到 [0.5, 2]（4sjypulp 的小目标事件 area_ratio 达 1.0–1.5 仍误切）。
- 建议报告口径：把 gate1 作为"保守负结果 + 一个强正例（36cc）+ 机制可解释"呈现；定性图上 36cc 的恢复链（frame 20/25/26）比均值数字更有说服力。
