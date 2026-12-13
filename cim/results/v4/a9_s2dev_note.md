# A9（首帧 anchor only）备注

A9 = 保守 V-CIM + global search，但禁止 recovery 后新增 anchor（`--vcim_anchor_add 1.1`），只使用首帧 anchor。

- S2 dev 上 **0 次实际切换**；
- 抽样检查 `0zp43ehc` 帧 00010/00050/00100，输出 PNG 与 B0（`/tmp/formal/dev_base`）**逐字节一致**；
- 因此 A9 的 J&F 与 B0 相同：**72.09**（未单独跑全量 eval）。
- 与 A3/A4/A5/A8 的 0 切换结果一致：保守 V-CIM 路径在 `vcim_tau_hi=0.5`、`delta=0.15` 下完全惰性。

详见 `round4_experiment_log.md` 4.11 与 `round4_research_report.md` 4.6。
