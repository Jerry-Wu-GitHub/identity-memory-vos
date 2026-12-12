# CIM 评测结果（统一口径）

目录按数据集分组；**以子目录文件为准**，顶层旧 CSV 已废弃（早期命名冲突）。

- dev60/：20 hard + 40 normal，调参集
  - base.csv, cim_gate2.csv
- test60b/：16 hard + 40 normal，独立测试（未调参）
  - base.csv, cim_gate2.csv（报告使用）
  - cim_adaptive_negative.csv（未采纳的小目标修正，含 qo95ddar 回归，仅作负结果）
- rand200/：200 个随机视频，无偏测试
  - base.csv, cim_gate2.csv
- ablations/：dev60 消融
  - readout.csv（逐帧竞争读出）
  - noneg.csv（去负原型）
  - noanchor.csv（去 anchors）
  - gate1_loose.csv（宽松门控）

所有 CSV 为逐视频 J/F/J&F/reappear/disappear；官方 metricsv2，首末帧不计。
