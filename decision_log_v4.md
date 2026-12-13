# 决策日志 v4（第4轮：VeriMem-R 诊断与候选生成）

> 规范：任何代码/阈值/划分变更追加一条；记录日期、决策、证据、影响范围。
> 关联：`verimem_plan_v4.md`（计划）、`round4_experiment_log.md`（实验记录）、`method_freeze_v4.md`（冻结）、`v4_repro.md`（复现）。

## D001（2026-12-13）Gate-0 环境与资产

- m1：`/tmp/venv-cim`、`/tmp/formal377`（367 视频帧+GT）、`/tmp/valid_all`、`/tmp/v3`、官方模型/零样本 L 权重可用。
- m2：重建 `/tmp/venv-cim`；从 train 分卷抽取 367 个 S2/S1 dev+test 视频到 `/tmp/formal377_m2`（7.3GB）；上传 IVer-D；同步代码。
- m3：venv 已建；未放数据/权重，本轮未参与主实验。
- 修复：m2/m3 原 `iverlib.py` 为 1080 维 v1b 版本，替换为 m1 的 1078 维版本。

## D002（2026-12-13）S2 dev 作为本轮 dev；test/valid 冻结

- S2 dev（100 视频/218 目标/13,481 帧）作为第4轮开发集；第2轮曾作为一次性 test，本轮明确改为 dev，结论只作为 dev 结果。
- S2 test/S1 test/test60b/rand200 未运行；valid433 未提交。
- 原因：G2/G3 未通过（见 D009），按计划不进入 test/valid。

## D003（2026-12-13）D1/D4：重现统计

- 340 个重现事件；缺席长度 mean/median/p90 15.2/4.5/55；重现目标面积 mean 0.53%、median 0.13%、76.8% <0.5%；基线重现帧 IoU mean 0.383、52.9% <0.1；缺席帧空率 88.2%。
- 结论：长消失/重现是真实短板；极小目标占主导。

## D004（2026-12-13）D2：Oracle GT re-init（不是可部署方法）

- 全部事件、清空所有目标记忆：J&F 72.09→81.87（+9.78），reappear +28.16。
- 全部事件、仅清空当前目标记忆：72.09→**82.64（+10.55）**，reappear +28.74；70 胜/5 负。
- 仅缺席≥5 帧、per-object：72.09→78.15（+6.06），reappear +18.62；44 胜/5 负。
- 结论：per-object 记忆修复是必要条件；长缺席贡献约 57% 增益；短闪烁也贡献约 4.5 点。

## D005（2026-12-13）可部署重捕获：负结果

- V-CIM 全局/局部重捕获（IVer-D accept 0.5）：0zp43ehc/3k6x255n/3up9ulso 均 0 接受（max v_cand 0.23–0.36）。
- 降 τ 到 0.30：0zp43ehc 接受 2 个错误候选，J&F 49.44→26.71（−22.73）。
- 原始 CIM 候选+IVer accept 0.5：S2 dev raw-only 70.19（−1.90），raw+refine+template 70.99（−1.10）；τ=0.8 分别 71.51（−0.58）/71.94（−0.15），仅止损。
- 结论：单帧候选/绝对阈值不可安全切换。

## D006（2026-12-13）候选生成：多尺度（1/16+1/8+1/4）

- 5 个困难视频：any-correct trigger 16.1%→34.1%；候选 969→4,845。
- 全量 S2 dev：any-correct trigger 6.18%→**11.51%**；候选 89,565、正确 3,421（3.82%）。
- 结论：多尺度候选是必要组件，但全量 88.5% 的 trigger 仍无正确候选。

## D007（2026-12-13）Candidate selector

- 628 pool verifier-val 189 视频拆 133/56；9,348/3,918 候选，正例 2.75%/2.91%。
- Logistic（11 维）：val AUC 0.868（IVer 0.837）；top-1 recall 61.7%（49.4%），top-1 precision 3.8%（3.1%）。
- 5 困难视频多尺度：selector 触发 t=0.8/0.9 precision 55.9%/61.5%，recall 30.0%/21.8%。
- 结论：selector 改善排序，但不能改变候选基础 precision。

## D008（2026-12-13）W=3 时序确认

- 5 困难视频：多尺度+selector 无确认时 5s7 −13.7、zlxq −16.8、e3dcd −8.9；加 W=3（面积比 0.5–2、质心位移≤0.2、frame gap≤4）后全部挡住，均值 59.59（+0.08）。
- 全量 S2 dev：71.60（−0.49），1 胜/5 负；`ntx3bu3p` −32.45、`toff20or` −13.65 为持续性误切换，W=3 未挡住。
- 结论：时序确认可挡瞬时误检，不能解决持续性高置信误检。

## D009（2026-12-13）Gate 判定：不进入 test/valid

- G0 通过；G1（oracle）通过；G2/G3 未通过（多尺度+selector+W=3 在 S2 dev 为 −0.49，无正收益）。
- 按计划 Gate-3/Gate-4：不运行 S2/S1 test、test60b、rand200；不提交 valid433；保留 **control 54.40（submission 1104053）** 为最佳，baseline 54.35 为第二保险。
- 本轮不产生新的 valid 分数；不修改 leaderboard。

## D010（2026-12-13）D5：官方模型 valid15 行为

- 官方 Large MSS-LVT16 + RCMS 在 valid15 上 `vcim_stats_only`；无逐帧 GT，只做行为观察。
- 高空的视频：amfdu83t 95.7%、c8lutf29 97.8%、r13u5z4y 88.6%、msinig6m 66–77%、4f98052b obj1 67.4%、pe0d85lk obj1 67.2%、q0sizv6m obj2 95.1%；最长连续空 18–87 帧。
- 结论：官方 valid15 同样存在长缺席/重现失败；D5 只作行为证据。

## D012（2026-12-13）S2 dev 消融 A3–A9

- A3（V-CIM tau 0.5）：72.09，0 切换；A4（+写冻结）：72.09，0 切换；A5（+global anchor）：72.09，0 切换；A8（−负原型）：72.09，0 切换；A9（首帧 anchor only）：72.09，抽样 PNG 与 B0 逐字节一致。
- A6（多尺度+selector+W=3）：71.60（−0.49）；A7（A6+raw repair）：**71.08（−1.01）**，repair 伤 5s7（−24.8）与 o5w9z7uf（−25.5）。
- A10（1/8/1/4）已包含在 A6 多尺度中，未单独拆出。
- 结论：保守 V-CIM 路径安全但惰性；唯一会切换的 A6 为负，A7 repair 更差；Oracle 82.64 为上限。

## D011（2026-12-13）交付与复现

- 代码：`cim/core` 加入 `verimem_*`、`cim_multiscale_candidate`、`cim_selector_json`、`cim_confirm_w` 等开关；关闭时回退 B0。
- 结果：`cim/results/v4/metrics/`、`cim/results/v4/diag/`；实验记录 `round4_experiment_log.md`。
- 权重：IVer-D、官方 IVer v3、gate_final、candidate selector；SHA 与路径见 `v4_repro.md`。
