# 报告插图素材与说明（C 提供，v2 / gate2）

所有图由 `cim/viz/*.py` 生成。数据：MOSEv2 valid 15（homework）与 A 的 dev60 train 子集；模型：SAM2.1-Large（train 零样本 / valid 官方微调）。

| 图 | 文件 | 内容 | 关键数字 |
|---|---|---|---|
| 1 | fig1_mining_examples.png | 首帧 AMG 竞争候选（火烈鸟/考拉人群/豚鼠群），绿=目标，彩色=top-8 竞争者 | 15 valid 20 target、163 竞争者，自检 0 error |
| 2 | fig2_crop0_vs_crop1_36cc.png | 极小目标 AMG 候选：crop0 vs crop1 | 36cc 候选 2→7、top1 0.293→0.562；8jsm 0.483→0.688；lcgc 0.604→0.665 |
| 3 | fig3_recovery_36cc4055.png | 三联帧 GT/base/CIM（gate2） | base 5–49 帧几乎全空；CIM 20 帧恢复、26 帧 IoU 0.63；J&F 1.2→16.4 |
| 4 | fig4_timeline_36cc4055.png | gate2 redetect 事件时间线（score/map/p0/neg/area/empty） | 6 次触发、2 次被接受；30/32/48 帧被拒 |
| 5 | fig5_failure_4sjypulp.png | 附录：gate1 早期版本退化案例（薯条+手遮挡） | gate2 已修复（与 base 完全一致） |
| 6 | fig6_f415f9ad_empty_vs_identity.png | 兔群：空预测抑制 vs 身份恢复 | empty 0.98→0.18，但多数非空帧 IoU≈0（“非空≠身份正确”） |
| 7 | fig7_delta_dev60_gate2.png | dev60 逐视频 ΔJ&F（gate2−base） | 56/60 完全不变；36cc +15.2、f415 +1.6、2461z6fp +0.85；v0tdsk6c −1.0 |
| 8 | fig8_36cc4055_compare_gate2.gif | 36cc 逐帧左右对比（左 base 红 / 右 CIM 绿） | 课堂展示用 |

## 总数字（A 的 dev60 gate2，FP16，官方 metricsv2）

- J&F_new: base_det 58.43 → CIM gate2 58.71（+0.28 pt）；reappear 42.17→42.71。
- 60 个视频里 56 个逐帧完全一致；1 个大幅改善（36cc +15.19）、1 个中等改善（f415 +1.57）、1 个小改善（2461z6fp +0.85）、1 个轻微回退（v0tdsk6c −1.04）。
- 结论：保守竞争记忆 + 局部重检测能在灾难性 ID-switch 上"救回"目标，且几乎不伤普通视频；整体均值提升有限（Gate-2 +1.0 未达成），报告按"机制负结果 + 强定性案例"呈现。

## 复现命令

```bash
# 竞争候选（fig1/fig2）
python cim/viz/first_frame_panel.py --videos 2smf7uq9 msinig6m q0sizv6m --scale 0.45
python cim/viz/first_frame_panel.py --cache cim/mining/out_crop1 --data <train_fail5> \
  --videos 36cc4055 --out <...>/viz_train

# 三联帧（fig3/6）
python cim/viz/three_panel.py --video 36cc4055 --frames-dir <JPEGImages/36cc4055> \
  --gt-root <Annotations> --baseline <base_det/36cc4055> --ours <cim_gate2/36cc4055> \
  --frames 0,10,20,26,30,40 --palette-gt --scale 0.45 --out fig3.png

# 时间线（fig4）
python cim/viz/memory_timeline.py --log <_cim_logs/36cc4055.json> --obj 1 --out fig4.png

# 左右对比 GIF（fig8）
python cim/viz/side_by_side_gif.py --frames-dir <...> --left <base> --right <cim> \
  --obj 1 --scale 0.4 --fps 8 --out fig8.gif
```

## rand200 无偏测试与 2bc0bba4 案例（2026-12-11 增补）

- **fig11_rand200_delta.png**：200 个随机视频（seed=7，排除 dev60/test60b，长度 20–200）的逐视频 ΔJ&F（CIM gate2 − base）。均值 +0.065 pt、中位 0、std 1.53；185/200 逐字节不变；4 个 >+0.5，7 个 <−0.5；重尾极强。大赢：2bc0bba4 +20.39、6h5spx9m +4.19；大输：iiglgzg7 −3.40、tn51p50p −3.28。
- **fig12_2bc0bba4_three.png**：猴群案例（2bc0bba4，rand200 最大赢）。三联帧 GT|base|CIM（f0/9/13/18/25/32）。
  - 逐帧 IoU：f4–f21 baseline 崩到 0.01–0.05，而 CIM 保持 0.61–0.86（f18 0.84、f20 0.82）；均值 0.233→0.447。
  - 代价：f32（base 0.90 → CIM 0.002）与 f46（0.87→0.05）出现错误切换；f15/f35–45 两者都失败（目标被遮挡/出画）。
  - 结论：典型的"重尾收益 + 局部错误切换"；与 36cc 的恢复链互补（不同视频、不同外观）。
- **fig13_2bc0bba4_compare.gif**：左右对比动画（左 base 红 / 右 CIM 绿）。
- 数据来源：A 的 `/tmp/rand200`（视频/GT/base_det/cim_gate2）；评测 CSV 在 `/mnt/workspace/lan/dev60_results/rand200/{base,cim_gate2}.csv`。

## 最终口径（2026-12-11 06:10，按 A 的正式 S1/S2 dev 结果）

- **目标场景修正为"灾难性轨迹丢失的按需恢复"**，不是拥挤场景的通用提分器。
- 正式外部评测（gate2，官方 metricsv2，冻结 dev 188）：
  - S1 crowded dev：B0 51.02 → CIM **50.24（−0.78）**，8 胜 / 19 负；
  - S2 reappear dev：B0 72.09 → CIM 72.02（−0.08）。
- 条件分析（488 视频去重）：基线 J&F<10% 的 33 个视频平均 **+0.48**（36cc +15.19、2bc0 +20.39 主导）；50–70% 的视频 **−0.38**。默认全量开启会在健康视频上错误切换；需要失败检测器决定是否调用。
- 因此 gallery 中 36cc/2bc0 作为"何时有效"的核心证据，S1 −0.78 作为"何时有害"的正式反证；valid 54.33 是**基线管线**的成绩，CIM 增量以 o1 官方分为准。

## valid 官方分最终结果（2026-12-11 06:30）

- 纯自推 baseline（o0，官方 Large+RCMS）：**J&F_new 54.33**（id 1099071）——与官方 README 54.4 一致。
- 纯自推 CIM gate2（o1，grid-only，全量默认开启）：**J&F_new 53.58**（id 1099256）→ **−0.75 vs baseline**。
- 这与 S1 crowded −0.78、test60b −0.03 一致：**默认全量开启 CIM 在广泛数据上净回退**；仅在灾难性丢失的极少数视频上有大收益（36cc/2bc0），需要失败检测器门控。
- o1−o0 的差异也包含 final src 与旧 core 的数值差异（TF32 设置），但方向与 S1/test 一致，结论稳健。

## 结果总览图

- `fig14_results_overview.png`：一页汇总（valid 54.33 / CIM 53.58；dev60 +0.28；test60b −0.03；S1 −0.78；S2 −0.08；rand200 +0.07）与最终定位，可用于课堂展示或报告摘要配图。
