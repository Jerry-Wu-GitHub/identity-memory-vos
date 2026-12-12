# AMG 竞争者增量：A/B 记录（旧 RCMS-dev 代码，训练侧零样本 L）

设置：train 5 个灾难视频（36cc4055/e7b34ab6/f415f9ad/qk2ikdec/vv8s8pcq），SAM2.1-L 零样本，FP16，官方 metricsv2 的逐帧 J（首末帧除外），RCMS-dev 代码（含 memory/readout，尚无 A 新版的 redetect）。
条件 A（grid）：CIM 只有网格 hard-negative（8 个）。
条件 B（grid+AMG）：额外加入本机 AMG 首帧竞争候选（每目标 ≤8 个，来自 `mining/out`）。

## 结果

| 视频 | frames | A: J | B: J | 预测 mask 逐帧完全一致？ | 备注 |
|---|---|---|---|---|---|
| 36cc4055 | 53 | 0.0003 | 0.0003 | 是（0/53 帧不同） | 目标跟踪错误，AMG 候选仅 2 个 |
| f415f9ad | 46 | 0.0162 | 0.0162 | 是（0/46） | restore 判定受负原型影响，但未改选 |
| qk2ikdec | 76 | 0.0491 | 0.0491 | 是（0/76） | 同上 |
| e7b34ab6 | 275 | 0.0400 | 0.0400 | 是 | - |
| vv8s8pcq | 21 | 0.0000 | 0.0000 | 是 | 无 CIM 日志（未触发多候选歧义） |

内部状态差异（36cc4055, frame 1 例）：错误顺序时 s_neg=0.66/restore=True；正确注入 AMG 后 s_neg=0.82/restore=False（更保守）。

## 结论（给 A/B）

1. 在旧 RCMS-dev 的 "逐帧多候选改选" 路径上，AMG 竞争原型只改变 s_neg/restore 标志，**没有改变最终 mask**；因此当前版本 AMG 候选的增量主要体现在"减少误恢复"，而不是提分。
2. AMG 候选真正可能有增益的路径是 A 新版 **redetect 门控**（用 s_pos/s_neg margin 决定是否局部重检测）：负原型越强，重检测越保守。建议 A 的 dev60 A/B 专门比较：
   - B1' = grid-only 负原型 + redetect
   - B2' = grid + AMG + redetect
   指标看 J&F、误切换率、以及 hard 视频的恢复帧数。
3. 对拥挤场景（多 GT 实例 / sim_top1>0.7）AMG 候选质量最好；对单目标场景（c8lutf29 等）top-8 混入背景，建议按 crowd 统计分层启用。

## 补充实验：极小目标需要 crop_n_layers≥1（C 的改进建议）

固定其它 AMG 参数，仅把 `crop_n_layers` 0→1，对三个小目标视频重跑首帧挖掘（同一套过滤/相似度规则）：

| 视频 | 目标面积 | 候选数 crop0→crop1 | top-1 sim crop0→crop1 | 耗时 crop0→crop1 |
|---|---|---|---|---|
| 36cc4055（摩托群） | 212 px / 0.04% | 2 → 7 | 0.293 → **0.562** | 1.3s → 3.8s |
| 8jsm23a7（麻将+手） | 2761 px / 0.13% | 15 → 29 | 0.483 → **0.688** | 1.1s → 4.4s |
| lcgc29va（车站） | 947 px / 0.04% | 22 → 69 | 0.604 → 0.665 | 1.2s → 4.3s |

可视化对比（`out_crop1/viz_train/36cc4055_obj1.png`）：crop1 下 top-8 覆盖了画面中另外两辆摩托（top-1 sim 0.562），而 crop0 只有 2 个背景候选（0.293）。
建议：对目标面积 <1% 的视频使用 crop_n_layers=1（或 ROI 放大） mining；对普通视频保留 crop0 以节省时间。该改动只影响竞争者挖掘，不改变 A 的推理器接口。
