# 第5轮实验脚本（TRACE / GridVer）

> 这些脚本在三台 L20 机器上执行；路径默认 `/mnt/workspace/cv_group` 与 `/tmp`，数据/权重为外部资产。
> 结论与数字见 `final_report.md`、`round5_experiment_log.md`、`decision_log_v5.md`。

| 脚本 | 用途 |
|---|---|
| `d1_events_json.py` | 事件级候选天花板：340 个 GT 重现事件与多尺度候选 npz 对齐 |
| `make_pool_events.py` / `filter_events.py` | 从 628 pool GT 生成重现事件；按分片过滤 |
| `d2_template_probe.py` | 模板 NCC + mask prompt 候选（last-seen 模板、局部半径、CCOEFF） |
| `d2_grid_probe.py` / `d2_grid_roi_probe.py` | 全帧 / ROI 放大 dense point grid 候选 |
| `d3_candidate_bank.py` / `d3_bank_iver.py` | 候选 bank（grid/ROI/template/default_refine）+ 特征 / IVer 评分 |
| `trace_probe_run.py` | 在视频预测器内部生成 dense grid 候选（trace_probe 钩子） |
| `trace_probe_score.py` / `trace_probe_desc_analysis.py` | 对 trace probe 候选做 IVer/描述子分析 |
| `selector_v4_eval.py` | 第4轮 candidate selector 在 grid 候选上的迁移评估 |
| `make_image_grid.py` | 628 pool / S2 dev 的 image-grid 候选数据引擎（训练 GridVer 用） |
| `train_gridver.py` | GridVer 训练（IVer 输入 + pred_iou/面积/距离扩展） |
| `eval_gridver.py` | GridVer 在指定 npz 目录上的 top-1/top-k 评估 |
| `patch_trace_probe.py` / `patch_trace_method.py` / `trace_method.txt` | 给远程 `sam2_video_predictor.py` 打 trace_probe 钩子（默认关闭） |

## 说明

- `trace_probe` 钩子默认关闭；未打补丁的环境不受影响。远程实际导入的模块可能是 `/tmp/sam2_rcms_dev/sam2`（m1）或 repo 路径（m2/m3），需按机器 patch。
- `make_image_grid.py` 输出每个视频一个 npz（frames/objs/points/areas/bboxes/cents/preds/obj_scores/iou_heads/ious/descs/anchors/anchor_areas/meta），供 `train_gridver.py` 直接读取。
- 第5轮没有产生可提交的 valid 方法包；control 54.40 保持。
