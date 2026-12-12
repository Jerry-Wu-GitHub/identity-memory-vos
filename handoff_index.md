# B/C 机器产物同步清单

通过 2001 端口文件管理器服务（m2 = 实验员B，m3 = 实验员C）拉取到本机：
- `handoff_b/`（4.9M）：B 的评测与冻结清单
- `handoff_c/`（69M）：C 的挖掘/提交代码、日志与定性素材
- 同时已合并进原接口骨架 `cim/{eval,cim/data/splits,mining,viz,submissions,results,docs}`，现在这些目录不再为空。

## handoff_b/cim/

| 路径 | 内容 |
|---|---|
| `cim/data/splits/` | S1/S2 候选池、dev/test 冻结清单（s1_dev/s1_test/s2_dev/s2_test/dev_union/test_union）、统计 |
| `eval_protocol.md` | 官方评测协议（FP16、首末帧、指标、防泄漏） |
| `decision_log.md` | B 的决策记录 D001–D00x |
| `report_stats_outline.md` | 报告统计章节提纲 |
| `eval/` | 指标、聚合、bootstrap、ID-switch、防泄漏审计、官方 metricsv2/score.py |
| `tools/` | 分卷抽取、推理入口、子集准备脚本 |
| `results/dev_b0_zs_l/` | B 的 S1/S2 dev B0 逐视频指标（video_metrics.jsonl + 汇总） |
| `results/history_baseline/` | 历史 SAM2.1 基线逐视频指标与失败分析 |
| `results/h0_verify/`、`h1p5_b0_vs_history.json` | 指标实现一致性/历史基线对照记录 |

## handoff_c/cim/

| 路径 | 内容 |
|---|---|
| `DELIVERABLES_C.md` | C 的交付说明 |
| `mining/` | AMG 缓存代码、schema、QC 报告、S1 crowding 统计、各缓存 manifest |
| `viz/` | 三联帧/GIF/时间线脚本；`viz/report_figs/gallery.html` 及 18 张报告图（含 36cc/2bc0/4sjypulp/f415、消融、rand200 分布） |
| `submissions/` | Codabench 提交代码、`submission_log.md`、`records/submit_*.json`（含 o0 54.33、o1 53.58 等原始返回） |
| `results/` | presence 阈值扫描 CSV、S1 crowding CSV |
| `handoff_a/core/` | C 保存的 A 的 gate2 代码包（run_batch/test_infer/src） |
| `handoff_b/b_handoff_v1/` | B 的早期 handoff（splits/results/eval） |

## 有意未拉取的大文件

- B `results/preds/`：逐帧预测 PNG（体积大；本机已有 A 的完整预测与评测）。
- C `submissions/valid/*.zip`：三个 190–212MB 提交包（分数与 id 已保存在 `submission_log.md`/`records/`）。
- C `viz/demo/`：约 146MB 的 GIF/三联帧副本（关键图已包含在 `viz/report_figs/`）。
- C `mining/out*/masks` 与 `emb`：AMG 缓存的大体积 mask/embedding（代码与 manifest 已保留）。

## 使用建议

- 复现/核对正式 S1/S2 结果：用 `handoff_b/cim/data/splits/` + `handoff_b/cim/eval/`。
- 课堂展示：直接打开 `handoff_c/cim/viz/report_figs/gallery.html`（离线单文件）。
- 官方提交记录：`handoff_c/cim/submissions/submission_log.md` 与 `records/`。
- 若还需要上述大文件，可再通过 `http://host2:2001` / `http://host3:2001` 的 `/api/v1/files/download-zip?paths=...` 拉取。
