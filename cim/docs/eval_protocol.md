# CIM 评测协议（eval_protocol）

> 负责人：实验员B。版本：v1（2026-12-10，待与 A/C 冻结）。本文件与代码 `cim/eval/` 配套。
> 一切数字必须注明：split / 场景子集 / 聚合口径（目标级或视频级）/ 样本量 / 模型 tag。

## 1. 数据与 split

| split | 路径 | GT | 本地评分 | 用途 |
|---|---|---|---|---|
| train | `/mnt/workspace/datasets/MOSEv2/{JPEGImages,Annotations}`（由 `train.tar.gz.aa/ab/ac` 合并解压） | 逐帧 | 可 | 定量、选型、消融 |
| valid | 由 C 从 `valid.tar.gz` 或 `homework.zip` 解出 | 仅首帧 | 不可（只能 Codabench） | 官方分 |
| meta | `datasets/MOSEv2/meta_train.json`、`meta_valid.json` | — | — | 帧表、object 列表、尺寸 |

- dev/test 冻结清单：`cim/data/splits/{s1,s2}_{dev,test}.json`，按视频名 SHA256(`seed=42`) 对半划分；冻结后修改必须记入 `cim/docs/decision_log.md`。
- 决策只看 dev；test 在 H8 方法冻结后只跑一次。
- 评估单位：**视频-目标对**（video-object）。官方汇总口径为 object-level 平均；本协议同时报告 video-level（先对每个视频内目标取平均，再对视频平均）。

## 2. 模型与基线

| tag | 含义 |
|---|---|
| `b0_zs_l` | 零样本 SAM2.1-Large（`sam2.1_hiera_l.yaml` + `sam2.1_hiera_large.pt`） |
| `b0_zs_s` | 零样本 SAM2.1-Small（对照，历史 77.13） |
| `b1_rcms` | b0 + RCMS 运行时（**plain `sam2.1_hiera_l.yaml` + `num_prev_frames_to_promote=4`、`low_quality_threshold=0.6`**）。注意：`*_rcms_mqf_mss_lvt.yaml` 的 MSS sigmoid(7.5/−4) 是配合官方微调权重的训练配方，不用于零样本 B1（见 D008） |
| `b2_cim_vN` | b1 + CIM（负记忆/竞争性读出，A 实现） |
| `ab_*` | 消融：`ab_noneg`、`ab_nodelay`、`ab_noadapt`、`ab_noanchor` 等 |
| `valid_*` | valid 提交包（官方微调 Large + RCMS/MSS，C 打包） |

- **train 定量只用零样本 SAM2.1**；官方 MOSEv2 微调权重在 train 上训练过，禁止用于 train 定量（防泄漏）。
- valid 官方分只用官方微调 Large + RCMS/MSS，FP16。

## 3. 推理协议（固定项）

- 输入：整段视频帧 + **仅第 0 帧 GT mask**（其中所有出现的目标 id 均可用；`objects_absent_first_frame` 视频单独统计）。
- 输出：逐帧 palette PNG，像素值 = object id；帧名与输入同名。
- 分辨率：原视频分辨率，不做缩放后再上采样（评测也只按原分辨率比对）。
- dtype：**FP16**（`torch.autocast("cuda", dtype=torch.float16)`）。禁止 BF16 参与最终对比：历史 BF16 在 `k7l5g03n` 上与 FP16 分叉（6.9 vs 42.7）。任何 tag 的 `run_summary.json` 必须记录 dtype。
- 阈值：mask logits > 0；非重叠约束：`++model.non_overlap_masks=true`（多目标）。
- 单视频上限 1200 帧（超出跳过并记录），输入帧加载 `offload_video_to_cpu=true`。
- 同一张表内：模型、分辨率、dtype、阈值、非重叠设置、视频顺序必须一致。

## 4. 指标定义（与官方 `score.py`/`metricsv2.py` 逐位一致）

评估帧：`frame_idx ∈ [1, length-2]`，**排除首帧与末帧**；GT 为 `P` 模式 palette PNG，按 `== object_id` 二值化。

- **J**（Region Jaccard）：逐帧 `IoU = (∩+1)/(∪+1)`，裁剪到 [0,1]；`∪==0` 时 J=1（GT 与预测均为空的消失帧）。
- **Ḟ / F_new**（Boundary F，`bound_th=0.1`，**area 模式**）：
  - 每帧边界像素膨胀半径 `bp = ceil(0.1 * sqrt(GT_area))`（GT 为空时用 `ceil(0.1*diag(H,W))`），并封顶 `0.008 * ||(H,W)||`；
  - 用 `skimage.morphology.disk(bp)` + `cv2.dilate` 做容差边界匹配，取 F1；
  - 另保留 legacy `F`（固定 `0.008*diag` 容差）仅用于对齐历史数字，不作为主指标。
- **J&F_new** = (J + F_new)/2（主指标）。
- **目标级汇总**：先对每个 (video, object) 在评估帧上取均值，再对所有目标取均值（官方口径）。
- **视频级汇总**：先对视频内目标取均值，再对视频取均值。
- **disappear / reappear**：在评估帧序列上按 GT 可见性（`empty_gt`）划分区间：可见→空 为 disappear 段，空→可见 为 reappear 段；分别对段内逐帧 J/F 求均值后在段/目标间平均。只在存在该段的目标上统计（`n_disappear_objs`、`n_reappear_objs` 必须一并报告）。
- **empty_pred_rate** = 可见帧中预测为空的帧数 / 可见帧数。
- **pred_on_invisible_rate** = GT 不可见帧中预测非空的帧数 / 不可见帧数。

### 4.1 CIM 扩展指标

- **id_switch_rate**（帧占比）：多目标视频中，对目标 `o` 的每一评估帧，计算 `IoU(pred_o, GT_o)` 与 `max_{j≠o} IoU(pred_o, GT_j)`（`j` 为该帧 GT 中出现的其他实例）。若后者严格大于前者，记一次 ID-switch 帧。`id_switch_rate = switch 帧数 / 评估帧数`。
  - 目标级报告；视频级 `id_switch_frame_rate` = 多目标视频内目标平均；`id_switch_video_rate` = 至少发生一帧 switch 的多目标视频占比。
  - 该指标只对多目标视频有意义，单目标视频不纳入统计。
- **margin_mean**（可选）：CIM 的正负 margin（`s+ - s-`）在评估帧上的均值，从 sidecar `<pred_root>/<vid>/cim_margins.jsonl`（每行 `{"frame":int,"obj_id":int,"margin":float}`）读取；无 sidecar 时为 null。

## 5. 目录与 tag 约定

- 代码：`cim/eval/`（B）。官方原始文件放 `cim/eval/official/`，不得改动。
- 结果：`results/<split>_<method>_<version>/video_metrics.jsonl`（逐视频一行，字段见下）与 `run_summary.json`。
  - 例：`results/dev_b0_zs_l/video_metrics.jsonl`、`results/dev_b2_cim_v1/...`、`results/test_b2_cim_v1/...`。
- 预测：`results/preds/<split>_<method>_<version>/<vid>/<frame>.png`（大文件统一放 `/mnt/workspace`）。
- 冻结 split：`cim/data/splits/*.json`（纯视频 id 列表；另附 `split_stats.json` 统计与 SHA256）。

### video_metrics.jsonl 字段（与 A 的历史基线兼容，扩展字段追加）

每个视频一行：`vid, width, height, length, num_objects, first_frame_ids, objects_absent_first_frame, objects[], error`。
每个目标：`obj_id, J, F_new, J&F_new, disappear_J&F_new, reappear_J&F_new, n_eval_frames, visible_frames, empty_pred_on_visible, pred_on_invisible, disappear_events, reappear_events, gt_area_frac_mean, gt_area_frac_max, gt_area_frac_median, pred_area_frac_mean`；扩展：`id_switch_frames, id_switch_rate, margin_mean`。

## 6. 命令

```bash
# 0) 环境（重启后重建）
python3 -m venv --system-site-packages /tmp/venv-cim
/tmp/venv-cim/bin/pip install --no-build-isolation --no-deps -e /mnt/workspace/cv_group/cim/vendor/sam2_rcms
/tmp/venv-cim/bin/pip install scikit-image iopath psutil

# 1) 零样本推理（B0；示例，A 的 core 就绪后换 b1/b2）
cd /mnt/workspace/cv_group/cim
/tmp/venv-cim/bin/python tools/run_inference.py --tag dev_b0_zs_l --videos data/splits/s1_dev.json \
  --data-root /mnt/workspace/datasets/MOSEv2 --pred-root results/preds/dev_b0_zs_l \
  --model-cfg configs/sam2.1/sam2.1_hiera_l.yaml --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt --dtype fp16

# 2) 逐视频指标
/tmp/venv-cim/bin/python eval/run_eval.py --tag dev_b0_zs_l --videos data/splits/s1_dev.json \
  --pred-root results/preds/dev_b0_zs_l --data-root /mnt/workspace/datasets/MOSEv2 \
  --out results/dev_b0_zs_l --workers 6 --id-switch

# 3) 汇总表
/tmp/venv-cim/bin/python eval/aggregate.py --results results/dev_b0_zs_l --splits-dir data/splits

# 4) 配对 bootstrap（B2 vs B1）
/tmp/venv-cim/bin/python eval/bootstrap.py --a results/dev_b1_rcms --b results/dev_b2_cim_v1 \
  --videos data/splits/s1_dev.json --n 10000 --seed 42 --out results/pair_s1_b1_b2.json

# 5) 复算一致性验收（H0-1.5）
/tmp/venv-cim/bin/python eval/verify_recompute.py --data-root <5vid_transfer>/data \
  --pred-root <5vid_transfer>/preds --reference /mnt/workspace/cv_group/cim/eval_baseline/results/video_metrics.jsonl \
  --videos <vid1> <vid2> ... --out /tmp/mose_work/verify5.json
```

## 7. 统计与显著性

- 配对 bootstrap：以视频为重采样单位（10,000 次，`seed=42`），对 video-level J&F 差 `B2-B1` 求 95% CI；同时报告逐视频胜/负/平与符号检验 p 值。
- 结论必须基于 dev 全量（S1/S2），不得以单例或超短视频下结论（<10 个目标的子集单独标注）。
- test 只评价一次；任何 test 结果异常不得回炉调参。

## 8. 防泄漏与可信度清单

- [ ] train 只用零样本 SAM2.1（不加载 MOSEv2 微调权重）；
- [ ] 推理目录只含第 0 帧 mask，不出现逐帧 GT；
- [ ] “其他实例”信息只取首帧（CIM 竞争者挖掘的首帧来源合法）；
- [ ] dev 调参、test 只评一次、不按 test 分数选择提交；
- [ ] 同一表格 dtype/分辨率/阈值/协议一致，`run_summary.json` 留有记录；
- [ ] 短视频（length<10）与零面积样本单独标注；
- [ ] 报告中严格区分“本地 train 分数”与“官方 valid 分数”。

## 9. 已知坑

1. **BF16 分叉**：历史 train 推理脚本 `run_inference.py` 使用 BF16；最终对比统一 **FP16**，如需与历史数字对比必须注明口径并在共同视频上对齐（B0 复跑 vs 历史基线差异 <0.05 视为通过）。
2. **RCMS 异步读掩码竞态**：质量分必须在 GPU logits 上算完再同步 CPU（A 负责）。
3. **ossfs 高延迟**：PNG 预测与结果写 `/mnt/workspace` 时采用每 20 视频批量/原子写入。
4. **palette 误读**：必须 `Image.open(...).convert("P")` 后比较 id，不能转 RGB。

## 10. 验收记录

### H0-1.5 复算一致性（2026-12-10）

- 验收包：A 提供的 5 个 train 视频（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`），内含逐帧 GT 与 SAM2.1-L FP16 预测。
- `eval/metrics.py` vs 官方 `metricsv2.py`（未取整逐对象）：**最大绝对误差 0.0**（fraction），PASS（tol=1e-6）。
- 与历史 `video_metrics.jsonl`（BF16 预测）相比：4/5 视频差异 ≤0.65pt，`2e0967f7` J 差 4.99pt（已知 dtype 分叉）。
- 结论：指标实现与官方逐位一致；历史 jsonl 与 FP16 复跑不可混用作 1e-6 参照，dtype 口径必须注明。
- 报告：`results/h0_verify/recompute_report_fp16_vs_history.json`。

### 跨机一致性（2026-12-10）

- B 端用零样本 SAM2.1-L FP16 重跑 A 的 5 视频包，与 A 预测逐帧前景 IoU 均值 0.99907–0.99999（最小 0.9964）；object-level J&F 63.2140 vs A 63.23（差 ≤0.03pt）。
- 结论：A/B 两机推理配置对齐，可交叉验证；差异来源仅 GPU 非确定性像素级抖动。
