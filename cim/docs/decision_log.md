# 决策日志（decision_log）

> 冻结后修改必须在此登记：日期、决策、原因、影响范围、SHA256（如涉及清单）。

## D001（2026-12-10）S1/S2 候选池与 dev/test 冻结 v1

- 来源：`eval_baseline/results/video_metrics.jsonl`（3664 train 视频，零样本 SAM2.1-L 历史基线）+ `datasets/MOSEv2/meta_train.json`。
- S1（拥挤/小目标）候选：length∈[40,200]，objects≥2，视频平均目标面积 <3%，基线 video-J&F<0.70 → **177 个**。
  - 暂未叠加 AMG 拥挤度（等 C 的 `competitors/<vid>.json`）；参数 `--amg-min` 已在 `eval/build_splits.py` 预留。
  - dev 89 / test 88（对象 276 / 302，帧 6433 / 6876）。基线 J&F 均值 0.494 / 0.512；目标面积均值 0.53% / 0.67%。
- S2（重现）：reappear_events>0 且 length≥50（池 1646）；按长度分层随机抽 200（seed=42）→ dev 100 / test 100。
  - 基线 J&F 均值 0.729 / 0.690；reappear-J&F 0.514 / 0.395。
- 划分：`sha256("42:<vid>")` 排序后奇偶交替（先 dev 后 test），确定性、可复现。
- 冻结文件：`cim/data/splits/{s1,s2}_{dev,test}.json`；统计与 SHA256 见 `split_stats.json`。
- 已知重叠：S1 与 S2 抽样集合交集 10 个视频（两场景定义不互斥，报告中分别口径统计）。
- 影响：后续任何增删都必须追加 Dxxx 记录并保留旧清单。

## D002（2026-12-10）最终对比统一 FP16

- 原因：历史 train 基线推理脚本使用 BF16；已知 `k7l5g03n` BF16=6.9 vs FP16=42.7 分叉（前人记录），A 在 Gate-1 也观察到 FP16/BF16 mask 差异。
- 决策：B0/B1/B2/消融与最终表格统一 `torch.autocast(dtype=float16)`；`run_summary.json` 必须记录 dtype。
- 影响：与历史 `video_metrics.jsonl`（BF16）比较时必须注明口径；B0 与历史基线的共同视频差异 <0.05 视为一致（H1.5-4 验收）。

## D003（2026-12-10）H0-1.5 复算验收记录（FP16 包）

- A 提供的 5 视频验收包（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`）预测为 FP16 重跑。
- 我方 `eval/metrics.py` 与官方 `tools/metrics2.py` 逐对象未取整结果对比：**最大绝对误差 0.0（fraction）**，PASS（tol=1e-6）。报告：`results/h0_verify/recompute_report_fp16_vs_history.json`。
- 与历史 `video_metrics.jsonl`（BF16）对比：4/5 视频 J/F 差 ≤0.65pt；`2e0967f7` J 差 4.99pt（已知 dtype 分叉，符合 D002）。
- 结论：指标实现可信；历史 jsonl 不能作为 FP16 复算的 1e-6 参照，dtype 差异单独记录。

## D004（2026-12-10）数据传输方案：file-transfer 分块 + 并行 range 下载

- 背景：hf-mirror 的 Xet 存储限速到 ~100KB/s，全量 train（58GB）按现速不可行；B 机器无法直连 A/C 内网（21.0.x.x 仅本机可达），但可通过公网域名 host1/host2/host3:2001（文件管理器）与 file-transfer-api 交换文件。
- 决策：A 从本地 train 分卷中抽取冻结子集的原始帧+GT，打成多个独立 tar.gz（每包 ≤60MB，包内含 `JPEGImages/<vid>/*.jpg` 与 `Annotations/<vid>/*.png`），经 file-transfer-api 上传；B 用 `tools/fetch_chunks.py`（多 range 并行，实测 ~2.3MB/s）拉取后 `tar xzf` 到 `/tmp/mose_work/MOSEv2_train`。
- 体积估计：dev 186 视频/17,977 帧 ≈2.5GB；test 185 视频/20,378 帧 ≈2.85GB（按 140KB/帧上限估）。
- 备选（若传输过慢）：A 在本地用 B 的 `eval/`（handoff 包）跑 B0/B1/B2 推理+指标，回传 `video_metrics.jsonl`（<1MB），B 做统计与审计；该方案需在 H4 前启用并记录偏差。
- 影响：B 机器上保留从分卷到冻结子集的抽取能力（`tools/extract_subset.py`），重启后可重建；全量 tar 不落地 B 机器。

## D005（2026-12-10）B 端端到端推理与 A 端 FP16 预测一致性

- 在 B 机器上用 `tools/run_inference.py`（零样本 SAM2.1-L，FP16，`sam2.1_hiera_l.yaml`，官方权重）重跑 A 的 5 视频验收包（`8fa0e537/6a009e50/ae42601c/2e0967f7/f79c1mq4`，47 帧）。
- 与 A 的 `pred_sam21L_fp16` 逐帧前景 IoU：均值 0.99907–0.99999，最小 0.9964（2e0967f7），像素差异 ≤39 px/帧（GPU 非确定性）。
- 指标（B 预测 + B 实现）：object-level J=59.8908 / F_new=66.5372 / J&F=63.2140，与 A 官方口径 59.89/66.57/63.23 一致（差 ≤0.03pt）。
- 结论：两机环境、config、FP16 路径对齐，B 端可以独立承担 dev/test 的 B0 推理与打分。

## D006（2026-12-10）S1/S2 dev/test 划分 v2：按难度分层

- 原因：v1 纯哈希奇偶划分导致 S1 baseline J&F dev/test = 52.0/54.8、S2 reappear-J&F dev/test = 58.5/44.6，分布差异偏大，影响 B2−B1 的配对检验功效。
- 决策：选择集不变（S1 177 / S2 200）；划分改为按难度分层后奇偶分半（S1 用 baseline video-J&F 四分位；S2 用 reappear-J&F 四分位），层内仍按 `sha256("42:<vid>")` 排序。
- 结果：S1 dev/test = 89/88，baseline J&F 0.4996/0.5070，面积 0.61%/0.59%；S2 dev/test = 100/100，baseline J&F 0.7191/0.7002，reappear-J&F 0.4587/0.4504。
- 影响：替换 v1 清单；A 的抽取请以下载包 v3 内 `data/splits/*` 为准。此前未进行任何 dev/test 评测，无结果需要作废。

## D007（2026-12-11）真实数据验证：指标复现 + id_switch 可用

- 从 A 的 dev60（`/tmp/dev60`）拉取 `edab084s`（2 目标、50 帧）的 GT 与 B0 预测，用 B 的 `eval/metrics.py` 复算：
  - 目标级 JF：0.8548 / 0.7111；视频级 J&F=0.7830、J=0.8001、F=0.7658，与 A 的 `eval_base.csv`（0.78296/0.80012/0.76581）一致；
  - `id_switch_rate`：目标2 = 0.2083（10/48 评估帧），目标1 = 0；说明 ID-switch 指标在真实拥挤视频上可检出漂移；
  - CIM v0 在该视频与 B0 完全相同（readout 默认关闭/未触发重检测），符合 A 的机制描述。
- `bea1c144` 在 A 的 dev60 抽取中缺 00050+ 帧（A 临时集不完整），仅 edab084s 用于验证。
- 结论：真实数据上指标对齐、扩展指标工作正常；id_switch 可作为 B2−B1 的辅助指标。

## D008（2026-12-11）B1 定义：零样本 plain config + RCMS 运行时

- 实测：`sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml` 与 plain `sam2.1_hiera_l.yaml` 唯一差异是 memory-encoder sigmoid（20/−10 → 7.5/−4，官方微调配方）；用零样本权重套该配置会在无消失事件的 5 个视频上产生大幅 mask 变化（J&F ±8pt），属于 MSS 记忆锐化而非 RCMS 贡献，不能作为 B1 的“+RCMS”定义。
- 决策：train split 的 B1 = plain config + RCMS 运行时参数（`num_prev_frames_to_promote=4`、`low_quality_threshold=0.6`，与官方 README 推理命令一致）。在 5 个无消失视频上 B1 与 B0 预测逐帧一致（符合 RCMS 只在消失/重现时介入）。
- valid 提交仍用官方微调权重 + `*_mss_lvt` 配置（Sigmoid 7.5/−4）。
- 影响：B1 与 B0 在 S1 上预期差异很小；S2（重现）才是 B1 的作用区间。若 A 的 CIM 代码包含自身 RCMS 补丁，以 A 的实现为准并在 run_summary 记录。

## D009（2026-12-11）Gate-2' 修订（A 提议，B 记录并执行统计）

- 原 Gate-2：dev 上 B2−B1 目标级 J&F ≥ +1.0，或 ID-switch 率相对下降 ≥20%。
- 实测（A 的 dev60 确定性重跑）：base 58.43 → CIM gate2 58.71（+0.28pt）；灾难样本 36cc4055 +15.19、f415f9ad +1.57、2461z6fp +0.85，仅 v0tdsk6c −1.04，其余 56/60 完全不变；独立 test60b 上 base 62.95 → CIM 62.91（中性）。
- 修订 Gate-2'（在冻结 dev 上判定，test 仅复核一次）：
  1) S1 dev：B2−B1 object-level J&F 正向（bootstrap 95% CI 下界 ≥ 0 视为“不劣”；>0 为正向），或 id_switch 帧率相对下降 ≥20%；
  2) S2 dev：reappear-J&F 不低于 B1；
  3) 整体 dev：不出现显著回退（B2−B1 的 95% CI 包含 0 视为中性）。
- 报告策略：按“保守竞争记忆+局部重检测在灾难性 ID-switch 样本有效、整体中性”的负结果 + 机制分析撰写，保留完整消融与 CI。
- 责任：B 执行统计与冻结判定，A 决定方法 freeze。
