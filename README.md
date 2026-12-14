# CV Group 复现仓库：CIM v1 + TrustGate v2 + VeriMem-R v4 + TRACE v5 + VERITAS v6 + BRIDGE v7 + FINALIZE v8

> 轮次：第1轮 CIM v1（报告 `cim_memory_recovery_report.md`）；第2轮 TrustGate（报告 `trustgate_cim_v2_report.md`）；第3轮 VeriMem/官方特征 IVer（报告 `verimem_experiment_report_v3.md`）；第4轮 VeriMem-R（长期消失/重现诊断，报告 `round4_research_report.md`，负结果）；第5轮 TRACE/GridVer（候选生成改进 + 选择瓶颈，报告 `round5_research_report.md` / `round5_experiment_log.md`，负结果）；第6轮 VERITAS（候选生成 scale + GT-dedup 泄漏诊断 + no-GT 选择负结果，报告 `round6_research_report.md` / `round6_experiment_log.md`，负结果）；第7轮 BRIDGE（延迟锚点 + 反向桥接诊断，报告 `round7_research_report.md` / `round7_experiment_log.md`，D2 通过、D3/D4 负结果）；**第8轮 FINALIZE（收口与交付：停止方法优化，canonical 重算/审计/最终报告/gallery/复现，无新 valid 提交；最终最佳 official valid 保持 control 54.40（submission 1104053））**。

本仓库包含复杂场景 VOS（MOSEv2）八轮工作的代码、主要实验数据、计划与报告：

- **v1（第1轮）**：CIM（负证据记忆 + 竞争感知恢复），报告 `cim_memory_recovery_report.md`；
- **v2（第2轮）**：TrustGate（IVer 身份校验 + 视频级失败门控），报告 `trustgate_cim_v2_report.md`；
- **v3（第3轮）**：VeriMem / 官方特征 IVer v3；valid control 54.40、v3 accept 0.5 54.28（负结果），报告 `verimem_experiment_report_v3.md`；
- **v4（第4轮）**：VeriMem-R（多尺度候选 + selector + W=3 + per-object 修复）；S2 dev 可部署 A6 71.60 vs B0 72.09（−0.49），oracle 82.64（+10.55）；不提交 valid，报告 `round4_research_report.md`。
- **v5（第5轮）**：TRACE/GridVer（事件级候选归因 + 模板/grid/ROI 候选 + GridVer 选择）；事件级候选 13.8%→困难视频约 70%，但选择 top-1 仍不足（GridVer 26%，hard5 22%）；不提交 valid，报告 `round5_research_report.md`、`round5_experiment_log.md`。
- **v6（第6轮）**：VERITAS（batched 模板/grid/ROI 候选生成 + GT-dedup/no-GT 对照 + 事件级 metadata verifier + DINOv2 patch pilot）；no-GT 1,200 全量 340 事件 ceiling 62.6%，但 metadata verifier A→B top-1 19.4%、DINO patch 26.1%；G2 未过，不提交 valid，报告 `round6_research_report.md`、`round6_experiment_log.md`。
- **v7（第7轮）**：BRIDGE（延迟锚点 + 反向桥接）；E1 失败事件 20 帧内恢复 37.8%（D1 通过）；延迟锚点 oracle S2 dev video J&F 72.09→77.57（+5.47）、reappear 45.74→62.59（+16.85），90 胜/8 负/2 平（D2 通过）；baseline 自锚点仅 +0.59（约 11% oracle，D3 未通过）；模板/mask prompt 提案在 117 个 weak 事件上仅 8 个 anchor IoU≥0.5（6.84%，D4 未通过）；不提交 valid，control 54.40 保持；报告 `round7_research_report.md`、`round7_experiment_log.md`。
- **v8（第8轮，FINALIZE）**：停止方法优化，转为期末交付；canonical 结果重算 15/15 审计 PASS（`cim/results/v8/summary/`）；最终报告 `round8_research_report.md`、最终定性 gallery `cim/viz/v8_final/gallery.html`、`v8_repro.md`、`round8_audit.md`、`presentation_outline_v8.md`；无新算法实验、无新 valid 提交，最终最佳 valid = **control 54.40（1104053）**。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `cim/` | 可复现代码与结果：`core/`（SAM2+RCMS+CIM+IVer）、`experiments/v4/`（第4轮诊断/消融脚本）、`experiments/v5/`（第5轮候选/GridVer/DINO 脚本）、`experiments/v6/`（第6轮 batched 候选生成脚本）、`experiments/v7/`（第7轮延迟锚点/反向桥接/提案诊断脚本）、`experiments/v8/`（第8轮 canonical 重算/表格/出图脚本）、`eval/`（官方指标）、`tools/`、`data/splits/`、`mining/`、`viz/`（`v8_final/` 最终 gallery）、`submissions/`、`docs/`、`results/`（`v8/summary/` canonical 表与哈希） |
| `lan/` | 第1轮/第2轮主要实验数据：`dev60_results/`（dev/test/rand/formal 的逐视频 CSV/JSON）、`valid15/`、`cim_code_20261211.tar.gz`、`trustgate_v2_20261212.tar.gz` |
| 根目录 `.md` | 计划、报告、展示大纲、复现说明、决策日志、提交记录、任务书 |

## 计划与报告

| 文件 | 内容 |
|---|---|
| [experiment_plan.md](./experiment_plan.md) | 第1轮 CIM v1 总方案（16h） |
| [v-cim_plan.md](./v-cim_plan.md) | 第2轮 V-CIM/TrustGate 计划（60h） |
| [cim_memory_recovery_report.md](./cim_memory_recovery_report.md) | 第1轮实验报告 v1 |
| [trustgate_cim_v2_report.md](./trustgate_cim_v2_report.md) | 第2轮实验报告 v2（655 合并、valid 提交） |
| [verimem_plan_v3.md](./verimem_plan_v3.md) | 第3轮 VeriMem 计划（60h） |
| [verimem_experiment_report_v3.md](./verimem_experiment_report_v3.md) | 第3轮实验报告 v3（官方特征 IVer、valid 54.40/54.28） |
| [verimem_plan_v4.md](./verimem_plan_v4.md) | 第4轮 VeriMem-R 计划（60h） |
| [verimem_plan_v5.md](./verimem_plan_v5.md) | 第5轮 TRACE 计划（60h，收口轮；模板候选 + 轨迹级确认 + 报告/定性交付） |
| [round5_research_report.md](./round5_research_report.md) | 期末报告（五轮工作总结；含第5轮 D1–D9；候选生成改进 + 选择瓶颈负结果） |
| [method_freeze_v5.md](./method_freeze_v5.md) | 第5轮方法冻结（诊断性，不用于 valid） |
| [v5_repro.md](./v5_repro.md) | 第5轮复现步骤、脚本、资产与结果路径 |
| [round5_experiment_log.md](./round5_experiment_log.md) | 第5轮逐项实验记录（D1–D3、GridVer、负结果） |
| [decision_log_v5.md](./decision_log_v5.md) | 第5轮决策日志 D001–D009 |
| [verimem_plan_v6.md](./verimem_plan_v6.md) | 第6轮 VERITAS 计划（60h；候选生成 scale + no-GT 身份验证） |
| [round6_research_report.md](./round6_research_report.md) | 第6轮研究报告（no-GT ceiling、GT-dedup 泄漏、选择负结果） |
| [round6_experiment_log.md](./round6_experiment_log.md) | 第6轮逐项实验记录 |
| [decision_log_v6.md](./decision_log_v6.md) | 第6轮决策日志 D001–D008 |
| [method_freeze_v6.md](./method_freeze_v6.md) | 第6轮方法冻结（诊断性，不用于 valid） |
| [v6_repro.md](./v6_repro.md) | 第6轮复现步骤、脚本与资产 |
| [verimem_plan_v7.md](./verimem_plan_v7.md) | 第7轮 BRIDGE 计划（60h；延迟锚点 + 身份条件化提案 + 双向修复） |
| [round7_research_report.md](./round7_research_report.md) | 第7轮研究报告（延迟锚点 oracle +5.47 / reappear +16.85；自锚点/提案负结果） |
| [round7_experiment_log.md](./round7_experiment_log.md) | 第7轮逐项实验记录（E1–E4a、D1–D4） |
| [decision_log_v7.md](./decision_log_v7.md) | 第7轮决策日志 D001–D006 |
| [method_freeze_v7.md](./method_freeze_v7.md) | 第7轮方法冻结（诊断性，不用于 valid） |
| [v7_repro.md](./v7_repro.md) | 第7轮复现步骤、脚本与结果路径 |
| [verimem_plan_v8.md](./verimem_plan_v8.md) | 第8轮 FINALIZE 计划（停止方法优化、60h 收口与交付计划） |
| [round8_research_report.md](./round8_research_report.md) | **期末最终报告 v8**（八轮方法、定量/定性、失败分析、设备/分工、复现） |
| [round8_experiment_log.md](./round8_experiment_log.md) | 第8轮逐项执行记录（资产核对、canonical 审计、素材/报告/复现） |
| [decision_log_v8.md](./decision_log_v8.md) | 第8轮决策日志（D001 停止优化、D002 交付范围/红线、D003 最终冻结） |
| [method_freeze_v8.md](./method_freeze_v8.md) | 第8轮最终方法冻结（CIM+TrustGate 安全恢复系统 + 诊断结论） |
| [v8_repro.md](./v8_repro.md) | 第8轮复现说明（八轮总入口 + v8 重算/出图命令） |
| [round8_audit.md](./round8_audit.md) | 第8轮独立审计（数字重算、哈希、链接、口径、遗留说明） |
| [presentation_outline_v8.md](./presentation_outline_v8.md) | 第8轮课堂展示大纲（8–10 分钟讲稿 + Q&A） |
| `cim/results/v8/summary/key_tables.md` | 第8轮 canonical 关键结果表（由原始结果重算，15 项审计 PASS） |
| `cim/viz/v8_final/gallery.html` | 第8轮最终定性 gallery（离线单文件，含 deployable/oracle 标注） |
| [round4_research_report.md](./round4_research_report.md) | 第4轮研究报告（Oracle 上限、候选瓶颈、负结果） |
| [round4_experiment_log.md](./round4_experiment_log.md) | 第4轮逐项实验记录（D1–D5、A3–A9、bootstrap） |
| [decision_log_v4.md](./decision_log_v4.md) | 第4轮决策日志 D001–D012 |
| [method_freeze_v4.md](./method_freeze_v4.md) | 第4轮方法冻结（诊断性，不用于 valid） |
| [v4_repro.md](./v4_repro.md) | 第4轮复现步骤、资产与结果路径 |
| [method_freeze.md](./method_freeze.md) | CIM gate2 参数、门控与消融 |
| [method_freeze_v2.md](./method_freeze_v2.md) | TrustGate v1 冻结参数、门控规则与复现命令 |
| [decision_log_v2.md](./decision_log_v2.md) | 第2轮决策日志 D001–D010 |
| [submission_log_v2.md](./submission_log_v2.md) | TrustGate / baseline 的 Codabench 提交 id、分数与 zip 哈希 |
| [v2_repro.md](./v2_repro.md) | TrustGate 复现步骤、资产哈希、注意事项 |
| [presentation_outline.md](./presentation_outline.md) | 第1轮课堂展示大纲 |
| [v2_presentation_outline.md](./v2_presentation_outline.md) | 第2轮课堂展示大纲 |
| [task_agent_a.md](./task_agent_a.md) / [task_agent_b.md](./task_agent_b.md) / [task_agent_c.md](./task_agent_c.md) | 第1轮三角色任务书 |
| [handoff_index.md](./handoff_index.md) | 第1轮 B/C 产物同步清单 |
| [small_baseline_pilot.md](./small_baseline_pilot.md) | SAM2.1-Small baseline pilot |
| [task.md](./task.md) | 期末总任务 |

## 快速复现

```bash
# 依赖（建议单独 venv）
cd cim/core
pip install -r ../requirements.txt
pip install --no-build-isolation -e ./sam2_rcms_cim

# v2：训练 IVer-D 与 TrustGate 检测器（需要先按 v2_repro.md 3.1 生成 iver_cache）
python iver/train_iver.py --cache-dir ../data/iver_cache --neg-dir ../data/iver_neg \
  --split-json ../data/splits/train_pool_split.json --manifest ../data/splits/train_pool_manifest.json \
  --out ../results/v2/iver_d --only-default
python iver/train_detector.py --stats ../results/v2/gate_v0/pool_stats.jsonl \
  --out ../results/v2/gate_final --fit-all --label-jf 20 --feature-set simple

# v2：门控推理
bash iver/run_gated.sh <SET> <cfg> <ckpt> <data_root> <videos.json> <out_dir> \
  ../results/v2/iver_d/iver.pt ../results/v2/gate_final/detector.json 0.55

# v8：canonical 重算/审计 + 关键表 + 最终图（本地 Python，无需 GPU）
python cim/experiments/v8/build_summary.py
python cim/experiments/v8/make_tables.py
python cim/experiments/v8/make_final_viz.py
```

## 路径与外部资产约定

- `cim/`、`lan/`、根目录 `.md` 为仓库内相对路径；报告中带 `/mnt/workspace/datasets`、`/mnt/workspace/models`、`/mnt/workspace/12_3_class` 的路径为**外部数据/权重**，不随仓库分发。
- **完整数据集不提交**；大体积中间数据（如 `cim/data/iver_cache`、AMG mask/embedding、逐帧预测 PNG、valid 提交 zip）不提交，目录内 README 说明重建方式。
- `plan_prompt.md` 不提交（已在 `.gitignore`）。
- 第1轮的前人 SAM2.1-Small handoff（`sam21_small_handoff/`）为外部归档，仓库仅保留占位说明。

## 关键结果速览

| 集合 | B0 | CIM v1 | TrustGate |
|---|---:|---:|---:|
| dev60 | 58.430 | 58.706 | **58.709** |
| S1 dev | 51.016 | 50.236 | **51.011** |
| S1 test | 54.534 | 54.128 | **54.534** |
| rand200 | 76.024 | 76.090 | **76.125** |
| 唯一 655 | 67.261 | 67.156 | **67.318** |
| valid 433（官方） | 54.35（重跑）；control **54.40（最终最佳）** | 53.58（v1 参考） | 54.07 |

第4轮（S2 dev 开发结果，非 test/valid）：Oracle per-object **82.64（+10.55）**；可部署 A6（多尺度+selector+W=3）**71.60（−0.49）**；A7 +repair **71.08（−1.01）**；保守 V-CIM 0 切换（72.09）。最佳 valid 仍为 control **54.40（1104053）**。

第5轮（事件级诊断，非 valid）：340 个 GT 重现事件上多尺度候选 ±2 帧 any-correct **13.8%**（default-failure 16.7%）；模板/grid/ROI 候选把 5 个困难视频事件级 any-correct 提到 **约 70%**；但选择仍难（单帧 cue top-1 ≤26%，GridVer val top-1 26%/top-5 73%，hard5 top-1 22%）。不提交 valid，control **54.40** 保持。

第6轮（no-GT 诊断，非 valid）：batched 候选生成把单事件从 216s 降到 25–32s；no-GT 1,200 候选全量 340 事件 any-correct **62.6%**（default-failure 47.2%，hard5 65.2%）。但 GT-dedup 400 候选上的 verifier top-1 64.5% 是泄漏；迁移 no-GT hard5 仅 4.3%。no-GT 上 metadata verifier A→B top-1 **19.4%**、top-5 30.0%；DINO patch 最好 26.1%。G2 未过，不提交 valid，control **54.40** 保持。详细信息见 `round6_research_report.md`。

第7轮（BRIDGE 诊断，非 valid）：E1 失败事件 20 帧内 baseline 自恢复 **37.8%**（hard5 46.7%）。E2 延迟锚点 GT oracle 在 S2 dev 上 video-level J&F **72.09→77.57（+5.47）**、reappear **45.74→62.59（+16.85）**（object-level J&F 82.07→84.90，reappear 56.01→68.05），**90 胜/8 负/2 平**，无 >2pt 跌幅。E3 baseline 自锚点仅 **+0.59**（~11% oracle），hard5 disappear −2.38。E4a 模板/mask prompt 提案在 S2 dev 117 个 weak 事件上仅 **8 个（6.84%）** anchor IoU≥0.5（oracle-best 提案 9.4–12.0%），D3/D4 未通过。按计划停止 Track A 集成/valid 提交，control **54.40** 保持。详细信息见 `round7_research_report.md`。

第8轮（FINALIZE 收口与交付）：在连续四轮（v4–v7）同一身份瓶颈负结果、可部署收益与 oracle 上限差 10 倍以上的证据下，停止方法优化并转入交付。canonical 重算 15 项审计全部 PASS（`cim/results/v8/summary/key_tables.md`）：v7 E1 68/180、E2 +5.475/+16.845（90/8/2）、E3 +0.586（45/22/33）、E4a 8/117=6.84%、v4 B0 72.09 / oracle 82.64 / A6 71.60 / A7 71.08、merged 655 gated 67.318。最终最佳官方 valid 保持 **control 54.40（1104053）**，**不再提交新 valid**；期末报告、最终 gallery、复现包与审计见 `round8_research_report.md`、`cim/viz/v8_final/gallery.html`、`v8_repro.md`、`round8_audit.md`。

> **最终冻结（v8）**：最佳官方 valid = **control 54.40（submission 1104053）**（SHA256 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`）；第二保险 baseline 54.35（1102402）。第8轮无新算法实验、无新 valid 提交；除非获得新身份先验资产（SAM3/强 ReID/检测/VLM）或训练预算/新目标，否则不再立项优化。
