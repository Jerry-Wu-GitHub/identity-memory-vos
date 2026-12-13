# CV Group 复现仓库：CIM v1 + TrustGate v2 + VeriMem-R v4

> 轮次：第1轮 CIM v1（报告 `cim_memory_recovery_report.md`）；第2轮 TrustGate（报告 `trustgate_cim_v2_report.md`）；第3轮 VeriMem/官方特征 IVer（报告 `verimem_experiment_report_v3.md`）；第4轮 VeriMem-R（长期消失/重现诊断，报告 `round4_research_report.md`，负结果）。

本仓库包含复杂场景 VOS（MOSEv2）四阶段工作的代码、主要实验数据、计划与报告：

- **v1（第1轮）**：CIM（负证据记忆 + 竞争感知恢复），报告 `cim_memory_recovery_report.md`；
- **v2（第2轮）**：TrustGate（IVer 身份校验 + 视频级失败门控），报告 `trustgate_cim_v2_report.md`；
- **v3（第3轮）**：VeriMem / 官方特征 IVer v3；valid control 54.40、v3 accept 0.5 54.28（负结果），报告 `verimem_experiment_report_v3.md`；
- **v4（第4轮）**：VeriMem-R（多尺度候选 + selector + W=3 + per-object 修复）；S2 dev 可部署 A6 71.60 vs B0 72.09（−0.49），oracle 82.64（+10.55）；不提交 valid，报告 `round4_research_report.md`。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `cim/` | 可复现代码与结果：`core/`（SAM2+RCMS+CIM+IVer）、`experiments/v4/`（第4轮诊断/消融脚本）、`eval/`（官方指标）、`tools/`、`data/splits/`、`mining/`、`viz/`、`submissions/`、`docs/`、`results/` |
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
| valid 433（官方） | **54.35（最佳）** | 53.58（v1 参考） | 54.07 |

第4轮（S2 dev 开发结果，非 test/valid）：Oracle per-object **82.64（+10.55）**；可部署 A6（多尺度+selector+W=3）**71.60（−0.49）**；A7 +repair **71.08（−1.01）**；保守 V-CIM 0 切换（72.09）。最佳 valid 仍为 control **54.40（1104053）**。
