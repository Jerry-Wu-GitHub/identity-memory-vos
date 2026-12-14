# 第8轮复现说明（八轮总入口 + v8 收口审计/出图）

> 2026-12-14。对应 `verimem_plan_v8.md`、`round8_research_report.md`、`round8_experiment_log.md`、`decision_log_v8.md`、`method_freeze_v8.md`。
> 第8轮为收口轮，无新算法实验/无新 valid 提交；最终最佳 valid = control **54.40（1104053）**。

## 1. 环境

- 3 × NVIDIA L20（45GB 显存；8 核 CPU / 62GB 内存；除 `/mnt/workspace` 外约 59GB 磁盘）。
- Python 运行时（历史实验机 m1）：`/tmp/venv-cim/bin/python`（torch 2.10.0+cu128，CUDA available；cv2 4.11）；`import sam2` 指向 `/tmp/sam2_rcms_dev/sam2`（含 `cim_multiscale_candidate` / `verimem` 补丁）。
- 本地轻量复算（第8轮）：Python 3.12 + numpy / matplotlib 即可，无 GPU 依赖；纯读取仓库内 JSON/JSONL 重算 canonical 与出图。
- 外部数据/权重路径（不随仓库分发）：`/mnt/workspace/datasets`、`/mnt/workspace/models`、`/mnt/workspace/12_3_class`；临时帧/预测在 `/tmp`（如 m1 `/tmp/formal377/train`、`/tmp/v4/a3_s2dev`、`/tmp/v7/*`）。

## 2. 仓库内可复核资产

- `cim/results/v3/valid433_control.zip`（SHA256 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`，官方 54.40，submission 1104053）。
- `cim/results/v3/valid433_v3.zip`（54.28，1104039）、`valid433_v3_t070.zip`（54.35，1104065）。
- `cim/submissions/records/`（提交原始记录）与 `cim/submissions/submission_log.md`。
- `cim/results/v2/merged/merged_655_rows.jsonl` / `merged_655.json`。
- `cim/results/v4/metrics/*.jsonl`、`cim/results/v4/diag/`、`cim/results/v4/candidate_selector/selector.json`。
- `cim/results/v5/diag/`（`event_ceiling_ms_340.json`、`d3_bank_hard.json`、`d4/d5/d6/d7_*` 等）。
- `cim/results/v7/{diag,metrics,proposals}/`。
- `cim/results/v6/README.md`（原始候选中转/远程路径说明；大体积 JSONL 不随仓库）。
- `cim/results/v8/summary/{canonical_summary.json,key_tables.md,metrics_table.csv,asset_hashes.json}`。
- `cim/viz/v8_final/{gallery.html,captions.md,fig_v8_*.png}`。

## 3. 第8轮复现命令（本地即可）

```bash
# 1) 重算 canonical 表并执行 15 项审计检查
python cim/experiments/v8/build_summary.py

# 2) 渲染可读关键表
python cim/experiments/v8/make_tables.py

# 3) 生成最终 6 张汇总/诊断图
python cim/experiments/v8/make_final_viz.py

# 4) 重新生成资产哈希（报告/展示/审计文件全部写完后执行一次）
python cim/experiments/v8/build_summary.py
```

- 校验 control 包（PowerShell 或 bash）：
  ```powershell
  (Get-FileHash -Algorithm SHA256 cim/results/v3/valid433_control.zip).Hash.ToLower()
  # 期望 533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465
  ```
  ```bash
  sha256sum cim/results/v3/valid433_control.zip
  ```
- 离线查看最终 gallery：直接用浏览器打开 `cim/viz/v8_final/gallery.html`（所有图片为相对路径，引用 `cim/viz/v8_final/`、`cim/viz/report_figs/`、`cim/viz/v2_demo/` 内已有文件）。

## 4. 第1–7轮关键复现入口

| 轮次 | 计划/报告 | 复现说明/脚本 |
|---|---|---|
| 第1轮 CIM | `experiment_plan.md`、`cim_memory_recovery_report.md` | `cim/core/run_batch.py`（`--cim 1 --redetect 1 --readout 0`）；`cim/viz/*.py` |
| 第2轮 TrustGate | `v-cim_plan.md`、`trustgate_cim_v2_report.md` | `v2_repro.md`；`cim/core/iver/{train_iver,train_detector,run_gated.sh}` |
| 第3轮 VeriMem v3 | `verimem_plan_v3.md`、`verimem_experiment_report_v3.md` | `cim/core/iver/run_gated_v3.sh`；`cim/results/v3/` |
| 第4轮 VeriMem-R | `verimem_plan_v4.md`、`round4_research_report.md` | `v4_repro.md`；`cim/results/v4/` |
| 第5轮 TRACE/GridVer | `verimem_plan_v5.md`、`round5_research_report.md` | `v5_repro.md`；`cim/experiments/v5/`、`cim/results/v5/` |
| 第6轮 VERITAS | `verimem_plan_v6.md`、`round6_research_report.md` | `v6_repro.md`；`cim/experiments/v6/`、`cim/results/v6/README.md`（原始候选远程） |
| 第7轮 BRIDGE | `verimem_plan_v7.md`、`round7_research_report.md` | `v7_repro.md`；`cim/experiments/v7/`、`cim/results/v7/` |
| 第8轮 FINALIZE | `verimem_plan_v8.md`、`round8_research_report.md` | 本文件；`cim/experiments/v8/`、`cim/results/v8/summary/`、`cim/viz/v8_final/` |

## 5. v7 关键命令（摘要，完整见 `v7_repro.md`）

```bash
cd /mnt/workspace/cv_group/cim/core
PY=/tmp/venv-cim/bin/python

$PY /tmp/v7/future_recovery.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --ann /tmp/formal377/train/Annotations --pred /tmp/v4/a3_s2dev \
  --out /mnt/workspace/cv_group/cim/results/v7/diag/future_recovery.json

$PY /tmp/v7/delayed_anchor_repair.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --anchor-source gt --out-dir /tmp/v7/oracle_delayed_s2dev \
  --log /mnt/workspace/cv_group/cim/results/v7/diag/oracle_delayed_s2dev.jsonl \
  --rev-root /tmp/v7/rev_oracle

$PY /tmp/v7/delayed_anchor_repair.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --anchor-source pred --out-dir /tmp/v7/self_anchor_s2dev \
  --log /mnt/workspace/cv_group/cim/results/v7/diag/self_anchor_s2dev.jsonl \
  --rev-root /tmp/v7/rev_self
```

- 评测：`cim/eval/run_eval.py` + `cim/eval/aggregate.py`（参数见 `v7_repro.md`）。
- 提案：`/tmp/v7/proposal_probe.py`、`/tmp/v7/proposal_anchor_save.py`、`/tmp/v7/analyze_proposals.py`（对应仓库 `cim/experiments/v7/`）。

## 6. 注意事项

- 所有可部署结论必须使用 no-GT 口径；GT-dedup 与 oracle 仅用于诊断/上限，报告中已标注。
- v6 原始候选 JSONL/预测 PNG 在远程机器（路径见 `cim/results/v6/README.md`），本地重算使用报告中的已审计数字并在 canonical 表中标注 report-sourced。
- `valid433_control.zip` 是最终提交，勿修改；任何新的 valid 提交需另立计划（本项目已停止优化）。
- 结果口径：v4/v7 metrics 是分数制（0–1）转百分比；merged_655 rows 的 b0/cim 已是百分制。`build_summary.py` 已处理。
