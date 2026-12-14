# 第8轮独立审计报告（v8 FINALIZE）

> 日期：2026-12-14。审计脚本：`cim/experiments/v8/build_summary.py`、`cim/experiments/v8/audit_delivery.py`。
> 审计对象：第1–7轮关键结果的可重算性、第8轮交付物完整性、哈希、链接、口径与防泄漏。
> 审计结论：**通过**（重算检查 15/15 PASS；交付检查全部 PASS）。最终最佳官方 valid = **control 54.40（submission 1104053）**。

## 1. 审计范围与方法

1. **原始数据重算**：只读取仓库内原始 JSON/JSONL/CSV，不信任报告中的手写数字；按 `cim/eval/aggregate.py` 同一公式重算 video-level / object-level 指标（video-level = 每个视频内 object 均值，再对视频平均）。
2. **哈希核对**：对最终 control zip 与第3轮两个对照 zip 计算 SHA256；对关键结果/脚本/文档生成 `asset_hashes.json`。
3. **交付物与链接检查**：检查必需文件存在；解析 Markdown 链接/图片/代码路径与 `gallery.html` 的图片 `src`，逐一验证目标存在。
4. **评分项完整性**：检查最终报告是否覆盖任务书要求的方案介绍、定性结果、定量结果、实验设备、成员分工。
5. **口径与红线**：确认 oracle / GT-dedup 未被写成可部署结果；确认无新算法实验、无新 valid 提交、control zip 未修改。

## 2. 数字重算结果（15/15 PASS）

| 检查项 | 结果 | 重算详情 |
|---|---|---|
| v7 E1 recovered_20 | PASS | 180 失败事件中 5/10/20 帧恢复 50/63/68（37.8%）；hard5 7/15（46.7%） |
| v7 E2 video J&F Δ | PASS | +5.475（72.093→77.567） |
| v7 E2 reappear Δ | PASS | +16.845（45.742→62.587） |
| v7 E2 胜/负/平 | PASS | 90/8/2；drop>2pt=0 |
| v7 E3 video J&F Δ | PASS | +0.586（72.093→72.678） |
| v7 E3 胜/负/平 | PASS | 45/22/33（胜/负按 1e-6 容差） |
| v7 E4a saved anchor | PASS | 8/117 = 6.84%，mean IoU 0.0695 |
| v7 E2 diagnostic repaired | PASS | 340/340 |
| v7 E3 diag repaired/skipped | PASS | 223/117 |
| v4 B0 S2 dev | PASS | 72.09（与 v4 `base_s2dev` / `a3_s2dev` 逐视频一致，最大误差 0.0） |
| v4 Oracle per-object | PASS | 82.64（+10.55） |
| v4 A6 | PASS | 71.60（−0.49） |
| v4 A7 | PASS | 71.08（−1.01） |
| merged 655 TrustGate | PASS | 67.31796564016993（B0 67.2609 / CIM 67.1562） |
| merged 655 门控规则 | PASS | 655/655 行与 `p≥0.55 或 (p≥0.50 且 empty_rate>0.5)` 一致 |

补充重算（写入 `cim/results/v8/summary/canonical_summary.json`）：
- v5 event ceiling 340 事件：trigger ±2 覆盖 90.6%；any-correct 13.8%；top-1 2.6%；
- v5 hard5 best bank：16/23 = 69.6%；DINO stride24 最好 top-1 7/23 = 30.4%（0.3p+1.0dino，重算验证）；
- v7 E2/E3 object-level：E2 84.90/68.05；E3 82.38/57.13；hard5 E2 +1.09（disappear −3.21）；hard5 E3 +0.12（disappear −2.38）。

## 3. 哈希核对

| 文件 | 结果 | SHA256 / 说明 |
|---|---|---|
| `cim/results/v3/valid433_control.zip` | PASS | `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`（76,869,304 bytes） |
| `cim/results/v3/valid433_v3.zip` | PASS | `a9ab6d4bf4eded049ab38dabab135167bf7dd08b21a0d72a74857df1f44aa19a` |
| `cim/results/v3/valid433_v3_t070.zip` | PASS | `24a6fdaee20c4adbf6a78f52a31fdb6f7df0e42a71aecdba38a5cb6b50069f55` |

- 资产完整清单见 `cim/results/v8/summary/asset_hashes.json`（含关键结果文件、脚本与报告/展示文档哈希）。

## 4. 交付物与链接检查

- 必需文件：全部存在（计划、报告、实验日志、决策日志、冻结、复现、审计、展示大纲、README、v8 脚本/结果/图/gallery/captions）。
- Markdown 链接/代码路径检查：无失效目标（脚本 `audit_delivery.py` 逐项解析）。
- `cim/viz/v8_final/gallery.html` 图片 `src`：全部存在（新建 6 图 + 复用 `report_figs` / `v2_demo` 既有素材）。
- 报告评分项覆盖：方案介绍（八轮方法）、定性结果（含 baseline 同帧对比与失败案例）、定量结果（官方 valid/655/S2 dev/瓶颈表）、实验设备（3×L20 45GB等）、成员分工（A/B/C 角色帽与时间线）全部覆盖。
- 无未完成占位标记（受检文档）。

## 5. 口径与红线审计

1. **deployable vs oracle 标注**：报告中 E2 延迟锚点、v4 Oracle per-object、E2/E3 诊断均明确标注 ORACLE/diagnostic；gallery/captions 每图有 deployable/ORACLE DIAGNOSTIC 标签；未将 GT-dedup 64.5% 当作可部署结果（标注 LEAKED/diagnostic only）。
2. **no-GT 口径**：第6轮及之后所有可部署候选/锚点结论均使用 no-GT；GT 仅用于标签/oracle/评测。
3. **防泄漏**：628 pool 与 655 评测视频哈希不相交说明保留；train/verifier 视频级拆分；S2 dev 仅作 dev；test/valid 未在 v8 重新调参。
4. **红线**：第8轮无新推理/训练/new valid；control zip 仅只读校验；README/报告/冻结文档一致声明不再提交新 valid。

## 6. 遗留差异与说明（不影响结论）

1. **v6 原始大体积候选不在仓库**：仅保留 `cim/results/v6/README.md` 与报告；canonical 表中 v6 数字标注 `report-sourced`，未在本地重算（其第6轮报告已与 v5/v4 资产及口径交叉一致）。
2. **TrustGate 提交 id**：`cim/submissions/records/submit_1102351.json` 是一次早期 Submitting 记录（bundle `valid_gated_trustgate.zip`）；各报告与提交日志中的最终 TrustGate 官方成绩 id 为 **1102394（54.07）**。本审计以报告/提交日志的最终 id 为准，并保留原始记录不删除。
3. **valid 重跑波动**：baseline 54.35 与 control 54.40 的 +0.05 来自同模型重跑像素级/不同包差异，不应解读为方法收益；报告已说明。
4. **历史报告中的小样本数字**：hard5 6/9 提案命中（v7 E4a pilot）未外推；canonical/报告以全量 340/117 weak 事件口径为准（8/117=6.84%）。

## 7. 审计签署

| 项目 | 结果 |
|---|---|
| 数字重算（`build_summary.py`） | 15/15 PASS |
| 交付检查（`audit_delivery.py`） | PASS（见 `cim/results/v8/summary/delivery_audit.json`） |
| 哈希核对 | PASS |
| 链接/素材检查 | PASS |
| 红线（无新 valid/无新算法） | PASS |
| **最终最佳 valid** | **control 54.40（submission 1104053）** |
| **审计结论** | **PASS — 交付冻结** |
