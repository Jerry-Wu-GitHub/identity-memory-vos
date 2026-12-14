# 第7轮实验记录（BRIDGE：延迟锚点 + 双向修复）

> 开始：2026-12-14。三机 m1/m2/m3（3 × NVIDIA L20 45GB，8 核 / 62GB）。
> 计划：`verimem_plan_v7.md`。
> 当前最佳 valid：control **54.40（1104053）**；baseline 54.35（1102402）。
> 结论先行：**D1 通过、D2 通过、D3 未通过、D4 未通过**。延迟锚点 oracle 在 S2 dev 上 video-level J&F **72.09→77.57（+5.47）**、reappear **45.74→62.59（+16.85）**，证明“延迟锚点 + 反向桥接”上限很强；但 baseline 自锚点只保留约 11% 增益（+0.59 video J&F），first-frame/last-seen 模板+m mask prompt 提案在 117 个 weak 事件上仅 8 个锚点 IoU≥0.5（6.84%），锚点精度远低于 0.70。按计划停止 Track A 集成/valid 提交，control 54.40 保底。

## 0. G0 环境与资产（2026-12-14）

### 0.1 访问方式

- m1：7860 端口 terminal 服务异常（GET `/terminal/api/v1/terminals/` 500；新建 terminal 无输出；services 显示 port 2000 terminal 已 stopped，last_exit_code -9）。改用 **OpenCode 2004 `/session/{id}/shell` API**（`/mnt/workspace/cv_group` 目录，session `ses_d8bcfd08affeHd6Uw2NgVJyBhs`）执行命令；返回 bash tool JSON。
- m2/m3：7860 `/terminal` WebSocket 正常；使用本地 `rc.py` 建立持久 bash terminal（m2 `7b189304-...`、m3 `daa6f1de-...`）；发送二进制帧，`\r` 提交。
- 本地 helper：`m1lib.py`（m1 shell/upload）、`rc.py`（m2/m3 terminal）、`m1sh.py`。
- m1 清理：无第4–6轮长任务残留；`/tmp` 中 `/tmp/valid_all` 27G 已删除（可由 `/mnt/workspace/datasets/MOSEv2/valid_parts` 或 m3 `valid.tar.gz` 重建），释放后根盘 36G 可用。

### 0.2 资产核对

- m1：`/tmp/formal377/train`（367 视频，JPEGImages/Annotations，S1/S2 dev/test）、`/tmp/mose_train_pool`（335 视频）、`/tmp/v4/a3_s2dev`（S2 dev 零样本 baseline 逐帧预测，A3 V-CIM 0 切换，等同 B0）、`/tmp/v4/eval_base_s2dev`、`/tmp/v6` 脚本、`/tmp/v4`/`/tmp/v5` 脚本。
- 本地 `cim/results/v3/valid433_control.zip` SHA256 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`，与历史一致；m1 远程缺该 zip（不影响本轮诊断；若需 valid 需经 2001 上传）。
- m1 `/tmp/venv-cim/bin/python`：torch 2.10.0+cu128、CUDA available、cv2 4.11；`import sam2` 解析到 `/tmp/sam2_rcms_dev/sam2`（v6 补丁版，含 `cim_multiscale_candidate`/`verimem`）。
- m2/m3：系统 python 3.12.13 有 torch 2.10.0+cu128/cv2/numpy；无 `/tmp/formal377`；m2 有 results/v6 candidates shard B；m3 有 data/{dev60,train_clips,valid,...} 与 `/mnt/workspace/datasets/MOSEv2/valid.tar.gz`。
- 验证 `/tmp/v4/a3_s2dev` 与 `s2dev_events.json` 的 `iou_at_reappear`：前 20 事件最大误差 0.0；数据/预测语义正确。

## 1. E1：未来恢复诊断（D1，通过）

- 脚本：`cim/experiments/v7/future_recovery.py`（m1 `/tmp/v7/future_recovery.py`）。
- 输入：`s2dev_events.json`（340 事件 / 98 视频）、`/tmp/formal377/train/Annotations`、`/tmp/v4/a3_s2dev`。
- 输出：`/mnt/workspace/cv_group/cim/results/v7/diag/future_recovery.json`。
- 定义：`recovered_k` = 重现帧 baseline IoU <0.1，且重现后 k 帧窗口内任一帧 baseline IoU ≥0.5。

| 指标 | 数值 |
|---|---:|
| 340 事件中重现帧 IoU<0.1 | 180 |
| 其中 5 帧内恢复 | 50（27.8%） |
| 其中 10 帧内恢复 | 63（35.0%） |
| 其中 20 帧内恢复 | **68（37.8%）** |
| hard5 失败事件 / 20 帧恢复 | 15 / 7（46.7%） |
| absent 10–29 帧失败事件 / 20 帧恢复 | 54 / 14（25.9%） |
| 面积 <0.5% 失败事件 / 20 帧恢复 | 154 / 61（39.6%） |
| 中位 best_later_step | 3 帧 |

- **D1 判定**：37.8% ≥30%，通过；self-anchor 有约 1/3 失败事件的供给。hard5 46.7%，全量 10–29 帧缺席较弱（25.9%）。

## 2. E2：延迟锚点 oracle（D2，通过）

- 脚本：`cim/experiments/v7/delayed_anchor_repair.py`（m1 `/tmp/v7/delayed_anchor_repair.py`）。
- 做法：oracle 选 t_a = [rf, rf+20] 内 baseline IoU 最高且 GT 面积 ≥0.2% 的帧（否则面积最大帧）；在 t_a 注入 **GT mask**；对 [rf, t_a] 反向帧序列跑 SAM2，反向传播到 rf；只替换 [rf, t_a] 目标 object 的 mask；其他帧/其他 object 保持 baseline。
- hard5 pilot（23 事件，全部 repaired）：
  - video-level：J&F 59.51→**60.60（+1.09）**；reappear 34.90→44.85（+9.95）；disappear 69.03→65.81（−3.21）；4 胜/1 负。
  - 事件级：15/23 改善（Δ mean gap >0.05），0 变差，8 持平；mean Δ gap = +0.257，mean Δ at rf = +0.213。
- S2 dev 全量（340 事件，全部 repaired）：
  - object-level：J&F 82.07→**84.90（+2.83）**；reappear 56.01→**68.05（+12.04）**；disappear 88.37→88.58（+0.21）。
  - video-level：J&F 72.09→**77.57（+5.47）**；reappear 45.74→**62.59（+16.85）**；disappear 83.44→83.76（+0.33）；**90 胜 / 8 负 / 2 平**；无单视频跌幅 >2pt；最差 −1.77（xzl5r5wi）；最好 +36.43（l0ek62ei）、+27.46（uggvrwfr）、+27.23（czo7tdq5）、+27.14（1wga7gtu）、+25.46（49s7f9p4）。
- **D2 判定**：reappear +12.04 object / +16.85 video，video J&F +5.47，通过（≥+10 reappear；≥+3 J&F 在 video 口径通过）。延迟锚点上限真实且很大。

## 3. E3：baseline 自锚点修复（D3，未通过）

- 同脚本，`--anchor-source pred`：t_a 选 baseline IoU 最高帧，要求 baseline anchor IoU ≥0.5，否则 skip；锚点 mask = t_a 的 baseline 预测 mask；反向传播同 E2。
- S2 dev 全量：223 repaired / 117 skipped。
  - object-level：J&F 82.07→82.38（**+0.31**）；reappear 56.01→57.13（+1.12）；disappear 88.37→88.31（−0.06）。
  - video-level：J&F 72.09→72.68（**+0.59**）；reappear 45.74→47.50（+1.76）；disappear 83.44→83.28（−0.16）；45 胜/22 负/33 平；无单视频跌幅 >2pt；最差 −1.88（xzl5r5wi）；最好 +12.71（1yywsruc）、+6.18（k8w3vjn1）、+5.76（7jwolo4g）、+4.67（vr10gy9y）、+3.58（fom0ccgy）。
  - 只保留 E2 增益的约 **11%**（0.59/5.47 video；0.31/2.83 object；1.76/16.85 reappear）。
- hard5：14 repaired / 9 skipped；video J&F 59.51→59.63（+0.12）；reappear 34.90→34.45（−0.45）；disappear 69.03→66.65（**−2.38**，absence 幻觉风险）；事件级 4 改善/0 变差/10 持平，mean Δ gap +0.0385。
- **D3 判定**：<+1.0 且仅保留 ~11% oracle 增益，未通过。self-anchor 安全但增益太小；hard5 disappear 下降说明若无缺席守卫不能直接集成。

## 4. E4a：身份条件化模板提案（H3/D4，未通过）

- 脚本：`cim/experiments/v7/proposal_probe.py`（probe）、`proposal_anchor_save.py`（保存 anchor mask）、`analyze_proposals.py`。
- 设置：at t_a（E2 oracle ta）；模板来自 first-frame GT mask 和 last-seen GT（probe）/ last-seen baseline pred（save）；模板 NCC（gray 0.6 + grad 0.4，6 尺度，local radius 250）取峰；SAM2 mask prompt + point prompt 解码；IoU 对 GT only 用于评测。
- hard5 pilot（23 事件）：
  - baseline anchor IoU ≥0.5：14/23（60.9%）；weak 9 事件。
  - weak 事件 oracle-best mask prompt ≥0.5：**6/9（66.7%）**，mean IoU 0.630；first-only 5/9（55.6%），last-seen GT 6/9；strong 事件 proposals 只有 3/14（21.4%），说明强 baseline 事件应保留 baseline。
- S2 dev 全量（340 事件）：
  - baseline anchor IoU ≥0.5：**223/340（65.59%）**，mean 0.6018；weak 117 事件。
  - oracle-best proposals（last+first，best mask_prompt）≥0.5：全量 20.88%；weak **9.4%（11/117）**，mean 0.0916；strong 26.9%。
  - oracle-best point_any：全量 26.18%；weak 12.0%（14/117）；strong 33.6%。
  - 单源 mask_prompt：last 14.12%、first 11.94%；point_any：last 17.65%、first 15.52%。
  - `proposal_anchor_save.py`（first-frame GT + last-seen baseline pred 模板，NCC 选择源/尺度，SAM2 mask prompt 解码）：117 weak 事件中仅 **8 个锚点 IoU≥0.5（6.84%）**，mean IoU 0.0695；good 事件：d7o12qjx、qmn6zqgq、0zp43ehc×3、ssi88irj、3k6x255n f485、hy97dn1d。
  - 选择校准：`pred_mask ≥0.8` 时 weak 提案 precision 仅 0.136（recall 1.0）；NCC 对好坏无可分性（good mean 0.418 vs bad 0.425）。另发现 SAM2 pred_iou 会在错误尺度上过自信（0zp：scale 0.5 pred 0.95 / IoU 0；scale 1.33 pred 0.81 / IoU 0.94），尺度/源选择不能用 pred_iou。
- **D4 判定**：weak 锚点精度 6.84%（oracle-best 提案上限也仅 9.4–12.0%），远低于 0.70；即使与 baseline 强锚点合并（223+8=231/340=67.9%）也未达 0.70 且需 oracle 门控。**H3/D4 未通过**。

## 5. 判定与下一步

| Gate | 结果 | 动作 |
|---|---|---|
| G0 | 通过 | 三机可用；m1 用 OpenCode 2004 shell；control SHA 本地核对一致 |
| D1 | 通过 | 37.8% 失败事件 20 帧内恢复；hard5 46.7% |
| D2 | 通过 | 延迟锚点 oracle video J&F +5.47 / reappear +16.85 |
| D3 | 未通过 | self-anchor video J&F +0.59（~11% oracle）；hard5 disappear −2.38 |
| D4 | 未通过 | weak 锚点精度 6.84%；提案天花板 9.4–12.0% |

- 按 `verimem_plan_v7.md` 预案：**停止 Track A 集成/valid 提交**；不运行 S1/S2 test、test60b、rand200；不提交 valid；control **54.40（1104053）** 保持。
- 本轮研究结论：
  1. 延迟锚点 + 反向桥接的 oracle 上限很强（video J&F +5.47 / reappear +16.85），且 90/100 视频改善、无 >2pt 跌幅；这验证了“换帧”的方向。
  2. 真正的瓶颈不是“有没有锚点增益”，而是**锚点身份/质量**：baseline 自锚点只能保留 ~11% 收益；模板 + mask prompt 提案在 S2 dev weak 事件上只有 6.84% 可达 IoU≥0.5。
  3. hard5 的 6/9 提案命中是小样本偏差，不能外推；全量 340 事件才是可靠口径。
  4. 若要继续：需要更强的身份条件化锚点生成/验证（例如 first+last-seen 多模板 + 检测/ReID/更强解码、oracle 门控的候选锚点训练），或转 Track V（FPN/DINO + 负原型的 no-GT verifier，但需重新解码候选 mask，成本高）；否则以本轮诊断 + CIM/TrustGate 安全系统交付。

## 6. 资产与路径

- 计划：`verimem_plan_v7.md`；本记录：`round7_experiment_log.md`；决策：`decision_log_v7.md`；方法冻结：`method_freeze_v7.md`；复现：`v7_repro.md`。
- 脚本：`cim/experiments/v7/`（`future_recovery.py`、`delayed_anchor_repair.py`、`event_gain.py`、`proposal_probe.py`、`proposal_anchor_save.py`、`analyze_proposals.py`、`analyze_anchor_save.py`、`compare_eval.py`、`fill_baseline.py`、`inspect_data.py`）。
- m1 结果：`/mnt/workspace/cv_group/cim/results/v7/`
  - `diag/future_recovery.json`、`diag/oracle_delayed_s2dev.jsonl`、`diag/self_anchor_s2dev.jsonl`、`diag/oracle_delayed_hard5.jsonl`、`diag/self_anchor_hard5.jsonl`、`diag/gain_*_hard5.json`
  - `metrics/oracle_delayed_s2dev.jsonl`、`metrics/self_anchor_s2dev.jsonl`、`metrics/oracle_delayed_hard5.jsonl`、`metrics/self_anchor_hard5.jsonl`、`metrics/base_hard5.jsonl`、`metrics/summary_*.json`
  - `proposals/proposal_probe_s2dev.json`、`proposals/proposal_probe_hard5.json`、`proposals/proposal_anchors_first_s2dev.json`、`proposals/anchors_first/`（117 masks）
- 临时预测：`/tmp/v7/oracle_delayed_s2dev`、`/tmp/v7/self_anchor_s2dev`、`/tmp/v7/oracle_delayed_hard5`、`/tmp/v7/self_anchor_hard5`；评测：`/tmp/v7/eval_*`。
