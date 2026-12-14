# 决策日志 v7（第7轮：BRIDGE）

> 规范：任何代码/阈值/划分变更追加一条；记录日期、决策、证据、影响范围。
> 关联：`verimem_plan_v7.md`、`round7_experiment_log.md`。

## D001（2026-12-14）G0：m1 访问切换与磁盘清理

- m1 7860 terminal 服务异常（list 500、新 terminal 无输出、port 2000 stopped），改用 OpenCode 2004 `/session/{id}/shell` API（session `ses_d8bcfd08affeHd6Uw2NgVJyBhs`，目录 `/mnt/workspace/cv_group`）。
- m2/m3 使用 7860 `/terminal` WebSocket 持久 bash（`rc.py`，二进制帧 + `\r`）。
- 删除 m1 `/tmp/valid_all`（27G，valid433 帧）；可由 valid_parts/m3 valid.tar.gz 重建。根盘 9.4G→36G 可用。
- 未改动数据/权重/control。

## D002（2026-12-14）E1：baseline 预测口径

- 使用 `/tmp/v4/a3_s2dev` 作为 S2 dev B0 逐帧预测（A3 V-CIM 0 切换，记录与 B0 一致）。
- 与 `s2dev_events.json` 的 `iou_at_reappear` 核对前 20 事件，最大误差 0.0；数据/预测语义正确。
- 事件级 `recovered_k` 定义：重现帧 IoU<0.1 且 k 帧窗口内任一帧 IoU≥0.5。

## D003（2026-12-14）E2/E3：延迟锚点修复实现

- 新脚本 `delayed_anchor_repair.py`：t_a 选 [rf, rf+20] 内 baseline IoU 最高且 GT 面积≥0.2% 的帧（fallback 面积最大）；反向帧目录 symlink + SAM2 predictor；仅替换 [rf, t_a] 当前 object；其他 object/帧保持 baseline。
- E2 用 GT 锚点（oracle）；E3 用 baseline 预测锚点（要求 anchor IoU≥0.5，否则 skip）；用于测量延迟锚点上限与自锚点保留比例。
- 修复输出缺失帧 bug：merge 中先检查 shape 再 unlink/write；为无事件的 2 个 S2 dev 视频（5twvf4ju、61urdhg8）创建 baseline symlink，保证 100 视频齐全。

## D004（2026-12-14）E2/E3 判定

- E1/D1 通过：37.8% 失败事件 20 帧内恢复（hard5 46.7%）。
- E2/D2 通过：S2 dev video J&F 72.09→77.57（+5.47），reappear 45.74→62.59（+16.85），90 胜/8 负/2 平，无 >2pt 跌幅。
- E3/D3 未通过：video J&F 72.09→72.68（+0.59，~11% oracle），reappear +1.76，hard5 disappear −2.38；self-anchor 增益不足且需缺席守卫。
- 决定：进入 E4a 提案/验证诊断；不直接集成 E3。

## D005（2026-12-14）E4a：身份条件化模板提案

- 新增 `proposal_probe.py`、`proposal_anchor_save.py`、`analyze_proposals.py`、`analyze_anchor_save.py`。
- hard5 pilot（23 事件）：weak baseline 9 事件上 oracle-best mask prompt 6/9（66.7%）≥0.5；但这是小样本。
- S2 dev 全量（340 事件）：baseline anchor≥0.5 223/340（65.59%）；weak 117；oracle-best proposals mask_prompt 全量 20.88%（weak 9.4%），point_any 26.18%（weak 12.0%）；first/last 单源约 12–18%。
- `proposal_anchor_save.py`（first-frame GT + last-seen baseline pred 模板，NCC 选源/尺度，SAM2 mask prompt）：117 weak 仅 8 个 anchor IoU≥0.5（6.84%），mean IoU 0.0695；pred_mask≥0.8 precision 0.136；NCC 无法区分好坏。
- 发现 SAM2 pred_iou 在错误尺度上过自信（0zp scale 0.5 pred 0.95/IoU 0；scale 1.33 pred 0.81/IoU 0.94）；尺度/源选择必须用 NCC/外观而非 pred_iou。
- D4 未通过（weak 精度远低于 0.70；合并 baseline 强锚点最多 231/340=67.9% 且需 oracle 门控）。

## D006（2026-12-14）收口决定

- 按计划 H3/D4 未通过：停止 Track A 集成与 valid 提交；不运行 S1/S2 test、test60b、rand200；不提交 valid。
- 保留 control **54.40（1104053）**；不重复提交。
- 交付本轮诊断：延迟锚点 oracle 上限（+5.47 video J&F / +16.85 reappear）、自锚点保留比例（~11%）、模板提案 weak 锚点精度（6.84%）；结论为“延迟锚点方向有效，但锚点身份/质量生成仍是硬瓶颈”。
- 待办（若继续）：Track V（FPN+DINO+负原型的 no-GT verifier，需重新解码候选 mask，成本高）；或 first+last-seen 多模板 + 更强检测/ReID/解码；或转交付。
