# 第7轮方法冻结（BRIDGE：延迟锚点 + 双向修复，诊断性）

> 2026-12-14。对应 `verimem_plan_v7.md`、`round7_experiment_log.md`、`decision_log_v7.md`、`v7_repro.md`。
> **状态：诊断性方法冻结，不用于 valid 提交。** H3/D4 未通过；valid 保留 control **54.40（1104053）**。

## 1. 组成

| 模块 | 说明 | 资产/开关 |
|---|---|---|
| 事件 | S2 dev 340 个 GT 重现事件 / 98 视频；hard5 23 事件 | `cim/results/v6/events/s2dev_events.json` |
| baseline 逐帧预测 | `/tmp/v4/a3_s2dev`（A3 V-CIM 0 切换 = B0）；100 视频 | `/tmp/v4/a3_s2dev` |
| 延迟锚点 | [rf, rf+20] 内 oracle 选 baseline IoU 最高且 GT 面积≥0.2% 的帧；fallback 最大面积 | `delayed_anchor_repair.py` |
| E2 oracle | t_a 注入 GT mask；反向传播到 rf；只替换 [rf, t_a] 当前 object | `--anchor-source gt` |
| E3 self-anchor | t_a 注入 baseline 预测 mask；要求 anchor IoU≥0.5，否则 skip | `--anchor-source pred` |
| E4a 提案 | first-frame GT / last-seen mask 模板 NCC（6 尺度，radius 250）+ SAM2 mask/point prompt | `proposal_probe.py`、`proposal_anchor_save.py` |
| E1 诊断 | 重现帧 IoU 与 20 帧内恢复率 | `future_recovery.py` |

## 2. 冻结结果

| 实验 | 结果 | 说明 |
|---|---|---|
| E1 失败事件 20 帧恢复 | 68/180（37.8%）；hard5 7/15（46.7%） | D1 通过 |
| E2 oracle video J&F | 72.09→77.57（+5.47）；90 胜/8 负/2 平；无 >2pt 跌幅 | D2 通过 |
| E2 oracle reappear | 45.74→62.59（+16.85）；object 56.01→68.05（+12.04） | 延迟锚点上限强 |
| E3 self-anchor video J&F | 72.09→72.68（+0.59，~11% oracle）；45 胜/22 负/33 平 | D3 未通过 |
| E3 hard5 | J&F +0.12；disappear −2.38 | 需缺席守卫 |
| E4a baseline anchor 精度 | 223/340（65.59%） | weak 117 / strong 223 |
| E4a weak 提案 | hard5 6/9（小样本）；S2 dev 全量 8/117（6.84%）；probe oracle-best 9.4–12.0% | D4 未通过 |

## 3. 版本纪律

- 本文件冻结第7轮“延迟锚点 oracle / baseline 自锚点 / 模板+mask prompt 提案”诊断变体。
- 后续任何提案/验证/帧选择改动必须新建 v8，并重新在 no-GT / 全量事件口径评估；**禁止**把 hard5 的 6/9 外推到全量。
- 该变体为诊断性/负结果，不得用于 valid 提交；valid 保留 control 54.40。
