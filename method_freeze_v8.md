# 第8轮最终方法冻结（FINALIZE：CIM + TrustGate 安全恢复系统 + 诊断结论）

> 2026-12-14。对应 `verimem_plan_v8.md`、`round8_research_report.md`、`round8_experiment_log.md`、`decision_log_v8.md`、`v8_repro.md`。
> **状态：最终交付冻结。第8轮无新算法、无新阈值、无新 valid 提交。最终最佳官方 valid：control 54.40（submission 1104053）。**

## 1. 最终定位

本项目交付两类成果：

1. **安全可部署系统（研究原型）**：`TrustGate + CIM v1 gate2` 的按需灾难 ID-switch 恢复系统（默认关闭时逐位回退 B0；启用时由视频级失败门控决定是否调用 CIM）。在 655 唯一视频合并上 67.318 vs B0 67.261（+0.057），Gate−CIM +0.162；36cc4055 1.25→16.44、2bc0bba4 +20.39；健康拥挤视频误切换被门控消除。官方 valid 433 上 TrustGate 54.07 < baseline 54.35，因此**正式提交保留 baseline/control 54.40**。
2. **诊断与边界证据（核心科学贡献）**：长期消失/重现的 oracle 上限（per-object +10.55/reappear +28.74；延迟锚点 +5.47/+16.85）；候选生成 scale 与 ceiling（no-GT 62.6%）；选择/锚点精度瓶颈（top-1 19–30%、weak 锚点 6.84%）；GT-dedup 泄漏（64.5%→4.3%）；这些证据共同支撑“当前特征/资源条件下优化路线已到边界”的结论。

## 2. 冻结参数（与历史版本一致，未改动）

### 2.1 CIM v1 gate2

| 项 | 冻结值 |
|---|---|
| 特征 | SAM2 FPN 1/16（64×64×256），mask 池化 + L2 归一化 |
| 负原型 | 首帧 8×8 网格 hard-negative top-8（排除目标重叠格），库上限 16 |
| 综合分 | `S(m)=IoU_head+0.3*s+ − 0.5*s−` |
| 触发 | 每 2 帧；默认 mask 为空或 (`map_default<0.30` 且 `peak−map_default>0.25`) |
| 窗口 | 上帧质心+速度，半径 8 特征格 |
| 门控 | 空默认 obj_score>−0.6；非空 `map_default≥0.30`；`p0≥0.55`；`neg≤0.60`；面积比 [0.5,2]；峰距≤8；增益>0.15；max switches=20 |
| 兼容开关 | `--cim 1 --redetect 1 --readout 0`（readout 默认关闭）；关闭即回退 B0 |

### 2.2 TrustGate v2

| 项 | 冻结值 |
|---|---|
| IVer-D | FPN 1/4+1/8+1/16 mask/ring/bbox 描述子 + 首帧锚点 + 几何 + CIM 负原型（1078 维；v1b 1080 维）；2 层 MLP 256 hidden GELU dropout 0.2；输出 p_correct 与 IoU 辅助 |
| 训练池 | 628 videos（与 655 评测视频哈希不相交），视频级 70/30；verifier-val AUROC 0.937（default 0.848） |
| 视频级检测器 | 8 维 logistic：`n_objects, p_mean, p_min, frac_p_lt_010, empty_rate, tiny_rate, obj_score_mean, neg_max_mean`；label=基线 J&F<20；pool 验证 AUC 0.750 / AUPRC 0.276 |
| 门控规则 | `p≥0.55` 或 (`p≥0.50` 且 `empty_rate>0.5`)；只对标记视频运行 CIM 覆盖 |
| 资产 | `cim/results/v2/iver_d/iver.pt`、`cim/results/v2/gate_final/detector.json` |

### 2.3 最终提交包（只读冻结）

| 项 | 值 |
|---|---|
| 最终最佳 | **control**，`cim/results/v3/valid433_control.zip`，官方 J&F_new **54.40**，submission **1104053** |
| SHA256 | `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465` |
| 第二保险 | baseline 重跑 **54.35**（submission 1102402）；v3 accept 0.7 亦为 54.35（1104065） |
| 不再提交 | 第8轮不产生新 valid 包；不重跑 valid433；不修改 control zip |

## 3. 冻结的诊断结论（引用 canonical 表）

| 轮次 | 冻结结论 | 关键数字 |
|---|---|---|
| v4 | 完美重捕获上限强，可部署变体负 | Oracle per-object 82.64（+10.55）；reappear 74.48（+28.74）；A6 71.60（−0.49）；A7 71.08（−1.01） |
| v5 | 候选生成可改进，选择是硬瓶颈 | 340 事件 any-correct 13.8%；hard5 ceiling 16/23=69.6%；GridVer val top-1 26%/top-5 73%；DINO 最好 top-1 7/23=30.4% |
| v6 | no-GT ceiling 62.6%，选择仍不足；GT-dedup 泄漏 | 213/340=62.6%；metadata A→B top-1 19.4%；DINO patch 26.1%；GT-dedup 64.5%→4.3% |
| v7 | 延迟锚点上限强，自锚点/提案不足 | E1 37.8%（68/180）；E2 +5.47/+16.85（90/8/2）；E3 +0.59（约 11%）；E4a weak 8/117=6.84% |
| v1–v3 | 安全重尾恢复系统 + 门控止损，valid 未超强 baseline | 655 合并 Gate 67.318 vs B0 67.261；valid control 54.40 |

## 4. 版本纪律

- 本文件冻结第1–8轮最终系统、资产与结论；任何后续方法研究必须新建 v9 计划，重新预注册 gate，不得在 valid 上调阈值。
- 第8轮交付物（报告/gallery/复现/审计）以 `cim/results/v8/summary/asset_hashes.json` 为准；禁止修改已冻结的 control zip 与 canonical 数字。
- 如未来获得 SAM3 权重/强 ReID/检测/VLM 或额外训练预算，需先证明新身份先验能把 top-1/commit precision/锚点 precision 推过安全线，再考虑重启。
