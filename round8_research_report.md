# 复杂场景视频目标分割：从竞争记忆、可信门控到可验证重捕获的系统性研究 —— 期末最终报告（v8）

> 日期：2026-12-14。作者：CV Group（单人操作 m1/m2/m3 三机，按角色帽记录分工）。
> 第8轮性质：**收口与交付轮**（停止方法优化、无新算法实验、无新 valid 提交）。
> 最终最佳官方 valid：**control 54.40（submission 1104053）**；第二保险 baseline 54.35（1102402）。
> 数据：MOSEv2 train 3,664 视频 / 7,629 目标 / 304,017 帧；valid 433 视频 / 66,526 帧；本地 S1/S2 dev/test、dev60、test60b、rand200、628 pool。
> 设备：3 × NVIDIA L20（45GB 显存，nvidia-smi 口径 48GB；8 核 CPU / 62GB 内存；除 `/mnt/workspace` 外约 59GB 磁盘）。
> 配套：`verimem_plan_v8.md`、`round8_experiment_log.md`、`decision_log_v8.md`、`method_freeze_v8.md`、`v8_repro.md`、`round8_audit.md`、`cim/results/v8/summary/key_tables.md`、`cim/viz/v8_final/gallery.html`。

---

## 摘要

本项目围绕复杂场景半监督视频目标分割（VOS）展开，在 MOSEv2 上以 SAM2.1-Large + 官方 RCMS/MQF 管线为基线，针对 small & crowded / 相似物干扰与长期消失/重现两类典型场景，完成了八轮递进研究（第1–7轮算法与诊断 + 第8轮收口交付）：

1. **CIM v1（竞争感知身份记忆）**：首帧正原型 + 网格 hard-negative 负原型 + 局部重检测门控。灾难 ID-switch 样本上数量级恢复（`36cc4055` J&F **1.25→16.44**；`2bc0bba4` **30.04→50.43，+20.39**）；但全量默认开启会在健康拥挤视频上误切换（S1 dev **−0.78**；valid 433 **53.58 vs baseline 54.33**）。负原型消融证明负证据是切换生效的必要条件。
2. **TrustGate v2（视频级失败门控）**：IVer 身份校验器（FPN 多尺度 mask/ring/bbox 描述子 + 首帧锚点 + 负原型 + 几何，2 层 MLP；verifier-val AUROC **0.937**）+ 8 维视频级失败检测器，只在判定轨迹失败时启用 CIM。唯一 655 视频合并 **67.318 vs B0 67.261（+0.057）**、**Gate−CIM +0.162**；健康拥挤视频回退被消除；但 valid 433 为 **54.07（−0.28 vs baseline）**，仍低于强基线。
3. **VeriMem v3（模型对齐身份验证）**：用官方 MOSEv2 模型特征重采 IVer 特征，AUROC **0.8553**，官方特征 gate 验证 AUROC 0.7629；但 valid 上 6 个实际切换净效果 **−0.12**（v3 accept 0.5 **54.28**，同 run **control 54.40**）。单帧绝对阈值无法安全门控。
4. **VeriMem-R v4（长期消失/重现的生命周期）**：首次量化“完美重捕获”上限：per-object GT 重注入在 S2 dev 上 **+10.55 J&F / reappear +28.74**（72.09→82.64；45.74→74.48）；但可部署多尺度候选 + selector + W=3 为 **71.60（−0.49）**，raw repair **71.08（−1.01）**；候选生成被定位为瓶颈（1/16 单尺度触发含正确候选仅 6.18%，多尺度 11.51%）。
5. **TRACE / GridVer v5（候选生成与选择）**：事件级归因确认 340 事件 ±2 帧 any-correct 仅 **13.8%**（default-failure 16.7%）；模板 NCC + dense grid + ROI 把 5 个困难视频事件级 ceiling 从 13.8% 提到 **约 70%（16/23）**；但选择成为新瓶颈：GridVer 验证 top-1 **26%**/top-5 73%，hard5 迁移 22%/30%；DINOv2 外观融合最好 top-1 **7/23 = 30.4%**；时序/颜色/DINO 链平均与学习式 reranker 均负。
6. **VERITAS v6（候选 scale + no-GT 身份验证）**：batched 候选生成（25–32s/事件）把 no-GT 1,200 全量 340 事件 any-correct 提升/保持到 **62.6%（213/340）**（default-failure 47.2%；hard5 65.2%）；发现 **GT-dedup 泄漏**（GT-dedup OOF top-1 64.5% 迁移 no-GT hard5 仅 **4.3%**）；no-GT metadata verifier A→B top-1 **19.4%**/top-5 30.0%；DINO patch 最好 **26.1%**；G2 未过。
7. **BRIDGE v7（延迟锚点 + 反向桥接）**：E1 失败事件 20 帧内 baseline 自恢复 **37.8%**（68/180；hard5 46.7%）；E2 延迟锚点 GT oracle 在 S2 dev 上 video J&F **72.09→77.57（+5.47）**、reappear **45.74→62.59（+16.85）**，90 胜/8 负/2 平，无 >2pt 跌幅；E3 baseline 自锚点仅 **+0.59（约 11% oracle）**、hard5 disappear **−2.38**；E4a 身份条件化模板/mask prompt 提案在 117 个 weak 事件上仅 **8 个（6.84%）** 锚点 IoU≥0.5（oracle-best 提案上限仅 9.4–12.0%），D3/D4 未通过。
8. **第8轮（FINALIZE）**：系统证据表明“在固定 SAM2.1+RCMS 上用 training-free 记忆/候选/轻量验证模块把 oracle 上限转成可部署 valid 收益”的优化之路已走到头：连续四轮在同一身份瓶颈上失败，剩余差距是数量级而非阈值；任务评分中 valid 仅占 10 分，报告/展示/实现/创新占 90 分。因此停止方法优化，完成 canonical 结果重算与审计、最终定性 gallery、期末报告、复现包与展示材料；**不再提交新的 valid 包**。

**最终定位**：CIM + TrustGate 是一个安全、可解释、可复现的“灾难 ID-switch 重尾恢复系统”；长期消失/重现的 oracle 上限很强，但极小目标/同类干扰物下的身份信息不足是当前特征与资源条件下的硬边界。本项目的主要贡献是机制设计、严格的口径纪律、可复现的负结果与失败分析，而不是一个新的 SOTA valid 分数。

---

## 1. 任务与问题分析

### 1.1 任务定义

输入任意视频片段与首帧目标掩码（半监督 one-shot VOS），输出该目标在整段视频序列中逐帧的掩码。评价使用 MOSEv2 官方指标：J、自适应边界 F_new、J&F_new，以及 disappear/reappear 分段指标；首帧与末帧不计。

### 1.2 MOSEv2 的典型难点与本项目范围

MOSEv2 相对 MOSEv1 显著增加了长期消失/重现、严重遮挡、小目标、同类拥挤、快速形变等复杂场景（SAM2 从 MOSEv1 约 76 J&F 降到 MOSEv2 约 50.9）。不同难点的应对策略并不一致：

- **heavy occlusion / long disappearance**：需要记忆写入/读取生命周期管理、重现重捕获与记忆修复；
- **small & crowded / 相似物干扰**：需要负证据、身份验证与 ID-switch 抑制；
- **object deformation**：需要多模态/外部先验（超出本项目主路径）。

本项目选择前两类，重点做**机制可解释、可复现、可消融**的改进；不追求在所有场景同时提分。官方 valid baseline 的指标缺口直接指向长期消失/重现：`disappear 66.90` vs `reappear 33.26`（1102402 口径）。

### 1.3 基线与评价协议

- **train 定量**：零样本 SAM2.1-Large（`sam2.1_hiera_large.pt`），FP16，1024 输入，首帧 GT，非重叠约束（避免官方 MOSEv2 微调模型在 train 上的泄漏）。
- **valid**：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`（FP16，官方 RCMS/MQF；`num_maskmem=7`、MSS sigmoid 7.5/−4）。
- **指标**：官方 `metricsv2`；J、F_new、J&F_new、disappear、reappear；配对 bootstrap 10,000 次（视频重采样，seed=42）。
- **口径纪律**：S2 dev 只作开发集；S1/S2 test、test60b、rand200 在冻结后最多评一次；valid 不在本地调阈值；**所有可部署候选/锚点评估必须使用 no-GT 口径**；GT 只用于训练标签、oracle 上限与评测。

---

## 2. 方法演进（七轮技术主线）

### 2.1 CIM v1：竞争感知身份记忆（第1轮）

SAM2 的记忆库只保存目标正证据，采用固定 FIFO、贪心写入与逐帧贪心读取；同类密集场景中一次错误掩码会立即污染记忆并导致不可逆 ID-switch。CIM 不修改网络权重，只在视频推理器中增加三个模块：

- **M1 竞争原型挖掘**：取 FPN 1/16 特征（64×64×256）池化并 L2 归一化得到首帧目标原型 `P+`；在 8×8 网格上排除目标重叠格，按与目标原型的余弦相似度取 top-8 作为负原型库（上限 16，可选 AMG/其他实例候选）。
- **M2 竞争感知恢复**：对候选掩码 `m` 定义
  ```
  s+(m) = cos(f(m), P+)                 # 目标证据
  s-(m) = max_c cos(f(m), P_c)          # 竞争证据
  S(m)  = IoU_head(m) + λ1 s+(m) − λ2 s−(m)   (λ1=0.3, λ2=0.5)
  ```
  只在默认身份证据不足时触发：每 2 帧检查一次，默认 mask 为空，或 `map_default < 0.30` 且局部窗口内出现强峰（`peak − map_default > 0.25`）；窗口为“上一帧质心 + 速度”半径 8 个特征格；对相关峰转 1024 坐标做 positive point prompt，mask decoder 多掩码解码后用 `S(m)` 选择。
- **门控（全部满足才切换）**：空默认时 object score > −0.6；非空默认时 `map_default ≥ 0.30`；候选首帧原型相似度 `p0 ≥ 0.55`；竞争相似度 `neg ≤ 0.60`（空默认豁免）；面积比相对上一帧在 `[0.5, 2]`；峰到运动预测点距离 ≤8；相对默认综合分增益 >0.15；最多 20 次。
- **M3 延迟负证据巩固**：切换后把被替换的默认掩码特征写入负原型库；高质量且正负 margin 为正的帧可提升为长期正锚点（本版消融中 anchors 无影响，如实保留为设计项）。

额外开销约 1.1–1.3× 基线；正常视频通常 0 次切换。所有实验 FP16 + `torch.use_deterministic_algorithms(True)` + 固定 cuBLAS workspace。

### 2.2 TrustGate v2：可信记忆门控（第2轮）

CIM v1 的负结果说明瓶颈是**何时调用恢复**与**候选是否可信**。第2轮：

- **IVer 身份校验器**：描述子取 SAM2 FPN 1/4（32ch）/1/8（64ch）/1/16（256ch）的 mask-mean、ring-mean、bbox-mean，逐块 L2 归一化，9 块共 1056 维；与首帧锚点逐块余弦 9 维；几何 10 维（log 面积、面积比、bbox、质心、object score、IoU 头）；CIM 负原型 3 维（1/16 mask 块与负库 max/top2、锚点-负库 max）；共 1078 维（v1b 加类型 flag 2 维共 1080）。头为 2 层 MLP（256 hidden，GELU，dropout 0.2），输出 `p_correct`（BCE）与 IoU 回归辅助损失，温度标定。训练 pool 628 视频（与 655 评测视频哈希不相交），正负样本含默认/GT/其他实例/平移负样本/CIM 候选，按视频 70/30。verifier-val AUROC：v0 0.879；v1b **0.937**（默认 0.848、候选 0.943、极小 0.938）；IVer-D（仅默认）默认 AUROC 0.849。
- **逐帧门控负结果**：候选接受/默认 veto 均不能稳定优于 CIM v1；36cc 默认分 0.711 vs 正确候选 0.716（差 0.005），f415/2461/v0tdsk 候选分 0.14–0.16 好坏不可分。结论：单帧外观分不能安全门控，必须在视频级判断轨迹是否已灾难性失败。
- **TrustGate 视频级失败检测**：对 628 pool 基线轨迹的 IVer-D 逐帧默认分聚合为视频级统计（p 均值/最小值/分位数、低分占比、空 mask 率、极小/小目标率、平均面积、object score/IoU 头均值、正负证据均值等）；用 8 维简化特征（`n_objects, p_mean, p_min, frac_p_lt_010, empty_rate, tiny_rate, obj_score_mean, neg_max_mean`）训练 class-balanced logistic 检测器（label = 基线 J&F<20；pool 验证 AUC 0.750 / AUPRC 0.276）。门控规则（dev 固定、test 不再调）：`p ≥ 0.55`，或 `p ≥ 0.50 且 empty_rate > 0.5`；命中则该视频用 CIM v1 重跑并覆盖，否则保留基线。

### 2.3 VeriMem v3：模型对齐身份验证（第3轮）

- 用官方 MOSEv2 模型在 628 pool 上重采 IVer 特征（`iver_cache_official`）并训练官方特征 IVer：**AUROC 0.8553**（default 0.8553、tiny 0.8757、jf<30 0.8142、jf30–50 0.8878；零样本 0.8489，约 +0.0064）。
- 官方特征 gate detector 验证 AUROC **0.7629**（旧 0.7504）、AUPRC 0.3868（旧 0.2756）；但 full valid 为避免同时换 gate+verifier 仍用旧 gate。
- 实际切换条件：`CIM would_switch AND v_cand ≥ accept_tau`（valid 用 accept 0.5；另测 0.7）。valid 433：gate 标记 81/432，16 个视频有 CIM 候选、24 个事件、10 个 veto、6 个实际切换；v3 accept 0.5 = **54.28**，同 run control（6 切换换回 baseline）= **54.40**，净效果 **−0.12**；accept 0.7 仅保留 2 个切换 = 54.35，与 baseline 持平。

### 2.4 VeriMem-R v4：长期消失/重现诊断（第4轮）

第4轮转向 valid 最大缺口 reappear，先量化问题与上限：

- S2 dev 340 个 GT 重现事件 / 98 视频：缺席长度 mean/median/p90/max = 15.2 / 4.5 / 55 / 114 帧；重现 GT 面积 mean 0.53%、median 0.13%、**76.8% <0.5%**；基线重现帧 IoU mean 0.383、median 0.00084、**52.9% <0.1**；缺席帧空率 88.2%。
- **Oracle per-object 记忆修复**：在每个 GT 重现帧注入 GT mask，并只清理当前目标在 `[fi−r, fi+r]` 的非条件记忆（`r = num_maskmem × memory_temporal_stride`），继续传播。S2 dev video J&F **72.09→82.64（+10.55）**，reappear **45.74→74.48（+28.74）**，70 胜 / 5 负 / 25 平；bootstrap 95% CI [+7.41,+14.03]，p<1e-4。对比：all-object 清理 81.87（+9.78，12 负例）；仅缺席≥5 帧 78.15（+6.06）。per-object 修复是多目标不受伤的必要条件。
- **可部署尝试**：原 CIM 1/16 单尺度点提示候选，17,913 候选 / 632 正确（3.53%），5,971 trigger 中 369 含正确候选（**6.18%**）。新增 1/16+1/8+1/4 多尺度候选（每 trigger 最多 15 候选）：89,565 候选 / 3,421 正确（3.82%），687/5,971 any-correct（**11.51%**）；5 个困难视频 trigger any-correct 34.1%。训练 11 维 candidate selector（IVer-D 分数、面积比、log 面积、object score、IoU 头、p0、负原型最大相似度、bbox、质心位移；val AUC 0.868）。加 W=3 时序确认（连续 3 个 redetect 事件满足 frame gap≤4、面积比 [0.5,2]、质心位移≤0.2）后 A6 = **71.60（−0.49）**（bootstrap CI [−1.31,+0.000004]，p=0.051，9/11/80）；A7 加 raw repair = **71.08（−1.01）**；保守 V-CIM A3/A4/A5/A8/A9 完全惰性（0 切换，72.09）。

### 2.5 TRACE / GridVer v5：事件级候选与选择（第5轮）

- **事件级候选天花板归因**：把第4轮多尺度候选与 340 个 GT 重现事件对齐：±2 帧 trigger 覆盖 **90.6%**，但含正确候选仅 **13.8%（47/340）**，default-failure 子集 16.7%，top-1（按 IoU head）仅 2.6%——第4轮 11.51% 不是被非事件 trigger 稀释，候选生成是硬瓶颈。
- **候选生成改进**：模板 NCC（灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4，6 尺度，local radius 250/top-3 峰）+ 全帧 dense point grid（stride 24，radius 200）+ ROI crop grid（400→1024，stride 64）；在 5 个困难视频（0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186）23 个事件上把事件级 any-correct 提到 **16/23（69.6%）**（hard5 best candidate set，9,200 候选）。
- **选择瓶颈**：在 400–1,600 候选/事件上，单帧 cue 的 top-1 precision 均 ≤26%（pred_iou 0/23、color 2/23、NCC 4/23、IVer 0/23、iver_plus_color 6/23）；GridVer（IVer 输入 + pred_iou/面积/距离等，628 pool image-grid 训练）验证 top-1 **26%**、top-5 **73%**，hard5 迁移 top-1 **22%**、top-5 30%，错误候选 p 可 ≥0.9。1-step 影子验证（D4）与 W=3 颜色链（D5）均伤害（raw mask 时序 IoU 对静态背景为 1.0，形成稳定错误链）。DINOv2 ViT-S/14 CLS/masked patch cosine 与 GridVer 融合是唯一小幅正信号（D6：top-1 6/23=26.1%、top-5 8/23=72.7% recall）；更密 stride24（D8）最好 `0.3p+1.0dino` top-1 **7/23=30.4%**、top-5 8/23；加 ROI 的 D8b ceiling 16/23 但 top-1 6/23（候选更多反而稀释）；pool 学习式 reranker D9 hard5 AUC 0.93 但 top-1 6/23、阈值 precision 0.20–0.46——高 AUC ≠ 安全 top-1。

### 2.6 VERITAS v6：候选 scale 与 no-GT 身份验证（第6轮）

- **batched 候选生成**：三路候选（模板 NCC、全帧 dense grid stride 24、ROI crop grid 400→1024 stride 64）改为 batch=64 point batch 解码，单事件 216s→25–32s。
- **no-GT 口径**：早期 GT-dedup 去重保留所有正确候选 + pred/color 高分候选，会显著高估 ceiling 与可分性；改为 no-GT（只按 pred/color/随机保留，max_keep 1200）。no-GT 1,200 全量 340 事件：事件级 any-correct **213/340 = 62.6%**（default-failure 85/180 = 47.2%；hard5 15/23 = 65.2%）；按缺席长度：1 帧 72.8%、2–4 66.3%、5–9 71.1%、10–29 48.6%、≥30 52.7%；按面积：<0.5% 59.4%、0.5–2% 72.9%、≥2% 75.0%。
- **GT-dedup 泄漏定量证据**：GT-dedup 211 事件 OOF top-1 **136/211 = 64.5%**（近乎等于 ceiling 67.3%）；同一模型迁移 no-GT hard5 仅 **1/23 = 4.3%**。改用 no-GT 170 事件 OOF top-1 38/170=22.4%，A→B（视频完全未见过）top-1 **33/170=19.4%**、top-5 51/170=30.0%，A→hard5 3/23=13.0%；commit precision th=0.8 为 0.62（29 commits）、th=0.9 为 0.80（20 commits）。增加训练事件（53→170）没有提升 top-1（22.6%→22.4%），说明瓶颈是特征可分行性而非样本量。
- **DINOv2 patch pilot**：CLS / masked patch / 4×4 grid / 背景 ring 负原型简单 cosine 融合最好 top-1 **6/23=26.1%**，未超过第5轮 D8 30.4%。G2 未通过（held-out top-1 19.4% < 0.6×ceiling；commit precision 不足；hard5 3/23 < 9/23）。

### 2.7 BRIDGE v7：延迟锚点与双向桥接（第7轮）

第6轮证明在重现第一帧从 1,200 候选中选 1 个是稳定硬瓶颈（目标中位面积仅 0.13%）。第7轮换问题表述：把重捕获推迟到目标更大/更稳的延迟锚点 `t_a`，少量身份条件化提案选锚点，再反向传播回填重现帧：

- **E1 未来恢复诊断**：S2 dev 340 事件中重现帧 IoU<0.1 的 180 个失败事件，5/10/20 帧内 baseline 自己恢复到 IoU≥0.5 的比例为 50（27.8%）/63（35.0%）/68（**37.8%**）；hard5 7/15=46.7%；absent 10–29 失败 54/14=25.9%；面积<0.5% 154/61=39.6%；中位 best_later_step 3 帧。D1 通过。
- **E2 延迟锚点 oracle**：在 `[rf, rf+20]` 内取 baseline IoU 最高且 GT 面积≥0.2% 的帧 `t_a`（fallback 最大面积），注入 **GT mask**，将 `[rf, t_a]` 帧反转以 `t_a` 锚点初始化 SAM2 反向传播，只替换 `[rf, t_a]` 目标 object 的 mask。S2 dev video J&F **72.09→77.57（+5.47）**，reappear **45.74→62.59（+16.85）**，disappear 83.44→83.76（+0.33），**90 胜/8 负/2 平**，无 >2pt 跌幅；best：l0ek62ei +36.43、uggvrwfr +27.46、czo7tdq5 +27.23、1wga7gtu +27.14、49s7f9p4 +25.46；object J&F 82.07→84.90（+2.83）、reappear 56.01→68.05（+12.04）。hard5 video 59.51→60.60（+1.09），reappear 34.90→44.85（+9.95），disappear 69.03→65.81（−3.21），4/1/0。D2 通过：延迟锚点上限很强。
- **E3 baseline 自锚点**：同设置但锚点 mask 用 `t_a` 的 baseline 预测，要求 anchor IoU≥0.5，否则 skip。S2 dev 223 repaired / 117 skipped：video J&F **72.09→72.68（+0.59，约为 oracle 增益的 11%）**，reappear 45.74→47.50（+1.76），disappear 83.44→83.28（−0.16），45 胜/22 负/33 平，无 >2pt 跌幅；hard5 J&F 59.51→59.63（+0.12），reappear −0.45，disappear **−2.38**（缺席幻觉风险）。D3 未通过：自锚点安全但增益太小，且缺缺席守卫。
- **E4a 身份条件化模板提案**：模板来自 first-frame GT / last-seen GT（probe）或 last-seen baseline pred（save），NCC（gray 0.6 + grad 0.4，6 尺度，radius 250）取峰，将模板 mask 平移/缩放作为 SAM2 mask prompt 或 point prompt 解码；选择尺度/源按 NCC，不用 pred_iou（发现 pred_iou 会在错误尺度过自信：0zp scale0.5 pred 0.95 / IoU 0；scale1.33 pred 0.81 / IoU 0.94）。S2 dev 全量：baseline anchor IoU≥0.5 为 223/340（65.59%），mean 0.6018；weak 117 事件。weak oracle-best 提案（mask prompt）≥0.5 仅 **9.4%（11/117）**，point any 12.0%（14/117）；可部署保存脚本 weak anchor≥0.5 仅 **8/117（6.84%）**，mean IoU 0.0695；pred_mask≥0.8 的 59 个提案仅 8 个 good（precision 0.136）；NCC 对好坏无可分性（good mean 0.418 vs bad 0.425）。hard5 的 6/9 为小样本偏差不可外推。D4 未通过（要求 precision ≥0.70、coverage ≥30%）。

### 2.8 第8轮：收口与交付（FINALIZE）

第8轮**不做**新算法/新阈值/新训练/新 valid 提交。具体工作：

- **结果重算与 canonical 冻结**：编写 `cim/experiments/v8/build_summary.py`，从原始 JSONL/JSON 重算 v2 655 合并、v4 S2 dev 各变体、v5 候选天花板、v7 E1/E2/E3/E4a 与 bootstrap 关键数字；15 项审计检查全部 PASS（见 `key_tables.md` 第 8 节与 `round8_audit.md`）。
- **最终定性素材**：整理 `cim/viz/v8_final/`（新生成 6 张汇总/诊断图 + 复用第1/2轮关键三联帧/GIF），统一标注 deployable vs ORACLE DIAGNOSTIC，附 `captions.md` 与离线 `gallery.html`。
- **报告与展示**：撰写本报告、`presentation_outline_v8.md`、`v8_repro.md`、`method_freeze_v8.md`、`decision_log_v8.md`、`round8_experiment_log.md`，更新 README，完成独立审计。

---

## 3. 实验设置

### 3.1 数据与划分

| 用途 | 集合 | 规模 | 说明 |
|---|---|---|---|
| train 定量 | MOSEv2 train | 3,664 视频 / 7,629 目标 / 304,017 帧 | 完整逐帧 GT；零样本 SAM2.1-L |
| 调参集 | dev60 | 60 视频 | 20 worst50 硬视频 + 40 常规（seed=0） |
| 独立 hard-biased | test60b | 56 视频 | 16 剩余 hard + 40 常规（seed=123） |
| 无偏随机 | rand200 | 200 视频 | seed=7，长度 20–200，排除 dev60/test60b |
| 拥挤子集 | S1 dev / S1 test | 89 / 88 视频 | 冻结清单（与 S2 少量重叠） |
| 重现子集 | S2 dev / S2 test | 100 / 100 视频（340 重现事件） | S2 dev 为第4–7轮主开发集；13,481 帧 |
| 训练池 | 628 pool | 628 视频（verifier_train 439 / val 189） | 与 655 评测视频哈希不相交 |
| 困难压力集 | hard5 | 5 视频 / 23 事件 | 0zp43ehc、3k6x255n、5s7d1x2b、zlxq5x54、e3dcd186 |
| 官方 | valid433 | 433 视频 / 66,526 帧 | 公开标注仅首帧；仅官方提交评分 |

### 3.2 指标与统计

- 视频级 J&F_new、reappear、disappear；object-level 辅助；配对 bootstrap 10,000 次（视频重采样，seed=42），95% CI；逐视频胜负平。
- 候选级：事件级 trigger 覆盖、any-correct@k（IoU≥0.5）、候选基础正例率、候选 AUC、top-1/top-5 precision/recall。
- 安全：单视频 Δ<−5pt 数量、disappear Δ、changed-frame rate、commit precision、re-lost rate、空 mask 率。
- 审计规则：所有表由原始文件重算；v6 因大体积候选只在远程，数字标注 report-sourced；禁止 GT-dedup 用于可部署结论。

---

## 4. 定量结果汇总

### 4.1 官方 valid 433（最终权威表）

| submission | 方法 | J&F_new | J | F_new | disappear | reappear | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| 1099071 | 官方 Large + RCMS baseline | 54.33 | 52.36 | 56.29 | 66.51 | 32.84 | 管线正确性验证 |
| 1099256 | CIM v1（gate2） | 53.58 | 51.65 | 55.50 | 65.82 | 32.09 | −0.75，全量开启误切换 |
| 1102402 | baseline 重跑 | 54.35 | 52.38 | 56.31 | 66.90 | 33.26 | 第二保险 |
| 1102394 | TrustGate | 54.07 | — | — | — | — | 比 CIM 高 0.49，比 baseline 低 0.28 |
| 1104039 | v3 accept 0.5（6 切换） | 54.28 | 52.32 | 56.25 | 66.33 | 32.73 | 同 run 6 切换净 −0.12 |
| 1104065 | v3 accept 0.7（2 切换） | 54.35 | 52.38 | 56.32 | 66.33 | 32.93 | 与 baseline 持平 |
| **1104053** | **control（同 run 6 切换换回 baseline）** | **54.40** | 52.43 | 56.36 | 66.52 | 32.93 | **最终最佳，冻结** |

**结论**：官方 valid 上没有方法超过强 baseline/control；control 与 baseline 的 0.05 差异属于同模型重跑像素级波动，不应解读为方法收益。第8轮不再提交。

### 4.2 唯一 655 视频合并（第2轮，重算验证）

| 集合（原始清单口径） | n | B0 | CIM v1 | TrustGate |
|---|---:|---:|---:|---:|
| dev60（调参） | 60 | 58.430 | 58.706 | 58.709 |
| S1 dev（拥挤） | 89 | 51.016 | 50.236 | 51.011 |
| S1 test（一次性） | 88 | 54.534 | 54.128 | 54.534 |
| S2 dev（重现） | 100 | 72.093 | 72.017 | 72.093 |
| S2 test（一次性） | 100 | 70.723 | 70.659 | 70.727 |
| test60b（一次性） | 56 | 62.946 | 62.911 | 62.946 |
| rand200（一次性） | 200 | 76.024 | 76.090 | 76.125 |
| **唯一合并（去重 655）** | **655** | **67.261** | **67.156** | **67.318**（82 flags） |

> 唯一合并行与门控规则已从 `cim/results/v2/merged/merged_655_rows.jsonl` 重算复核（gated = flag ? cim : b0；655/655 行符合规则）；各原始集合行为第2轮报告的原清单口径，因集合间存在少量重叠/去重归属差异，单集合均值与合并 `by_source` 细表略有不同（细表见 `key_tables.md` 第2节）。

- Δ Gate−B0 = **+0.057**（bootstrap 95% CI [−0.004,+0.147]，含 0，收益集中）；Δ Gate−CIM = **+0.162**（95% CI [+0.062,+0.283]，符号检验 p≈6e-4）。
- 门控规则复核：82 个 flags 与规则 `p≥0.55 或 (p≥0.50 且 empty_rate>0.5)` 在 655 条记录上 **655/655 一致**。
- 分桶（按 B0 J&F）：<10% 34 视频 CIM +0.468 / Gate **+0.493**；10–30% 43 视频 +0.253 / +0.006；30–50% 77 视频 −0.133 / **+0.265**；50–70% 155 视频 **−0.458** / **0.000**；≥70% 346 视频 −0.041 / 0.000。TrustGate 完全消除中高分段回退并保留灾难恢复。

### 4.3 S2 dev 重算汇总（第4–7轮，非 valid）

| 变体 | 口径 | J&F | Δ vs B0 | reappear | disappear | 类型 |
|---|---|---:|---:|---:|---:|---|
| B0 | video | 72.09 | — | 45.74 | 83.44 | deployable baseline |
| A3–A5/A8（保守 V-CIM） | video | 72.09 | 0.00 | 45.74 | 83.44 | 0 切换 |
| **Oracle per-object（v4）** | video | **82.64** | **+10.55** | **74.48** | 83.81 | **ORACLE** |
| Oracle per-object, absent≥5 | video | 78.15 | +6.06 | 64.37 | 82.52 | **ORACLE** |
| Oracle all-object clean | video | 81.87 | +9.78 | 73.90 | 83.30 | **ORACLE** |
| A6 多尺度+selector+W=3 | video | 71.60 | −0.49 | 45.06 | 82.07 | deployable |
| A7 A6+raw repair | video | 71.08 | −1.01 | 43.92 | 82.27 | deployable |
| raw_only τ=0.5 | video | 70.19 | −1.90 | 43.54 | 81.64 | deployable |
| raw_full τ=0.5 | video | 70.99 | −1.10 | 45.21 | 82.23 | deployable |
| raw_only τ=0.8 | video | 71.51 | −0.58 | 45.37 | 83.44 | deployable |
| raw_full τ=0.8 | video | 71.94 | −0.15 | 45.48 | 83.44 | deployable |
| **Oracle delayed anchor（v7 E2）** | video | **77.57** | **+5.47** | **62.59** | 83.76 | **ORACLE** |
| self-anchor（v7 E3） | video | 72.68 | +0.59 | 47.50 | 83.28 | deployable diagnostic |

- Bootstrap（v4 原始 JSON）：B0 vs Oracle per-object +10.55，95% CI [+7.41,+14.03]，p<1e-4，89/9/2；B0 vs A6 −0.49，95% CI [−1.31,+0.000004]，p=0.051，9/11/80。
- Object-level：B0 82.07 / reappear 56.01；Oracle per-object 87.38 / 77.61；E2 delayed anchor 84.90 / 68.05；E3 self-anchor 82.38 / 57.13；A6 81.70 / 54.91；A7 81.46 / 54.19。
- hard5（v7 重算）：E2 ORACLE J&F 59.51→60.60（+1.09），reappear 34.90→44.85，disappear 69.03→65.81（−3.21），4/1/0；E3 self-anchor 59.51→59.63（+0.12），reappear 34.90→34.45（−0.45），disappear 69.03→66.65（**−2.38**），2/2/1。

### 4.4 候选生成 / 选择 / 锚点瓶颈汇总

| 层级 | 指标 | 数值 | 来源 |
|---|---|---:|---|
| 候选生成（v4） | 1/16 单尺度 trigger 含正确候选 | 6.18%（369/5,971） | `cim/results/v4/diag/s2dev_candidate_ceiling.json` |
| 候选生成（v4） | 多尺度 1/16+1/8+1/4 any-correct | 11.51%（687/5,971） | `s2dev_multiscale_ceiling.json` |
| 事件级（v5） | 340 事件 ±2 trigger 覆盖 | 90.6% | `event_ceiling_ms_340.json` |
| 事件级（v5） | 多尺度候选 any-correct（±2） | 13.8%；default-failure 16.7%；top-1 2.6% | 同上 |
| 困难视频（v5） | hard5 最佳候选集 any-correct | 16/23 = 69.6% | `d3_bank_hard.json` |
| 选择（v5） | GridVer val top-1 / top-5 | 26% / 73% | `round5_research_report.md` |
| 选择（v5） | GridVer hard5 迁移 top-1 / top-5 | 22% / 30% | 同上 |
| 选择（v5） | DINO 融合最好 top-1（stride24, 0.3p+1.0dino） | 7/23 = 30.4% | 重算 `d6_dino_hard5_s24.json` |
| 候选 scale（v6） | no-GT 1,200 全量 340 any-correct | **62.6%（213/340）**；default-failure 47.2%；hard5 65.2% | `round6_research_report.md`（远程原始） |
| 泄漏陷阱（v6） | GT-dedup 211 事件 OOF top-1 → no-GT hard5 | **64.5% → 4.3%** | 同上 |
| 选择（v6） | no-GT metadata verifier OOF / A→B top-1 | 22.4% / **19.4%**（top-5 30.0%） | 同上 |
| 选择（v6） | DINO patch 最好 top-1 | 6/23 = 26.1% | 同上 |
| 锚点（v7） | baseline anchor IoU≥0.5 | 223/340 = 65.59%，mean 0.6018 | `proposal_probe_s2dev.json` |
| 锚点（v7） | weak 事件 oracle-best mask prompt / point any ≥0.5 | 9.4% / 12.0% | 同上 |
| 锚点（v7） | weak 事件可部署提案 anchor≥0.5 | **8/117 = 6.84%**，mean IoU 0.0695 | `proposal_anchors_first_s2dev.json`（重算） |
| 锚点（v7） | 提案 pred_mask≥0.8 的 good 数 | 8/59（precision 0.136） | 同上 |

### 4.5 关键统计结论

- **候选生成已经不是主要瓶颈**：no-GT 1,200 候选在全量 340 事件保住 62.6% 的 ceiling，batched 生成 25–32s/事件。
- **选择/身份验证是稳定硬瓶颈**：四轮换候选生成、特征、分类器、时序链、帧位置，top-1 始终停留在 19–30%，weak 锚点更只有 6.84%，远低于 40–70% 安全线；增加训练事件（53→170）top-1 不变（22.6%→22.4%）。
- **oracle 与可部署差 10 倍以上**：E2 delayed anchor oracle +5.47，而 E3 self-anchor 只保留 +0.59（约 11%）；weak 事件提案精度 6.84% vs D4 要求 70%。
- **valid 收益锁定**：自第3轮 control 54.40 以来所有方法在 valid 上为负/持平；继续提交期望收益为负。

---

## 5. 定性结果

> 素材与详细图注：`cim/viz/v8_final/gallery.html`、`cim/viz/v8_final/captions.md`。以下所有数字已与 canonical 表核对。**ORACLE** 图仅用于说明上限，不是可部署方法。

### 5.1 灾难 ID-switch 恢复（正例）

- **36cc4055（越野摩托群，目标约 212 px ≈ 0.04% 画面）**：B0 第 5–49 帧几乎全空（IoU≈0），J&F **1.25**；CIM 在第 20 帧经局部重检测切换，第 25–26 帧 IoU 0.49/0.63，之后维持 0.17–0.35，J&F **16.44（+15.19）**。门控时间线：6 次触发仅 1 次被接受；消融去负原型后所有切换被拒、增益完全消失（负证据必要）。素材：`cim/viz/report_figs/fig3_recovery_36cc4055.png`、`fig4_timeline_36cc4055.png`、`cim/viz/v2_demo/36cc_compare.gif`。
- **2bc0bba4（猴群，rand200）**：B0 从 f5 起丢失（IoU 0.01–0.05），J&F **30.04**；CIM 在 f4 切换（p0=0.86，neg=0.45），f5–10 恢复 0.66–0.68，f20/25 达 0.82/0.84，J&F **50.43（+20.39）**；f32/f46 仍有两次错误切换，体现收益与风险共用同一门控。素材：`fig12_2bc0bba4_three.png`、`fig13_2bc0bba4_compare.gif`。

### 5.2 TrustGate 门控止损（正例）

- **qhykjzwc**：CIM v1 66.28→44.72（−21.56）；TrustGate p=0.205 未标记，输出=B0。
- **w17yj4f5**：CIM v1 76.29→64.89（−11.39）；TrustGate p=0.127 未标记，输出=B0。
- 对照：36cc p=0.554（标记，保留 CIM 恢复）；2bc0 p=0.800（标记，保留 CIM 恢复）；2461z6fp p=0.170 未标记（损失 +0.85）；v0tdsk6c p=0.185 未标记（避免 −1.04）。素材：`cim/viz/v2_demo/qhykjzwc_three.png`、`w17yj4f5_three.png`、`cim/viz/v8_final/fig_v8_gate_decisions.png`。

### 5.3 长期消失/重现：oracle 上限与可部署差距（诊断）

- **E2 延迟锚点 oracle（非部署）**：S2 dev video J&F 72.09→**77.57（+5.47）**、reappear 45.74→**62.59（+16.85）**、90 胜/8 负/2 平、无 >2pt 跌幅。最好视频 l0ek62ei +36.43、uggvrwfr +27.46、czo7tdq5 +27.23。hard5 4 胜/1 负但 disappear −3.21，说明无缺席守卫上限也会伤缺席段。
- **E3 baseline 自锚点（可部署诊断）**：S2 dev J&F 72.09→**72.68（+0.59，约 11% oracle）**、reappear 45.74→47.50（+1.76）、45/22/33；最好 1yywsruc +12.71、k8w3vjn1 +6.18、7jwolo4g +5.76。hard5 disappear **−2.38**，说明缺席守卫必需。
- **E4a 身份条件化提案（失败分析）**：117 个 weak 事件可部署提案锚点 IoU≥0.5 仅 **8/117（6.84%）**；mean IoU 0.0695；pred_mask≥0.8 的 59 个提案仅 8 个 good；SAM2 pred_iou 在错误尺度上可 0.95 而 IoU=0（0zp：scale0.5 pred0.95/IoU0；scale1.33 pred0.81/IoU0.94），说明尺度/源选择不能依赖 pred_iou，且 raw 特征无法区分同类干扰物。素材：`cim/viz/v8_final/fig_v8_anchor_quality.png`、`fig_v8_oracle_vs_deployable.png`、`fig_v8_bottleneck.png`、`fig_v8_future_recovery.png`。

![CIM 方法框架](cim/viz/report_figs/fig0_method.png)

![Oracle vs deployable](cim/viz/v8_final/fig_v8_oracle_vs_deployable.png)

![Bottleneck](cim/viz/v8_final/fig_v8_bottleneck.png)

### 5.4 失败案例与边界

- **f415f9ad（兔群）**：CIM 空预测率 0.98→0.18，但除 f2 外多数非空 mask 与 GT IoU≈0；J&F 仅 1.60→3.17。“非空 ≠ 身份正确”：点 prompt 只保证分割出物体，不保证是目标。素材 `fig6_f415f9ad_empty_vs_identity.png`。
- **4sjypulp（极小目标 + 手遮挡）**：目标约 0.4% 面积，1/16 特征不足 1–2 格；gate2 收紧门控后与 baseline 一致。76.8% 重现事件面积 <0.5%，是候选生成与身份验证的长期困难源。素材 `fig5_failure_4sjypulp.png`。
- **持续性高置信误检**：`ntx3bu3p`（−32.45）、`toff20or`（−13.66）的错误候选连续通过面积/质心一致性，W=3 无法过滤；GridVer 对错误候选可给 p≥0.9。
- **raw repair 有害**：A7 在 imperfect 候选提交后清空记忆会删掉正确旧记忆（71.60→71.08；5s7d1x2b 51.81→27.02、o5w9z7uf 95.98→70.53）。
- **GT-dedup 泄漏**：64.5% top-1 是候选被 GT 筛过的假象；迁移 no-GT hard5 仅 4.3%。后续所有可部署结论必须 no-GT。

### 5.5 性能分析

| 方法 / 阶段 | 额外开销 / 耗时 | 触发 / 规模 | 说明 |
|---|---|---|---|
| B0（SAM2.1-L，FP16，1024） | 1.0× | — | 基线 |
| CIM v1 | 1.1–1.3× 基线 | rand200 4,356 redetect → 26 次切换 | 每帧 64×64 相关图 + 触发时一次 point-prompt mask decoder |
| TrustGate | CIM + 视频级统计 | 655 合并 82 flags（7 help / 3 harm，其余中性） | 只对判定失败视频运行 CIM |
| VeriMem v3 | CIM + IVer（1078 维 MLP） | valid 24 事件、10 veto、6 切换 | 官方特征 IVer |
| 多尺度候选（v4/v5） | 每 trigger 最多 15 候选 | 89,565 候选 / 5,971 trigger | 额外 4 次 mask decoder 调用 |
| batched 候选生成（v6） | 25–32s/事件（原 216s） | 340 事件 no-GT 1,200 | batch=64 point batch |
| GridVer | 小模型 <1MB | 每候选一次前向 | 需候选描述子 |
| 延迟锚点修复（v7） | 每视频一次前向+反向传播 | 340 事件 / 100 视频 | 只用于诊断上限 |
| 官方 valid433 推理 | 约 1–1.5h / 次（3 机分片） | 66,526 帧 | 官方 Large + RCMS/MQF |

---

## 6. 失败分析（核心科学结论）

1. **收益高度集中、重尾**：CIM 只在极少数灾难 ID-switch 上产生大增益（36cc +15.19、2bc0 +20.39），多数视频完全不变；中高分段平均为负（[50,70) −0.46），因此必须视频级门控而不能全量开启。
2. **负证据有效但会误拒**：负原型是 36cc 恢复的必要条件，但也会拒绝与干扰物相似的正确候选（3k6x255n f102 正确候选因 neg=0.713>0.60 被硬门控拒绝）。后续设计把负相似度改为软特征而非硬拒绝。
3. **单帧身份分不可靠**：IVer 在 CIM 候选上排序强（AUC 0.97–0.995）但绝对分不适配（GT visible mask 自身仅 50.7%/74.8% 过 0.5）；在 grid 候选上分布外（AUC 0.47）；GridVer 错误候选可 p≥0.9。
4. **候选生成 ≠ 能选中**：候选 ceiling 已从 13.8% 提到 no-GT 62.6%（困难视频 ~70%），但候选正确率仅 2–3%，在 1,200 候选中 top-1 仍只有 19–30%。增加候选反而稀释 top-5。
5. **时序/外观链不够**：raw mask 时序 IoU 对静态背景为 1.0、对移动小目标反而低；颜色/DINO 链平均降低 top-1；需要真正更强的身份特征（ReID/FPN 多尺度监督/外部 detector/VLM）而不是更长的链。
6. **延迟锚点方向对，但锚点身份/质量生成是最后 10 倍差距**：E2 oracle +5.47/+16.85 且 90/100 视频改善，说明“换帧 + 反向桥接”有效；但 baseline 自锚点只保留 11%，weak 事件模板/mask prompt 提案只有 6.84% 精度，oracle-best 提案也只有 9.4–12.0%。现有特征（SAM2 FPN 1/16、DINO-ViT-S CLS/patch、NCC、颜色、metadata）无法在极小/同类干扰物上分辨身份。
7. **GT-dedup 是最重要的实验陷阱**：用 GT IoU 保留正确候选会把 ceiling 与可分性人为抬高（64.5% vs 19–22%）。必须使用 no-GT 口径。
8. **官方 valid 是强 baseline**：所有稀疏切换都没有超过 control 54.40；在强 baseline 上，边际收益被误切换吞掉。valid 上迁移还存在分布差（零样本特征 vs 官方微调模型）。

---

## 7. 结论与展望

### 7.1 结论

1. **CIM + TrustGate 是一个安全、可解释、可复现的灾难重尾恢复系统**：灾难 ID-switch 上数量级恢复，655 合并保持基线（67.318 vs B0 67.261，Gate−CIM +0.162），valid 把 CIM 的 −0.75 收窄到 −0.28（54.07），但未超过 control 54.40。
2. **长期消失/重现是 MOSEv2 的真实短板**：oracle per-object +10.55 / reappear +28.74；延迟锚点 oracle +5.47 / +16.85；per-object 修复是必要条件。
3. **候选生成可改进并已 scale**：事件级 ceiling 13.8%→困难视频约 70%→no-GT 全量 340 事件 62.6%；batched 25–32s/事件。
4. **选择/身份验证是硬边界**：GT-dedup 泄漏、no-GT top-1 19.4%、DINO patch 26.1%、v5 最好 30.4%、weak 锚点 6.84%——跨方法一致且特征可分行性饱和（53→170 事件 top-1 不变）。
5. **第8轮停止方法优化**：四次尝试同一瓶颈均未跨越；可部署与 oracle 差 10 倍以上；任务评分 valid 仅 10 分而报告/展示等占 90 分。最终最佳 valid 保持 **control 54.40（1104053）**。

### 7.2 展望：什么条件才值得重启优化

在现有资源（3×L20、60h、无外部强先验）与固定 SAM2.1+RCMS + training-free 路线下，继续微调同一路线的期望收益为负。只有在以下至少一项成立时才重启（并重新立项/预注册 gate）：

1. **新的身份先验资产**：SAM3 官方权重与可用推理代码；更强的开放词汇检测/ReID 模型；多模态大模型先验；或额外标注/训练预算。
2. **允许训练式方案**：足够 GPU 时间做 SAM2/适配器训练式微调，且能在 train/held-out 上可信评测（本项目红线内未做）。
3. **目标改变**：不以官方 valid 分数为主，而针对某个具体场景做新的机制验证对比。

---

## 8. 设备、分工与时间线

### 8.1 实验设备与数据

- 设备：3 台相同配置服务器，每台 NVIDIA L20 45GB（nvidia-smi 口径 48GB）、8 核 CPU（3300MHz）、62GB 内存、除 `/mnt/workspace` 外约 59GB 磁盘；PyTorch 2.10.0+cu128、CUDA 12.8；FP16 + `torch.use_deterministic_algorithms(True)` + 固定 cuBLAS workspace。
- 数据/权重：MOSEv2 train 3,664 视频/304,017 帧、valid 433/66,526 帧；SAM2.1 Large/官方微调 Large MSS-LVT16 + RCMS/MQF 权重；DINOv2 ViT-S/14 缓存。外部数据路径 `/mnt/workspace/datasets`、`/mnt/workspace/models`、`/mnt/workspace/12_3_class`，不随仓库分发。

### 8.2 成员分工（如实记录：单人操作三机，按角色帽执行）

| 角色 | 机器 | 职责 |
|---|---|---|
| A（主控/方法） | m1 | 代码权威源；CIM/TrustGate/VeriMem/TRACE/VERITAS/BRIDGE 实现；IVer/GridVer 训练；主实验；valid 推理；报告汇总；第8轮 canonical 审计与报告 |
| B（数据/评测） | m2 | 数据引擎；B0 逐帧缓存；候选 collect/统计；评测/统计/bootstrap；防泄漏审计；第8轮独立重算复核 |
| C（交付/定性） | m3 | 竞争候选缓存/定性素材/gallery；提交打包与 Codabench 提交记录；资产哈希与独立抽检；第8轮素材与展示整理 |

> 说明：实际由单人通过 m1/m2/m3 三机并行执行，角色帽按交付责任划分记录，保证报告分工真实。

### 8.3 八轮时间线

| 轮次 | 日期 | 主题 | 主要产出 |
|---|---|---|---|
| 第1轮 | 2026-12-11 | CIM v1（负证据记忆 + 竞争感知恢复） | 36cc 1.25→16.44、2bc0 +20.39；valid 53.58；负结果与失败分析 |
| 第2轮 | 2026-12-12 | TrustGate（IVer + 视频级失败门控） | 655 合并 +0.057；Gate−CIM +0.162；valid 54.07 |
| 第3轮 | 2026-12-12 | VeriMem（官方特征 IVer v3） | AUROC 0.8553；valid 6 切换净 −0.12；control 54.40 |
| 第4轮 | 2026-12-13 | VeriMem-R（长期消失/重现诊断） | Oracle +10.55/+28.74；A6 −0.49、A7 −1.01；候选瓶颈 |
| 第5轮 | 2026-12-13 | TRACE / GridVer（候选生成 + 选择） | hard5 ceiling ~70%；最好 top-1 30.4%；选择瓶颈 |
| 第6轮 | 2026-12-14 | VERITAS（候选 scale + no-GT 验证） | no-GT ceiling 62.6%；GT-dedup 泄漏；A→B top-1 19.4% |
| 第7轮 | 2026-12-14 | BRIDGE（延迟锚点 + 反向桥接） | oracle +5.47/+16.85；self-anchor +0.59；提案 6.84% |
| 第8轮 | 2026-12-14 | FINALIZE（收口与交付） | canonical 审计 PASS；最终 gallery/报告/复现/展示；停止优化，不再提交 |

---

## 9. 复现与资产

- **代码**：`cim/core`（SAM2+RCMS+CIM+IVer）、`cim/experiments/v4/`、`v5/`、`v6/`、`v7/`、`v8/`（`build_summary.py`、`make_tables.py`、`make_final_viz.py`）；`cim/eval/`（官方指标、aggregate、bootstrap、audit）。
- **关键资产**：
  - 最终 control 包 `cim/results/v3/valid433_control.zip`，SHA256 `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`，官方 **54.40（1104053）**；
  - baseline 包 `valid433_v3_t070.zip`（54.35，1104065）及 `submit_1104053/1104065/1104039` 记录在 `cim/submissions/records/`；
  - IVer-D `cim/results/v2/iver_d/iver.pt`、官方 IVer v3 `cim/results/v3/iver_official/iver.pt`、TrustGate `cim/results/v2/gate_final/detector.json`、selector `cim/results/v4/candidate_selector/selector.json`、GridVer `cim/results/v5/gridver_v2.pt`（说明见 `cim/results/v5/README.md`）；
  - 第8轮 canonical 表：`cim/results/v8/summary/{canonical_summary.json,key_tables.md,metrics_table.csv,asset_hashes.json}`。
- **复现总入口**：`v8_repro.md`（环境、数据约定、每轮关键命令、资产重建说明）；各轮详见 `v2_repro.md`、`v4_repro.md`、`v5_repro.md`、`v6_repro.md`、`v7_repro.md`。
- **防泄漏**：628 pool 与 655 评测视频哈希不相交；训练/验证按视频拆分；确认集冻结后最多评一次；valid 不在本地调阈值。
- **大体积数据不提交**：完整数据集、权重、逐帧预测 PNG、候选 JSONL、valid zip 遵循 `.gitignore`，目录内 README 说明重建方式。

---

## 10. 参考文献（主要）

1. Ravi et al. **SAM 2: Segment Anything in Images and Videos.** arXiv:2408.00714, 2024.
2. Meta AI. **SAM 3.** arXiv:2511.16719, 2025.
3. Ding et al. **MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2508.05630, 2025.
4. Ding et al. **MOSE: A New Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2302.01872, ICCV 2023.
5. FudanCVL. **MOSEv2 baseline / RCMS**（官方代码与权重）.
6. Yang et al. **SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree.** arXiv:2410.16268, 2024.
7. Vidović et al. **DAM4SAM: Distractor-Aware Memory for Visual Object Tracking with SAM2.** arXiv:2509.13864, 2025.
8. **Competitive Memory Readout**（SAM3 上的同类竞争记忆读出）.
9. **OAMVOS: Reliability-Aware State Machine and Branch Recovery for MOSE.**
10. **StreamDAM: Presence-Aware Streaming Memory.**
11. **SAM2Dual: Short-Term + Long-Term Memory with Text-Aware Memory.**
12. Cheng & Schwing. **XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model.** ECCV 2022.
13. Cheng et al. **Putting the Object Back into Video Object Segmentation (Cutie).** arXiv:2310.12982, 2023.
14. Oquab et al. **DINOv2: Learning Robust Visual Features without Supervision.** 2023.

---

## 附录 A：关键负结果清单

| 负结果 | 证据 |
|---|---|
| CIM 全量开启伤健康拥挤视频 | S1 dev −0.78；valid 53.58 vs baseline 54.33 |
| 逐帧候选接受/默认 veto 不可靠 | dev60 与 CIM 持平/更差；36cc 默认/候选 0.711/0.716 |
| TrustGate 仍低于强 baseline | valid 54.07 vs baseline 54.35 |
| 单帧绝对阈值切换净负 | v3 valid 6 切换 −0.12（54.28 vs control 54.40） |
| 多尺度+selector+W=3 仍负 | S2 dev 71.60（−0.49） |
| raw repair 有害 | A7 71.08（−1.01）；5s7d1x2b/o5w9z7uf 大幅下降 |
| 候选选择单帧 cue 不足 | 图像 bank top-1 0–26%；IVer-D grid AUC 0.473 |
| GridVer 迁移不足 | val top-1 26%、hard5 top-1 22%；错误候选 p≥0.9 |
| 时序/颜色/DINO 链平均 | 均从 21.7% 降到 8.7–13% |
| DINO patch 不够 | 最好 6/23=26.1%，未超过 D8 30.4% |
| GT-dedup 泄漏 | OOF 64.5% → no-GT hard5 4.3% |
| no-GT metadata 不足 | OOF 22.4%；A→B 19.4%；增数据无提升 |
| 自锚点增益太小 | +0.59（约 11% oracle）；hard5 disappear −2.38 |
| 模板/mask prompt 提案不足 | weak 可部署锚点 8/117=6.84%；oracle-best 9.4–12.0% |
| valid 无正增量 | 最佳始终 control 54.40 |

## 附录 B：第8轮交付文件索引

| 文件/目录 | 内容 |
|---|---|
| `round8_research_report.md` | 本报告（期末最终报告） |
| `verimem_plan_v8.md` | 第8轮收口计划与停止优化决策 |
| `round8_experiment_log.md` | 第8轮逐项执行记录（审计/渲染/写作，无新算法实验） |
| `decision_log_v8.md` | D001 停止优化、D002 交付范围/红线、D003 最终冻结 |
| `method_freeze_v8.md` | 最终冻结：CIM+TrustGate 安全恢复系统 + 诊断结论；control 54.40 |
| `v8_repro.md` | 八轮复现总说明与资产重建 |
| `round8_audit.md` | 独立审计：数字/口径/哈希/链接/防泄漏 |
| `presentation_outline_v8.md` | 8–10 分钟课堂展示大纲、讲稿、Q&A |
| `cim/viz/v8_final/` | 最终 gallery、6 张汇总/诊断图、captions |
| `cim/results/v8/summary/` | canonical_summary.json、key_tables.md、metrics_table.csv、asset_hashes.json |
