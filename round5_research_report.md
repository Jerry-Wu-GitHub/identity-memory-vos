# 复杂场景视频目标分割：从竞争记忆到可验证重捕获的系统性研究

> **期末报告（五轮工作总结，2026-12-13）**；第5轮已完成 G0–D9 实验（D1–D9 含负结果），课堂 deck 按要求不做。
> 数据：MOSEv2（train 3664 视频；valid 433 视频 / 66,526 帧；本地 S1/S2 dev/test、dev60、test60b、rand200、628 pool）
> 设备：3 × NVIDIA L20（45GB 显存，nvidia-smi 口径 48GB；8 核 CPU / 62GB 内存）
> 最佳官方 valid：**control 54.40（submission 1104053）**；baseline 54.35（1102402）第二保险
> 说明：本报告如实包含正结果与负结果；第5轮未提交新的 valid 方法包。G2 失败只否定“单帧 selector 直接切换”；D4–D9 已继续验证 top-k、时序、DINO 与学习式 reranker，结论是身份验证仍是硬瓶颈，不是路线终止。

---

## 摘要

本项目围绕复杂场景半监督视频目标分割（VOS）展开，以 SAM2.1-Large + 官方 MOSEv2 RCMS 管线为基线，针对 small & crowded / 相似物干扰与长期消失/重现两类典型场景，完成了五轮递进研究：

1. **CIM v1（竞争感知身份记忆）**：用负原型与局部重检测恢复灾难性 ID-switch，在 `36cc4055` 上把 J&F 从 1.25 提升到 16.44、在 `2bc0bba4` 上 +20.39；但全量开启会在健康拥挤视频上误切换（S1 dev −0.78，valid 53.58 vs baseline 54.33）。
2. **TrustGate v2（视频级失败门控）**：用 IVer-D 统计特征训练视频级失败检测器，只在判定失败时启用 CIM；655 个唯一视频合并 67.318 vs B0 67.261（+0.057），S1 dev 恢复到 51.011，valid 54.07（仍低于 baseline 54.35）。结论：门控能止损，但不能把稀疏恢复变成全量提分。
3. **VeriMem v3（模型对齐身份验证）**：用官方 MOSEv2 模型特征重训 IVer，AUROC 0.855；但 valid 上 6 个实际 verifier 切换净效果 −0.12（v3 54.28，同 run control 54.40）。结论：单帧绝对阈值无法安全门控。
4. **VeriMem-R v4（长期消失/重现诊断）**：首次量化“完美重捕获”上限：per-object GT 重注入在 S2 dev 上 **+10.55 J&F / +28.74 reappear**；但可部署多尺度候选 + selector + W=3 为 **71.60（−0.49）**，raw repair 为 **71.08（−1.01）**；候选生成被定位为硬瓶颈。
5. **第5轮 TRACE / GridVer（候选生成与选择瓶颈）**：在 340 个 GT 重现事件上重新做事件级归因，发现第4轮的“候选天花板 11.51%”并非被非事件 trigger 稀释：事件级 ±2 帧 any-correct 仅 **13.8%**，default-failure 子集仅 **16.7%**。随后用图像分辨率模板 NCC、dense point grid、ROI 放大与 mask prompt 把 5 个困难视频的事件级 any-correct 提到 **约 70%**；但候选选择成为新的硬瓶颈：颜色/模板/形状/pred IoU/IVer-D 等单帧 cue 的 top-1 precision 均 ≤26%，在 image-grid 候选上重训的 GridVer 验证 top-1 26%、top-5 73%；迁移到 5 个困难视频（该候选设置下 ceiling 48%）仅 top-1 22%、top-5 30%。进一步实现 1-step 影子验证（D4）：top-1 从 21.7% 降到 13–17%，raw mask IoU 单独 0%，因为静态背景候选的时序 IoU=1.0；再实现 W=3 外观条件化影子链（D5）：仍从 21.7% 降到 8.7%，颜色/模板链平均反而伤害。结论是现有 SAM2 特征下的时序/外观链不足以验证身份；随后引入 **DINOv2 ViT-S/14** 做外观重排序（D6），融合后 top-1 从 21.7% 提到 **26.1%**、top-5 从 54.5% 提到 **72.7%**，是唯一小幅正信号；D7 的 DINO W=3 影子链仍为负（8.7–13%），D8 用更密候选（stride 24）+ DINO 融合把 top-1 提到 **30.4%（7/23）**、top-5 34.8%，是目前最好的 top-1，但仍低于 40%。D8b 进一步用最佳候选集（stride24 grid + ROI）把 ceiling 提到 **16/23（69.6%）**，但 DINO 融合 top-1 仍为 6/23（26.1%）、top-5 8/23；候选更多反而稀释 top-5。D9 在 628 pool 的 DINO 候选上训练学习式 reranker：hard5 候选 AUC 0.934/0.892，但 top-1 仅 6/23、5/23，阈值 precision 0.20–0.46，**高 AUC ≠ 安全 top-1**。结论：候选生成已解决约 70% ceiling，**选择/身份验证是硬瓶颈**；当前最好可部署 top-1 仍是 D8 手工 DINO 融合 30.4%，未达 G2；下一步需要更强 ReID/外部 detector、DINO patch-level/注意力或更大 per-object 训练数据。本轮不提交 valid 方法包，保留 control **54.40**。

**最终定位**：CIM + TrustGate 是可在灾难样本上产生数量级恢复、在全量上保持基线的“安全恢复系统”；长期消失/重现的候选生成已有实质改进，但“候选是否为目标”的身份验证仍是未解瓶颈。项目的主要贡献是机制设计 + 严格的负结果与失败分析，而不是一个新的 SOTA valid 分数。

---

## 1. 任务与问题分析

### 1.1 任务定义

输入任意视频片段与首帧目标掩码，输出该目标在整段视频中逐帧的掩码（半监督 one-shot VOS）。评价使用 MOSEv2 官方指标 J、自适应边界 F、J&F，以及 disappear/reappear 分段指标。

### 1.2 MOSEv2 的典型难点

MOSEv2 相对 MOSEv1 显著增加了长期消失/重现、严重遮挡、小目标、同类拥挤、快速形变等场景；SAM2 从 MOSEv1 的约 76 J&F 降到 MOSEv2 的约 50.9。不同难点的应对策略并不一致：

- **heavy occlusion / long disappearance**：需要记忆写入/读取的生命周期管理（何时停写、何时重捕获、如何修复）；
- **small & crowded / 相似物干扰**：需要身份验证、负证据、ID-switch 抑制；
- **object deformation**：需要多模态/外部先验。

本项目选择前两类，重点做 **机制可解释、可复现、可消融** 的改进；不追求“在所有场景上同时提分”。

### 1.3 基线与评价协议

- train 定量：零样本 SAM2.1-Large（FP16，1024，首帧 GT，非重叠约束）。
- valid：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`（FP16，官方 RCMS/MQF）。
- 指标：官方 `metricsv2`；首末帧不计；J、F、J&F、disappear、reappear；配对 bootstrap 10,000 次（视频重采样，seed=42）。
- 数据使用历史：S1/S2 dev/test、dev60、test60b、rand200 在第1/2/4轮均已被使用；本轮所有确认集只做“冻结后评一次”，报告中不宣称无偏 test。valid 已多次提交，最佳仍为 control 54.40。

---

## 2. 方法演进

### 2.1 CIM v1：竞争感知身份记忆

SAM2 的记忆库只保存目标正证据，采用固定 FIFO、贪心写入与逐帧贪心读取；在同类密集场景中，一次错误掩码会立即污染记忆并导致不可逆 ID-switch。CIM 在推理器中加入三个模块：

- **M1 竞争原型挖掘**：首帧 GT 正原型 + 网格 hard-negative 负原型（可选 AMG 实例候选）；
- **M2 竞争感知恢复**：默认身份证据不足时，在运动窗口内用正原型找峰，point prompt 重解码候选，并通过存在性、正/负 margin、面积、运动、分数增益门控；
- **M3 延迟负证据巩固**：切换后把旧掩码写入负记忆，高质量帧提升为正锚点。

关键结果：

| 集合 | B0 | CIM v1 |
|---|---:|---:|
| dev60（60） | 58.430 | **58.706（+0.276）** |
| S1 crowded dev（89） | 51.016 | 50.236（−0.780） |
| S2 reappear dev（100） | 72.093 | 72.017（−0.076） |
| rand200 | 76.024 | 76.090（+0.066） |
| valid 433 | 54.33 | 53.58（−0.75） |

- 灾难恢复：`36cc4055` 1.25→16.44（+15.19）；`2bc0bba4` 30.04→50.43（+20.39）。
- 错误集中在“默认 mask 本来正确、但目标极小、1/16 特征相似度失真”的健康视频；去掉负原型后所有切换被拒，36cc 增益完全消失。

### 2.2 TrustGate v2：视频级失败检测

CIM v1 的结论是“没有失败检测器时不应全量开启”。TrustGate 把问题拆成“何时调用恢复”与“候选是否可信”：

- **IVer 身份校验器**：FPN 1/4+1/8+1/16 的 mask/ring/bbox 描述子 + 首帧锚点 + 负原型；2 层 MLP 输出 p_correct；verifier-val AUROC 0.937（默认 0.848、候选 0.943）。
- **逐帧门控（负结果）**：dev60 上候选接受/默认 veto 均不能稳定优于 CIM v1；36cc 默认分 0.711、正确候选 0.716，单帧外观无法区分。
- **TrustGate**：对基线轨迹的 IVer-D 逐帧分数做视频级统计，训练 8 维 logistic 失败检测器（label=基线 J&F<20），只在视频级判定失败时运行 CIM。

| 集合 | B0 | CIM v1 | TrustGate |
|---|---:|---:|---:|
| dev60 | 58.430 | 58.706 | **58.709** |
| S1 dev | 51.016 | 50.236 | **51.011** |
| S1 test | 54.534 | 54.128 | **54.534** |
| rand200 | 76.024 | 76.090 | **76.125** |
| 唯一 655 | 67.261 | 67.156 | **67.318（+0.057，CI [−0.004,+0.147]）** |
| valid 433 | 54.35 | 53.58 | 54.07 |

门控消除了 CIM 在健康拥挤视频上的净回退（Gate−CIM +0.162，CI [+0.062,+0.283]），但相对强 baseline 仍为 −0.28。

### 2.3 VeriMem v3：模型对齐身份验证

第3轮用官方 MOSEv2 模型在 628 pool 上重新采集 IVer 特征，替换零样本特征：

- 官方特征 IVer v3 AUROC **0.8553**（零样本 0.8489，约 +0.0064）；default 0.8553、tiny 0.8757、jf<30 0.8142、jf30–50 0.8878。
- 官方特征 gate detector val AUROC 0.7629（旧 0.7504）、AUPRC 0.3868（旧 0.2756）。
- dev60：CIM 58.706 → verifier-accept 58.719（仅 +0.013）。
- valid433：gate 标记 81/432、16 个视频有 CIM 候选、24 个事件、10 个 veto、6 个实际切换；v3 accept 0.5 = **54.28**，同 run control = **54.40**，6 个切换净效果 **−0.12**。

结论：把 verifier 从零样本特征对齐到官方模型能提升 AUROC，但在强 baseline 上，稀疏的单帧绝对阈值切换仍然净负。

### 2.4 VeriMem-R v4：长期消失/重现的生命周期

第4轮转向 valid 最大指标缺口：reappear 32.9–33.3 vs disappear 66.5–66.9。S2 dev 的重现统计：

- 340 个重现事件；缺席长度 mean/median/p90/max = 15.2 / 4.5 / 55 / 114 帧；
- 重现面积 mean 0.53%、median 0.13%、**76.8% <0.5%**；
- 基线重现帧 IoU mean 0.383、median 0.00084、**52.9% <0.1**；缺席帧空率 88.2%。

Oracle 实验（在 GT 重现帧注入 GT mask、per-object 清理记忆）：

| 变体 | J&F | Δ | reappear | Δ | 胜/负/平 |
|---|---:|---:|---:|---:|---:|
| 基线 | 72.09 | — | 45.74 | — | — |
| Oracle，all-object 清理 | 81.87 | +9.78 | 73.90 | +28.16 | 64/12/24 |
| **Oracle，per-object 清理** | **82.64** | **+10.55** | **74.48** | **+28.74** | **70/5/25** |
| Oracle，per-object，仅缺席≥5 | 78.15 | +6.06 | 64.37 | +18.62 | 44/5/51 |

可部署尝试（S2 dev）：

| 变体 | J&F | Δ | 说明 |
|---|---:|---:|---|
| B0 | 72.09 | — | 零样本 L |
| raw-only，IVer τ=0.5 | 70.19 | −1.90 | 原始 CIM 候选 + IVer |
| raw+refine+template，τ=0.5 | 70.99 | −1.10 | 加 mask-prompt refine + 首帧模板 |
| raw-only，τ=0.8 | 71.51 | −0.58 | 提高阈值只止损 |
| raw+refine+template，τ=0.8 | 71.94 | −0.15 | 接近中性 |
| **A6：多尺度 + selector + W=3** | **71.60** | **−0.49** | 唯一会切换的路径 |
| A7：A6 + raw repair | 71.08 | −1.01 | repair 反而有害 |
| Oracle per-object | 82.64 | +10.55 | 非部署上限 |

候选级诊断：

- 1/16 单尺度：17,913 候选，632 正确（3.53%）；5,971 trigger，369 含正确（6.18%）；
- 多尺度 1/16+1/8+1/4：89,565 候选，3,421 正确（3.82%），687 含正确（**11.51%**）；
- 5 个困难视频：trigger 323，any-correct 34.1%；
- 候选 mask 由 point prompt 生成，IoU 约 0.7；IVer 绝对分不适配候选（GT visible mask 自身仅 50.7%/74.8% 过 0.5）；负证据门控会拒绝正确候选；持续性高置信误检可连续通过 W=3。

### 2.5 第5轮 TRACE / GridVer：候选生成与选择瓶颈

第5轮不再换“恢复规则”，而是回答三个问题：

1. 第4轮的 11.51% 是否被“非重现事件的 trigger”稀释？
2. 图像分辨率模板 / dense point grid / ROI 放大能否补候选质量？
3. 轨迹级相对验证 / 学习式 selector 能否把候选变成安全提交？

#### 2.5.1 事件级候选天花板（D1）

用 `s2dev_events.json` 的 340 个 GT 重现事件与第4轮多尺度候选 npz 对齐：

| 指标 | 精确帧 | ±2 帧 |
|---|---:|---:|
| trigger 覆盖 | 27.6% | **90.6%** |
| 含正确候选（IoU≥0.5） | 5.3% | **13.8%** |
| top-1 正确（按 IoU head） | 2.6% | — |
| 每事件候选数 | 4.1 | 24.0 |
| 每事件正确候选数 | 0.13 | 0.48 |

- 全 trigger 口径仍为 687/5,971 = **11.51%**，与第4轮一致；事件级 ±2 仅 **13.8%**，default-failure 子集（192/340）仅 **16.7%**。
- 结论：**11.51% 不是被非事件 trigger 稀释，候选生成是硬瓶颈**；trigger 时机 ±2 覆盖已 90.6%，不是主因。

#### 2.5.2 候选生成改进（D2）

- 模板 NCC：`TM_CCORR_NORMED` + mask 分数饱和、峰值全错；改用灰度 CCOEFF 0.6 + 梯度 CCOEFF 0.4，last-seen 帧命中正确（1.0/0.997）。
- 0zp43ehc 全 12 事件：全局模板 3/12 any-correct；**local radius 200** 后 **7/12**；命中 mask IoU median 0.85、最大 0.945。
- 全帧 dense point grid（stride 24、radius 200）：0zp **8/12**；5 个困难视频合计 12/23。
- ROI 裁剪放大（400→1024，stride 64）在 11 个全帧失败事件上新增 4 个命中（0zp226、e3dcd101/104、zlxq6）；3k6 198 到 0.468 仍差。
- 合并全帧 grid + ROI grid + template：5 个困难视频 23 个事件的事件级 any-correct 约 **16/23（70%）**；default-failure 子集约 9/18（50%）。
- 仍失败的事件几乎都是面积 ≤1.6e-4、严重遮挡/形变的目标；这是 SAM2 1024 分辨率与图像质量的极限。

#### 2.5.3 候选选择（D3，负结果）

- 图像特征候选 bank（5 个困难视频/23 事件，每事件 400 候选）：事件级 any-correct 16/23（69.6%）；简单 cue 的 top-1 precision：pred_iou 0/23、color_sim 2/23、NCC 4/23、IVer（图像特征）0/23；最好的 `iver_plus_color` 6/23（26%）。
- 候选级 AUC：pred_iou 0.010、color_sim 0.294、iver 0.389（多数反相关）；形状模板 IoU top-1 2/12。
- 视频预测器特征空间（0zp/12 事件，8,976 条）：any-correct 9/12（75%）；IVer-D AUC 0.473、top-1 1/12、top-10 7/12；pred_iou top-1 4/12。
- 在 628 pool 的 image-grid 候选上重训 **GridVer**（IVer 输入 + pred_iou/面积/距离等扩展特征）：149–175 train events、31 val events；验证 top-1 8/31（26%）、top-5 recall **73%**；5 个困难视频迁移 top-1 5/23（22%）、top-5 7/23（30%）；错误候选 p 常高达 0.9+（过置信）。
- 结论：**候选存在 ≠ 能选中**；单帧外观/IoU/形状/IVer 均不足以安全选择；GridVer 能把正确候选排进 top-5，但 top-1 precision 与跨分布迁移仍不足。

#### 2.5.4 1-step 时序（影子）验证（D4，负结果）

- 对 5 个困难视频/23 个事件，在 t 与 t+1 各生成约 500 个 image-grid 候选，用 GridVer 打分，按 256×256 mask IoU 匹配 t→t+1。
- 选择规则对比（事件率 / 对 ceiling 11 的 recall）：

| 规则 | top-1 正确 | 事件率 | recall |
|---|---:|---:|---:|
| `p_t`（单帧 GridVer） | 5/23 | 21.7% | 45.5% |
| `p_t + temp_iou` | 3/23 | 13.0% | 27.3% |
| `p_t + 0.5*p_next + 0.5*temp_iou` | 4/23 | 17.4% | 36.4% |
| `temp_iou` 单独 | 0/23 | 0% | 0% |

- 关键现象：`temp_iou` 单独完全失败，因为**静态背景/大块区域**在 t→t+1 的 mask IoU=1.0，而真实小目标移动/形变，IoU 反而低；raw mask 一致性是“反判别”的。
- 结论：影子轨迹不能只用 raw mask IoU 做质量分；必须用**目标外观条件**（模板/颜色/IVer/ReID）评估轨迹，raw IoU 只作弱正则。这是 D5 的设计依据，不是路线终点。

#### 2.5.5 W=3 外观条件化影子链（D5，负结果）

- 对同样 23 个事件生成 t、t+1、t+2 三帧候选，链匹配 IoU≥0.25；链分数用 GridVer 均值 + last-seen/first-frame 颜色直方图相似度。
- 结果：`p_t` 5/23（21.7%）；`mean_p` 2/23（8.7%）；`mean_p + 0.3*color_last`、`mean_p + 0.3*color_first`、再加 mean IoU 均为 2/23（8.7%）。
- 关键现象：**链平均反而伤害**；高 p 的静态/背景候选在 3 帧上持续存在，形成“稳定链”，颜色/模板相似度不足以把它与目标区分。
- 结论：在 SAM2 自带特征下，raw temporal、颜色、GridVer 链式平均都不能解决“候选是否为目标”；下一步必须换更强的身份特征（RGB ReID / DINO / CLIP / 外部 detector）或更高分辨率 ROI/per-object 隔离。候选生成已证明可改（13.8%→约 70%），瓶颈已精确定位到身份验证；这是阶段结论，不是路线终点。

#### 2.5.6 DINOv2 外观重排序（D6，小幅正信号）

- 环境：m1 通过 `torch.hub` 成功加载 **DINOv2 ViT-S/14**（84MB，22M 参数）；HuggingFace 不通，但 DINO 权重在 `dl.fbaipublicfiles.com` 可用并已缓存。
- 设置：5 个困难视频/23 事件；目标模板 = 首帧 GT / last-seen GT 的 mask bbox crop；候选 crop 背景置为前景均值；DINO CLS cosine；与 GridVer 分数做线性融合。
- 结果（23 事件，ceiling 11）：

| 规则 | top-1 正确 | 事件率 | top-5 命中 | top-5 recall |
|---|---:|---:|---:|---:|
| `p_t`（GridVer） | 5/23 | 21.7% | 6/23 | 54.5% |
| `dino` 单独 | 4/23 | 17.4% | 7/23 | 63.6% |
| `p + 2*dino`（或 0.1–0.5p+dino） | **6/23** | **26.1%** | **8/23** | **72.7%** |

- 关键现象：DINO 单分不如 GridVer，但融合后 top-1 +1、top-5 +2；正确候选在 top-5 的比例从 54.5% 提到 **72.7%**（8/11 ceiling）；DINO 对 0zp251、3k6 160 等 GridVer 失败事件有补位作用。
- 结论：DINOv2 是当前唯一带来小幅正信号的“更强身份特征”；但 top-1 仍只有 26%，不能直接切换。

#### 2.5.7 DINO W=3 影子链（D7，负结果）与密集候选 DINO 融合（D8，小幅提升）

- D7（DINO 条件化 W=3 链，23 事件/ceiling 11）：`p_t` 5/23（21.7%）；`dino_chain` 2/23（8.7%）；`dino_p_chain` 3/23（13.0%）；`dino_p_iou_chain` 3/23（13.0%）。链平均仍伤害，静态/背景候选形成稳定链。
- D8（密集候选 stride 24 + DINO 融合，23 事件/ceiling 12）：`p_t` 5/23、top-5 6/23；最佳 `0.3*p + 1.0*dino` **top-1 7/23（30.4%）**、top-5 8/23（34.8%，recall 66.7%）。
- 结论：DINO 融合在更密候选上把 top-1 从 5/23 提到 **7/23**，是目前最好的 top-1；但仍低于 40%，最佳权重在 23 事件上可能过拟合。

#### 2.5.8 最佳候选集 + DINO（D8b，负结果）

- 在 stride24 grid 基础上加入 ROI crop grid，候选集 23 事件 **ceiling 16/23（69.6%）**，确认“最佳候选生成”目标达成。
- 但 `p_t` top-1 5/23、top-5 5/23；DINO 融合最佳 `0.2–0.3p+dino` top-1 **6/23（26.1%）**、top-5 8/23（50% of ceiling）。
- 候选更多（1,635/事件）反而让 top-5 recall 从 8/12 降到 8/16；正确候选存在，但被大量高 p/高 DINO 干扰物淹没。
- 结论：**候选生成已解决约 70% ceiling，选择/身份验证是硬瓶颈**；当前最好 top-1 仍是 D8 stride24 的 **7/23（30.4%）**，低于 40%，不能安全切换。

#### 2.5.9 628 pool 学习式 DINO+GridVer reranker（D9，负结果）

- 在 m1 pool 分片上生成带 DINO 特征的 image-grid 候选（47 视频 / 65,346 候选 / 1,164 正例），训练 class-balanced LogisticRegression。
- D9a（特征 `[p, dino]`）：hard5 候选 AUC **0.934**，但 top-1 6/23、top-5 7/23；τ=0.5 覆盖 11 事件、precision 0.455；τ≥1 无覆盖。
- D9b（特征 `[p, dino, log 面积, pred, dist, log 宽/高]`）：hard5 AUC 0.892、top-1 5/23、top-5 6/23；阈值 precision 仅 0.20–0.27。
- 结论：**高候选 AUC ≠ 安全的 top-1 precision**；pool 学习式融合不迁移到 hard5，更多特征/数据反而略差。第5轮最好 top-1 仍是 D8 手工 DINO 融合 **30.4%**，未达到 G2 的 ≥40% / commit precision ≥0.7；不提交 valid 方法包。下一步需要更强 ReID/外部 detector、DINO patch-level/注意力特征，或更大规模 per-object 训练数据——这是当前特征/数据条件下的边界，不是路线终点。

---

## 3. 实验设置

### 3.1 数据

| 用途 | 集合 | 规模 |
|---|---|---|
| train 定量 | MOSEv2 train | 3,664 视频 / 7,629 目标 / 304,017 帧 |
| 主 dev（第4/5轮） | S2 dev | 100 视频 / 218 目标 / 13,481 帧 |
| 安全 dev | S1 dev / dev60 | 89 / 60 视频 |
| 确认集 | S2 test / S1 test / test60b / rand200 | 100 / 88 / 56 / 200 视频 |
| 训练池 | 628 pool（排除 655 评测视频） | 628 视频；verifier_train 439 / verifier_val 189 |
| 官方 | valid433 | 433 视频 / 66,526 帧 |

### 3.2 设备

3 × NVIDIA L20（45GB 显存，nvidia-smi 48GB）、8 核 CPU、62GB 内存；数据与权重在 `/mnt/workspace`，临时帧/预测在 `/tmp`；PyTorch 2.10.0+cu128、CUDA 12.8；FP16 + `torch.use_deterministic_algorithms(True)`。

### 3.3 指标与统计

- 视频级 J&F、reappear、disappear；配对 bootstrap 10,000 次（seed=42）；
- 候选级：事件级 trigger recall、any-correct@k、候选 mask IoU、候选 AUC、top-1 precision/recall；
- 安全：单视频跌幅 >5pt 的数量、changed-frame rate、commit precision、re-lost rate；
- 性能：frames/s、峰值显存、额外开销、触发/提交次数。

---

## 4. 定量结果汇总

### 4.1 官方 valid（433）

| 提交 | 方法 | J&F | 备注 |
|---|---|---:|---|
| 1099071 | 官方 Large + RCMS baseline | 54.33 | 管线正确性验证 |
| 1099256 | CIM v1（gate2） | 53.58 | −0.75 |
| 1102402 | baseline 重跑 | 54.35 | 第二保险 |
| 1102394 | TrustGate | 54.07 | 比 CIM 高 0.49，比 baseline 低 0.28 |
| 1104039 | v3 accept 0.5（6 切换） | 54.28 | 同 run 6 切换净 −0.12 |
| **1104053** | **control（同 run 6 切换换回 baseline）** | **54.40** | **最佳** |

valid 指标拆解（baseline）：J 52.38 / F_new 56.31 / disappear 66.90 / **reappear 33.26**。reappear 是最大缺口。

### 4.2 S2 dev 与 oracle

| 变体 | J&F | Δ | reappear |
|---|---:|---:|---:|
| B0 | 72.09 | — | 45.74 |
| Oracle per-object | **82.64** | **+10.55** | **74.48（+28.74）** |
| 可部署 A6 | 71.60 | −0.49 | 45.06 |
| A7（+raw repair） | 71.08 | −1.01 | — |

### 4.3 第5轮候选诊断

| 指标 | 数值 |
|---|---:|
| 重现事件数（S2 dev） | 340 |
| trigger ±2 覆盖 | 90.6% |
| 事件级 any-correct（多尺度，±2） | 13.8% |
| default-failure 事件 any-correct | 16.7%（32/192） |
| 5 个困难视频合并 any-correct（template+stride24+ROI） | 约 70%（16/23） |
| 5 个困难视频 any-correct（image-grid stride32，用于 GridVer） | 48%（11/23） |
| GridVer val top-1 事件正确率 / top-5 事件命中率 | 26% / **73%** |
| GridVer hard5 迁移 top-1 / top-5 事件命中率 | 22% / 30% |

---

## 5. 定性结果

素材来源：`cim/viz/report_figs/gallery.html`（第1轮）、`cim/viz/v2_demo`（第2轮）、`cim/results/v4/diag` 与第5轮 `cim/results/v5/diag`。

### 5.1 灾难恢复（正例）

- **36cc4055（越野摩托赛，多车手同框）**：B0 第 5–49 帧几乎全空，J&F 1.25；CIM 在 f20 首次切换，f25–26 达到 IoU 0.49/0.63，之后维持 0.17–0.35，J&F **16.44**。机制：错误默认掩码与负原型高度相似（0.74），正确候选峰与负原型相似度低（0.51）；去掉负原型后切换被拒、增益消失。
- **2bc0bba4（rand200，单目标，平均面积 0.54%）**：B0 从 f5 起 IoU≈0.01–0.05；CIM f4 切换（p0=0.86，neg=0.45），f5–10 恢复到 0.66–0.68，f20/25 达到 0.82/0.84，J&F 30.04→50.43（+20.39）。
- **TrustGate 抑制 CIM 误切换**：qhykjzwc（CIM 66.28→44.72）与 w17yj4f5（76.29→64.89）被门控拒绝（p=0.205/0.127），输出与 B0 一致。

### 5.2 长期消失/重现（负例与上限）

- S2 dev 的 340 个重现事件中，52.9% 的基线重现帧 IoU<0.1；10–29 帧缺席桶最差（IoU mean 0.197、77.1% <0.1）。
- Oracle per-object 重注入可将整体 +10.55、reappear +28.74；但可部署多尺度候选在事件级只有 13.8% 含正确候选，且选中困难。
- 第5轮的模板/网格/ROI 候选把 5 个困难视频的事件级 any-correct 提到约 70%，但 GridVer/单帧 cue 无法稳定选中；这是“有正确候选但不能安全使用”的典型失败展示。

### 5.3 失败案例

- `4sjypulp`、`8jsm23a7`：极小目标 + 手部遮挡，1/16 特征图上不足 1–2 个格子；CIM 与 B0 都失败。
- `ntx3bu3p`（−32.45）、`toff20or`（−13.66）：持续性高置信错误候选连续通过面积/质心一致性，W=3 无法过滤。
- `5s7d1x2b`、`o5w9z7uf`：raw repair 删掉有用记忆，A7 反而降到 71.08。
- GridVer 在 hard5 上对错误候选给出 p≥0.9，说明“模型置信度”不能当作安全门控。

### 5.4 定性素材清单

| 素材 | 内容 |
|---|---|
| `cim/viz/report_figs/fig0_method.png` | CIM 总体框架（负原型 + 局部重检测 + 延迟负证据） |
| `fig3_recovery_36cc4055.png` / `fig4_timeline_36cc4055.png` / `fig8_36cc4055_compare_gate2.gif` | 36cc4055：B0 空输出 → CIM 恢复；逐帧时间线（map/p0/neg/area/empty） |
| `fig12_2bc0bba4_three.png` / `fig13_2bc0bba4_compare.gif` | 2bc0bba4：B0 丢失 → CIM 恢复（+20.39） |
| `fig1_mining_examples.png` | 首帧竞争候选：火烈鸟群、考拉帽人群、豚鼠群；网格 hard-negative 与 AMG 覆盖 |
| `fig5_failure_4sjypulp.png` | 极小目标 + 手遮挡失败案例 |
| `fig6_f415f9ad_empty_vs_identity.png` | “非空 ≠ 身份正确”：空输出率下降但仍跟错对象 |
| `fig7_delta_dev60_gate2.png` / `fig9_delta_test60b.png` / `fig11_rand200_delta.png` | 逐视频 Δ J&F 分布（dev60/test60b/rand200） |
| `cim/viz/v2_demo/36cc_three.png`、`qhykjzwc_three.png`、`w17yj4f5_three.png` | TrustGate：36cc 被标记并恢复；qhykjzwc/w17 被拒绝，保持 B0 |

> 以上素材均与 B0 同帧对比；`gallery.html` 为离线单文件，可直接在浏览器打开。

### 5.5 性能分析

| 方法 | 额外开销 | 触发/切换 | 说明 |
|---|---|---|---|
| B0 | 1.0× | — | FP16，1024 |
| CIM v1 | 1.1–1.3× | 稀疏；200 视频 4,356 次 redetect、26 次切换 | 每帧一次 64×64 相关图 + 触发时 point prompt |
| TrustGate | CIM + 视频级统计 | 655 合并 82 flags、7 help / 3 harm | 只对失败视频运行 CIM |
| VeriMem v3 | CIM + IVer | valid 24 事件、6 切换 | 官方特征 IVer |
| 第5轮候选生成 | 每事件约 300–1,600 候选 | 只用于事件帧 | dense grid/ROI/template；离线 selector |
| GridVer | 小 MLP（<1MB） | 每候选一次前向 | 训练/推理便宜，但需要候选描述子 |

---

## 6. 失败分析

1. **收益高度集中、重尾**：CIM 只在极少数灾难 ID-switch 上产生大增益；多数视频完全不变。门控能止损，但不能把稀疏恢复变成平均提分。
2. **负证据有效但会误拒**：负原型是 36cc 恢复的必要条件；但它也会拒绝与干扰物相似的正确候选（3k6x255n f102 `neg=0.713 > 0.60`）。
3. **单帧身份分不可靠**：IVer 排序能力在 CIM 候选上很强（AUC 0.97–0.995），但绝对分不适配候选；在 grid 候选上 IVer-D 分布外（AUC 0.47）。GridVer 在分布内 top-5 73%，但 top-1 仅 26%，且对困难视频迁移差。
4. **候选生成与选择是两件事**：第5轮证明候选可以从 13.8% 提到约 70%，但“候选存在”不等于“能选中”；外观/颜色/形状/pred IoU 在极小目标上常常反相关。
5. **持续性误检**：错误候选可以“持续且自信”，面积/质心一致性（W=3）无法过滤；需要轨迹级、跨段的验证器。
6. **repair 有害**：raw 提交本身可能不完美，清空记忆会同时删掉正确旧记忆；per-object 修复只有在精确 GT/强确认后才有效（oracle）。
7. **官方 valid 是强 baseline**：所有稀疏切换都没有超过 control 54.40；在强 baseline 上，边际收益被误切换吞掉。

---

## 7. 与已有工作的关系

- **SAM2Long**：全视频多路径记忆树；本项目不做多路径树，只做事件级候选 + 验证。
- **DAM4SAM**：训练式干扰物感知记忆；本项目 training-free、面向 VOS 长视频与灾难 ID-switch。
- **OAMVOS / StreamDAM**：缺席/存在性状态机与流式记忆；本项目重点是负证据、竞争原型与身份验证。
- **SAM2Dual / SAM2Long**：双记忆/长时记忆；本项目不重复这些路线。
- **Re-Prompting SAM3 / Competitive Memory Readout**：外部 detector/概念提示；本项目使用 SAM2 自身多尺度特征与 dense grid 候选，不依赖 SAM3。
- **前人 crop/LoRA/多记忆槽**：已证明收益有限或失败；本项目不重复。

---

## 8. 结论与展望

### 结论

1. CIM + TrustGate 是一个**安全、可解释、可复现**的灾难恢复系统：在 36cc/2bc0 等样本上数量级恢复，在全量 655 上保持基线（67.318 vs 67.261），在 valid 上把 CIM 的 −0.75 收窄到 −0.28（54.07），但仍未超过 control 54.40。
2. 长期消失/重现是 MOSEv2 的真实短板；oracle 完美重捕获 +10.55 / reappear +28.74，per-object 修复是必要条件。
3. 第5轮把事件级候选天花板从 13.8% 提到约 70%（5 个困难视频），证明**候选生成可以改进**；但候选选择/身份验证是新的硬瓶颈。D4–D9 继续验证了 raw temporal、颜色链、DINO 链、DINO 融合与 pool 学习式 reranker：最好可部署 top-1 仅 **30.4%（D8）**，候选 AUC 可达 0.93 但 top-1/阈值 precision 不足，仍不能安全提交。
4. 最佳官方 valid 保持 **control 54.40**；本轮不提交新的 valid 方法包，避免负回退。

### 展望

- **轨迹级验证**：对 top-5 候选做 W=6 影子跟踪，用轨迹稳定性 + **外观条件**（DINO/模板/ReID）+ 默认轨迹对比做选择；D4/D5/D7 已证明 raw IoU/颜色/链平均不够，必须换更强的轨迹质量分数。
- **更强身份先验**：DINO patch-level/注意力特征、RGB ReID、外部 detector 或 SAM3 概念提示；重点是提高极小目标的候选可验证性。
- **更高分辨率 ROI / per-object 隔离**：1/4 局部 patch、crop 放大、AMG/ROI-AMG；继续提升候选 recall 与 mask IoU。
- **安全写入/修复**：只在轨迹确认后清理记忆；把“何时停写、何时重捕获、何时修复”做成完整状态机。
- **多模态/形变**：对 object deformation 引入 LVLM/几何先验（超出本轮 60h 范围）。

---

## 9. 成员分工与时间线

本轮按 A/B/C 三轨组织（实际由单人操作三机，按角色帽子记录）：

| 角色 | 机器 | 职责 |
|---|---|---|
| A（主控/方法） | m1 | 代码权威源、CIM/TrustGate/VeriMem/TRACE 实现、IVer/GridVer 训练、主实验、valid 推理、报告汇总 |
| B（实验/评测） | m2 | 数据引擎、S2 dev 候选 collect、评测/统计/bootstrap、防泄漏审计、确认集复跑 |
| C（交付/定性） | m3（部分） | 定性素材、gallery、提交打包、复现记录、独立抽检 |

时间线（60h 轮次内的实际执行）：

- H0–4：环境/资产复检、`/tmp` 清理、control 校验、三机代码同步；
- H4–12：D1 事件级候选归因（340 事件；13.8%）、D2 模板/网格/ROI 候选（5 困难视频 70% ceiling）；
- H12–24：候选 selector/verifier 诊断（IVer、颜色、形状、pred IoU、旧 selector），发现单帧选择瓶颈；
- H24–40：628 pool image-grid 数据引擎、GridVer 训练（149–175 events，top-1 26%、top-5 73%）、hard5 迁移评估（22%/30%）；
- H40–52：负结果固化、报告/定性/复现整理；
- H52–60：最终审计与交付。

---

## 10. 复现与资产

- 代码：`cim/core`（SAM2+RCMS+CIM+IVer）、`cim/experiments/v4`（第4轮诊断/消融）、`cim/experiments/v5/`（第5轮 `d1_*`、`d2_*`、`d3_*`、`make_image_grid.py`、`train_gridver.py`、`eval_gridver.py` 等；远程执行时同步到 `/tmp/v5`）；`trace_probe` 钩子默认关闭，原文件备份 `.orig_trace`。
- 关键权重/资产：官方 Large `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt`；零样本 L `sam2.1_hiera_large.pt`；IVer-D `cim/results/v2/iver_d/iver.pt`；官方 IVer v3 `cim/results/v3/iver_official/iver.pt`；TrustGate `cim/results/v2/gate_final/detector.json`；control zip `cim/results/v3/valid433_control.zip`（SHA `533bb42d…`，54.40）。
- 复现文档：`v2_repro.md`、`v4_repro.md`、`v5_repro.md`、`method_freeze.md`、`method_freeze_v2.md`、`method_freeze_v4.md`、`method_freeze_v5.md`、`round4_experiment_log.md`、`round5_experiment_log.md`、`decision_log_v5.md`。
- 防泄漏：628 pool 与 655 评测视频哈希不相交；verifier_train/val 按视频拆分；确认集只在冻结后评一次；valid 提交记录见 `submission_log_v2.md` 与 `cim/submissions/records/`。

---

## 11. 参考文献（主要）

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

---

## 附录 A：关键负结果清单

| 负结果 | 证据 |
|---|---|
| CIM 全量开启伤健康拥挤视频 | S1 dev −0.78；valid 53.58 vs 54.33 |
| 逐帧候选接受/默认 veto 不可靠 | dev60 与 CIM 持平或更差；36cc 默认/候选分 0.711/0.716 |
| TrustGate 仍低于强 baseline | valid 54.07 vs 54.35 |
| 单帧绝对阈值切换净负 | v3 valid 6 切换 −0.12 |
| 多尺度 + selector + W=3 仍负 | S2 dev 71.60（−0.49） |
| raw repair 有害 | A7 71.08（−1.01）；5s7/o5w9z7uf 大幅下降 |
| 候选选择单帧 cue 不足 | 图像 bank top-1 0–26%；IVer-D grid AUC 0.473 |
| GridVer 迁移不足 | val top-1 26%、hard5 top-1 22%；错误候选 p≥0.9 |
| valid 无正增量 | 最佳仍为 control 54.40 |

## 附录 B：第5轮关键文件

- `cim/results/v5/diag/event_ceiling_ms_340.json`：340 事件级候选天花板；
- `cim/results/v5/diag/d3_bank_hard.json`、`d3_bank_shape_0zp.json`：候选 bank 与形状特征；
- `cim/results/v5/trace_probe/0zp43ehc.npz`：视频预测器特征候选；
- `cim/results/v5/image_grid_m1/m2`、`image_grid_hard5`：628 pool / hard5 的 image-grid 候选；
- `cim/results/v5/gridver_v2.pt`：GridVer 预训练权重；
- `/tmp/v5/d1_*.py`、`d2_*.py`、`d3_*.py`、`make_image_grid.py`、`train_gridver.py`、`eval_gridver.py`：可复现脚本。
