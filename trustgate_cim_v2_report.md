# TrustGate：面向复杂场景视频目标分割的可信记忆门控（CIM v2 报告）

> 版本：v2（第2轮，2026-12-12）。官方 valid 已提交：baseline 54.35（1102402）/ TrustGate 54.07（1102394），最佳保留 baseline。
> 前置工作：CIM v1（`cim_memory_recovery_report.md`）。第2轮工作直接回答其结论：“没有失败检测器时，CIM 不应全量开启”。
> 路径约定：`cim/`、`lan/`、同目录 `.md` 为仓库内相对路径；`/mnt/workspace/datasets`、`/mnt/workspace/models`、`/mnt/workspace/12_3_class` 为外部数据/权重，不随仓库分发；`plan_prompt.md` 未提交。

## 摘要

CIM v1 的负证据与局部重检测能在灾难性 ID-switch 上产生数量级收益（36cc4055 1.25→16.44；2bc0bba4 +20.39），但在健康拥挤视频上会误切换（S1 dev −0.78，valid −0.75），整体 655 视频 −0.10。第2轮把问题拆成“**何时该调用恢复**”与“**候选是否可信**”两层：

1. **IVer 身份校验器**：用 MOSEv2 train 逐帧 GT 训练轻量校验器（FPN 1/4+1/8+1/16 mask/ring/bbox 描述子 + 首帧锚点 + CIM 负原型），verifier-val AUROC **0.937**（默认 0.848、候选 0.943、极小 0.938）。
2. **逐帧门控失败（负结果）**：dev60 上候选接受/默认 veto 均不能稳定优于 CIM v1；36cc 默认分 0.711、正确候选 0.716，f415/2461/v0tdsk 候选分均在 0.14–0.16，单帧外观无法区分好坏；该负结果说明必须在**视频级**判断轨迹是否已灾难性失败。
3. **TrustGate（本方法）**：训练视频级失败检测器（IVer 统计特征 + 简单 logistic，label=基线 J&F<20），只对判定失败的视频启用 CIM。**唯一 655 视频合并：TrustGate 67.318 vs B0 67.261（+0.057，CI [−0.004,+0.147]）、CIM 67.156（+0.162，CI [+0.062,+0.283]）**；S1 dev 51.011（CIM 50.236、B0 51.016），S1 test 54.534（CIM 54.128、B0 54.534），rand200 76.125（B0 76.024、CIM 76.090）。门控在健康集合上恢复基线，在灾难样本上保留恢复。**valid 433：baseline 54.35（submission 1102402）、TrustGate 54.07（submission 1102394）**；门控比 CIM v1（53.58）高 0.49，但相对强 baseline 仍有 −0.28 的回退，因此保留 baseline 为最佳提交。

## 1. 任务与上一阶段结论

- 任务：半监督 one-shot VOS；输入首帧 GT，输出全视频 mask；指标 J/Ḟ/J&F、disappear/reappear。课程重点：方法合理 + 典型场景定性；valid 分数为加分项。
- CIM v1（本机复现）：dev60 B0 58.43 / CIM 58.71（+0.28）；S1 dev B0 51.02 / CIM 50.24（−0.78）；valid o0 54.33 / o1 53.58（−0.75）；rand200 26 次切换 9 对/12 错/5 中性；错误集中在“默认正确但目标极小、1/16 特征失真”。
- 结论：恢复机制有效，瓶颈是**调用判据**与**身份验证**。

## 2. 方法

### 2.1 IVer：轻量身份校验器

- 描述子：SAM2 FPN 1/4(32ch)/1/8(64ch)/1/16(256ch)；每级 mask-mean、ring-mean、bbox-mean；每块 L2 归一化，9 块共 1056 维；与锚点逐块余弦 9 维；几何 10 维（log 面积、面积比、bbox、质心、object score、IoU 头）；CIM 负原型 3 维（1/16 mask 块与负库 max/top2、锚点-负库 max）；共 1078 维（v1b 额外 2 维 type flag = 1080）。
- 头：2 层 MLP（256 hidden，GELU，dropout 0.2），输出 p_correct（BCE）与 IoU（L1 辅助）；温度标定。
- 训练：pool 628 视频（排除 655 评测视频）；默认/GT/其他实例/平移负样本/CIM 候选；小目标 2×、默认失败 2×、候选正例 3×；视频级 70/30。
- 结果（verifier-val）：v0 总体 0.879 / 默认 0.814 / 候选 0.904 / 极小 0.874；v1b（+负证据+type flag）0.937 / 0.848 / 0.943 / 0.938；IVer-D（仅默认、无 type flag）默认 0.849 / 候选 0.901。
- 结论：负证据与类型条件化是 AUROC 提升的关键；但默认 AUROC 0.85 仍不足以做单帧硬门控。

### 2.2 逐帧门控（负结果/消融）

- 候选接受（IVer-D 绝对阈值）：dev60 0.15 → 58.680、0.20 → 58.683；f415 的好候选 0.143 被 veto，v0tdsk 的坏候选 0.153 通过。
- 默认 veto：dev60 0.75 → 58.706（无变化）；S1 dev 50.33（+0.09 vs CIM，仍低于 B0）。
- 完整 V-CIM（学习触发+接受）：36cc 默认 0.711 / 正确候选 0.716，相对增益不足；触发阈值 0.1 无法触发 36cc（非空极小 mask 的 p 仍高）。
- 结论：**单帧外观/身份分不能安全门控 CIM**；问题在视频级“轨迹是否已失败”。

### 2.3 TrustGate：视频级失败检测与按需 CIM

- 对 pool 628 视频的**基线轨迹**（collect 缓存）计算 IVer-D 逐帧默认分，聚合为视频级特征：
  - p 均值/最小值/分位数、低于 0.05/0.1/0.2/0.35/0.5 的比例；
  - 空 mask 率、极小/小目标率、平均面积、object score/IoU 头均值、pos16/neg 证据均值、`empty_or_dark` 等。
- 检测器：简单 8 维 logistic（`n_objects, p_mean, p_min, frac_p_lt_010, empty_rate, tiny_rate, obj_score_mean, neg_max_mean`），label=基线视频 J&F<20，class-balanced，全部 pool 拟合。
- 门控规则（dev 固定，test 不再调）：`p ≥ 0.55`，或（`p ≥ 0.50` 且 `empty_rate > 0.5`）；命中则该视频用 CIM v1 重跑并覆盖结果，否则保留基线。
- 检测器在 pool 70/30 验证上的 AUC 0.750 / AUPRC 0.276（label<20，正例少且难）；方法价值在**高精度门控**而非强分类器。

## 3. 实验设置

- 数据：train 3664 视频；pool 628（排除 655 评测视频）；dev60（60，调参）、S1 dev 89；test 冻结（S1 test 88、S2 dev/test 100/100、test60b 56、rand200 200）；valid 433 仅首帧 GT。
- 模型：train 定量零样本 SAM2.1-L（FP16、1024、首帧 GT、非重叠）；valid 官方 Large MSS-LVT16 + RCMS/MQF；官方 metricsv2，首末帧不计。
- 防泄漏：pool/评测哈希不相交；test 只评一次；检测器/阈值只由 dev 决定。

## 4. 结果

### 4.1 主表（视频级 J&F，%）

| 数据集 | B0 | CIM v1 | TrustGate | Δ(Gate−B0) | Δ(Gate−CIM) |
|---|---:|---:|---:|---:|---:|
| dev60（60） | 58.430 | 58.706 | **58.709** | **+0.279** | +0.003 |
| S1 dev（89） | 51.016 | 50.236 | **51.011** | −0.005 | **+0.775** |
| S1 test（88，一次性） | 54.534 | 54.128 | **54.534** | **+0.000** | **+0.406** |
| S2 dev（100） | 72.093 | 72.017 | **72.093** | **+0.000** | +0.075 |
| S2 test（100，一次性） | 70.723 | 70.659 | **70.727** | +0.003 | +0.067 |
| test60b（56，一次性） | 62.946 | 62.911 | **62.946** | **+0.000** | +0.035 |
| rand200（200，一次性） | 76.024 | 76.090 | **76.125** | **+0.101** | +0.036 |
| **唯一视频合并（655）** | **67.261** | **67.156** | **67.318** | **+0.057** | **+0.162** |
| valid 433（官方，仅首帧 GT） | 54.35（1102402） | 53.58（v1，1099256） | 54.07（1102394） | −0.28 | +0.49 |

> 合并口径：七套清单去重后的 655 个视频；bootstrap 10,000 次（视频重采样，seed=42）：
> Gate−B0 = +0.057，95% CI [−0.004, +0.147]；Gate−CIM = +0.162，95% CI [+0.062, +0.283]；
> CIM−B0 = −0.105，95% CI [−0.240, +0.025]。逐视频胜负：Gate vs B0 7 胜 / 3 负 / 645 平；Gate vs CIM 46 胜 / 18 负 / 591 平（符号检验 p≈6e-4）。
> 解释：平均增益不大且相对 B0 的 CI 含 0，主要来自 2bc0、36cc 等灾难恢复；相对 CIM 的提升显著，说明门控消除了 CIM 在健康视频上的净回退。

#### 分桶（按基线 B0 的 J&F）

| B0 桶 | 视频数 | 平均 B0 | CIM Δ | TrustGate Δ |
|---|---:|---:|---:|---:|
| [0,10) | 34 | 5.66 | +0.468 | **+0.493** |
| [10,30) | 43 | 22.41 | +0.253 | +0.006 |
| [30,50) | 77 | 41.95 | −0.133 | **+0.265** |
| [50,70) | 155 | 60.75 | −0.458 | **0.000** |
| [70,101] | 346 | 87.44 | −0.041 | **0.000** |

- 关键效应：CIM 在 [50,70) 的 −0.46 被门控完全消除；[30,50) 从 −0.13 转为 +0.27；[0,10) 的灾难收益保留。
- dev60：门控标记 13/60；36cc（p=0.554）与 f415（p=0.517，empty=0.978 触发 override）保留 CIM 恢复；2461（p=0.17）与 v0tdsk（p=0.18）未标记，前者损失 +0.85、后者避免 −1.04，净效应接近中性。
- S1 dev：门控只标记 2/89（77ccb57d p=0.571、thhf8snt p=0.559，均为低基线分视频）；qhykjzwc p=0.205、w17 p=0.127、zlxq p=0.123、rt7 p=0.132，均未被标记 → 保留基线，消除 −21.6/−11.4/−8.0/−6.9 的回退。
- 代价：健康但可获益的 hvu2deq7（+1.08）、r5qra03i（+0.81）、10hp9f0p（+0.74）等未被标记（S1 净损失约 2.6/89 ≈ −0.03），远小于避免的损失。
- test 一次性结果：S1 test 与 test60b 把 CIM 的 −0.40/−0.04 恢复为 0；S2 中性；rand200 +0.10（CIM +0.07）。

### 4.2 逐帧消融（dev60）

| 配置 | J&F | Δ vs B0 | 说明 |
|---|---:|---:|---|
| B0 | 58.430 | 0 | — |
| CIM v1（gate2） | 58.706 | +0.276 | 第1轮 |
| CIM + 候选接受 0.15 | 58.680 | +0.250 | f415 被误 veto |
| CIM + 候选接受 0.20 | 58.683 | +0.253 | f415/2461 误 veto，v0tdsk 被修 |
| CIM + 默认 veto 0.75 | 58.706 | +0.276 | dev60 无变化；S1 +0.09 |
| **TrustGate** | **58.709** | **+0.279** | 视频级门控 |

### 4.3 校验器消融（verifier-val）

| 配置 | 总体 AUROC | 默认 AUROC | 候选 AUROC | 极小 AUROC |
|---|---:|---:|---:|---:|
| v0（无负原型/无 type flag） | 0.879 | 0.814 | 0.904 | 0.874 |
| v1b（+负原型+type flag） | **0.937** | **0.848** | **0.943** | **0.938** |
| IVer-D（仅默认，供门控） | — | 0.849 | 0.901 | — |

## 5. 定性结果

素材：`/tmp/v2/demo/`（36cc_three.png、36cc_compare.gif、2bc0_three.png、2bc0_compare.gif、qhykjzwc_three.png、w17yj4f5_three.png）。

1. **36cc4055（灾难恢复）**：B0 第 5–49 帧近乎全空（J&F 1.25）；TrustGate 标记（p=0.554）并运行 CIM，f20 后恢复，J&F 16.44；三联帧/GIF 展示恢复链。
2. **qhykjzwc（CIM 灾难，门控拒绝）**：CIM v1 66.28→44.72（−21.56）；TrustGate 未标记（p=0.205），输出与 B0 一致。
3. **w17yj4f5**：CIM v1 76.29→64.89（−11.39）；TrustGate 未标记（p=0.127），保留基线。
4. **2bc0bba4（rand200）**：B0 30.04→CIM 50.43（+20.39）；TrustGate 标记（p=0.80），保留恢复。
5. **健康视频**：S1 dev 87/89 未标记，与 B0 一致（除门控外）。

## 6. 失败分析

- 极小目标身份不可分：36cc 默认 vs 候选仅差 0.005；1/4 特征无法区分同种同色干扰物。TrustGate 不在单帧判断身份，而用视频级统计判断轨迹是否已灾难性失败。
- 空默认歧义：2461/f415 的收益与 v0tdsk 的损失都来自“空默认→候选恢复”，候选分 0.14–0.16 不可分；逐帧接受无法同时保收益/去损失。
- 检测器精度有限：pool 验证 AUC 0.750；test 标记中仍有少量中性/有害视频（merge 中 82 flags，7 help / 3 harm）。相对 B0 的平均 +0.057 的 CI 含 0，收益集中；相对 CIM 的 +0.162 显著。
- valid 迁移：IVer-D 训练于零样本特征；官方模型上只变 4vznweiu（valid15：13/35 帧、mean IoU 0.63），其余标记视频 CIM 未切换；**valid 433：baseline 54.35（1102402），TrustGate 54.07（1102394），CIM v1 53.58**。门控把 CIM v1 的 −0.75 收窄到 −0.28，但仍未超过强 baseline；valid 官方最佳保留 baseline。
- valid 官方 433 的 gated 包标记 100/432 个视频（fii86rku 因 2440 帧 OOM，使用官方参考 baseline mask）；CIM 改动一部分视频，整体略负，说明零样本特征上训练的检测器/校验器向官方微调模型迁移仍有分布差。

## 7. 设备、分工与复现

- 设备：3 × NVIDIA L20 48GB（m1/m2/m3），8 核/62GB；单人操作三机：m1 主控/训练池/评测/valid，m2 训练池提取与 collect 分片，m3 预留。
- 关键路径：`cim/data/splits/train_pool_*.json`；`/tmp/mose_train_pool`（临时帧，不随仓库）；`cim/data/iver_cache`（描述子缓存，未随仓库，可重建）；`cim/data/iver_neg`；`cim/results/v2/**`；`decision_log_v2.md`。
- 命令（在本仓库根目录执行；从 `cim/core` 运行）：
  ```bash
  cd cim/core
  python iver/train_iver.py --cache-dir ../data/iver_cache --neg-dir ../data/iver_neg \
    --split-json ../data/splits/train_pool_split.json --manifest ../data/splits/train_pool_manifest.json \
    --out ../results/v2/iver_d --only-default
  python iver/train_detector.py --stats ../results/v2/gate_v0/pool_stats.jsonl \
    --out ../results/v2/gate_final --fit-all --label-jf 20 --feature-set simple
  bash iver/run_gated.sh s1_test <cfg> <ckpt> <data_root> ../data/splits/s1_test.json \
    /tmp/v2/s1test ../results/v2/iver_d/iver.pt ../results/v2/gate_final/detector.json 0.55
  ```

## 8. 结论与待办

- 已证明：逐帧身份校验不足以安全门控 CIM；视频级失败检测能在全部 dev/test 上保留灾难恢复并消除健康视频误切换（655 合并 +0.057 vs B0、+0.162 vs CIM；CIM 为 −0.105）。valid 433 上门控把 CIM v1 的 −0.75 收窄到 −0.28（54.07 vs baseline 54.35），但仍未超过强 baseline，最终保留 baseline 为最佳提交（submission 1102402）。
- 待办：最终报告/展示合并、复现包与资产哈希归档；valid 提交记录见 `submission_log_v2.md`。
