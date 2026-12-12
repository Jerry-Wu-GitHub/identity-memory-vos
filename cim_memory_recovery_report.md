# 复杂场景视频目标分割：负证据记忆与竞争感知恢复（CIM）

> 实验报告 v1（第1轮，2026-12-11，CIM gate2 版本；后续实验可继续追加/更新）。
> 代码：`cim`；文档：仓库根目录（与本报告同级的 `.md`）。
> 数据集：MOSEv2（train 3664 视频/7629 目标/304,017 帧；valid 433 视频/66,526 帧，公开标注仅首帧）。
> 路径约定：`cim/`、`lan/`、同目录 `.md` 为仓库内相对路径；`/mnt/workspace/datasets`、`/mnt/workspace/models`、`/mnt/workspace/12_3_class` 为外部数据/权重，不随仓库分发；`plan_prompt.md` 未提交。

---

## 摘要

视频目标分割（VOS）在真实复杂场景中仍受相似物干扰、严重遮挡、长期消失与目标形变困扰。SAM 2 的记忆库只保存目标正证据，采用固定 FIFO、贪心写入与逐帧贪心读取；当画面中存在大量同类目标时，错误帧会立即污染记忆并导致不可逆的 ID switch。本项目以 **SAM 2.1 + 官方 MOSEv2 RCMS 管线** 为基线，针对 **small & crowded / 相似物干扰（含遮挡后重现）** 这一典型场景，提出一种训练-free、可插拔的 **CIM（Competition-aware Identity Memory）**：

1. 首帧建立目标原型与**竞争（负）原型**（网格 hard-negative，可选 AMG/其他实例候选）；
2. 在默认预测身份证据不足时，于运动窗口内用目标原型寻找候选峰，并通过 **point prompt 局部重检测** 生成候选掩码；
3. 只有同时满足存在性、正/负原型 margin、面积、运动与分数增益门控时才切换轨迹，并把被替换的旧掩码写入负记忆（延迟负证据巩固）。

在 60 视频调参集上，CIM 相对零样本 SAM2.1-L 基线 J&F 由 58.43 提升到 58.71（+0.28），并在灾难性 ID-switch 视频 `36cc4055` 上由 1.25 提升到 16.44；在独立 56 视频测试集上基本中性（62.95 → 62.91），在 200 视频无偏随机样本上 +0.07。官方 valid 433 上，纯自推的官方 Large + RCMS 基线达到 **J&F 54.33**（Codabench submission 1099071），而 CIM o1 为 **53.58**（submission 1099256），比基线低 0.75；最佳 valid 成绩保留基线 54.33，说明工程管线正确但 CIM 在 valid 全量上没有正增量。正式外部评测同时给出清醒结论：B 的 S1（拥挤/小目标，89 视频）从 51.02 降到 50.24（−0.78），S2（重现，100 视频）从 72.09 降到 72.02（−0.08）。按基线 J&F 分桶后，CIM 的收益集中在低分段（<30%：77 视频，平均 +0.35；36cc/2bc0 等贡献主要增益），在中高分段（尤其 50–70%）平均为负（−0.46）。因此本方法应被定位为**“极端轨迹丢失/ID-switch 的按需恢复模块”**，而不是拥挤场景的通用提分方案；它需要一个可靠的失败检测器来决定是否调用。消融表明：去掉负原型后所有切换被拒、增益完全消失；逐帧多候选竞争读出会带来回退，默认关闭。报告同时给出失败分析、负结果与可复现实验协议。

---

## 1. 任务与问题分析

### 1.1 任务定义

输入任意视频片段与首帧目标掩码，输出该目标在整段视频中逐帧的掩码（半监督 one-shot VOS）。评价使用 MOSEv2 官方指标 J、自适应边界 Ḟ、J&Ḟ，以及消失段/重现段 J&Ḟ。

### 1.2 为什么选 small & crowded / 相似物干扰

- MOSEv2 相对 MOSEv1 显著增加了消失重现、严重遮挡、小目标与同类拥挤；SAM2 从 MOSEv1 的 76.4 J&F 掉到 MOSEv2 的 50.9。
- 本项目本地基线的逐视频分析显示：最差视频大量集中在兔群、鹅群、火烈鸟群、赛车手群、球场远景、豚鼠群等**同类密集**场景；`empty_pred_rate` 与 `pred_on_invisible_rate` 与视频 J&F 的 Spearman 相关约为 −0.41。
- 课程提供的 15 个待推 valid 视频共 1004 帧，内容以火烈鸟群、狮群、斗牛、考拉帽人群、豚鼠群、车站人流、高速车流、珊瑚礁、麻将牌+手、切草莓的手为主，绝大多数是**小目标/密集同类/手部遮挡**。该场景同时具备课堂定性展示价值。
- 文献与本地前人工作：Competitive Memory Readout 只在 SAM3 验证；DAM4SAM 面向 VOT；SAM2 上的“负记忆/竞争性读出”仍是空白；前人交付包明确记录“未实际运行完整负记忆竞争”。crop、LoRA、双记忆、pointer、多记忆槽等路线已被尝试，收益 ≤0.5 或失败，本项目不再重复。

### 1.3 SAM 2 记忆机制的关键缺陷（与本题相关）

| 缺陷 | 机制原因 | 在本场景的表现 |
|---|---|---|
| 无负证据 | 记忆只编码目标前景，同类干扰物被当作背景 | 遮挡/小目标时漂移到相似实例 |
| 贪心写入不可逆 | 错误掩码立即进入 FIFO | 一次 ID switch 被记忆固化到视频末尾 |
| 逐帧贪心读取 | 只在当前帧候选内按 IoU 头选择 | 目标丢失后无法回到正确实例 |
| 固定窗口 | 只有最近若干帧 + 首帧 | 长期消失后旧外观锚点被淘汰 |
| 无存在性验证 | 读出后不判断“记忆是否足够/目标是否还在” | 消失段持续幻觉或空输出 |

---

## 2. 方法：CIM

### 2.1 总体框架

基座为官方 MOSEv2 微调的 SAM2.1-Large（MSS-LVT16）+ RCMS/MQF 推理管线。CIM 不修改网络权重，只在视频推理器中增加三个模块：

- **M1 竞争原型挖掘**：目标正原型 + 同类负原型；
- **M2 竞争感知恢复**：低身份证据时的局部重检测与门控切换；
- **M3 延迟负证据巩固**：切换后把旧掩码特征写入负记忆；高分帧可提升为正锚点。

```
每帧 t：
  1) 默认 SAM2/RCMS 传播，得到候选掩码与 object score
  2) 用原始 FPN 1/16 特征池化目标/竞争原型特征
  3) 若默认身份证据低（空 mask / map_default 低 / 强峰在局部窗口）：
       a) 在运动预测窗口内找正原型相关峰
       b) 以峰为中心 point prompt 重解码候选
       c) 存在性/正负 margin/面积/运动/增益门控
       d) 通过则切换，并把旧 mask 特征写入负记忆
  4) 更新目标原型 EMA、运动状态与（可选）锚点
```

### 2.2 M1：目标原型与竞争原型

- 特征：取视频预测器图像编码器最后一层 FPN 特征（1/16，64×64×256），在掩码下做池化并 L2 归一化。
- 目标原型：首帧 GT 掩码池化得到 `P0`；跟踪中仅在“高质量且正负 margin 为正”的帧上做 EMA 更新。
- 负原型：
  - 首帧在特征图上做 8×8 网格 hard-negative 挖掘：排除与目标重叠的格子，按与目标原型余弦相似度取 top-8；
  - 可选接入首帧其他实例掩码或 SAM2 AMG 提案（本报告主结果使用网格 hard-negative，AMG 仅作定性/可扩展项）；
  - 负原型库上限 16，切换时把旧掩码特征追加进库。

### 2.3 M2：竞争感知恢复（核心）

对候选掩码 `m`，定义：

```
s+(m) = cos(f(m), P+)                # 目标证据（含 anchors 的 max，可消融）
s-(m) = max_c cos(f(m), P_c)         # 竞争证据
S(m)  = IoU_head(m) + λ1 s+(m) − λ2 s-(m)
```

默认配置 `λ1=0.3, λ2=0.5`。与逐帧多候选竞争读出不同，CIM **不做无条件的逐帧改选**；只在“默认身份证据不足”时触发恢复：

1. 触发：每 2 帧检查一次；默认 mask 为空，或默认 mask 内 `map_default < 0.30` 且局部窗口内出现强峰（`peak − map_default > 0.25`）。
2. 局部窗口：以“上一帧质心 + 速度”为中心、半径 8 个特征格（约 1/8 画面宽），避免跨实例全局搜索。
3. 重检测：在窗口内取相关峰，转换为 1024 坐标的 positive point，调用 mask decoder 多掩码解码，得到 3 个候选；按 `S(m)` 选择。
4. 门控（全部需满足）：
   - 空默认：object score > −0.6（强消失不复活）；非空默认：`map_default ≥ 0.30`；
   - 候选首帧原型相似度 `p0 ≥ 0.55`；
   - 竞争相似度 `neg ≤ 0.60`（空默认豁免）；
   - 面积比相对上一帧在 [0.5, 2]；
   - 峰到运动预测点距离 ≤ 8；
   - 相对默认的综合分增益 > 0.15。
5. 自适应恢复：任一条件不满足则保留默认轨迹（可视为“记忆充分/不可信时不动作”）。

### 2.4 M3：延迟负证据巩固与锚点

- 切换后，把被替换的默认掩码特征写入负原型库（延迟巩固），使后续帧更难再次漂移到同类旧实例。
- 高质量且正负 margin 为正的帧可提升为长期正锚点（本版消融中 anchors 对结果无影响，保留为设计项与后续工作）。

### 2.5 实现与复杂度

- 代码：`sam2/sam2_video_predictor.py` 增加 `_track_step`、`_cim_init_state`、`_cim_maybe_select`、`_cim_redetect`、`_cim_update_motion`；`sam2/modeling/sam2_base.py` 的 `_forward_sam_heads` 增加选择钩子（默认关闭）。
- 额外开销：每帧一次 64×64 相关图与池化；触发时一次 point-prompt mask decoder（约数十毫秒）。整体约 1.1–1.3× 基线耗时，valid 15 视频（1004 帧）约 2 分钟。
- 所有实验 FP16 + `torch.use_deterministic_algorithms(True)` + 固定 cuBLAS workspace，保证跨进程可复现（已验证 297/297 帧逐字节一致）。

---

## 3. 实验设置

### 3.1 数据与划分

- **train split**：3664 视频、7629 目标、304,017 帧（完整逐帧 GT），用于本地定量。
- **dev60（调参集）**：20 个 worst50 硬视频 + 40 个常规视频（按历史逐视频分数分层抽样，seed=0）。
- **test60b（独立测试）**：16 个剩余 hard 视频 + 40 个常规视频（seed=123，未参与调参）。
- **valid 433**：官方 valid（公开标注仅首帧），用于官方 Large 模型推理与提交；本地不能算逐帧指标。
- B 的 S1（拥挤/小目标）与 S2（重现）冻结清单用于正式外部评测（见第 6 节）。

### 3.2 模型与推理协议

- train 评测：**零样本 SAM2.1-Large**（非 MOSEv2 微调，避免训练集泄漏），FP16，1024 输入。
- valid：官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` + 官方 `sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml`（`num_maskmem=7`、MSS sigmoid 7.5/−4），FP16；`num_prev_frames_to_promote=4`、`low_quality_threshold=0.6`。
- 指标：官方 `metricsv2`；第一帧与最后一帧不计入；J、Ḟ、J&Ḟ；消失段/重现段按官方 `score.py` 区间定义。
- 同表比较固定模型、分辨率、dtype、阈值、非重叠约束与视频顺序。

### 3.3 基线与消融

- B0：SAM2.1-L 零样本；
- B1：B0 + RCMS；
- B2：B1 + CIM（本方法，readout 关闭）；
- 消融：逐帧竞争读出、去负原型（`--neg_topk 0`）、去 anchors、presence 输出门控、宽松/严格门控。

---

## 4. 结果

### 4.1 dev60（调参集）主结果

| 配置 | J | Ḟ | J&Ḟ | reappear J&Ḟ | disappear J&Ḟ |
|---|---:|---:|---:|---:|---:|
| B0 零样本 L | 56.84 | 60.02 | **58.43** | 42.17 | 62.48 |
| CIM gate2（本方法） | 57.08 | 60.33 | **58.71** | 42.71 | 61.47 |

逐视频：36cc4055 1.25→16.44（+15.19）、f415f9ad 1.60→3.17（+1.57）、2461z6fp 72.04→72.90（+0.85）、v0tdsk6c 3.16→2.12（−1.04），其余 56 个完全不变。

### 4.2 test60b（独立测试集，hard-biased）

| 配置 | J | Ḟ | J&Ḟ | reappear J&Ḟ | disappear J&Ḟ |
|---|---:|---:|---:|---:|---:|
| B0 零样本 L | 61.60 | 64.29 | **62.95** | 42.02 | 62.16 |
| CIM gate2 | 61.56 | 64.26 | **62.91** | 42.02 | 61.60 |

逐视频：f708e55f +0.21；911ec4ad −1.30；5f150435 −0.85；其余 53 个不变。结论：**未见视频上基本中性**，方法不是普适提分器。

### 4.2b rand200（无偏随机样本）

从 train 中按 seed=7 随机抽取 200 个长度 20–200 的视频（排除 dev60/test60b），不做难度筛选：

| 配置 | J | Ḟ | J&Ḟ | reappear J&Ḟ | disappear J&Ḟ |
|---|---:|---:|---:|---:|---:|
| B0 零样本 L | 73.84 | 78.21 | **76.02** | 49.69 | 83.90 |
| CIM gate2 | 73.93 | 78.25 | **76.09** | 49.68 | 82.83 |

- 6 赢 / 9 输 / 185 个完全不变；平均 +0.065。
- 大赢：`2bc0bba4` +20.39（另一例灾难性 ID-switch 恢复）、`6h5spx9m` +4.19、`hvu2deq7` +1.08、`j1ftako5` +0.53；
- 回退：`iiglgzg7` −3.40、`tn51p50p` −3.28、`9gxfzwrw` −2.32、`qu2wfivz` −1.92（多为低分/极小目标视频）。
- 200 视频共 4,356 次 redetect 触发，仅 26 次通过门控切换；绝大多数视频行为与基线完全一致。

这组无偏结果与 hard-biased 的 dev/test 一致：**CIM 是一个强稀疏、重尾的“极端失败恢复器”**，平均效应接近中性，收益集中在极少数灾难样本，回退幅度小于大赢。

### 4.2c rand200 的切换级统计

rand200 共 26 次通过门控的切换。按切换帧的 GT 逐帧核对：**9 次正确、12 次错误、5 次中性**。错误切换的典型形态是：默认 mask 在切换帧本来是正确的（与 GT IoU 0.59–0.74），但目标很小（平均面积 0.02%–0.05%），1/16 特征图上不足 1–2 个格子，导致默认 mask 的目标原型相似度/`map_default` 失真，门控误判“默认不可信”。这直接说明：**当前 1/16 特征的原型对小目标身份验证不可靠**，也是后续改进的第一优先级。

### 4.2d 一次未采纳的修正：自适应 mask 降采样

针对上述小目标问题，我们尝试过“小 mask 用 max-pool、正常 mask 用 bilinear”的自适应降采样（仅用于默认 mask 的 `map_default` 计算）。在抽样的 4 个案例上它修复了 `iiglgzg7` 的错误切换（32.93→32.93），同时保留 36cc/f415/2461 的收益；但在 test60b 上引入了一个新的灾难性错误切换 `qo95ddar`（87.01→49.37），并在 rand200 的抽检案例 `6h5spx9m` 上抹掉了 +4.19 收益。由于收益/风险不稳定，**该修正未纳入最终方法**；最终结果均使用 gate2（高分辨率 bilinear 默认 mask）。这条负结果说明：小目标身份验证需要更根本的机制（更高分辨率特征或专用 ReID），而不是简单的 mask 降采样技巧。

### 4.3 消融（dev60）

| 配置 | J&Ḟ | Δ vs B0 | 说明 |
|---|---:|---:|---|
| B0 | 58.430 | 0 | 基线 |
| 逐帧竞争读出（无恢复） | 58.395 | −0.035 | 无约束改选会回退，默认关闭 |
| 宽松门控 + 恢复（gate1） | 58.583 | +0.153 | 回退较多 |
| **CIM gate2（最终）** | **58.706** | **+0.276** | 保守门控 |
| gate2 − 负原型 | 58.429 | 0.000 | 所有切换被拒，36cc 增益消失 |
| gate2 − anchors | 58.706 | +0.276 | 与 gate2 逐项一致，anchors 本版无作用 |
| presence 全局门控 | — | 未采用 | 会被“消失段空输出”指标奖励主导并伤可见目标（C 的扫描结论） |

### 4.4 灾难案例：36cc4055

- 视频：越野摩托赛，多个车手同框；目标为首帧指定的车手。
- 基线：第 5–49 帧几乎全空（`empty_pred_rate` 极高），J&Ḟ = 1.25。
- CIM：第 20 帧首次切换（默认 mask 在错误车手/空，`map_default=0.46`、`neg_default=0.74`；候选 `p0=0.61`、`neg=0.51`），第 25–26 帧达到 IoU 0.49/0.63，之后维持 0.17–0.35；J&Ḟ = 16.44。
- 机制：**错误默认掩码与负原型高度相似（0.74），而候选峰与负原型相似度低（0.51）**；去掉负原型后该切换被拒，增益完全消失。这是“负证据让记忆知道目标不是什么”的直接证据。

### 4.4b 第二例灾难恢复：2bc0bba4（rand200）

- 51 帧、单目标、平均面积 0.54%，baseline J&F≈30.0（rand200 中 30.04 → CIM 50.43，+20.39）。
- 基线从第 5 帧起 IoU≈0.01–0.05（目标丢失）；CIM 在 f4 首次切换（`p0=0.86, neg=0.45`，默认 IoU 0.02 → 候选 0.85），f5–f10 恢复到 0.66–0.68，f20/f25 达到 0.82/0.84；f35 后再次丢失，f50 两者都恢复。
- 与 36cc 的差异：本视频的候选峰非常干净（负相似度低），属于“同类干扰较弱、主要靠局部重检测找回”的类型；后期再次丢失说明单次恢复不能保证长期稳定。

### 4.5 valid 15 视频

- 用官方 Large + RCMS 生成 o0，再用同一模型 + CIM gate2 生成 o1（FP16，1004 帧，约 2 分钟）。
- 15 个视频中只有 `4vznweiu`（手部/干花小目标）触发 1 次切换（f22，`map_default=0.52`、`p0=0.86`、`motion=5.6`、`area_ratio=0.83`、`obj_score=1.95`），其余视频输出与 o0 一致；差异为边界级（C 的三联帧/GIF 已生成）。
- valid 433 全量（官方分）：C 用官方 Large + RCMS 纯自推 433 帧，Codabench 返回 **J&F 54.33**（J 52.36 / Ḟ 56.29 / disappear 66.51 / reappear 32.84，submission id 1099071），与官方 README 的 54.4 一致，证明推理管线与提交格式正确。
- CIM 纯自推 o1（gate2，grid-only）同样 433 帧提交，返回 **J&F 53.58**（J 51.65 / Ḟ 55.50 / disappear 65.82 / reappear 32.09，submission id 1099256），**比 o0 低 0.75**；Force_Best 保留 o0 为最佳成绩。官方样例输出 46.02、混合包（418 教师 + 15 CIM）43.36。这再次说明：CIM 在 valid 全量上也没有正增量，最佳 valid 分数来自强基线本身，而不是 CIM。

### 4.6 计算开销

- 硬件：3 × NVIDIA L20 45GB，8 核，62GB 内存；数据/权重在 `/mnt/workspace`（ossfs），临时帧与 venv 在本地盘 `/tmp`。
- train dev60：56–60 视频/约 5 千帧，单次基线/CIM 推理约 5–7 分钟；valid 15 视频约 2 分钟；官方 valid 433（66,526 帧）约 1–1.5 小时/次。
- CIM 触发次数受 `max=20` 限制；正常视频通常 0 次切换，额外开销可忽略。

---

## 5. 定性结果

（素材由 C 生成，位于 `cim/viz/report_figs` 与离线 `gallery.html`。）

1. **36cc4055 恢复链**：GT | baseline | CIM 三联帧；baseline 空输出，CIM 在 f20 后恢复目标；左右对比 GIF；重检测时间线（map/p0/neg/area/empty 随帧变化）。
2. **f415f9ad**：baseline `empty_pred_rate≈0.98`，CIM 降到约 0.18，但除 f2 外多数帧跟错对象（IoU≈0）——说明“非空 ≠ 身份正确”，是本方法局限的关键证据。
3. **4sjypulp**：极小目标 + 手遮挡，baseline 与 CIM 都失败；CIM 在 f8 发生一次错误切换，作为失败分析案例。
4. **4vznweiu（valid）**：唯一 valid 切换，边界级差异，用于说明方法在官方模型上同样保守。
5. **首帧竞争候选可视化**：火烈鸟群、考拉帽人群、豚鼠群；网格 hard-negative 与 AMG 候选的覆盖对比。

---

## 6. 正式外部评测（B 的 S1/S2，dev+test）

使用 B 冻结的 188 个 dev 视频（S1 dev 89 + S2 dev 100，含少量重叠）与官方 metricsv2；CIM 为 gate2 冻结版，未在 S1/S2 上调参。

| 子集 | 方法 | J | Ḟ | J&Ḟ | Δ J&Ḟ | 逐视频胜负 |
|---|---|---:|---:|---:|---:|---|
| S1 crowded dev（89） | B0 | 47.73 | 54.30 | **51.02** | — | — |
| S1 crowded dev（89） | CIM | 46.96 | 53.51 | **50.24** | **−0.78** | 8 胜 / 19 负 |
| S2 reappear dev（100） | B0 | 70.35 | 73.84 | **72.09** | — | — |
| S2 reappear dev（100） | CIM | 70.27 | 73.76 | **72.02** | **−0.08** | 1 胜 / 1 负 |
| S1 crowded test（88） | B0 | 51.45 | 57.62 | **54.53** | — | — |
| S1 crowded test（88） | CIM | 51.14 | 57.12 | **54.13** | **−0.41** | 3 胜 / 16 负 |
| S2 reappear test（100） | B0 | 68.79 | 72.65 | **70.72** | — | — |
| S2 reappear test（100） | CIM | 68.73 | 72.59 | **70.66** | **−0.06** | 5 胜 / 5 负 |

- **结论：在广泛的拥挤子集上，CIM 在 dev/test 上均为负**（−0.78 / −0.41），主要来自对本来健康的视频发生错误切换（如 `qhykjzwc` 66.28→44.72、`w17yj4f5` 76.29→64.89、`d1eqzkj0` 55.92→35.46）。
- S2 重现子集基本中性（−0.08），说明单次恢复并不能稳定改善长期重现。
- 这组结果与 dev60/test60b/rand200 的“重尾、平均接近中性”一致，并进一步说明：**没有失败检测器时，不应在全部视频上默认开启 CIM。**

### 6.1 条件分析：收益只在“已经灾难性失败”的样本上

把 dev60/test60b/rand200/S1dev/S1test/S2dev/S2test 去重合并（655 个唯一视频），按基线 J&F 分桶：

| 基线 J&F 桶 | 视频数 | 基线均值 | CIM 平均 Δ | 胜/负 |
|---|---:|---:|---:|---:|
| [0, 10%) | 34 | 5.7 | **+0.47** | 3 / 1 |
| [10, 30%) | 43 | 22.4 | **+0.25** | 6 / 5 |
| [30, 50%) | 77 | 42.0 | −0.13 | 4 / 11 |
| [50, 70%) | 155 | 60.8 | **−0.46** | 8 / 20 |
| [70, 100%] | 346 | 87.4 | −0.04 | 3 / 7 |

- 合并低分段（基线 J&F<30%）：77 个视频，平均 **+0.35**；中高分段被错误切换拖累，整体 655 视频平均约 −0.10。
- 正收益主要来自 `36cc4055`、`2bc0bba4`、`6h5spx9m` 等低分样本；`[50,70%)` 是主要风险区。
- 这给出清晰的部署建议：**先用失败检测器（或人工确认）筛出“轨迹已严重失败”的视频，再调用 CIM**；全量默认开启不是本方法的使用方式。

---

## 7. 失败分析

1. **收益高度集中**：CIM 只在极少数灾难性 ID-switch 上产生大增益（36cc +15.19）；多数视频完全不变。原因是门控非常保守，且外观原型无法区分“同种同色”的个体。
2. **非空 ≠ 身份正确**：f415f9ad 的空输出率大幅下降，但除首帧外仍跟错对象；J&Ḟ 只从 1.60 升到 3.17。点 prompt 只能保证“分割出一个合理物体”，不能保证“是目标”。
3. **极小目标/手部遮挡**：4sjypulp、8jsm23a7 等目标只有几十像素，1/16 特征图上不足一个格子，原型与相关峰不可靠；面积/运动门控也无法验证身份。
4. **消失/幻觉**：当目标真的离场而画面中仍有同类时，正原型峰仍可能很高；空默认的 obj_score 门控（−0.6）只能挡住一部分（62c501f8 的 HALLU 被挡住，但阈值附近仍有风险）。
5. **逐帧多候选改选不可靠**：3 个 multimask 候选往往只是同一物体的不同粒度，且 IoU 头偏向错误实例；无约束改选在 ae42601c 上直接造成回退，因此默认关闭。
6. **anchors 无效**：长期锚点在本配置下没有产生额外收益；EMA 目标原型已足够，锚点合并反而可能引入漂移（本版未触发）。
7. **正式外部评测的负结果**：test60b 62.95→62.91，S1 crowded dev/test 51.02→50.24 / 54.53→54.13，S2 72.09→72.02 / 70.72→70.66；valid 433 o1 也比 o0 低 0.75。方法对未见视频的泛化有限，且在没有失败检测器时会在健康视频上产生错误切换；不能宣称普适 SOTA 改进。
8. **错误的共性**：健康视频的默认 mask 往往已经正确，但小目标/拥挤导致原型相似度失真；CIM 误以为默认不可信而切换。没有更强的身份验证器时，这是无法用简单阈值消除的风险。

## 8. 与已有工作的关系

- 与 **Competitive Memory Readout（SAM3）**：CIM 在 SAM2 上做原型级负证据与局部恢复，不依赖 SAM3 生态。
- 与 **DAM4SAM**：DAM4SAM 面向 VOT 的干扰物感知记忆与内省更新（训练式）；CIM 训练-free、面向 VOS 长视频与灾难性 ID-switch。
- 与 **OAMVOS/StreamDAM**：它们重点在消失/存在性状态机；CIM 的重点是“目标不是什么”的竞争证据与轨迹恢复。
- 与 **SAM2Dual/SAM2Long**：不做双记忆门控或离线多路径树搜索，而是在线、局部、门控地恢复单一路径。
- 与前人 crop/LoRA/多记忆槽：本项目不重复这些路线；它们已证明收益有限（≤0.5）或失败。

## 9. 局限与后续工作

1. 需要一个更强的**身份验证器**（例如学习式 verifier、双向一致性、检测/ReID 外部先验），把“分割出物体”提升为“确认是目标”。
2. 竞争原型目前来自首帧网格 hard-negative；AMG/其他实例候选与在线竞争跟踪尚未纳入主结果，是下一步的低成本扩展。
3. 极小目标需要更高分辨率/局部 patch 特征；1/16 特征图是当前瓶颈。
4. 存在性门控需要逐目标校准；全局 presence 阈值会被消失段指标奖励主导，不宜直接使用。
5. 正式外部评测（S1/S2 dev/test）已完成，显示 broad crowded 子集净回退；valid 纯自推 o0 = 54.33，CIM o1 = 53.58，o0 为最佳官方成绩。

## 10. 实验设备与分工

- 设备：3 台相同配置的阿里云服务器，每台 NVIDIA L20 45GB、8 核 CPU、62GB 内存；`/mnt/workspace` 为持久化 ossfs，venv/临时帧放本地盘；PyTorch 2.10.0+cu128、CUDA 12.8。
- 数据/模型：MOSEv2 train 分卷 58GB、valid 26.7GB；SAM2.1 Small/Large；官方 MOSEv2 微调 Large（MSS-LVT16）。
- 分工：
  - **实验员A（队长）**：总方案、CIM 方法设计与实现、RCMS/配置对齐、dev/test 调参与推理、valid 推理、报告汇总；
  - **实验员B**：评测协议、S1/S2 子集与冻结划分、逐视频指标/ID-switch 统计、bootstrap 与防泄漏审计；
  - **实验员C**：AMG 竞争候选缓存、定性素材（三联帧/GIF/记忆库时间线/HTML gallery）、valid 打包与 Codabench 提交、资产哈希与复现记录；纯自推 o0 获 official valid J&F 54.33（submission 1099071）。
- 时间：总时长原定 16 小时，因数据下载与平台评分问题延长至 32 小时；实际有效实验约 24 小时（含三次官方 valid 提交与队列等待）。

## 11. 结论

CIM 用“目标不是什么”的负证据与保守的局部重检测，在 SAM2.1 上实现了一个可解释、训练-free 的**极端轨迹丢失/ID-switch 恢复模块**。它在灾难案例上能带来数量级的相对提升（36cc4055 1.25→16.44；rand200 的 2bc0bba4 +20.39），在普通视频上大多不改动（dev60 56/60、test60b 53/56、rand200 185/200 完全不变）；但正式评测显示，若默认开启，它会在广泛的拥挤子集上净回退（S1 −0.78），中高分段平均为负；valid 全量 o1 也比 o0 低 0.75（53.58 vs 54.33）。消融证明负原型是切换生效的必要条件，而逐帧竞争读出与 anchors 在本版中没有正贡献。该工作更适合作为“面向典型场景的机制验证与失败分析 + 按需恢复工具”，而不是通用 VOS 提分方案；后续的核心是**失败检测器（决定何时调用）与更强的身份验证器**，以及更高分辨率的小目标记忆。

---

## 参考文献（主要）

1. Ravi et al. **SAM 2: Segment Anything in Images and Videos.** arXiv:2408.00714, 2024.
2. Meta AI. **SAM 3.** arXiv:2511.16719, 2025.
3. Ding et al. **MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2508.05630, 2025.
4. Ding et al. **MOSE: A New Dataset for Video Object Segmentation in Complex Scenes.** arXiv:2302.01872, ICCV 2023.
5. FudanCVL. **MOSEv2 baseline / RCMS**（官方代码与权重）. GitHub MOSE-api / HuggingFace FudanCVL/MOSEv2_baseline.
6. Yang et al. **SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree.** arXiv:2410.16268, 2024.
7. Vidović et al. **DAM4SAM: Distractor-Aware Memory for Visual Object Tracking with SAM2.** arXiv:2509.13864, 2025.
8. **Competitive Memory Readout**（SAM3 上的同类竞争记忆读出）. arXiv:2608.22064, 2026.
9. **OAMVOS: Reliability-Aware State Machine and Branch Recovery for MOSE.** arXiv:2604.22837, 2026.
10. **StreamDAM: Presence-Aware Streaming Memory.** arXiv:2608.03912, 2026.
11. **SAM2Dual: Short-Term + Long-Term Memory with Text-Aware Memory.** arXiv:2608.18640, 2026.
12. **SeC: Concept-Level Memory with LVLM.** arXiv:2507.15852, 2025.
13. Cheng & Schwing. **XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model.** arXiv:2207.07115, ECCV 2022.
14. Cheng et al. **Putting the Object Back into Video Object Segmentation (Cutie).** arXiv:2310.12982, 2023.
15. **SAM2RL / SAM3RL: Reinforcement Learning for Memory Control.** arXiv:2507.08548 / 2610.19931.
16. **TinySAM 2: Memory Quality Management and Token Compression.** arXiv:2605.18013, 2026.
17. **3AM: Geometry Memory with MUSt3R.** arXiv:2601.08831, 2026.
18. **Re-Prompting SAM 3 via Object Retrieval.** arXiv:2603.23788, 2026.
19. **Memory Specificity Audit.** arXiv:2609.12090, 2026.
20. 本项目前人交付：`sam21_small_handoff`（SAM2.1-Small 的 crop/LoRA/多记忆槽等负结果与复现记录）。

---

## 12. 复现与资产

- 代码：`cim/core`；共享包 `lan/cim_code_20261211.tar.gz`。
- 运行示例（在本仓库根目录执行）：
  ```bash
  cd cim/core
  pip install --no-build-isolation -e sam2_rcms_cim
  python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
    --ckpt /path/sam2.1_hiera_large.pt \
    --video_dir <JPEGImages> --ann_dir <Annotations> \
    --out_dir <out> --video_list <videos.json> --dtype fp16 \
    --cim 1 --redetect 1 --readout 0
  ```
- 评测（在本仓库根目录执行）：`python cim/eval/run_eval.py --tag <tag> --pred-root <out> --ann-root <Annotations> --videos <videos.json> --data-root <data-root> --meta <meta_train.json> --out <eval_dir> --workers 5`。
- 关键文件：`experiment_plan.md`、`task_agent_a.md`、`task_agent_b.md`、`task_agent_c.md`、`cim/docs/` 决策日志、`lan/dev60_results/` 全部 eval CSV。
- 提交记录：Codabench MOSEv2（competition 10062）：纯自推 o0 = 54.33（id 1099071），CIM o1 = 53.58（id 1099256）；详见 `cim/submissions/submission_log.md` 与 `lan/dev60_results/formal/`。
