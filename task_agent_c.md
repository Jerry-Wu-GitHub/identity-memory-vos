# Agent C 任务书：竞争者挖掘、可视化与提交

> 总方案：`experiment_plan.md`。你的角色是**竞争者挖掘 + 定性展示 + 官方提交负责人**：为 CIM 提供高质量、可缓存的竞争候选，产出课堂展示素材，并负责所有 Codabench 提交与记录。
> 机器：1 × L20 45GB / 8 核 / 62GB；总实验时长 16h。

---

## 1. 职责边界

你负责：

- `cim/mining/`：AMG 提案、首帧实例库、竞争候选缓存与格式；
- `cim/viz/`：三联帧、竞争原型叠加、记忆库时间线、GIF/HTML gallery；
- `cim/submissions/`：valid 预测打包、哈希、Codabench 提交与记录；
- 数据/资产溯源、提交日志。

你不负责：

- CIM 核心算法（Agent A）；
- 评测指标与统计（Agent B）；
- 方法最终配置（A 决定，你提供挖掘质量反馈）。

## 2. 关键资产

| 资产 | 路径 |
|---|---|
| 作业包（15 valid + 418 output） | `/mnt/workspace/12_3_class/homework.zip` |
| 全部 valid 433 | `/mnt/workspace/datasets/MOSEv2/valid_parts/` + `meta_valid.json` |
| train 分卷 | `/mnt/workspace/datasets/MOSEv2/parts/` |
| 官方 full-433 参考提交 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` |
| 历史提交 | `/mnt/workspace/12_3_class/submission_{sam21L_vanilla_433,sam21L_rcms_433,official_sam21L_rcms_full433}.zip` |
| 基线 montage 工具 | `/mnt/workspace/sam2_baseline/scripts/make_worst_assets.sh`、`build_failure_html.py` |
| RCMS 代码 | `/mnt/workspace/12_3_class/sam2_rcms_code` |
| 官方微调 Large 权重 | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` |

## 3. 任务清单与时间

### H0–1.5（数据与提案）

1. 从 `homework.zip` 解出 15 个 valid 视频与首帧 mask；确认与 `meta_valid.json` 的长度/对象数一致。
2. 从 train 候选池（B 提供）抽取 ~150 个视频，按需解压到 `/tmp/mose_work`。
3. 建 AMG 管线（SAM2 `SAM2AutomaticMaskGenerator`，`points_per_side=32`）：
   - 首帧必跑；关键帧（每 S 帧或基线低分帧）按预算跑；
   - 对每个目标输出竞争候选：mask（RLE/PNG）、面积比、与目标 IoU、嵌入相似度；
   - 嵌入用 SAM2 image encoder 池化特征（与 CIM 读出一致），或同时缓存 DINO 级特征备用。
4. 冻结缓存格式 `cim/mining/schema.md` 并交给 A：
   ```json
   {"video_id": "...", "targets": {"1": {"keyframes": [0, 20],
     "competitors": [{"frame": 0, "mask_rle": "...", "area": 1234,
                      "iou_target": 0.0, "sim": 0.87, "embedding": "xxx.npy"}]}}}
   ```

**验收**：15 valid + 150 train 视频首帧提案完成；格式冻结；嵌入可被 A 直接读取。

### H1.5–4（竞争库与可视化原型）

1. 首帧实例库：多目标视频中其他实例的首帧 mask 作为合法竞争者（不读逐帧 GT）。
2. 挖掘质量检查：对 5 个明显拥挤视频（火烈鸟、狮群、斗牛、豚鼠、考拉人群）人工查看竞争候选是否覆盖真实同类物；统计候选数量/相似度分布。
3. 可视化原型：
   - 输入帧 + 目标 mask + 竞争候选彩色叠加；
   - 原型相似度矩阵（目标 vs 竞争者）。
4. 与 A 联调：A 读取缓存后能稳定重建负面原型 FIFO。

**验收**：5 个视频的可视化面板可读；A 端到端读取无错误。

### H4–6（demo 工具链）

1. 三联帧脚本：GT | baseline | ours，统一尺寸、同一颜色映射；
2. 记忆库时间线：每帧正/负原型数量、score/margin 曲线、被提升的锚点标记；
3. 视频级 GIF/WebP 与离线 HTML gallery（参考现有 `SAM21_*_Worst50_Offline.html`，单文件内嵌、无需联网）；
4. 支持批量：给定 `tag` 与视频清单，一键产出。

**验收**：给定任意一版预测目录，10 分钟内产出 5 个案例的完整素材。

### H6–8（失败案例挖掘）

1. 基于 B 的逐视频 delta，挑选 top 改进与 top 退化案例；
2. 对 6–10 个重点案例做逐帧核对，标注 ID-switch 前后、遮挡/重现时刻；
3. 给 A/B 反馈“竞争挖掘是否覆盖真实干扰物”，用于 Gate-2 决策。

**验收**：每个案例有帧级说明（哪一帧切换、哪一帧恢复）。

### H8–10.5（valid baseline 提交）

1. 接收 A 的 `valid_o0_rcms_l` 预测（433 视频逐帧 PNG）；
2. 校验：433 个文件夹、帧名与输入一致、PNG 可解码、无缺失/多余；
3. 打包（在输出根目录执行 zip，确保视频文件夹在 zip 根）；
4. 通过 Codabench MCP 工具或网页提交，记录 submission id、时间、分数（J&F/J/Ḟ/disappear/reappear）；
5. 与官方参考 zip 抽 5 个视频比较 mask，确认管线正确性。

**验收**：提交成功且分数可查；记录归档。

### H10.5–12（valid CIM 提交，Gate-3）

1. 接收 A 的 `valid_o1_cim`，同样校验/打包/提交；
2. 追加“混合保险”提交：教师 418 输出 + 我们 15 个视频的输出（作业要求形态）；
3. 对比三次分数，选出最优并记录；若 CIM 下降，保留 baseline 为最佳提交；
4. 提交次数 ≤20/天，避免无意义重复。

**验收**：三种提交（baseline/CIM/混合）均有 id 与分数记录；最终最佳成绩明确。

### H12–14（课堂展示素材与报告图）

1. 6–10 组三联帧 + 动画；
2. 竞争原型/记忆库时间线图；
3. 方法示意图（与 A 配合）；
4. 结果总览一页图（S1/S2/valid）；
5. 所有素材带数据来源与生成脚本。

**验收**：课堂可直接播放的离线 HTML/视频；报告插图齐全。

### H14–15.5（归档与复现）

1. 资产 SHA256 清单；
2. 提交历史表（含每次提交的文件名、id、分数、时间）；
3. 数据溯源：train/valid 分卷校验、模型 SHA、作业包 15 视频校验；
4. 清理 `/tmp` 中间文件前确认已同步。

## 4. 数据与合规注意

1. **只用首帧 GT**（目标 + 其他实例）；逐帧 GT 只用于 B 的评测，绝不进入推理或竞争库。
2. **AMG 提案不是 GT**，来源与参数必须记录（points_per_side、pred_iou_thresh、stability_score_thresh、crop_n_layers）。
3. **官方参考 zip 只用于对齐验证**，不直接作为我们方法的输出提交（混合保险除外，且必须注明）。
4. **提交账号**：使用课程指定账号；不提交含教师输出冒充自推的“全量”包，混合包单独标注。
5. **大文件**：预测 PNG、zip、HTML 放 `/mnt/workspace`；解压与中间帧放 `/tmp`。

## 5. 交付物

- `cim/mining/`：AMG/实例库/缓存代码与格式文档；
- 15 valid + 150 train 的竞争候选缓存；
- `cim/viz/`：三联帧、时间线、HTML gallery 生成脚本与成品；
- `cim/submissions/`：valid 预测、zip、`submission_log.md`（id/分数/时间）；
- 报告“定性结果”章节素材与说明。

## 6. 完成标准

- A 能直接使用你的缓存完成 CIM 推理；
- 6–10 组案例可离线播放，且与 baseline 同帧对比；
- Codabench 至少完成 baseline 与 CIM 两次有效提交，最佳成绩有据可查；
- 所有资产可溯源（哈希、参数、脚本）。
