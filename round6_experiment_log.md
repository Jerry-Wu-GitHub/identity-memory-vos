# 第6轮实验记录（执行中）

> 开始：2026-12-14 03:00 CST。三机 m1/m2/m3（3 × L20 45GB）。
> 计划：`verimem_plan_v6.md`；决策：`decision_log_v6.md`。
> 当前最佳 valid：control **54.40（1104053）**；baseline 54.35（1102402）。

## 0. G0 环境与资产（2026-12-14 03:00–03:30）

### 0.1 终端访问

- m1/m2 的 2000 端口 terminal 服务在平台长时间运行后出现 pexpect 线程异常/HTTP 挂起；不能作为主入口。
- 改用三机 **7860 端口主应用**的 terminal router：`https://host1:7860/terminal/api/v1/terminals/`，WebSocket 同路径；三机均健康。
- 本机到 2001/2002/7860 可直连；2000 在 m1/m2 上不可用（m3 可用但不再依赖）。
- 使用 `rc.py`（本地工具）通过 7860 创建/读取 terminal，支持一次性命令与持久 shell。

### 0.2 清理旧进程

- m1 上有约 56 个第4/5轮遗留进程（`/tmp/v5/*`、`/tmp/oc4_*`、`run_batch.py`），占用 40GB 显存 / 58GB 内存，导致 terminal 2000 与系统卡死。
- 先用 `/proc` 扫描 + SIGKILL 清理；随后发现 m1 port 2000 terminal 服务（PID 42）仍在派生子进程，kill 其进程组后彻底清理。
- m2 同样清理 19 个遗留进程（`make_image_grid_dino.py`、`run_batch.py`、`ocr4_*`、`eval/run_eval.py`）。
- 清理后：m1 内存 3GB used、GPU 0MiB；m2 内存 9GB used、GPU 0MiB；m3 内存 1GB used、GPU 0MiB。

### 0.3 数据与代码

| 机器 | 数据 | 代码/资产 | 备注 |
|---|---|---|---|
| m1 | `/tmp/formal377/train`（S1/S2 dev/test 377 视频帧+标注）、`/tmp/mose_train_pool`（628 pool 帧）、`/tmp/valid_all`（valid433） | `/mnt/workspace/cv_group/cim/core`（SAM2+RCMS+CIM+IVer）、`/tmp/v5`（第5轮脚本）、`cim/results/v5/gridver_v2.pt`、DINOv2 ViT-S/14 缓存 | 主力机 |
| m2 | `/tmp/formal377_m2`（S1/S2 377 视频帧+标注）、`/tmp/mose_train_pool` | `cim/core`、`/tmp/v5` 部分脚本、DINOv2 ViT-S/14 缓存 | 第二 GPU |
| m3 | `/mnt/workspace/datasets/MOSEv2`（valid tar）、`/mnt/workspace/cv_group/data`（dev60/train_clips/valid） | `/tmp/v5` 部分脚本、venv | 可用于 eval/定性；无完整 train |

- 三机 venv：`/tmp/venv-cim`；torch 2.10.0+cu128；`sam2` 从 `cim/core/sam2_rcms_cim` 导入；`cv2` 4.11。
- 事件文件：`cim/results/v6/events/s2dev_events.json`（340 events / 98 videos），从第4轮 `cim/results/v4/diag/s2dev_events.json` 复制。

### 0.4 G0 判定

- G0 通过：control/baseline 与历史一致（未重跑全量，沿用已验证提交）；三机 GPU 空闲；数据/代码可用；无新泄漏风险。
- 维护决定：不再使用 port 2000；所有新实验走 7860 terminal router。

## 1. E1：S2 dev 340 事件候选 bank（进行中）

### 1.1 方法

- 新脚本：`cim/experiments/v6/build_candidate_bank_v6.py`（基于第5轮 `d3_candidate_bank.py`，把逐点 `predictor.predict` 改为 `_prep_prompts` + `_predict` 的 batch 推理）。
- 候选源：全帧 dense point grid（stride 24，radius 200）+ ROI crop grid（400→1024，stride 64）+ 模板 NCC（CCOEFF 0.6 + 梯度 0.4，6 尺度，top-3 峰）。
- 每事件 top 400 候选；记录 `source, area, area_ratio, pred_iou, color_sim, color_dist, dist, iou_gt, shape_iou, point, ncc, scale`。
- 本阶段 `--shape-features 0`（关闭 shape_iou，节省时间）；GT IoU 只用于诊断/训练标签。
- 340 事件按视频均分为两片（各 49 视频 / 170 事件）：m1 片 A、m2 片 B；输出 `s2dev_shard_a.json` / `s2dev_shard_b.json`。

### 1.2 速度

- 单事件 25–32s（含 SAM2 image encode、~545 个 point prompt、ROI resize、400 候选特征）。
- 双机并行预计 70–90 分钟完成 340 事件。

### 1.3 早期观察

- 0zp43ehc：f29/f31/f71 any-correct=0，f56=5，f151=13，f226=1；与第5轮“0zp 8/12”一致，事件难度差异大。
- 100edaef f32、1yywsruc f25 等出现 40+ 正确候选；说明候选生成在部分事件上并不缺候选。
- 待全量完成后统计事件级 any-correct、default-failure、按缺席长度/面积分层，做 G1 判定。

## 2. E2：DINOv2 patch-level 身份特征 pilot（进行中）

- 新脚本：`/tmp/v6/dino_patch_pilot.py`（在 m1 运行）。
- 复用第5轮 `d6_dino_rerank.gen_t` 生成候选与 mask；DINOv2 ViT-S/14 `forward_features` 取 CLS + patch tokens。
- 特征：CLS cosine、masked patch average cosine、4×4 grid cosine、背景 ring 负原型 cosine。
- 首测：0zp43ehc f226（第5轮已知有 1 个正确候选，best IoU 0.73）。
- 目标：验证 patch 特征能否把正确候选排到 top-1；若单事件有信号，扩展到 hard5 23 事件。

## 3. 待办

- E1 完成后：合并两片，统计 G1；若 any-correct ≥25%（hard5 ≥60%），进入 E2/E3；否则先补候选生成。
- E2 完成后：在 hard5 23 事件上比较 CLS / masked / grid / 融合的 top-1、top-5。
- 同时准备 train pool 事件挖掘与 verifier 训练脚本（`mine_events.py`、`train_verifier.py`）。

## 4. E1 中途：GT-dedup 候选 bank 与 ceiling（部分，211/340 事件）

> 重要说明：本节候选 bank 的 `dedup` 仍使用 GT IoU 保留正确候选（`use_gt=True`），只能作为**诊断上限**，不能作为可部署结果。第5节给出 no-GT 对照。

- 已完成 211 事件 / 72 视频（shard A 117 + shard B 94，后因切换到 no-GT 而提前停止）。
- 事件级 any-correct **142/211 = 67.3%**；default-failure（基线 reappear IoU<0.1）**52/98 = 53.1%**。
- 按缺席长度：1 帧 78.0%、2–4 帧 72.9%、5–9 帧 75.0%、10–29 帧 59.0%、≥30 帧 **27.3%**。
- 按重现面积：<0.5% 62.0%、0.5–2% 82.1%、≥2% 85.7%。
- 平均候选数 407.6（400–979）。
- 结论（暂定）：候选生成在短/中缺席上已足够；**≥30 帧长缺席**仍是候选生成的主要失败桶；G1 的 any-correct 远高于 25% 门槛。

### 4.1 GT-dedup 候选上的事件级 verifier（诊断，非部署）

- 新脚本 `train_verifier_v6c.py` / `train_verifier_v7.py`：事件级相对特征（pred_iou/color/ncc/area_ratio/dist 的 rank、z-score、margin、source one-hot、缺席长度、候选数），HGB + GroupKFold(by video)。
- 211 事件 OOF（v7，无 GT-only 特征）：**top-1 136/211 = 64.5%**，top-5 139/211 = 65.9%，ceiling 142/211 = 67.3%；commit precision：th=0.7 → 0.864（154 commits），th=0.8 → 0.878（147），th=0.9 → 0.912（137）。
- **但**：把在 GT-dedup 400 候选上训练的 verifier 直接迁移到 no-GT 1200 候选（hard5 23 事件），top-1 仅 **1/23**，commit precision 0.05。说明 GT-dedup 候选的分布与 no-GT 差异极大，**GT-dedup 上的高分不可部署**。

## 5. E1 可部署对照：hard5 no-GT 候选 bank

- 脚本增加 `--dedup-no-gt --max-keep 1200`；hard5 5 视频 / 23 事件，完整候选池约 1,275/事件，去重后 907–1,200。
- 结果：any-correct **15/23 = 65.2%**；总候选 26,670，正确 558（2.1%）。
- 对照 GT-dedup 400：16/23（69.6%）。no-GT 1200 只损失 1 个事件（0zp f226 的单个正确候选被丢），说明**保留 1,200 候选足以保住大部分 ceiling**；400 候选的 no-GT 在 0zp f56 等事件会丢正确候选。
- 结论：可部署候选生成应使用 **no-GT + 较大 max_keep（≥1,200）**；候选生成不是主要瓶颈，**选择/验证**才是。

## 6. E2：DINOv2 patch 特征（hard5 23 事件，no-dedup 候选）

- 脚本 `/tmp/v6/dino_patch_pilot.py`：DINOv2 ViT-S/14 `forward_features`，CLS / masked patch average / 4×4 grid cosine / 背景 ring 负原型。
- 23 事件 ceiling **15/23（65.2%）**；简单分数组合：
  - GridVer p：top-1 5/23，top-5 6/23；
  - p + grid：top-1 **6/23（26.1%）**，top-5 8/23；
  - p + masked：top-1 5/23，top-5 8/23；
  - CLS 单独 4/23，masked 单独 4/23，grid 单独 5/23。
- 结论：**raw patch/CLS cosine 融合没有超过第5轮 D8（7/23）**；简单外观相似度不是选择瓶颈的解。patch 特征可作为学习式 verifier 的输入，但不能直接作为 top-1 规则。

## 7. 当前判断与下一步

- 候选生成：短/中缺席 ceiling 足够；长缺席（≥30）仍是候选生成短板；no-GT 1200 可保住 ~65% hard5 ceiling。
- 选择：GT-dedup 上的高 OOF 不可部署；必须用 no-GT 1200 候选训练/评估 verifier。
- 正在运行：m1 no-GT shard A、m2 no-GT shard B（各 170 事件，max_keep 1200）。完成后：
  1. 在 no-GT shard A 上训练 v7 verifier，在 hard5 no-GT 23 事件 + no-GT shard B 上做视频级 held-out 评估；
  2. 若 top-1 ≥40–50%、commit precision ≥0.7，进入安全提交/视频级集成；
  3. 若仍低，转向更强的 no-GT 候选选择（source 配额、GridVer/IVer 分数、模板 NCC）或收口为诊断报告。

## 8. no-GT 候选上的 verifier（阶段性负结果）

### 8.1 no-GT shard A 中途（53 事件 / 20 视频）

- v7（事件级相对特征 + HGB，无 GT-only 特征）OOF：
  - ceiling 34/53（64.2%）；**top-1 12/53（22.6%）**；top-5 14/53（26.4%）；
  - commit precision：th=0.4 → 0.40（20 commits）、th=0.5 → 0.42（19）、th=0.7 → 0.50（10）。
- 训练 no-GT shard A 53 事件，直接迁移到 hard5 no-GT 23 事件：
  - **top-1 2/23（8.7%）**；top-5 5/23（21.7%）；commit precision 0.13–0.22。
- 对比：
  - GT-dedup 211 事件 OOF top-1 64.5%（但候选选择用了 GT，不可部署）；
  - no-GT 1200 候选上，metadata verifier 仅 22.6% OOF / 8.7% 迁移；
  - DINO patch 简单融合 top-1 6/23（26.1%），未超过第5轮 D8 的 7/23（30.4%）。

### 8.2 G2 判定

- G2 要求：held-out top-1 ≥0.6×ceiling、commit precision ≥0.7；hard5 top-1 ≥9/23。
- 实测：no-GT shard A top-1 22.6%（ceiling 64.2%，仅 0.35×ceiling）、commit precision ≤0.50；hard5 迁移 8.7%。
- **G2 未通过**。按计划：停止 Track A 的集成/valid 提交；不进入 S2 dev 视频级集成，不提交 valid；保留 control 54.40。
- 结论：候选生成不是唯一瓶颈；**在 no-GT 1,200 候选上，metadata-only 与 raw DINO patch 都无法完成身份选择**。身份验证仍是硬瓶颈，需要更强的 ReID/FPN 描述子、更大规模 per-object 训练数据或轨迹级相对验证。

## 9. 收口决定（按计划 G2 失败）

- 继续完成 no-GT shard A/B（340 事件）以给出完整 no-GT ceiling 与 verifier OOF 的最终数字；不再启动新的方法分支。
- 不集成 SAM2 推理器、不运行 S2 dev 视频级、不提交 valid；control **54.40（1104053）** 保持。
- 交付：`round6_research_report.md`（研究/负结果报告）、更新 `decision_log_v6.md`、`method_freeze_v6.md`、`v6_repro.md`、`README.md`；不做课堂 deck（按用户要求）。
- 报告核心：候选生成可 scale（短/中缺席 ceiling 高；长缺席 ≥30 仍是短板）；GT-dedup 会严重高估 verifier；no-GT 选择瓶颈未解；给出失败分析与下一步建议。

## 10. 最终补全：no-GT 全量 340 事件

### 10.1 全量 no-GT ceiling

- m1 shard A 170 + m2 shard B 170 完成；no-GT 1,200 候选。
- 事件级 any-correct **213/340 = 62.6%**；default-failure **85/180 = 47.2%**；平均候选 1,128（857–1,200）。
- 按缺席长度：1 帧 72.8%、2–4 66.3%、5–9 71.1%、**10–29 48.6%**、≥30 52.7%。
- 按面积：<0.5% 59.4%、0.5–2% 72.9%、≥2% 75.0%。
- 结论：G1 在 no-GT 口径通过；10–29 帧缺席与 <0.5% 极小目标是候选生成短板，但整体 ceiling 仍足够高。

### 10.2 最终 verifier：train A 170 → eval B 170

- 训练 A：170 事件 / 49 视频 / 192,186 候选 / 6,342 正例（3.3%）。
- OOF A：top-1 38/170（22.4%），top-5 43/170（25.3%）。
- 训练 A → 评估 B（视频完全未见过）：ceiling 96/170（56.5%）；**top-1 33/170（19.4%）**，top-5 51/170（30.0%）。
- commit precision：th=0.8 → 0.621（29 commits）；th=0.9 → 0.800（20 commits，覆盖 11.8%）。
- A → hard5：top-1 3/23（13.0%），top-5 6/23（26.1%）。
- 结论：增加训练事件（53→170）未提升 top-1（22.6%→22.4%）；metadata 特征可分行性饱和。G2 最终未通过。

### 10.3 最终交付状态

- 不集成、不运行 S2 dev 视频级、不提交 valid；control **54.40（1104053）** 保持。
- 报告、实验记录、决策日志、方法冻结、复现文档已生成；本轮研究闭环完成。
