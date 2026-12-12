# 决策日志 v2（V-CIM）

> 规范：任何代码/阈值/划分变更必须追加一条。记录日期、决策、证据、影响范围、SHA256（如涉及清单）。
> 关联文档：`v-cim_plan.md`（计划）、`method_freeze_v2.md`（后续冻结）。

## D001（2026-12-11）Gate-0：三机环境与 smoke 复检

- 三机：m1/m2/m3 均为 1×L20 48GB；GPU 空闲；venv 已建（m1 `/tmp/venv-cim`，m2/m3 新建，均为 `python3 -m venv --system-site-packages` + `pip install -e /tmp/sam2_rcms_cim` + `scikit-image iopath psutil`）。
- m1 venv 的 `sam2` 指向 `/tmp/sam2_rcms_dev`；m2/m3 指向 `/tmp/sam2_rcms_cim`。三机 `import sam2` 正常，torch 2.10.0+cu128，CUDA 可用。
- `run_batch.py` 原第 13 行硬编码 `sys.path.insert(0, '/tmp/sam2_rcms_dev')`，已改为按 `SAM2_SRC` 环境变量可选注入（默认不注入，使用 venv 安装包）。原文件备份 `run_batch.py.orig`。
- smoke：5 视频（2e0967f7/6a009e50/8fa0e537/ae42601c/f79c1mq4），三机 FP16 结果逐项一致：
  - JF：42.65 / 92.31 / 59.12 / 50.03 / 92.64；
  - 与历史（BF16）对比：8fa0e537 42.64、6a009e50 92.31、ae42601c 59.53（−0.41）、f79c1mq4 92.66、2e0967f7 46.96（+3.07，已知 BF16/FP16 分叉，D002 口径允许）。
  - 结论：Gate-0 通过；后续所有对比统一 FP16。

## D002（2026-12-11）训练池冻结（verifier 训练/校准）

- 依据：`cim/results/history_baseline/video_metrics.jsonl`（3664 视频、7629 目标）计算视频级 J&F（目标平均 ×100）。
- 排除集合：dev60 / test60b / rand200 / S1/S2 dev+test 七套清单去重后的 **655 个视频**（与 `cim_memory_recovery_report.md` 的 655 唯一视频一致；清单 SHA256 见 `train_pool_manifest.json` 的 `eval_union_sorted_sha256`）。
- 选择规则（seed=2026，`sha256("2026:<vid>")` 排序）：剩余 3009 视频中取全部 178 个 J&F<30 + 150 个 [30,50) + 150 个 [50,70) + 150 个 ≥70，共 **628 视频 / 59,067 帧 / 954 目标**。
- 训练/校准划分：按同一哈希排序 70/30 → **verifier_train 439 / verifier_val 189**，无交叠。
- 冻结文件与 SHA256：
  - `train_pool_628.json`（列表），排序后 SHA256 `0de4a82d6b1d5af30a273f0ed2fe2269071fd5d47ca55046df2358e3bb2744f3`；
  - `train_pool_split.json`、`train_pool_manifest.json`（含每视频 jf/len/nobj/split）；
  - 提取分片：`pool_m1.json`（335 视频/29,405 帧，m1）与 `pool_m2.json`（293 视频/29,662 帧，m2），互不重叠且并集=628。
- 影响：训练池不得加入任何评测视频；dev 仅用于方法调参，test 冻结后只评一次。

## D003（2026-12-11）collect 描述子协议（v1）

- 采集入口：`run_batch.py --collect 1 --collect_stride 2 --collect_candidates 1 --collect_no_switch 1 --cim 1 --redetect 1 --save_masks 0`。
- 每条样本：`frame, obj, stype, iou, area, bbox(4), centroid(2), obj_score, iou_head, desc(1056)`；
  - `stype`：0=默认 mask，1=GT mask，2=其他 GT 实例（若标注存在），3=默认 mask 平移负样本，4=首帧锚点，5=CIM 重检测候选（3 个/触发帧）；
  - `desc` 为 FPN 1/4(32ch)/1/8(64ch)/1/16(256ch) 的 `mask/ring/bbox` 均值，逐块 L2 归一化，共 9×C 维（96+192+768=1056）；
  - `iou` 为样本 mask 与目标 GT 在 1024 网格上的 IoU；`area` 为样本面积占比；`anchor` 行 `iou=1`。
- `collect_no_switch=1` 时，CIM 仅做候选生成、不做切换：默认轨迹保持基线（已验证 36cc4055/4sjypulp 与 cim=0 的默认样本逐项一致）。
- 采样：`stride=2`；每触发帧最多 3 个候选。缓存为每视频一个 `.npz`（float16 描述子），预计全池 <1.5GB。
- 影响：IVer 训练/推理必须使用同一描述子与几何定义；训练脚本 `cim/core/iver/train_iver.py`。

## D004（2026-12-11）代码同步约定

- 权威代码：m1 `cim/core`；`sam2` 运行时副本在 `/tmp/sam2_rcms_dev/sam2`（m1）与 `/tmp/sam2_rcms_cim/sam2`（m2/m3）。
- 机间：通过 2001 文件管理器（`download-zip`/`upload`）同步；m1 为唯一来源；每次代码变更后在三机 `py_compile` 并重启对应任务。
- 结果：`cim/results/v2/**`，每次运行带 tag；关键 CSV/JSON 从三机回收到 m1。

## D005（2026-12-11）训练池提取与 collect 启动

- m1 提取 335 视频/29,405 帧（5.3G），m2 提取 293 视频/29,662 帧（5.5G）；帧+GT 位于 `/tmp/mose_train_pool/{JPEGImages,Annotations}`。
- collect：m1/m2 各跑一半，命令见 D003；`--cim 1 --redetect 1 --collect_no_switch 1`，`stride=2`；缓存 `/tmp/iver_cache_m1|m2`。
- 早期质量检查（m1 前 86 视频，25,412 样本）：stype 计数 0=5576、1=5576、2=3858、3=2856、4=133、5=7413；IoU<0.1 占 60.7%，IoU>0.5 占 28.9%，符合“正负平衡 + 硬负样本”设计。
- 已知：MOSEv2 单目标视频的标注不含其他实例，type 2 只在多目标视频出现；硬负样本主要由 shift(type 3) 与 CIM 候选(type 5) 提供。

## D006（2026-12-11）首帧锚点对齐检查

- collect 的 anchor（type 4）用 GT 最近邻 resize 到 1024；V-CIM 推理时 anchor 来自 `add_new_mask`（bilinear antialias + ≥0.5）。
- 实测 4 个视频的 block cosine：2e0967f7 0.9998、6a009e50 1.0000、36cc4055 0.9850（面积 0.03% 极小目标）、4sjypulp 0.9988。
- 结论：差异可接受（≥0.985），不重启 collect；极小的 36cc 锚点差异记录为已知噪声，后续若 verifier 在极小目标上偏差明显，再补采 anchor-only 缓存。

## D007（2026-12-12）IVer 训练与逐帧门控负结果

- 数据：pool 628 视频，cache + neg 全量；verifier_train 439 / val 189。
- 结果（verifier-val）：
  - v0（无负原型/无 type flag）：总体 AUROC 0.879、默认 0.814、候选 0.904、极小 0.874；
  - v1b（+负原型+type flag）：总体 0.937、默认 0.848、候选 0.943、极小 0.938；
  - IVer-D（仅默认样本、无 type flag，供门控）：默认 0.849、候选 0.901。
- 逐帧门控（dev60，视频 J&F）：
  - B0 58.430、CIM v1 58.706；
  - CIM + 候选接受 0.15 = 58.680、0.20 = 58.683（f415 被误 veto、v0tdsk 未 veto）；
  - CIM + 默认 veto 0.75 = 58.706；
  - 36cc f20 默认 p=0.711、候选 p=0.716，无法用相对/绝对阈值安全区分；f415/2461/v0tdsk 候选 p 均在 0.14–0.16，无法区分好坏。
- 结论：**逐帧身份校验不能安全门控 CIM**；记录为负结果/消融。

## D008（2026-12-12）TrustGate：视频级失败检测与按需 CIM（当前方法）

- 视频级特征：IVer-D 在**基线轨迹**上的 p 统计、空/极小率、object score/IoU 头、负证据等；pool 训练，标签为基线视频 J&F<20。
- 最终检测器：简单 8 维 logistic（`gate_final/detector.json`）；最终门控规则（dev 固定）：`p≥0.55` 或（`p≥0.50` 且 `empty_rate>0.5`）；训练/阈值只由 pool + dev 决定。
- dev 结果：
  - dev60：58.709（B0 +0.279，CIM +0.003），标记 13/60；
  - S1 dev：51.011（B0 −0.005，CIM +0.775），标记 2/89；
  - 合并 149：54.11 vs B0 54.00、CIM 53.65。
- 定性：36cc/f415/2461/v0tdsk 在 dev60 被标记，CIM 灾难恢复保留；qhykjzwc/w17/zlx/rt7 在 S1 dev 未被标记，避免 −21.6/−11.4/−8.0/−6.9 的回退；代价是未标记的健康增益（hvu/r5qra/10hp 等）。
- 影响：test 集合（S1 test/S2 dev+test/test60b/rand200）用同一检测器/阈值一次性评估；valid 先跑 valid15 与无标签分位检查，若迁移异常则保留 o0=54.33；提交保留 baseline 保险（Force_Best）。

## D009（2026-12-12）测试集一次性结果与合并 655（方法冻结）

- 最终门控规则冻结：`p≥0.55` 或（`p≥0.50` 且 `empty_rate>0.5`）；检测器 `gate_final`（简单 8 维 logistic，label<20），训练于 pool，阈值只由 dev 决定。
- 测试集（一次性）视频级 J&F（%）：
  - S1 test（88）：B0 54.534 / CIM 54.128 / Gate **54.534**；
  - S2 dev（100）：72.093 / 72.017 / **72.093**；
  - S2 test（100）：70.723 / 70.659 / **70.727**；
  - test60b（56）：62.946 / 62.911 / **62.946**；
  - rand200（200）：76.024 / 76.090 / **76.125**。
- 唯一视频合并（655）：B0 67.261 / CIM 67.156 / Gate **67.318**；Gate−B0 +0.057（95% CI [−0.004,+0.147]），Gate−CIM +0.162（CI [+0.062,+0.283]），CIM−B0 −0.105（CI [−0.240,+0.025]）；Gate vs CIM 46 胜/18 负（p≈6e-4）。
- 分桶：Gate 在 [0,10) +0.493、[30,50) +0.265、[50,70) 0.000、≥70 0.000；CIM 在 [50,70) −0.458。
- 定性：36cc（p=0.554）与 2bc0（p=0.800）被标记并恢复；qhykjzwc（p=0.205）、w17（0.127）、zlxq（0.123）、rt7（0.132）不被标记，保留基线；valid15 仅 4vznweiu 改变（13/35 帧，mean IoU 0.63）。
- 冻结：trustgate_v1 = iver_d + gate_final + 规则（0.55/0.50/0.5）；valid 433 正在跑，o0 保留为最佳保险。

## D010（2026-12-12）valid 433 提交与最终最佳

- 官方模型 + verifier baseline stats：432/433 完成；`fii86rku`（2440 帧）CUDA OOM，未进入 stats；其 baseline mask 从官方参考 full-433 zip 补齐（抽样与本机 baseline 逐像素一致）。
- 门控：`FLAGGED 100/432`；CIM 重跑 100 视频（14.5 min，0 失败）；gated 包 433/66,526/0 error，zip 73,442,292 B，SHA256 `0673C39C...D2A001`。
- 提交（本账号 owner `mxhfddvlnrc2`，Windows 本地 curl 上传；阿里云到 Codabench S3 写速约 2KB/s，httpx 多次 WriteTimeout）：
  - TrustGate gated：id **1102394**，Finished，**J&F_new 54.07**（J 52.11 / F_new 56.02 / disappear 66.41 / reappear 32.63）；
  - baseline（官方参考 full-433 zip）：id **1102402**，Finished，**J&F_new 54.35**（J 52.38 / F_new 56.31 / disappear 66.90 / reappear 33.26）。
- 结论：TrustGate 把 CIM v1 的 valid −0.75 收窄到 −0.28，但仍低于强 baseline；按 Gate-4 **保留 baseline 54.35 为最佳提交**（本账号 Force_Best）。valid 提交记录见 `submission_log_v2.md`。
- 清理：提交 job 日志中的临时 token/presigned URL 已删除/清零；最终代码/权重/检测器/结果哈希见 `v2_repro.md`。


