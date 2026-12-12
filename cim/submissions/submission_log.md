# Codabench 提交记录（MOSEv2 valid，competition 10062 / phase 16401）

> 账号：C 的 codabench-mcp token（每人 token 独立）。规则：20 次/天，Force_Best。
> 提交包一律为 zip 根目录下 `<video_id>/<frame>.png`，共 433 个视频。打包前必须过 `validate_pack.py`。

| # | 时间 (CST) | tag | 包名 / SHA256 | submission id | J&F | J | Ḟ | F | J&Ḟ | disappear | reappear | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | - | valid_o0_rcms_l | 待 A 交付 | - | - | - | - | - | - | - | - | baseline（官方微调 Large + RCMS/MQF/MSS，FP16） |
| 2 | - | valid_o1_cim | 待 A 交付 | - | - | - | - | - | - | - | - | CIM 正式版 |
| 3 | - | valid_mix_418+15 | 待定 | - | - | - | - | - | - | - | - | 混合保险（可选；需 homework/output） |

## 流程

1. 接收 A 的预测根目录（433 个视频子目录）。
2. `python cim/submissions/validate_pack.py --pred <root> --meta /mnt/workspace/datasets/MOSEv2/meta_valid.json --zip <tag>.zip`
3. 若 0 error → 用 Codabench MCP `submit_to_phase(phase_id=16401, bundle_path=<tag>.zip)`。
4. 轮询 `get_submission` / `poll_submission`，把 id 与 5 项分数填入上表，并保存原始返回 JSON 到 `cim/submissions/records/`。
5. 记录 zip 的 SHA256（`sha256sum <tag>.zip`）。

## 对齐验证（与官方参考 zip）

- 抽样 5 个视频（2smf7uq9 / c8lutf29 / 8jsm23a7 / msinig6m / q0sizv6m）逐 mask 与官方 full-433 参考比较前景 IoU（A 已做 3 个，均值 ≥0.99）。

## 冒烟测试（非正式，仅验证提交通路）

| 时间 (CST) | 包 | submission id | 状态 | 说明 |
|---|---|---|---|---|
| 2026-12-10 23:53 | sample_submission_mosev2_valid.zip（官方样例，433 视频） | 1098715 | Submitted → 等待评分 | 验证 zip 结构/帧命名/上传/评分链路；MCP submit_to_phase 失效（旧 /api/data/），改用 codabench_submit.py（/api/datasets/ 3-step + Content-Type 签名） |

## 评分可达性更正（2026-12-11 04:00）

- 之前"平台不评分"的结论**不成立**：平台评分 worker 有 1–2 小时队列延迟，随后正常返回分数。
- 官方 sample 提交 1098715：**Finished**，J&F_new **46.02**，J 44.23，Ḟ 47.81，disappear 61.63，reappear 23.24，F 50.00，J&F 47.12（该包是官方提供的参考输出，不是我们的方法；仅用于冒烟测试，完成后应删除以免占用 Force_Best 榜首）。
- 混合包 1098768（418 教师 + 15 自推 CIM）：**Finished**，J&F_new 43.36，J 41.62，Ḟ 45.10，disappear 60.49，reappear 20.52。
- 纯自推 baseline（o0）1099071：Running（scoring_hostname-worker6），等待分数。

## 混合保险提交（homework 形态：418 教师输出 + 15 自推）

| 时间 (CST) | 包 | submission id | 状态 | 说明 |
|---|---|---|---|---|
| 2026-12-11 00:42 | valid_mix_418teacher_15cim.zip（433 视频/66,526 帧，0 error） | 1098768 | Submitting → 平台未评分 | 418 个教师输出（homework/output）+ 15 个自推（CIM gate2，官方微调 Large，来自 A 的 valid15_o1）；SHA256 `a24f08af...c015d1f6ba` |

- 包位置：`cim/submissions/valid/valid_mix_418teacher_15cim.zip`（212MB）。
- 口径：混合包按要求单独标注，不冒充全量自推；纯自推 baseline/CIM 的 433 包仍需 A 的完整 valid 预测。

## 纯自推 433 提交（官方 Large + RCMS，o0）

| 时间 (CST) | 包 | submission id | 状态 | 说明 |
|---|---|---|---|---|
| 2026-12-11 03:48 | valid_o0_rcms_433.zip（433 视频/66,526 帧，0 error，191.9MB） | 1099071 | **Finished：J&F_new 54.33**（J 52.36 / Ḟ 56.29 / disappear 66.51 / reappear 32.84 / F 58.85 / J&F 55.61） | 纯自推 baseline：官方微调 Large MSS-LVT16 + RCMS/MQF，FP16；SHA256 `e4a5262e4af88eb9146fa90311c99305bb996bf15c91ad408806206b5a389e2d`；与官方 README 的 valid 54.4 一致，管线正确 |

- 包位置：`cim/submissions/valid/valid_o0_rcms_433.zip`。
- 说明：不依赖教师 418 输出；首次上传因 S3 写超时失败（已把 httpx timeout 调到 30min），重试成功。

## 纯自推 433 提交（官方 Large + RCMS + CIM gate2，o1）

| 时间 (CST) | 包 | submission id | 状态 | 说明 |
|---|---|---|---|---|
| 2026-12-11 06:03 | valid_o1_cim_433.zip（433 视频/66,526 帧，0 error，191.6MB） | 1099256 | **Finished：J&F_new 53.58**（J 51.65 / Ḟ 55.50 / disappear 65.82 / reappear 32.09 / F 57.98 / J&F 54.81） | 纯自推 CIM：官方微调 Large MSS-LVT16 + RCMS + CIM gate2（grid-only，无 AMG）；SHA256 `07404fa606389d31e83f9c455f0bc4c833ee6d91b09080ac7a5c08c1ae0c3582`（重试版 zip） |

- 包位置：`cim/submissions/valid/valid_o1_cim_433.zip`。
- 特殊处理：`fii86rku`（2440 帧）单次推理 OOM，分段（0–812/791–1603/1449–2262/2251–2439，重叠 1 帧）补齐；其余 432 个视频单次推理。
- 首次上传 S3 写队列停滞（send-q 持续增长），杀掉重试后 26.6s 上传成功。
