# valid 提交包（未随仓库分发）

本目录在原机器上保存 `valid_o0`/`valid_o1` 等 433 视频提交 zip（每个约 190MB）。为控制仓库体积，本仓库不包含这些 zip；提交 id 与分数见：

- `submission_log_v2.md`（TrustGate / baseline）
- `cim/submissions/submission_log.md`（第1轮 CIM v1）
- `cim/submissions/records/`（原始返回 JSON）

提交包可由 `cim/submissions/run_valid.py` 或 `iver/run_gated.sh` 生成的预测目录重新打包。
