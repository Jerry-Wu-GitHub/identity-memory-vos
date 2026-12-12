# TrustGate v2 官方 valid 提交记录（MOSEv2 competition 10062 / phase 16401）

> 2026-12-12。提交账号 owner `mxhfddvlnrc2`；不记录 token。
> 上传方式：本机 Windows → Codabench（阿里云到 Codabench S3 的写速约 2KB/s，httpx 多次 WriteTimeout；改用本地 curl PUT 成功，73MB 约 22s）。

| 提交 | id | 状态 | J&F_new | J | F_new | disappear | reappear | 说明 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline（官方 Large + RCMS/MQF，o0） | **1102402** | Finished | **54.35** | 52.38 | 56.31 | 66.90 | 33.26 | 官方参考 full-433 zip；433/66,526/0 error；**本账号最佳** |
| TrustGate（IVer-D + gate_final + 规则 0.55/0.50/0.5） | **1102394** | Finished | 54.07 | 52.11 | 56.02 | 66.41 | 32.63 | gated 包；标记 100/432；fii86rku 用官方参考 baseline（2440 帧 OOM） |
| 第1轮 CIM v1（参考） | 1099256 | Finished | 53.58 | 51.65 | 55.50 | 65.82 | 32.09 | 不在本账号 API；引用第1轮 `submission_log.md` |
| 第1轮 o0（参考） | 1099071 | Finished | 54.33 | 52.36 | 56.29 | 66.51 | 32.84 | 不在本账号 API；引用第1轮 `submission_log.md` |

- ZIP SHA256：
  - baseline `submission_sam21L_rcms_full433.zip`：`FDDD171D14209304D96F984F99DBAF7DE46459A4DEDF2841AD12966623FEC5A2`；
  - gated `valid_gated_trustgate.zip`：`0673C39CB92950C57CEC4C2E7069D388DE7C4437B880E873DE4F34C803D2A001`。
- 结论：TrustGate 把 CIM v1 的 valid −0.75 收窄到 **−0.28**（54.07 vs 54.35），但仍未超过官方强 baseline；按 Gate-4 保留 **baseline 54.35** 为最佳提交（Force_Best）。
- 备注：fii86rku（2440 帧）在官方模型 + verifier 下 OOM；其 baseline mask 来自 `submission_official_sam21L_rcms_full433.zip`，与本地 baseline 抽样逐像素一致。
