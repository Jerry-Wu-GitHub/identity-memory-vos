# AMG 竞争候选缓存（未随仓库分发）

上一组 C 的 `mining/out/`、`mining/out_crop1/` 包含首帧 AMG 候选的 mask/embedding 大文件（数百 MB）。本仓库保留 `mining/` 代码、schema、manifest 与 QC 记录，大体积 mask/embedding 不随仓库分发。

需要时按 `cim/mining/amg_cache.py` 与 `cim/mining/schema.md` 重新生成。
