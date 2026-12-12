# v3 valid submission artifacts

本目录的大体积 zip 不随 git 提交；文件保留在本地和 m1，并已提交到 Codabench。

| 文件 | 官方 J&F_new | submission | SHA256 |
|---|---:|---:|---|
| `valid433_control.zip` | **54.40** | 1104053 | `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465` |
| `valid433_v3_t070.zip` | 54.35 | 1104065 | `24a6fdaee20c4adbf6a78f52a31fdb6f7df0e42a71aecdba38a5cb6b50069f55` |
| `valid433_v3.zip` | 54.28 | 1104039 | `a9ab6d4bf4eded049ab38dabab135167bf7dd08b21a0d72a74857df1f44aa19a` |

- control：同一轮 CIM 运行，但 6 个 verifier 切换视频替换回 baseline；当前最佳。
- v3 accept 0.5：6 个实际切换，净效果约 −0.12。
- v3 accept 0.7：仅保留 2 个切换，与 baseline 持平。
- 复现与结论见 `verimem_experiment_report_v3.md`。
