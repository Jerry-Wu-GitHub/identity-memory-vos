# SAM2.1-Small（native）作为 baseline 的 pilot 结果

> 2026-12-12。目的：回答“如果改用 SAM2.1-Small（无优化）作为 baseline 会怎样”。
> 配置：`configs/sam2.1/sam2.1_hiera_s.yaml` + `sam2.1_hiera_small.pt`，FP16，1024，首帧 GT，`--promote 0 --lq 0`（关闭 RCMS 提升，近似 native），无任何后处理/训练。
> CIM：同一 Small 模型上启用 CIM v1（`--cim 1 --redetect 1 --readout 0`），参数未针对 Small 重调。

## 1. Pilot 数字（视频级 J&F，%）

| 集合 | Small B0 | Small + CIM | Δ CIM | Large B0 | Large + CIM | Δ CIM |
|---|---:|---:|---:|---:|---:|---:|
| dev60（60） | 57.84 | 57.81 | **−0.03** | 58.43 | 58.71 | **+0.28** |
| S1 dev（89） | 49.38 | 49.29 | **−0.09** | 51.02 | 50.24 | **−0.78** |

- Small native 在 dev60 仅比 Large 低 0.59，但在拥挤 S1 dev 低 1.64。
- 第1轮 handoff 的 **Small native 官方 valid = 47.58**（Codabench）；Large+RCMS valid 为 54.33/54.35，差距 **−6.75**。
- CIM v1 在 Small 上基本中性（dev60 −0.03、S1 −0.09），没有复现 Large 上的 dev60 +0.28；说明 CIM 的触发/门控/原型阈值是在 Large 特征上调的，不能直接迁移到 Small。

## 2. 结论与建议

1. **不建议把 Small 作为主 baseline**：valid 绝对分会从 54.35 降到约 47.6（−6.7），而 CIM/TrustGate 在 Small 上没有显示出正增益；课程的 valid 评分（10 分）会明显受损。
2. “无优化”不一定需要 Small：train 定量本来就用**零样本 SAM2.1-Large**（未在 MOSEv2 上训练）；官方 Large+RCMS/MSS 只用于 valid 提交（课程提供的强基线）。Small 是更小的 backbone，不是“同一 baseline 的无优化版本”。
3. 若要用 Small 作为**补充 baseline**（报告中的一张小表/消融），当前 pilot 已足够说明“方法对 backbone 的迁移性有限”；不必为它重跑全量。
4. 若坚持 Small 主 baseline：需要 (a) 用 Small 重采 628 视频的 IVer 描述子/负原型（约 1–2h），(b) 重训 IVer-D 与门控检测器（约 10min），(c) 重跑 dev/test（约 2–4h），(d) valid native Small + gated 提交（约 3h）。预计 valid 约 48（低于 54.35），且 CIM 本身在 Small 上没有正增益，收益/成本不划算。

## 3. 资产

- Pilot 预测/指标在 m1 `/tmp/v2/small/`（`pred_*`、`eval_*`）。
- Small 权重 `/mnt/workspace/models/sam2/sam2.1_hiera_small.pt`；历史 handoff：`sam21_small_handoff`（native valid 47.58）。
