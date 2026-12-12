# VeriMem / 模型对齐 IVer v3 实验报告

> 运行时间：2026-12-12  
> 范围：按用户要求，**不做定性展示方案**，只做机制验证、定量评测与可提交产物。  
> 结论先行：官方特征训练的 IVer v3 达到 AUROC 0.855（零样本 0.849）；dev60 verifier-accept 仅比 CIM 高 **+0.013 pt**；官方 valid 上，6 个实际切换的包为 **54.28**，同一次运行但把 6 个切换换回 baseline 的 control 为 **54.40**，说明 verifier 接受的 6 个切换净效果 **−0.12**。当前最佳 valid 是 control **54.40**；v3 方法本身在 valid 上为负结果。

## 1. 本轮做了什么

1. 用官方 MOSEv2 模型在 628 视频训练池上重新采集 IVer 特征，替换零样本特征。
2. 训练官方特征版 IVer v3，并训练官方特征版视频级 gate detector。
3. 在 dev60 上比较 CIM、verifier-accept、不同阈值、write gate、零样本/官方 verifier。
4. 在 valid15 + valid432（排除此前 OOM 的 `fii86rku`）上跑完整 gate → CIM → verifier 流程，并补回 `fii86rku` 打包 valid433。
5. 生成可提交 zip 并计算哈希。

## 2. 方法改动

### 2.1 模型对齐 IVer

- 特征来源改为官方 checkpoint：`sam2.1_hiera_l_MOSEv2_mss_lvt16.pt`。
- 候选/默认掩码的 descriptor + geometry 走同一套 `iverlib` 特征。
- 训练输入：628 视频池，官方特征缓存 `iver_cache_official`（628 个 npz）。
- 负原型：`iver_neg_official_m1`（m1 的 335 视频负样本；m2 负样本未采集）。
- 输出：`cim/results/v3/iver_official/iver.pt`。

### 2.2 verifier 接受逻辑

实际生效条件（`sam2_video_predictor.py`）：

- 先由 CIM 判断 `would_switch = switch_gain > cim_switch_margin`。
- 若同时启用 `--vcim_veto` 和 `--vcim_accept_tau`：
  - 计算候选分数 `v_cand`；
  - **`v_cand < accept_tau` 则 veto，不切换**；
  - `v_cand >= accept_tau` 才真正切换。
- `--vcim_veto_tau 1.1` 的作用是关闭旧的 `v_def >= tau` 相对 veto 分支，只保留候选绝对分阈值。

因此本轮 valid 的实际切换条件可以概括为：

```text
CIM would_switch AND v_cand >= 0.5
```

## 3. 模型指标

### 3.1 IVer v3（官方特征）

| 指标 | 值 |
|---|---:|
| valid AUROC | **0.8553** |
| default AUROC | 0.8553 |
| tiny AUROC | 0.8757 |
| jf_lt30 AUROC | 0.8142 |
| jf_30_50 AUROC | 0.8878 |
| tau_lo_fpr05 | 0.3300 |

对照：零样本 IVer v3 AUROC 0.8489。官方特征带来约 **+0.0064**。

### 3.2 官方特征 gate detector

| 指标 | 官方 gate | 旧 `gate_final` |
|---|---:|---:|
| train AUROC | 0.8039 | 0.7962 |
| val AUROC | **0.7629** | 0.7504 |
| val AUPRC | 0.3868 | 0.2756 |

官方 gate 更好，但 full valid 仍使用已验证的 `gate_final`，避免同时引入两个未验证变量。

## 4. dev60 结果

评测：60 视频，J&F_new。

| 方案 | J&F | Δ vs CIM |
|---|---:|---:|
| B0 baseline | 58.430 | −0.276 |
| CIM | 58.706 | 0 |
| CIM + 零样本 verifier, accept 0.5 | **58.7191** | **+0.0132** |
| CIM + 零样本 verifier, accept 0.7 | 58.7191 | +0.0131 |
| CIM + 官方 verifier, accept 0.5 | 58.7191 | +0.0131 |
| CIM + write gate 0.5 | 58.430 | −0.276 |

观察：

- accept 0.5 / 0.7 / 官方 verifier 的结果几乎完全一致，说明当前候选分数分布是“要么明显高于阈值、要么明显低于阈值”。
- 收益只有 **+0.013 pt**，在 dev60 上接近噪声；不能据此推断 valid 一定为正。
- write gate 已判负，本轮不进入 valid。

## 5. valid 结果

### 5.1 valid15

- gate 0.55 标记 4/15：`1qlssuz2`、`4vznweiu`、`8jsm23a7`、`lcgc29va`。
- `4vznweiu` 有 CIM 候选，但 `v_cand=0.3425 < 0.5`，被 veto。
- 最终无实际切换；mask 与 baseline 的差异仅来自 GPU 非确定性像素抖动。

### 5.2 valid432（+ `fii86rku` = 433）

运行参数：

- gate threshold 0.55
- accept tau 0.5
- write gate 0
- verifier：`iver_official/iver.pt`
- detector：`gate_final/detector.json`
- 排除 `fii86rku` 后跑 432，完成后从官方 baseline 参考包补回 `fii86rku`。

统计：

| 项目 | 数量 |
|---|---:|
| valid 视频总数 | 433 |
| gate 标记 | **81 / 432**（18.75%） |
| 有 CIM 候选的视频 | 16 |
| CIM 候选切换事件 | 24 |
| verifier veto 视频 | 10 |
| verifier veto 事件 | 18 |
| **实际切换视频** | **6** |
| **实际切换事件** | **6** |

实际切换的 6 个视频（均 `v_cand >= 0.5`）：

| 视频 | 帧 | v_def | v_cand |
|---|---:|---:|---:|
| `5ok9kdgh` | 8 | 0.6069 | 0.6597 |
| `738gn873` | 36 | 0.6084 | 0.6411 |
| `cfbr7xpu` | 38 | 0.5894 | 0.5713 |
| `j0g7w19y` | 24 | 0.7778 | 0.7622 |
| `m9pbo5k1` | 10 | 0.6738 | 0.7153 |
| `x4fwj57h` | 58 | 0.6484 | 0.6113 |

说明：`v_cand >= 0.5` 是绝对质量阈值，不要求 `v_cand >= v_def`；因此 `cfbr7xpu`、`j0g7w19y`、`x4fwj57h` 虽然候选分略低于默认分，仍被放行。

被 veto 的代表样本：

- `4vznweiu`：`v_cand=0.3425`，3 个候选事件全部 veto。
- `75kz72md`：`v_cand=0.2350`。
- `qstqlpis`：`v_cand=0.2979`。
- `sycsiwft`：`v_cand=0.4199`。
- `wn68v2m2`：5 个候选事件全部 veto，`v_cand` 0.2588–0.3923。
- `ua46borz`：2 个候选事件全部 veto。
- `xrm71fta`：2 个候选事件全部 veto。

### 5.3 官方 valid 提交结果

| 提交 | 实际切换 | J&F_new | J | F_new | disappear | reappear | F | J&F | submission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline（旧包） | 0 | 54.35 | 52.38 | 56.31 | 66.90 | 33.26 | 58.88 | 55.63 | 1102402 |
| **control（同 run，6 切换换回 baseline）** | **0** | **54.40** | 52.43 | 56.36 | 66.52 | 32.93 | 58.93 | 55.68 | 1104053 |
| v3 accept 0.7（仅 2 个切换） | 2 | 54.35 | 52.38 | 56.32 | 66.33 | 32.93 | 58.88 | 55.63 | 1104065 |
| v3 accept 0.5（6 个切换） | 6 | 54.28 | 52.32 | 56.25 | 66.33 | 32.73 | 58.80 | 55.56 | 1104039 |

解释：

- **control 54.40** 是同一轮 CIM 运行，但把 6 个实际切换视频替换回 baseline；其余 427 个视频与 v3 包完全一致。因此 `54.40 − 54.28 = +0.12` 可归因于这 6 个切换的净负效果。
- control 比旧 baseline 54.35 高 0.05，属于同模型重跑的像素级波动，不应解读为方法收益。
- accept 0.7 只保留 `j0g7w19y`、`m9pbo5k1` 两个切换，得分 54.35，与 baseline 持平；被排除的 4 个切换（`5ok9kdgh`、`738gn873`、`cfbr7xpu`、`x4fwj57h`）合计约 −0.07。
- 结论：**verifier 接受 CIM 切换在 valid 上是负结果；不应提交 v3 accept 0.5 作为最终分数。**

## 6. 负结果与风险

1. **write gate 负结果**：dev60 58.430，低于 CIM 58.706；已关闭，不进入 valid。
2. **verifier 接受在 valid 上为负**：v3 accept 0.5 为 54.28，同 run control 为 54.40，6 个切换净效果 **−0.12**；accept 0.7 为 54.35，也仅与 baseline 持平。
3. **绝对阈值语义**：`v_cand >= 0.5` 允许候选分略低于默认分，存在“候选质量不如默认但仍切换”的风险；`cfbr7xpu`、`j0g7w19y`、`x4fwj57h` 属于此类。
4. **所有 432 视频都被重新保存**：与 baseline 参考包相比，未切换视频也存在像素级差异（约 6.4 万帧有非零差异），这是 GPU 非确定性，不应解读为语义变化；提交包仍按 433 视频完整覆盖。
5. **官方 gate 未用于 full valid**：官方 gate val AUROC 0.7629 优于旧 gate 0.7504，但为避免同时换 gate + verifier，full valid 仍用旧 gate；官方 gate 只作为后续实验。

## 7. 提交包与官方分数

| 包 | 文件 | 大小 | SHA256 | 官方 J&F_new |
|---|---|---:|---|---:|
| baseline（旧） | `m1:/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` | 191.9MB | `e4a5262e…a389e2d` | 54.35 |
| **control（最佳）** | `cim/results/v3/valid433_control.zip` | 74MB | `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465` | **54.40** |
| v3 accept 0.7 | `cim/results/v3/valid433_v3_t070.zip` | 74MB | `24a6fdaee20c4adbf6a78f52a31fdb6f7df0e42a71aecdba38a5cb6b50069f55` | 54.35 |
| v3 accept 0.5 | `cim/results/v3/valid433_v3.zip` | 74MB | `a9ab6d4bf4eded049ab38dabab135167bf7dd08b21a0d72a74857df1f44aa19a` | 54.28 |

- 所有包均为 433 个视频目录、66,526 张 PNG；已排除 `_cim_logs/`、`_vcim_logs/`。
- control 包已提交并位于 leaderboard（submission 1104053）。
- 最佳 valid：**control 54.40**；baseline 54.35 作为保底。
- v3 accept 0.5（54.28）不应作为最终提交；其 6 个切换净负。

提交建议：

- 最终分数使用 **control 54.40**（已经是当前最佳）。
- 若要求“纯 baseline 且不引入任何重跑差异”，使用旧 baseline 54.35。
- v3 accept 0.5 仅保留为负结果实验，不再提交。

## 8. 关键文件

- `cim/results/v3/iver_official/iver.pt`：官方特征 IVer。
- `cim/results/v3/iver_official/report.json`：AUROC 0.8553。
- `cim/results/v3/gate_official/detector.json`：官方 gate，val AUROC 0.7629。
- `cim/results/v3/valid433_control.zip`：同 run control，官方 **54.40**（最佳）。
- `cim/results/v3/valid433_v3_t070.zip`：accept 0.7，官方 54.35。
- `cim/results/v3/valid433_v3.zip`：accept 0.5，官方 54.28。
- `cim/submissions/records/submit_1104039.json`、`submit_1104053.json`、`submit_1104065.json`：官方提交记录。
- `cim/core/iver/run_gated_v3.sh`：valid gate+CIM+verifier 流程。
- `cim/core/sam2_rcms_cim/sam2/sam2_video_predictor.py`：`v_cand < accept_tau` veto 逻辑。
- `/tmp/v3/v3_summary.json`：valid 432 汇总。
- `/tmp/v3/accepted_events.json`：24 个 `would_switch` 事件明细。
- `/tmp/v3/analysis.log`：433 视频/帧数校验与差异统计。
- `/tmp/v3/dev60_veto50.eval.log`、`/tmp/v3/dev60_veto70.eval.log`、`/tmp/v3/dev60_official50.eval.log`：dev60 结果。
- `/tmp/v3/valid432_v3.log`、`/tmp/v3/valid432_v3/run_valid432_cim.log`：valid 运行日志。
- `/mnt/workspace/cv_group/cim/data/iver_cache_official`：628 视频官方特征 cache。
- `/mnt/workspace/cv_group/cim/data/iver_neg_official_m1`：官方负原型。

## 9. 复现命令（关键）

valid432：

```bash
cd /mnt/workspace/cv_group/cim
bash core/iver/run_gated_v3.sh valid432 \
  configs/sam2.1/sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml \
  /mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt \
  /tmp/valid_all /tmp/v3/valid432.json /tmp/v3/valid432_v3 \
  ../results/v3/iver_official/iver.pt ../results/v2/gate_final/detector.json \
  0.55 0.5 0
```

dev60 verifier：

```bash
bash /tmp/oc3/dev60_veto.sh 0.5 dev60_accept50
```

## 10. 限制

- 官方 valid 已给出明确负结果：6 个 verifier 切换净效果 −0.12；control 54.40 最佳。
- dev60 只有 60 视频，+0.013 的变化不足以支撑强结论。
- 官方 verifier 训练时 m2 的负原型缺失（m2 视频负特征未采集），可能限制跨机泛化。
- 未做全量 655 合并评测；本轮只交付 valid433 包和 dev60 机制对比。
- 定性展示按要求未执行。
