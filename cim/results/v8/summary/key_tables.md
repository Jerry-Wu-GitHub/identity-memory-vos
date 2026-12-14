# v8 Canonical 关键结果表（由 `build_summary.py` 重算）

> 本文件所有数字均来自 `canonical_summary.json`；标注 oracle/report-sourced 的条目已在表中注明。

## 1. 官方 valid 提交（MOSEv2 valid433）

| submission | 方法 | J&F | J | F_new | disappear | reappear | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| 1099071 | baseline_official_L_RCMS | 54.33 | 52.36 | 56.29 | 66.51 | 32.84 | pure self-push baseline; pipeline sanity |
| 1099256 | CIM_v1_gate2 | 53.58 | 51.65 | 55.50 | 65.82 | 32.09 | full-enable CIM; -0.75 vs baseline |
| 1102402 | baseline_rerun | 54.35 | 52.38 | 56.31 | 66.90 | 33.26 | second safety baseline |
| 1102394 | TrustGate | 54.07 | — | — | — | — | gated CIM; -0.28 vs baseline |
| 1104039 | v3_accept05 | 54.28 | 52.32 | 56.25 | 66.33 | 32.73 | 6 switches net -0.12 vs same-run control |
| 1104065 | v3_accept07 | 54.35 | 52.38 | 56.32 | 66.33 | 32.93 | 2 switches; ties baseline |
| 1104053 | control_best | 54.40 | 52.43 | 56.36 | 66.52 | 32.93 | same run with 6 switches reverted to baseline; FINAL BEST |

**最终最佳：1104053 control 54.40；第二保险：1102402 baseline 54.35。第8轮不再提交。**

## 2. 唯一 655 视频合并（重算）

| 指标 | 数值 |
|---|---:|
| 唯一视频 | 655 |
| B0 | 67.261 |
| CIM v1 | 67.156 |
| TrustGate | 67.318 |
| Δ Gate−B0 | +0.057 |
| Δ Gate−CIM | +0.162 |
| flags | 82 |
| 门控规则复核 | 655/655 |

| B0 桶 | n | 平均 B0 | CIM Δ | TrustGate Δ |
|---|---:|---:|---:|---:|
| 0-10 | 34 | 5.66 | +0.468 | +0.493 |
| 10-30 | 43 | 22.41 | +0.253 | +0.006 |
| 30-50 | 77 | 41.95 | -0.133 | +0.265 |
| 50-70 | 155 | 60.75 | -0.458 | +0.000 |
| 70-101 | 346 | 87.44 | -0.041 | +0.000 |

**合并行 `by_source` 归属口径（去重后每视频只归属一次，与原始集合单表均值略有差异）：**

| 来源 | n | B0 | CIM | TrustGate | flags |
|---|---:|---:|---:|---:|---:|
| dev60 | 60 | 58.43 | 58.71 | 58.71 | 13 |
| rand200 | 180 | 78.60 | 78.71 | 78.72 | 27 |
| s1_dev | 89 | 51.02 | 50.24 | 51.01 | 2 |
| s1_test | 87 | 55.12 | 54.73 | 55.12 | 2 |
| s2_dev | 96 | 73.79 | 73.79 | 73.79 | 11 |
| s2_test | 91 | 72.27 | 72.27 | 72.27 | 13 |
| test60b | 52 | 65.50 | 65.47 | 65.50 | 14 |

## 3. S2 dev（100 视频）重算指标

| 变体 | 口径 | J&F | Δ vs B0 | reappear | disappear | 备注 |
|---|---|---:|---:|---:|---:|---|
| base_s2dev | video | 72.09 | +0.00 | 45.74 | 83.44 | B0 / zero-shot SAM2.1-L |
| a3_s2dev | video | 72.09 | -0.00 | 45.74 | 83.44 | V-CIM 0 切换（=B0） |
| a4_s2dev | video | 72.09 | -0.00 | 45.74 | 83.44 | A3 + 缺席写冻结（0 切换） |
| a5_s2dev | video | 72.09 | -0.00 | 45.74 | 83.44 | A4 + global anchor（0 切换） |
| a8_s2dev | video | 72.09 | -0.00 | 45.74 | 83.44 | A5 − 负原型（0 切换） |
| oracle_perobj | video | 82.64 | +10.55 | 74.48 | 83.81 | ORACLE per-object GT re-init |
| oracle_min5 | video | 78.15 | +6.06 | 64.37 | 82.52 | ORACLE per-object, absent≥5 |
| oracle_allevent_allobj | video | 81.87 | +9.78 | 73.90 | 83.30 | ORACLE all-object clean |
| raw_only | video | 70.19 | -1.90 | 43.54 | 81.64 | RAW + IVer τ=0.5 |
| raw_full | video | 70.99 | -1.10 | 45.21 | 82.23 | RAW+refine+template τ=0.5 |
| raw_only_t08 | video | 71.51 | -0.58 | 45.37 | 83.44 | RAW + IVer τ=0.8 |
| raw_full_t08 | video | 71.94 | -0.15 | 45.48 | 83.44 | RAW+refine+template τ=0.8 |
| ms_sel_full | video | 71.60 | -0.49 | 45.06 | 82.07 | A6 多尺度+selector+W=3（deployable） |
| a7_s2dev | video | 71.08 | -1.01 | 43.92 | 82.27 | A6 + raw repair |
| ORACLE delayed anchor | video | 77.57 | +5.47 | 62.59 | 83.76 | 90/8/2；drop>2pt=0 |
| self-anchor deployable | video | 72.68 | +0.59 | 47.50 | 83.28 | 45/22/33；drop>2pt=0 |

**Object-level S2 dev：**

| 变体 | object J&F | object reappear |
|---|---:|---:|
| base_s2dev | 82.07 | 56.01 |
| oracle_perobj | 87.38 | 77.61 |
| ms_sel_full | 81.70 | 54.91 |
| a7_s2dev | 81.46 | 54.19 |
| e2_oracle_delayed | 84.90 | 68.05 |
| e3_self_anchor | 82.38 | 57.13 |

## 4. hard5（5 视频 / 23 事件）v7 重算

| 变体 | J&F | Δ vs B0 | reappear | disappear | 胜/负/平 |
|---|---:|---:|---:|---:|---:|
| ORACLE delayed | 59.51→60.60 | +1.09 | 34.90→44.85 | 69.03→65.81 | 4/1/0 |
| self-anchor | 59.51→59.63 | +0.12 | 34.90→34.45 | 69.03→66.65 | 2/2/1 |

## 5. 候选生成 / 选择 / 锚点瓶颈

| 项目 | 数值 | 来源 |
|---|---:|---|
| S2 dev 340 事件 ±2 trigger 覆盖 | 90.6% | v5 event_ceiling |
| 多尺度候选事件级 any-correct（±2） | 13.8% | v5 event_ceiling |
| 多尺度候选 top-1（按 IoU head） | 2.6% | v5 event_ceiling |
| hard5 最佳候选集 any-correct | 16/23 = 69.6% | v5 d3_bank_hard |
| hard5 DINO 融合最好 top-1 | 7/23 = 30.4%（0.3p+1.0dino, stride24） | v5 d6_dino_hard5_s24 / 重算验证 |
| no-GT 1,200 全量 340 事件 any-correct | 213/340 = 62.6%；default-failure 47.2%；hard5 65.2% | v6 report-sourced |
| no-GT metadata verifier A→B top-1 / top-5 | 19.4% / 30.0% | v6 report-sourced |
| DINO patch 最好 top-1 | 6/23 = 26.1% | v6 report-sourced |
| v7 baseline anchor ≥0.5 | 65.59%（223/340），mean 0.6018 | v7 proposal probe |
| v7 weak 事件数 | 117（strong 223） | v7 proposal probe |
| v7 weak oracle-best mask prompt ≥0.5 | 9.4% | v7 proposal probe |
| v7 weak oracle-best point any ≥0.5 | 12.0% | v7 proposal probe |
| v7 weak 可部署提案锚点 ≥0.5 | 8/117 = 6.84%，mean IoU 0.0695 | v7 proposal_anchors_first_s2dev |
| v7 weak 提案 pred_mask≥0.8 | 59 个，其中 good 8 | v7 proposal_anchors_first_s2dev |

## 6. v7 诊断复核

| 项目 | 数值 |
|---|---:|
| 事件总数 | 340 |
| 重现帧 IoU<0.1 失败事件 | 180 |
| 5/10/20 帧内恢复 | 50/63/68（20 帧 37.8%） |
| E2 diagnostic repaired | 340/340 |
| E3 diagnostic repaired/skipped | 223/117 |

## 7. Bootstrap / 统计（v4 原始 JSON）

| 对比 | Δ | 95% CI | p | 胜/负/平 |
|---|---:|---|---:|---|
| B0 vs Oracle per-object | +10.55 | [+7.41, +14.03] | <1e-4 | 89/9/2 |
| B0 vs A6（多尺度+selector+W=3） | -0.49 | [-1.31, +0.00] | 0.051 | 9/11/80 |

## 8. 审计检查

| 检查 | 结果 | 详情 |
|---|---|---|
| v7_e1_recovered_20 | PASS | {"n": 180, "recovered_5": 50, "recovered_5_rate": 0.2778, "recovered_10": 63, "recovered_10_rate": 0.35, "recovered_20": 68, "recovered_20_rate": 0.3778} |
| v7_e2_video_jf_delta | PASS | 5.475 |
| v7_e2_reappear_delta | PASS | 16.845 |
| v7_e2_wlt | PASS | [90, 8, 2] |
| v7_e3_video_jf_delta | PASS | 0.586 |
| v7_e3_wlt | PASS | [45, 22, 33] |
| v7_e4a_saved_good | PASS | 8/117 |
| v7_e2_diag_repaired | PASS | 340 |
| v7_e3_diag_repaired_skipped | PASS | {"repaired": 223, "skipped": 117} |
| v4_base_72.09 | PASS | 72.0925326975764 |
| v4_oracle_82.64 | PASS | 82.64490214268515 |
| v4_a6_71.60 | PASS | 71.60253911756688 |
| v4_a7_71.08 | PASS | 71.08116768025249 |
| merged_655_gated_67.318 | PASS | 67.31796564016993 |
| merged_655_rule | PASS | 655/655 |

**Audit overall: PASS**
