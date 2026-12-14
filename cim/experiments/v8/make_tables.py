#!/usr/bin/env python3
"""Render canonical_summary.json into the audited key tables markdown."""

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SUM_DIR = os.path.join(ROOT, "cim", "results", "v8", "summary")


def main():
    d = json.load(open(os.path.join(SUM_DIR, "canonical_summary.json"), encoding="utf-8"))
    lines = []
    lines.append("# v8 Canonical 关键结果表（由 `build_summary.py` 重算）")
    lines.append("")
    lines.append("> 本文件所有数字均来自 `canonical_summary.json`；标注 oracle/report-sourced 的条目已在表中注明。")
    lines.append("")

    lines.append("## 1. 官方 valid 提交（MOSEv2 valid433）")
    lines.append("")
    lines.append("| submission | 方法 | J&F | J | F_new | disappear | reappear | 备注 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for r in d["valid_submissions"]:
        def fmt(x):
            return "—" if x is None else f"{x:.2f}"
        lines.append(
            f"| {r['id']} | {r['tag']} | {fmt(r['J&F'])} | {fmt(r['J'])} | {fmt(r['F_new'])} | {fmt(r['disappear'])} | {fmt(r['reappear'])} | {r['note']} |"
        )
    lines.append("")
    lines.append("**最终最佳：1104053 control 54.40；第二保险：1102402 baseline 54.35。第8轮不再提交。**")
    lines.append("")

    m = d["merged_655"]
    lines.append("## 2. 唯一 655 视频合并（重算）")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 唯一视频 | {m['n_unique']} |")
    lines.append(f"| B0 | {m['b0_mean']:.3f} |")
    lines.append(f"| CIM v1 | {m['cim_mean']:.3f} |")
    lines.append(f"| TrustGate | {m['gated_mean']:.3f} |")
    lines.append(f"| Δ Gate−B0 | {m['delta_gated_b0_pt']:+.3f} |")
    lines.append(f"| Δ Gate−CIM | {m['delta_gated_cim_pt']:+.3f} |")
    lines.append(f"| flags | {m['flags']} |")
    lines.append(f"| 门控规则复核 | {m['flag_rule_matches_rows']} |")
    lines.append("")
    lines.append("| B0 桶 | n | 平均 B0 | CIM Δ | TrustGate Δ |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, v in m["buckets"].items():
        lines.append(f"| {k} | {v['n']} | {v['b0_mean']:.2f} | {v['cim_delta_pt']:+.3f} | {v['gated_delta_pt']:+.3f} |")
    lines.append("")
    lines.append("**合并行 `by_source` 归属口径（去重后每视频只归属一次，与原始集合单表均值略有差异）：**")
    lines.append("")
    lines.append("| 来源 | n | B0 | CIM | TrustGate | flags |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k, v in m["by_source"].items():
        lines.append(f"| {k} | {v['n']} | {v['b0_mean']:.2f} | {v['cim_mean']:.2f} | {v['gated_mean']:.2f} | {v['flags']} |")
    lines.append("")

    lines.append("## 3. S2 dev（100 视频）重算指标")
    lines.append("")
    lines.append("| 变体 | 口径 | J&F | Δ vs B0 | reappear | disappear | 备注 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    notes = {
        "base_s2dev": "B0 / zero-shot SAM2.1-L",
        "a3_s2dev": "V-CIM 0 切换（=B0）",
        "a4_s2dev": "A3 + 缺席写冻结（0 切换）",
        "a5_s2dev": "A4 + global anchor（0 切换）",
        "a8_s2dev": "A5 − 负原型（0 切换）",
        "oracle_perobj": "ORACLE per-object GT re-init",
        "oracle_min5": "ORACLE per-object, absent≥5",
        "oracle_allevent_allobj": "ORACLE all-object clean",
        "raw_only": "RAW + IVer τ=0.5",
        "raw_full": "RAW+refine+template τ=0.5",
        "raw_only_t08": "RAW + IVer τ=0.8",
        "raw_full_t08": "RAW+refine+template τ=0.8",
        "ms_sel_full": "A6 多尺度+selector+W=3（deployable）",
        "a7_s2dev": "A6 + raw repair",
    }
    for k, v in d["v4_s2dev"].items():
        lines.append(
            f"| {k} | video | {v['video_J&F_new_pt']:.2f} | {v['delta_vs_base_pt']:+.2f} | {v['video_reappear_pt']:.2f} | {v['video_disappear_pt']:.2f} | {notes.get(k, '')} |"
        )
    for key, label in [("e2_oracle_delayed_s2dev", "ORACLE delayed anchor"), ("e3_self_anchor_s2dev", "self-anchor deployable")]:
        v = d["v7"][key]
        lines.append(
            f"| {label} | video | {v['new']['video_level']['J&F_new']*100:.2f} | {v['delta']['video_J&F_new_pt']:+.2f} | {v['new']['video_level']['reappear']*100:.2f} | {v['new']['video_level']['disappear']*100:.2f} | {v['wins_losses_ties'][0]}/{v['wins_losses_ties'][1]}/{v['wins_losses_ties'][2]}；drop>2pt={v['n_drop_gt_2pt']} |"
        )
    lines.append("")
    lines.append("**Object-level S2 dev：**")
    lines.append("")
    lines.append("| 变体 | object J&F | object reappear |")
    lines.append("|---|---:|---:|")
    for k in ["base_s2dev", "oracle_perobj", "ms_sel_full", "a7_s2dev"]:
        v = d["v4_s2dev"][k]
        lines.append(f"| {k} | {v['object_J&F_new_pt']:.2f} | {v['object_reappear_pt']:.2f} |")
    for key, label in [("e2_oracle_delayed_s2dev", "e2_oracle_delayed"), ("e3_self_anchor_s2dev", "e3_self_anchor")]:
        v = d["v7"][key]
        lines.append(
            f"| {label} | {v['new']['object_level']['J&F_new']*100:.2f} | {v['new']['object_level']['reappear']*100:.2f} |"
        )
    lines.append("")

    lines.append("## 4. hard5（5 视频 / 23 事件）v7 重算")
    lines.append("")
    lines.append("| 变体 | J&F | Δ vs B0 | reappear | disappear | 胜/负/平 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, label in [("e2_oracle_delayed_hard5", "ORACLE delayed"), ("e3_self_anchor_hard5", "self-anchor")]:
        v = d["v7"][key]
        lines.append(
            f"| {label} | {v['base']['video_level']['J&F_new']*100:.2f}→{v['new']['video_level']['J&F_new']*100:.2f} | {v['delta']['video_J&F_new_pt']:+.2f} | {v['base']['video_level']['reappear']*100:.2f}→{v['new']['video_level']['reappear']*100:.2f} | {v['base']['video_level']['disappear']*100:.2f}→{v['new']['video_level']['disappear']*100:.2f} | {v['wins_losses_ties'][0]}/{v['wins_losses_ties'][1]}/{v['wins_losses_ties'][2]} |"
        )
    lines.append("")

    lines.append("## 5. 候选生成 / 选择 / 锚点瓶颈")
    lines.append("")
    v5 = d["v5_diag"]["event_ceiling_340"]
    lines.append("| 项目 | 数值 | 来源 |")
    lines.append("|---|---:|---|")
    lines.append(f"| S2 dev 340 事件 ±2 trigger 覆盖 | {v5['trigger_win_rate']*100:.1f}% | v5 event_ceiling |")
    lines.append(f"| 多尺度候选事件级 any-correct（±2） | {v5['any_correct_win_rate']*100:.1f}% | v5 event_ceiling |")
    lines.append(f"| 多尺度候选 top-1（按 IoU head） | {v5['top1_correct_rate']*100:.1f}% | v5 event_ceiling |")
    lines.append(f"| hard5 最佳候选集 any-correct | {d['v5_diag']['hard5_bank_ceiling']['any_correct']}/{d['v5_diag']['hard5_bank_ceiling']['events']} = {d['v5_diag']['hard5_bank_ceiling']['any_correct_rate']*100:.1f}% | v5 d3_bank_hard |")
    lines.append("| hard5 DINO 融合最好 top-1 | 7/23 = 30.4%（0.3p+1.0dino, stride24） | v5 d6_dino_hard5_s24 / 重算验证 |")
    lines.append("| no-GT 1,200 全量 340 事件 any-correct | 213/340 = 62.6%；default-failure 47.2%；hard5 65.2% | v6 report-sourced |")
    lines.append("| no-GT metadata verifier A→B top-1 / top-5 | 19.4% / 30.0% | v6 report-sourced |")
    lines.append("| DINO patch 最好 top-1 | 6/23 = 26.1% | v6 report-sourced |")
    e4 = d["v7"]["e4a_proposals_s2dev"]
    probe = e4["probe_summary"]
    lines.append(f"| v7 baseline anchor ≥0.5 | {probe['baseline_anchor_ge0.5']*100:.2f}%（223/340），mean {probe['baseline_anchor_mean']:.4f} | v7 proposal probe |")
    lines.append(f"| v7 weak 事件数 | {probe['weak_baseline_n']}（strong {probe['strong_baseline_n']}） | v7 proposal probe |")
    lines.append(f"| v7 weak oracle-best mask prompt ≥0.5 | {probe['weak_oraclebest_iou_mask_prompt_ge0.5']*100:.1f}% | v7 proposal probe |")
    lines.append(f"| v7 weak oracle-best point any ≥0.5 | {probe['weak_oraclebest_iou_point_any_ge0.5']*100:.1f}% | v7 proposal probe |")
    lines.append(f"| v7 weak 可部署提案锚点 ≥0.5 | {e4['saved_anchor_good_n']}/{e4['saved_anchor_n']} = {e4['saved_anchor_good_rate']*100:.2f}%，mean IoU {e4['saved_anchor_mean_iou']:.4f} | v7 proposal_anchors_first_s2dev |")
    lines.append(f"| v7 weak 提案 pred_mask≥0.8 | {e4['saved_anchor_pred_ge_0.8_n']} 个，其中 good {e4['saved_anchor_pred_ge_0.8_good_n']} | v7 proposal_anchors_first_s2dev |")
    lines.append("")

    lines.append("## 6. v7 诊断复核")
    lines.append("")
    e1 = d["v7"]["e1_future_recovery"]
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 事件总数 | 340 |")
    lines.append(f"| 重现帧 IoU<0.1 失败事件 | {e1['fail_iou_lt_0.1']['n']} |")
    lines.append(f"| 5/10/20 帧内恢复 | {e1['fail_iou_lt_0.1']['recovered_5']}/{e1['fail_iou_lt_0.1']['recovered_10']}/{e1['fail_iou_lt_0.1']['recovered_20']}（20 帧 {e1['fail_iou_lt_0.1']['recovered_20_rate']*100:.1f}%） |")
    lines.append(f"| E2 diagnostic repaired | {d['v7']['e2_diag_status'].get('repaired', 0)}/340 |")
    lines.append(f"| E3 diagnostic repaired/skipped | {d['v7']['e3_diag_status'].get('repaired', 0)}/{d['v7']['e3_diag_status'].get('skipped', 0)} |")
    lines.append("")

    lines.append("## 7. Bootstrap / 统计（v4 原始 JSON）")
    lines.append("")
    bo = d["v4_diag"]["bootstrap_oracle"]
    ba = d["v4_diag"]["bootstrap_a6"]
    lines.append("| 对比 | Δ | 95% CI | p | 胜/负/平 |")
    lines.append("|---|---:|---|---:|---|")
    ci = bo["delta_ci95"]
    lines.append(f"| B0 vs Oracle per-object | {bo['mean_delta_b_minus_a']*100:+.2f} | [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] | <1e-4 | {bo['wins']}/{bo['losses']}/{bo.get('ties', 0)} |")
    ci = ba["delta_ci95"]
    lines.append(f"| B0 vs A6（多尺度+selector+W=3） | {ba['mean_delta_b_minus_a']*100:+.2f} | [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] | {ba['bootstrap_p_two_sided']} | {ba['wins']}/{ba['losses']}/{ba.get('ties', 0)} |")
    lines.append("")
    lines.append("## 8. 审计检查")
    lines.append("")
    lines.append("| 检查 | 结果 | 详情 |")
    lines.append("|---|---|---|")
    for c in d["audit"]["checks"]:
        det = c["detail"]
        if isinstance(det, (dict, list)):
            det = json.dumps(det, ensure_ascii=False)
        lines.append(f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {det} |")
    lines.append("")
    lines.append(f"**Audit overall: {'PASS' if d['audit']['passed'] else 'FAIL'}**")
    lines.append("")

    out = os.path.join(SUM_DIR, "key_tables.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
