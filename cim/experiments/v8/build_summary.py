#!/usr/bin/env python3
"""Recompute and freeze the canonical result tables for the v8 delivery report."""

import csv
import glob
import hashlib
import json
import os
from datetime import date

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "cim", "results", "v8", "summary")
EPS = 1e-6


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_eval(path):
    recs = {}
    for r in load_jsonl(path):
        if r.get("error") is not None or not r.get("objects"):
            continue
        recs[r["vid"]] = r
    video_rows = []
    objs = []
    for vid, d in recs.items():
        o = d["objects"]
        objs.extend(o)
        video_rows.append(
            {
                "vid": vid,
                "J": float(np.mean([x["J"] for x in o])),
                "F_new": float(np.mean([x["F_new"] for x in o])),
                "J&F_new": float(np.mean([x["J&F_new"] for x in o])),
                "disappear": float(np.mean([x["disappear_J&F_new"] for x in o if x.get("disappear_J&F_new") is not None]))
                if any(x.get("disappear_J&F_new") is not None for x in o)
                else None,
                "reappear": float(np.mean([x["reappear_J&F_new"] for x in o if x.get("reappear_J&F_new") is not None]))
                if any(x.get("reappear_J&F_new") is not None for x in o)
                else None,
            }
        )
    return {
        "n_videos": len(video_rows),
        "n_objects": len(objs),
        "video_level": {
            "J": float(np.mean([r["J"] for r in video_rows])),
            "F_new": float(np.mean([r["F_new"] for r in video_rows])),
            "J&F_new": float(np.mean([r["J&F_new"] for r in video_rows])),
            "disappear": float(np.mean([r["disappear"] for r in video_rows if r["disappear"] is not None])),
            "reappear": float(np.mean([r["reappear"] for r in video_rows if r["reappear"] is not None])),
        },
        "object_level": {
            "J": float(np.mean([x["J"] for x in objs])),
            "F_new": float(np.mean([x["F_new"] for x in objs])),
            "J&F_new": float(np.mean([x["J&F_new"] for x in objs])),
            "disappear": float(np.mean([x["disappear_J&F_new"] for x in objs if x.get("disappear_J&F_new") is not None])),
            "reappear": float(np.mean([x["reappear_J&F_new"] for x in objs if x.get("reappear_J&F_new") is not None])),
        },
        "_per_video": {r["vid"]: r["J&F_new"] for r in video_rows},
    }


def compare_eval(base_path, new_path):
    b = summarize_eval(base_path)
    n = summarize_eval(new_path)
    bv = b["_per_video"]
    nv = n["_per_video"]
    common = sorted(set(bv) & set(nv))
    deltas = {v: nv[v] - bv[v] for v in common}
    wins = sum(1 for d in deltas.values() if d > EPS)
    losses = sum(1 for d in deltas.values() if d < -EPS)
    ties = len(common) - wins - losses
    drop_2pt = sum(1 for d in deltas.values() if d < -0.02)
    best = sorted(deltas.items(), key=lambda x: -x[1])[:5]
    worst = sorted(deltas.items(), key=lambda x: x[1])[:3]
    return {
        "n_videos": len(common),
        "base": {k: v for k, v in b.items() if k != "_per_video"},
        "new": {k: v for k, v in n.items() if k != "_per_video"},
        "delta": {
            "video_J&F_new_pt": (n["video_level"]["J&F_new"] - b["video_level"]["J&F_new"]) * 100,
            "video_reappear_pt": (n["video_level"]["reappear"] - b["video_level"]["reappear"]) * 100,
            "video_disappear_pt": (n["video_level"]["disappear"] - b["video_level"]["disappear"]) * 100,
            "object_J&F_new_pt": (n["object_level"]["J&F_new"] - b["object_level"]["J&F_new"]) * 100,
            "object_reappear_pt": (n["object_level"]["reappear"] - b["object_level"]["reappear"]) * 100,
        },
        "wins_losses_ties": [wins, losses, ties],
        "n_drop_gt_2pt": drop_2pt,
        "best_videos": [{"vid": v, "delta_pt": round(d * 100, 2)} for v, d in best],
        "worst_videos": [{"vid": v, "delta_pt": round(d * 100, 2)} for v, d in worst],
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {
        "meta": {
            "created": str(date.today()),
            "status": "final delivery snapshot (round 8)",
            "best_valid_submission": 1104053,
            "best_valid_method": "control",
            "best_valid_J&F_new": 54.40,
            "note": "recomputed from local result files where available; v6 values are report-sourced because raw v6 candidates are remote-only",
        },
        "valid_submissions": [
            {"id": 1099071, "tag": "baseline_official_L_RCMS", "J&F": 54.33, "J": 52.36, "F_new": 56.29, "disappear": 66.51, "reappear": 32.84, "note": "pure self-push baseline; pipeline sanity", "source": "cim/submissions/submission_log.md"},
            {"id": 1099256, "tag": "CIM_v1_gate2", "J&F": 53.58, "J": 51.65, "F_new": 55.50, "disappear": 65.82, "reappear": 32.09, "note": "full-enable CIM; -0.75 vs baseline", "source": "cim/submissions/submission_log.md"},
            {"id": 1102402, "tag": "baseline_rerun", "J&F": 54.35, "J": 52.38, "F_new": 56.31, "disappear": 66.90, "reappear": 33.26, "note": "second safety baseline", "source": "verimem_experiment_report_v3.md"},
            {"id": 1102394, "tag": "TrustGate", "J&F": 54.07, "J": None, "F_new": None, "disappear": None, "reappear": None, "note": "gated CIM; -0.28 vs baseline", "source": "trustgate_cim_v2_report.md"},
            {"id": 1104039, "tag": "v3_accept05", "J&F": 54.28, "J": 52.32, "F_new": 56.25, "disappear": 66.33, "reappear": 32.73, "note": "6 switches net -0.12 vs same-run control", "source": "verimem_experiment_report_v3.md"},
            {"id": 1104065, "tag": "v3_accept07", "J&F": 54.35, "J": 52.38, "F_new": 56.32, "disappear": 66.33, "reappear": 32.93, "note": "2 switches; ties baseline", "source": "verimem_experiment_report_v3.md"},
            {"id": 1104053, "tag": "control_best", "J&F": 54.40, "J": 52.43, "F_new": 56.36, "disappear": 66.52, "reappear": 32.93, "note": "same run with 6 switches reverted to baseline; FINAL BEST", "source": "cim/submissions/submission_log.md"},
        ],
        "merged_655": {},
        "v4_s2dev": {},
        "v5_diag": {},
        "v6_report_only": {
            "no_gt_1200_events": 340,
            "no_gt_1200_any_correct": 213,
            "no_gt_1200_any_correct_rate": 0.626,
            "no_gt_default_failure_any_correct": "85/180 = 47.2%",
            "no_gt_hard5_any_correct": "15/23 = 65.2%",
            "gt_dedup_211_oof_top1": "136/211 = 64.5% (LEAKED, diagnostic only)",
            "gt_dedup_to_no_gt_hard5_top1": "1/23 = 4.3%",
            "no_gt_shard_a_oof_top1": "38/170 = 22.4%",
            "no_gt_A_to_B_top1": "33/170 = 19.4%",
            "no_gt_A_to_B_top5": "51/170 = 30.0%",
            "no_gt_A_to_hard5_top1": "3/23 = 13.0%",
            "dino_patch_best_top1": "6/23 = 26.1%",
            "source": "round6_research_report.md / cim/results/v6/README.md (raw v6 candidates are remote-only)",
        },
        "v7": {},
        "audit": {},
    }

    rows = load_jsonl(os.path.join(ROOT, "cim", "results", "v2", "merged", "merged_655_rows.jsonl"))
    gated = [r["cim"] if r["flag"] else r["b0"] for r in rows]
    rule_ok = sum(
        1
        for r in rows
        if ((r["p"] >= 0.55) or (r["p"] >= 0.50 and r["empty_rate"] > 0.5)) == bool(r["flag"])
    )
    buckets = {}
    for r in rows:
        b = r["b0"]
        key = "0-10" if b < 10 else "10-30" if b < 30 else "30-50" if b < 50 else "50-70" if b < 70 else "70-101"
        buckets.setdefault(key, []).append(r)
    summary["merged_655"] = {
        "n_unique": len(rows),
        "b0_mean": float(np.mean([r["b0"] for r in rows])),
        "cim_mean": float(np.mean([r["cim"] for r in rows])),
        "gated_mean": float(np.mean(gated)),
        "delta_gated_b0_pt": float(np.mean(gated) - np.mean([r["b0"] for r in rows])),
        "delta_gated_cim_pt": float(np.mean(gated) - np.mean([r["cim"] for r in rows])),
        "flags": int(sum(1 for r in rows if r["flag"])),
        "flag_rule_matches_rows": f"{rule_ok}/{len(rows)}",
        "buckets": {
            k: {
                "n": len(v),
                "b0_mean": float(np.mean([r["b0"] for r in v])),
                "cim_delta_pt": float(np.mean([r["cim"] - r["b0"] for r in v])),
                "gated_delta_pt": float(np.mean([(r["cim"] if r["flag"] else r["b0"]) - r["b0"] for r in v])),
            }
            for k, v in sorted(buckets.items())
        },
        "by_source": {},
        "source": "recomputed from cim/results/v2/merged/merged_655_rows.jsonl",
    }
    for r in rows:
        k = r["src"]
        summary["merged_655"]["by_source"].setdefault(k, []).append(r)
    summary["merged_655"]["by_source"] = {
        k: {
            "n": len(v),
            "b0_mean": float(np.mean([r["b0"] for r in v])),
            "cim_mean": float(np.mean([r["cim"] for r in v])),
            "gated_mean": float(np.mean([(r["cim"] if r["flag"] else r["b0"]) for r in v])),
            "flags": int(sum(1 for r in v if r["flag"])),
        }
        for k, v in sorted(summary["merged_655"]["by_source"].items())
    }

    v4_metrics = [
        "base_s2dev",
        "a3_s2dev",
        "a4_s2dev",
        "a5_s2dev",
        "a8_s2dev",
        "oracle_perobj",
        "oracle_min5",
        "oracle_allevent_allobj",
        "raw_only",
        "raw_full",
        "raw_only_t08",
        "raw_full_t08",
        "ms_sel_full",
        "a7_s2dev",
    ]
    base_path = os.path.join(ROOT, "cim", "results", "v4", "metrics", "base_s2dev.jsonl")
    for name in v4_metrics:
        path = os.path.join(ROOT, "cim", "results", "v4", "metrics", f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        s = summarize_eval(path)
        d_jf = (s["video_level"]["J&F_new"] - summarize_eval(base_path)["video_level"]["J&F_new"]) * 100
        summary["v4_s2dev"][name] = {
            "n_videos": s["n_videos"],
            "video_J&F_new_pt": s["video_level"]["J&F_new"] * 100,
            "video_J_pt": s["video_level"]["J"] * 100,
            "video_F_new_pt": s["video_level"]["F_new"] * 100,
            "video_disappear_pt": s["video_level"]["disappear"] * 100,
            "video_reappear_pt": s["video_level"]["reappear"] * 100,
            "object_J&F_new_pt": s["object_level"]["J&F_new"] * 100,
            "object_reappear_pt": s["object_level"]["reappear"] * 100,
            "delta_vs_base_pt": d_jf,
        }

    e1_path = os.path.join(ROOT, "cim", "results", "v7", "diag", "future_recovery.json")
    e1 = json.load(open(e1_path, encoding="utf-8"))
    e2 = compare_eval(
        base_path,
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "oracle_delayed_s2dev.jsonl"),
    )
    e3 = compare_eval(
        base_path,
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "self_anchor_s2dev.jsonl"),
    )
    e2_hard5 = compare_eval(
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "base_hard5.jsonl"),
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "oracle_delayed_hard5.jsonl"),
    )
    e3_hard5 = compare_eval(
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "base_hard5.jsonl"),
        os.path.join(ROOT, "cim", "results", "v7", "metrics", "self_anchor_hard5.jsonl"),
    )
    anchors = json.load(open(os.path.join(ROOT, "cim", "results", "v7", "proposals", "proposal_anchors_first_s2dev.json"), encoding="utf-8"))
    ev = anchors["events"]
    good = [e for e in ev if e.get("iou_gt_anchor", 0) >= 0.5]
    probe = json.load(open(os.path.join(ROOT, "cim", "results", "v7", "proposals", "proposal_probe_s2dev.json"), encoding="utf-8"))["summary"]
    diag_oracle = load_jsonl(os.path.join(ROOT, "cim", "results", "v7", "diag", "oracle_delayed_s2dev.jsonl"))
    diag_self = load_jsonl(os.path.join(ROOT, "cim", "results", "v7", "diag", "self_anchor_s2dev.jsonl"))

    summary["v7"] = {
        "e1_future_recovery": e1["summary"]["all"],
        "e2_oracle_delayed_s2dev": e2,
        "e3_self_anchor_s2dev": e3,
        "e2_oracle_delayed_hard5": e2_hard5,
        "e3_self_anchor_hard5": e3_hard5,
        "e2_diag_status": {s: sum(1 for r in diag_oracle if r.get("status") == s) for s in sorted(set(r.get("status") for r in diag_oracle))},
        "e3_diag_status": {s: sum(1 for r in diag_self if r.get("status") == s) for s in sorted(set(r.get("status") for r in diag_self))},
        "e4a_proposals_s2dev": {
            "probe_summary": probe,
            "saved_anchor_n": len(ev),
            "saved_anchor_good_n": len(good),
            "saved_anchor_good_rate": len(good) / len(ev),
            "saved_anchor_mean_iou": float(np.mean([e["iou_gt_anchor"] for e in ev])),
            "saved_anchor_good_events": [{"vid": e["vid"], "oid": e["oid"], "rf": e["rf"], "ta": e["ta"]} for e in good],
            "saved_anchor_pred_ge_0.8_n": sum(1 for e in ev if e.get("pred_mask", 0) >= 0.8),
            "saved_anchor_pred_ge_0.8_good_n": sum(1 for e in ev if e.get("pred_mask", 0) >= 0.8 and e.get("iou_gt_anchor", 0) >= 0.5),
        },
        "source": "recomputed from v7 metric JSONL / diag JSON / proposal JSON",
    }

    ev340 = json.load(open(os.path.join(ROOT, "cim", "results", "v5", "diag", "event_ceiling_ms_340.json"), encoding="utf-8"))["summary"]
    d3 = json.load(open(os.path.join(ROOT, "cim", "results", "v5", "diag", "d3_bank_hard.json"), encoding="utf-8"))["summary"]
    summary["v5_diag"] = {
        "event_ceiling_340": ev340,
        "hard5_bank_ceiling": d3,
        "d6_dino_best_top1": "7/23 = 30.4% (0.3*p + 1.0*dino, stride24)",
        "source": "recomputed/extracted from cim/results/v5/diag/*.json and round5_research_report.md",
    }

    summary["v4_diag"] = {
        "oracle_perobj": json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "oracle_perobj_analysis.json"), encoding="utf-8")),
        "ms_sel_full": json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "ms_sel_full_analysis.json"), encoding="utf-8")),
        "bootstrap_oracle": {k: v for k, v in json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "bootstrap_oracle_perobj.json"), encoding="utf-8")).items() if k != "per_video_delta"},
        "bootstrap_a6": {k: v for k, v in json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "bootstrap_ms_sel_full.json"), encoding="utf-8")).items() if k != "per_video_delta"},
        "multiscale_ceiling": {k: v for k, v in json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "s2dev_multiscale_ceiling.json"), encoding="utf-8")).items() if k != "per_video"},
        "single_scale_ceiling": json.load(open(os.path.join(ROOT, "cim", "results", "v4", "diag", "s2dev_candidate_ceiling.json"), encoding="utf-8")),
    }

    checks = []
    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
    check("v7_e1_recovered_20", e1["summary"]["all"]["fail_iou_lt_0.1"]["recovered_20"] == 68, e1["summary"]["all"]["fail_iou_lt_0.1"])
    check("v7_e2_video_jf_delta", abs(e2["delta"]["video_J&F_new_pt"] - 5.47) < 0.02, round(e2["delta"]["video_J&F_new_pt"], 3))
    check("v7_e2_reappear_delta", abs(e2["delta"]["video_reappear_pt"] - 16.85) < 0.02, round(e2["delta"]["video_reappear_pt"], 3))
    check("v7_e2_wlt", e2["wins_losses_ties"] == [90, 8, 2], e2["wins_losses_ties"])
    check("v7_e3_video_jf_delta", abs(e3["delta"]["video_J&F_new_pt"] - 0.59) < 0.02, round(e3["delta"]["video_J&F_new_pt"], 3))
    check("v7_e3_wlt", e3["wins_losses_ties"] == [45, 22, 33], e3["wins_losses_ties"])
    check("v7_e4a_saved_good", len(good) == 8 and len(ev) == 117, f"{len(good)}/{len(ev)}")
    check("v7_e2_diag_repaired", sum(1 for r in diag_oracle if r.get("status") == "repaired") == 340, len(diag_oracle))
    check("v7_e3_diag_repaired_skipped", (sum(1 for r in diag_self if r.get("status") == "repaired"), sum(1 for r in diag_self if r.get("status") != "repaired")) == (223, 117), summary["v7"]["e3_diag_status"])
    check("v4_base_72.09", abs(summary["v4_s2dev"]["base_s2dev"]["video_J&F_new_pt"] - 72.09) < 0.02, summary["v4_s2dev"]["base_s2dev"]["video_J&F_new_pt"])
    check("v4_oracle_82.64", abs(summary["v4_s2dev"]["oracle_perobj"]["video_J&F_new_pt"] - 82.64) < 0.03, summary["v4_s2dev"]["oracle_perobj"]["video_J&F_new_pt"])
    check("v4_a6_71.60", abs(summary["v4_s2dev"]["ms_sel_full"]["video_J&F_new_pt"] - 71.60) < 0.03, summary["v4_s2dev"]["ms_sel_full"]["video_J&F_new_pt"])
    check("v4_a7_71.08", abs(summary["v4_s2dev"]["a7_s2dev"]["video_J&F_new_pt"] - 71.08) < 0.03, summary["v4_s2dev"]["a7_s2dev"]["video_J&F_new_pt"])
    check("merged_655_gated_67.318", abs(summary["merged_655"]["gated_mean"] - 67.31796564016993) < 1e-9, summary["merged_655"]["gated_mean"])
    check("merged_655_rule", rule_ok == len(rows), f"{rule_ok}/{len(rows)}")
    summary["audit"]["checks"] = checks
    summary["audit"]["passed"] = all(c["ok"] for c in checks)

    out_json = os.path.join(OUT_DIR, "canonical_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    rows_csv = []
    for name, v in summary["v4_s2dev"].items():
        rows_csv.append({"set": "S2dev", "variant": name, "video_JF": round(v["video_J&F_new_pt"], 2), "delta_pt": round(v["delta_vs_base_pt"], 2), "reappear": round(v["video_reappear_pt"], 2)})
    for k in ["e2_oracle_delayed_s2dev", "e3_self_anchor_s2dev"]:
        v = summary["v7"][k]
        rows_csv.append({"set": "S2dev", "variant": k, "video_JF": round(v["new"]["video_level"]["J&F_new"] * 100, 2), "delta_pt": round(v["delta"]["video_J&F_new_pt"], 2), "reappear": round(v["new"]["video_level"]["reappear"] * 100, 2)})
    with open(os.path.join(OUT_DIR, "metrics_table.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "variant", "video_JF", "delta_pt", "reappear"])
        w.writeheader()
        w.writerows(rows_csv)

    asset_paths = [
        "cim/results/v3/valid433_control.zip",
        "cim/results/v3/valid433_v3.zip",
        "cim/results/v3/valid433_v3_t070.zip",
        "cim/results/v2/gate_final/detector.json",
        "cim/results/v2/iver_d/iver.pt",
        "cim/results/v2/merged/merged_655.json",
        "cim/results/v2/merged/merged_655_rows.jsonl",
        "cim/results/v4/candidate_selector/selector.json",
        "cim/results/v4/metrics/base_s2dev.jsonl",
        "cim/results/v4/metrics/oracle_perobj.jsonl",
        "cim/results/v4/metrics/ms_sel_full.jsonl",
        "cim/results/v4/diag/s2dev_multiscale_ceiling.json",
        "cim/results/v5/diag/event_ceiling_ms_340.json",
        "cim/results/v7/metrics/oracle_delayed_s2dev.jsonl",
        "cim/results/v7/metrics/self_anchor_s2dev.jsonl",
        "cim/results/v7/proposals/proposal_anchors_first_s2dev.json",
        "cim/results/v7/proposals/proposal_probe_s2dev.json",
        "cim/results/v8/summary/canonical_summary.json",
    ]
    hashes = {}
    for rel in asset_paths:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            hashes[rel] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    for doc in [
        "README.md",
        "round8_research_report.md",
        "verimem_plan_v8.md",
        "v8_repro.md",
        "presentation_outline_v8.md",
        "round8_audit.md",
    ]:
        p = os.path.join(ROOT, doc)
        if os.path.exists(p):
            hashes[doc] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    with open(os.path.join(OUT_DIR, "asset_hashes.json"), "w", encoding="utf-8") as f:
        json.dump({"created": str(date.today()), "files": hashes}, f, ensure_ascii=False, indent=2)

    print("wrote", out_json)
    print("audit passed:", summary["audit"]["passed"])
    for c in checks:
        print(("PASS" if c["ok"] else "FAIL"), c["name"], c["detail"])


if __name__ == "__main__":
    build()
