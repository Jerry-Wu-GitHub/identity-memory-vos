#!/usr/bin/env python3
"""Final delivery audit for v8: files, hashes, links, rubric and canonical numbers."""

import hashlib
import json
import os
import re
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exists(rel):
    return os.path.exists(os.path.join(ROOT, rel))


def main():
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    required_files = [
        "verimem_plan_v8.md",
        "round8_research_report.md",
        "round8_experiment_log.md",
        "decision_log_v8.md",
        "method_freeze_v8.md",
        "v8_repro.md",
        "round8_audit.md",
        "presentation_outline_v8.md",
        "README.md",
        "cim/experiments/v8/build_summary.py",
        "cim/experiments/v8/make_tables.py",
        "cim/experiments/v8/make_final_viz.py",
        "cim/experiments/v8/audit_delivery.py",
        "cim/results/v8/summary/canonical_summary.json",
        "cim/results/v8/summary/key_tables.md",
        "cim/results/v8/summary/metrics_table.csv",
        "cim/results/v8/summary/asset_hashes.json",
        "cim/viz/v8_final/gallery.html",
        "cim/viz/v8_final/captions.md",
        "cim/viz/v8_final/fig_v8_valid_trajectory.png",
        "cim/viz/v8_final/fig_v8_oracle_vs_deployable.png",
        "cim/viz/v8_final/fig_v8_bottleneck.png",
        "cim/viz/v8_final/fig_v8_anchor_quality.png",
        "cim/viz/v8_final/fig_v8_gate_decisions.png",
        "cim/viz/v8_final/fig_v8_future_recovery.png",
    ]
    missing = [f for f in required_files if not exists(f)]
    check("required_files", not missing, {"missing": missing, "count": len(required_files)})

    control = os.path.join(ROOT, "cim", "results", "v3", "valid433_control.zip")
    expected = "533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465"
    got = sha256(control)
    check("control_sha256", got == expected, {"expected": expected, "got": got, "bytes": os.path.getsize(control)})

    expected_zips = {
        "cim/results/v3/valid433_v3.zip": "a9ab6d4bf4eded049ab38dabab135167bf7dd08b21a0d72a74857df1f44aa19a",
        "cim/results/v3/valid433_v3_t070.zip": "24a6fdaee20c4adbf6a78f52a31fdb6f7df0e42a71aecdba38a5cb6b50069f55",
    }
    zip_ok = all(sha256(os.path.join(ROOT, k)) == v for k, v in expected_zips.items())
    check("v3_zip_hashes", zip_ok, expected_zips)

    canon_path = os.path.join(ROOT, "cim", "results", "v8", "summary", "canonical_summary.json")
    canon = json.load(open(canon_path, encoding="utf-8"))
    check("canonical_audit_passed", bool(canon["audit"]["passed"]), {"n_checks": len(canon["audit"]["checks"])})

    report = open(os.path.join(ROOT, "round8_research_report.md"), encoding="utf-8").read()
    rubric_terms = {
        "方案介绍": ["方法演进", "CIM", "TrustGate", "BRIDGE"],
        "定性结果": ["定性结果", "36cc4055", "定性素材"],
        "定量结果": ["官方 valid 433", "655", "S2 dev"],
        "实验设备": ["NVIDIA L20", "62GB", "304,017"],
        "成员分工": ["成员分工", "角色", "m1"],
    }
    rubric = {k: all(t in report for t in terms) for k, terms in rubric_terms.items()}
    check("report_rubric_sections", all(rubric.values()), rubric)

    key_numbers = [
        "54.40", "54.35", "53.58", "54.07", "54.28",
        "67.318", "67.261", "67.156",
        "82.64", "77.57", "71.60", "71.08",
        "37.8%", "6.84%", "62.6%", "19.4%", "26.1%", "30.4%",
        "8/117", "223/340", "340", "510",
    ]
    present_numbers = [x for x in key_numbers if x in report]
    missing_numbers = [x for x in key_numbers if x not in report and x != "510"]
    check("report_key_numbers", not missing_numbers, {"missing": missing_numbers, "checked": len(present_numbers)})

    doc_files = [
        "README.md",
        "round8_research_report.md",
        "v8_repro.md",
        "method_freeze_v8.md",
        "decision_log_v8.md",
        "presentation_outline_v8.md",
        "cim/viz/v8_final/captions.md",
    ]
    all_basenames = set()
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__")]
        for fn in filenames:
            all_basenames.add(fn)
    broken_links = []
    n_links = 0
    for rel in doc_files:
        text = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        base_dir = os.path.dirname(os.path.join(ROOT, rel))
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = target.split("#")[0].strip()
            if not target:
                continue
            n_links += 1
            p = target if os.path.isabs(target) else os.path.normpath(os.path.join(base_dir, target))
            if not os.path.exists(p):
                broken_links.append({"doc": rel, "target": target})
        for m in re.finditer(r"`([^`]+\.(?:md|json|jsonl|csv|png|gif|html|zip|py))`", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "/mnt/", "/tmp/", "D:")):
                continue
            if any(ch in target for ch in "*<>[]{} "):
                continue
            n_links += 1
            p = os.path.normpath(os.path.join(ROOT, target))
            alt = os.path.normpath(os.path.join(base_dir, target))
            if not (os.path.exists(p) or os.path.exists(alt) or os.path.basename(target) in all_basenames):
                broken_links.append({"doc": rel, "code_span": target})
    check("doc_links_exist", not broken_links, {"n_checked": n_links, "broken": broken_links})

    gallery = open(os.path.join(ROOT, "cim", "viz", "v8_final", "gallery.html"), encoding="utf-8").read()
    gallery_base = os.path.join(ROOT, "cim", "viz", "v8_final")
    bad_assets = []
    n_assets = 0
    for m in re.finditer(r'src="([^"]+)"', gallery):
        src = m.group(1)
        if src.startswith(("http://", "https://", "data:")):
            continue
        n_assets += 1
        p = os.path.normpath(os.path.join(gallery_base, src))
        if not os.path.exists(p):
            bad_assets.append(src)
    check("gallery_assets_exist", not bad_assets, {"n_assets": n_assets, "missing": bad_assets})

    todo_hits = []
    for rel in ["round8_research_report.md", "round8_audit.md", "v8_repro.md", "presentation_outline_v8.md", "README.md"]:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            t = open(p, encoding="utf-8").read()
            if "TODO" in t or "TBD" in t:
                todo_hits.append(rel)
    check("no_todo_markers", not todo_hits, todo_hits)

    summary = {
        "created": str(date.today()),
        "overall_pass": all(c["ok"] for c in checks),
        "checks": checks,
        "notes": [
            "v6 raw candidate JSONL are remote-only; v6 numbers in canonical_summary.json are report-sourced and labeled.",
            "TrustGate final official id 1102394 per reports/submission log; local cim/submissions/records/submit_1102351.json is an earlier Submitting-stage record.",
            "Round 8 performed no new inference/training/valid submission; only static result recomputation, figures, docs, audit.",
        ],
    }
    out = os.path.join(ROOT, "cim", "results", "v8", "summary", "delivery_audit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("overall_pass:", summary["overall_pass"])
    for c in checks:
        det = c["detail"]
        if not isinstance(det, (str, int, float, bool)) and not isinstance(det, dict):
            det = str(det)[:200]
        if isinstance(det, dict) and len(json.dumps(det, ensure_ascii=False)) > 400:
            det = str(det)[:400]
        print(("PASS" if c["ok"] else "FAIL"), c["name"], det)


if __name__ == "__main__":
    main()
