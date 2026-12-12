#!/usr/bin/env python3
"""Merge TrustGate results across all evaluation sets into the unique-video view.

Usage:
  python iver/merge_sets.py --detector results/v2/gate_final/detector.json \
    --out results/v2/merged_655.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.gate_features import SIMPLE_FEATURES  # noqa: E402
from iver.simulate_gate import load_eval  # noqa: E402

ROOT = "/mnt/workspace/cv_group/cim"
L = "/mnt/workspace/lan/dev60_results"

SETS = [
    # name, stats, b0, cim, videos list (optional for stats)
    ("dev60", "/tmp/v2/dev60/stats.jsonl",
     "/tmp/v2/dev60/eval_dev_b0_v2/video_metrics.jsonl",
     "/tmp/v2/dev60/eval_dev_cim_v2/video_metrics.jsonl", None),
    ("s1_dev", "/tmp/v2/s1dev/stats.jsonl",
     "/tmp/v2/s1dev/eval_s1_b0/video_metrics.jsonl",
     "/tmp/v2/s1dev/eval_s1_cim_diag/video_metrics.jsonl", None),
    ("s1_test", "/tmp/v2/formal_stats/stats.jsonl",
     f"{L}/formal/eval_s1_test_base.csv", f"{L}/formal/eval_s1_test_cim.csv",
     f"{ROOT}/data/splits/s1_test.json"),
    ("s2_dev", "/tmp/v2/formal_stats/stats.jsonl",
     f"{L}/formal/eval_s2_dev_base.csv", f"{L}/formal/eval_s2_dev_cim.csv",
     f"{ROOT}/data/splits/s2_dev.json"),
    ("s2_test", "/tmp/v2/formal_stats/stats.jsonl",
     f"{L}/formal/eval_s2_test_base.csv", f"{L}/formal/eval_s2_test_cim.csv",
     f"{ROOT}/data/splits/s2_test.json"),
    ("test60b", "/tmp/v2/t60_stats/stats.jsonl",
     f"{L}/test60b/base.csv", f"{L}/test60b/cim_gate2.csv", None),
    ("rand200", "/tmp/v2/rand_stats/stats.jsonl",
     f"{L}/rand200/base.csv", f"{L}/rand200/cim_gate2.csv", None),
]


def load_stats(path):
    return {json.loads(l)["vid"]: json.loads(l) for l in open(path) if l.strip()}


def score(row, det):
    feats = det["features"]
    x = np.array([row[k] for k in feats], dtype=np.float64)
    mean = np.array([det["mean"][k] for k in feats], dtype=np.float64)
    std = np.array([det["std"][k] for k in feats], dtype=np.float64)
    coef = np.array([det["coef"][k] for k in feats], dtype=np.float64)
    z = ((x - mean) / std) @ coef + det["intercept"]
    return float(1.0 / (1.0 + np.exp(-z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--empty-threshold", type=float, default=0.5)
    ap.add_argument("--empty-rate", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    det = json.load(open(args.detector))
    stats_cache = {}
    rows = {}
    for name, spath, bpath, cpath, vpath in SETS:
        if spath not in stats_cache:
            stats_cache[spath] = load_stats(spath)
        st = stats_cache[spath]
        b0 = load_eval(bpath)
        cim = load_eval(cpath)
        vids = json.load(open(vpath)) if vpath else list(b0)
        for v in vids:
            if v not in st or v not in b0 or v not in cim:
                continue
            if v in rows:
                continue
            p = score(st[v], det)
            er = float(st[v].get("empty_rate", 0.0))
            flag = p >= args.threshold or (
                p >= args.empty_threshold and er > args.empty_rate
            )
            rows[v] = {
                "src": name, "p": p, "empty_rate": er, "flag": bool(flag),
                "b0": b0[v], "cim": cim[v],
            }
    vals = list(rows.values())
    b0m = np.mean([r["b0"] for r in vals])
    cm = np.mean([r["cim"] for r in vals])
    gm = np.mean([r["cim"] if r["flag"] else r["b0"] for r in vals])
    om = np.mean([max(r["b0"], r["cim"]) for r in vals])
    out = {
        "n_unique": len(vals),
        "b0": float(b0m), "cim": float(cm), "gated": float(gm),
        "oracle": float(om),
        "delta_gated_b0": float(gm - b0m),
        "delta_gated_cim": float(gm - cm),
        "delta_cim_b0": float(cm - b0m),
        "flags": int(sum(r["flag"] for r in vals)),
        "help_flagged": int(sum(1 for r in vals if r["flag"] and r["cim"] - r["b0"] > 0.01)),
        "harm_flagged": int(sum(1 for r in vals if r["flag"] and r["cim"] - r["b0"] < -0.01)),
        "buckets": {},
        "by_source": {},
    }
    edges = [(0, 10), (10, 30), (30, 50), (50, 70), (70, 101)]
    for lo, hi in edges:
        sel = [r for r in vals if lo <= r["b0"] < hi]
        if not sel:
            continue
        out["buckets"][f"{lo}-{hi}"] = {
            "n": len(sel),
            "b0": float(np.mean([r["b0"] for r in sel])),
            "cim_delta": float(np.mean([r["cim"] - r["b0"] for r in sel])),
            "gated_delta": float(np.mean(
                [(r["cim"] if r["flag"] else r["b0"]) - r["b0"] for r in sel])),
        }
    for name, _, _, _, _ in SETS:
        sel = [r for r in vals if r["src"] == name]
        if not sel:
            continue
        out["by_source"][name] = {
            "n": len(sel),
            "b0": float(np.mean([r["b0"] for r in sel])),
            "cim": float(np.mean([r["cim"] for r in sel])),
            "gated": float(np.mean([r["cim"] if r["flag"] else r["b0"] for r in sel])),
            "flags": int(sum(r["flag"] for r in sel)),
        }
    print(json.dumps(out, indent=2))
    json.dump(out, open(args.out, "w"), indent=2)
    with open(args.out.replace(".json", "_rows.jsonl"), "w") as f:
        for v, r in sorted(rows.items()):
            f.write(json.dumps({"vid": v, **r}) + "\n")


if __name__ == "__main__":
    main()
