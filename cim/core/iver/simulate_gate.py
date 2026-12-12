#!/usr/bin/env python3
"""Simulate video-level gating of CIM from detector scores.

Usage:
  python iver/simulate_gate.py --stats /tmp/v2/s1dev/stats.jsonl \
    --detector results/v2/gate_v0c/detector.json \
    --b0 /tmp/v2/s1dev/eval_s1_b0/video_metrics.jsonl \
    --cim /tmp/v2/s1dev/eval_s1_cim_diag/video_metrics.jsonl \
    --threshold 0.5
"""

import argparse
import json

import numpy as np


def load_eval(path):
    out = {}
    if path.endswith(".csv"):
        import csv

        for row in csv.DictReader(open(path)):
            vid = row.get("vid")
            try:
                jf = float(row.get("J&F_new"))
            except (TypeError, ValueError):
                continue
            out[vid] = jf * 100.0
        return out
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line)
        objs = d.get("objects") or []
        if objs:
            out[d["vid"]] = sum(o["J&F_new"] for o in objs) / len(objs) * 100.0
    return out


def score(stats, det):
    feats = det["features"]
    x = np.array([stats[k] for k in feats], dtype=np.float64)
    mean = np.array([det["mean"][k] for k in feats], dtype=np.float64)
    std = np.array([det["std"][k] for k in feats], dtype=np.float64)
    coef = np.array([det["coef"][k] for k in feats], dtype=np.float64)
    z = ((x - mean) / std) @ coef + det["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--b0", required=True)
    ap.add_argument("--cim", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--empty-override", type=int, default=0)
    ap.add_argument("--empty-threshold", type=float, default=0.5)
    ap.add_argument("--empty-rate", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    det = json.load(open(args.detector))
    stats = {}
    for line in open(args.stats):
        if line.strip():
            r = json.loads(line)
            stats[r["vid"]] = r
    b0 = load_eval(args.b0)
    cim = load_eval(args.cim)
    rows = []
    for v in b0:
        if v not in cim or v not in stats:
            continue
        p = score(stats[v], det)
        rows.append({"vid": v, "p": float(p), "b0": b0[v], "cim": cim[v],
                     "empty_rate": float(stats[v].get("empty_rate", 0.0))})
    if not rows:
        raise SystemExit("no common videos")

    def is_flag(r, th):
        return r["p"] >= th or (
            args.empty_override
            and r["p"] >= args.empty_threshold
            and r["empty_rate"] > args.empty_rate
        )
    b0m = np.mean([r["b0"] for r in rows])
    cm = np.mean([r["cim"] for r in rows])
    res = {"n": len(rows), "b0": float(b0m), "cim": float(cm)}
    for th in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9]:
        g = np.mean([r["cim"] if is_flag(r, th) else r["b0"] for r in rows])
        flagged = [r for r in rows if is_flag(r, th)]
        # gate precision vs "CIM better" and vs "baseline catastrophic"
        if flagged:
            tp_help = sum(1 for r in flagged if r["cim"] - r["b0"] > 0.01)
            tp_bad = sum(1 for r in flagged if r["b0"] < 30)
            prec_help = tp_help / len(flagged)
            prec_bad = tp_bad / len(flagged)
            gain = sum(max(r["cim"] - r["b0"], 0) for r in flagged) / len(flagged)
            loss = sum(max(r["b0"] - r["cim"], 0) for r in flagged) / len(flagged)
        else:
            prec_help = prec_bad = gain = loss = 0.0
        res[str(th)] = {
            "gated": float(g),
            "delta_vs_b0": float(g - b0m),
            "delta_vs_cim": float(g - cm),
            "flagged": len(flagged),
            "prec_help": prec_help,
            "prec_b0_bad": prec_bad,
            "mean_gain_on_flagged": gain,
            "mean_loss_on_flagged": loss,
        }
    oracle = np.mean([max(r["b0"], r["cim"]) for r in rows])
    res["oracle_best_per_video"] = float(oracle)
    res["oracle_delta_vs_b0"] = float(oracle - b0m)
    ranked = sorted(rows, key=lambda r: -r["p"])
    res["top15"] = [
        {"vid": r["vid"], "p": round(r["p"], 3),
         "b0": round(r["b0"], 2), "cim": round(r["cim"], 2)}
        for r in ranked[:15]
    ]
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)
        with open(args.out.replace(".json", "_rows.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
