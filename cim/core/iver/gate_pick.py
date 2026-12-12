#!/usr/bin/env python3
"""Apply the video-level failure detector to stats and emit a flagged video list.

Usage:
  python iver/gate_pick.py --stats /tmp/stats.jsonl \
    --detector results/v2/gate_final/detector.json --threshold 0.5 \
    --out /tmp/flagged.json --scores-out /tmp/scores.jsonl
"""

import argparse
import json

import numpy as np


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
    ap.add_argument("--stats", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--empty-override", type=int, default=0)
    ap.add_argument("--empty-threshold", type=float, default=0.5)
    ap.add_argument("--empty-rate", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores-out", default="")
    args = ap.parse_args()

    det = json.load(open(args.detector))
    rows = [json.loads(l) for l in open(args.stats) if l.strip()]
    flagged = []
    scores = []
    for r in rows:
        p = score(r, det)
        scores.append({"vid": r["vid"], "p": p,
                       "b0_jf_hist": r.get("jf")})
        if p >= args.threshold or (
            args.empty_override
            and p >= args.empty_threshold
            and r.get("empty_rate", 0.0) > args.empty_rate
        ):
            flagged.append(r["vid"])
    flagged = sorted(flagged)
    json.dump(flagged, open(args.out, "w"))
    if args.scores_out:
        with open(args.scores_out, "w") as f:
            for s in scores:
                f.write(json.dumps(s) + "\n")
    print(f"FLAGGED {len(flagged)}/{len(rows)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
