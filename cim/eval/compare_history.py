#!/usr/bin/env python3
"""H1.5-4 acceptance: compare a new FP16 B0 run against the historical BF16
baseline on common videos. Pass if video-level mean |delta J&F| < 0.05 and
<=5% of videos exceed 0.05 (reported regardless).

Usage:
  python compare_history.py \
    --new /mnt/workspace/cv_group/cim/results/dev_b0_zs_l \
    --history /mnt/workspace/cv_group/cim/eval_baseline/results/video_metrics.jsonl \
    --videos /mnt/workspace/cv_group/cim/data/splits/s1_dev.json \
             /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
    --out /mnt/workspace/cv_group/cim/results/h1p5_b0_vs_history.json
"""

import argparse
import json
import os

import numpy as np


def load_jsonl(path):
    recs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error") is not None or not d.get("objects"):
                continue
            recs[d["vid"]] = {
                "JF": float(np.mean([o["J&F_new"] for o in d["objects"]])),
                "length": d["length"],
                "num_objects": d["num_objects"],
            }
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="results dir with video_metrics.jsonl")
    ap.add_argument("--history", required=True)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    new = load_jsonl(os.path.join(args.new, "video_metrics.jsonl"))
    hist = load_jsonl(args.history)
    vids = sorted(set(new) & set(hist))
    if args.videos:
        wanted = set()
        for path in args.videos:
            with open(path) as f:
                v = json.load(f)
            if isinstance(v, dict):
                v = v.get("videos", [])
            wanted.update(v)
        vids = [v for v in vids if v in wanted]
    if not vids:
        raise SystemExit("no common videos")
    deltas = np.array([new[v]["JF"] - hist[v]["JF"] for v in vids])
    report = {
        "new": args.new,
        "history": args.history,
        "num_common": len(vids),
        "mean_delta": float(deltas.mean()),
        "mean_abs_delta": float(np.abs(deltas).mean()),
        "max_abs_delta": float(np.abs(deltas).max()),
        "n_gt_005": int((np.abs(deltas) > 0.05).sum()),
        "frac_gt_005": float((np.abs(deltas) > 0.05).mean()),
        "passed": bool(np.abs(deltas).mean() < 0.05),
        "worst10": [
            {"vid": v, "delta": float(new[v]["JF"] - hist[v]["JF"]), "length": new[v]["length"]}
            for v in sorted(vids, key=lambda x: -abs(new[x]["JF"] - hist[x]["JF"]))[:10]
        ],
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
