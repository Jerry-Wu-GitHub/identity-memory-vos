#!/usr/bin/env python3
"""Export per-video crowding stats from a competitor cache for B's S1 filter.

Outputs CSV columns:
  video, n_targets, mean_area_pct, mean_n_amg, mean_n_candidates, mean_gt,
  mean_sim_top1, mean_sim_mean, min_sim_top1, max_sim_top1

Usage:
  python crowding_report.py --cache out --out s1_crowding.csv --videos s1.json
"""

import argparse
import csv
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/mnt/workspace/cv_group/cim/mining/out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", default=None, help="json list to filter")
    ap.add_argument("--check-cache", default=None, help="second cache to add crop1 columns")
    args = ap.parse_args()

    wanted = None
    if args.videos:
        wanted = set(json.load(open(args.videos)))

    rows = []
    comp_dir = os.path.join(args.cache, "competitors")
    for fn in sorted(os.listdir(comp_dir)):
        if not fn.endswith(".json"):
            continue
        v = fn[:-5]
        if wanted is not None and v not in wanted:
            continue
        d = json.load(open(os.path.join(comp_dir, fn)))
        h, w = d["frame_size"]
        area_pct, n_amg, n_cand, n_gt, sim1, simm = [], [], [], [], [], []
        for oid, t in d["targets"].items():
            area_pct.append(100.0 * t["area"] / (h * w))
            n_amg.append(t["n_amg_proposals"])
            n_cand.append(t["crowding"]["n_candidates"])
            n_gt.append(t["n_gt_instances"])
            sim1.append(t["crowding"]["sim_top1"] or 0.0)
            simm.append(t["crowding"]["sim_mean"] or 0.0)
        row = {
            "video": v,
            "n_targets": len(area_pct),
            "mean_area_pct": round(float(np.mean(area_pct)), 4),
            "mean_n_amg": round(float(np.mean(n_amg)), 2),
            "mean_n_candidates": round(float(np.mean(n_cand)), 2),
            "mean_gt": round(float(np.mean(n_gt)), 2),
            "mean_sim_top1": round(float(np.mean(sim1)), 4),
            "mean_sim_mean": round(float(np.mean(simm)), 4),
            "min_sim_top1": round(float(np.min(sim1)), 4),
            "max_sim_top1": round(float(np.max(sim1)), 4),
        }
        if args.check_cache:
            p2 = os.path.join(args.check_cache, "competitors", fn)
            if os.path.exists(p2):
                d2 = json.load(open(p2))
                row["mean_n_candidates_crop1"] = round(
                    float(np.mean([t["crowding"]["n_candidates"] for t in d2["targets"].values()])), 2
                )
                row["mean_sim_top1_crop1"] = round(
                    float(np.mean([t["crowding"]["sim_top1"] or 0 for t in d2["targets"].values()])), 4
                )
        rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if not rows:
        raise SystemExit("no rows")
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out, len(rows), "videos")


if __name__ == "__main__":
    main()
