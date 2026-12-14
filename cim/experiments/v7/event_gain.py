#!/usr/bin/env python3
"""Per-event gain diagnostic for delayed-anchor repair outputs."""
import argparse
import json
import os

import numpy as np
from PIL import Image


def load_mask(path):
    return np.asarray(Image.open(path))


def pred_mask(p, oid):
    p = np.asarray(p)
    if p.max() > 1:
        return p == oid
    return p > 0


def iou(a, b):
    inter = np.logical_and(a, b).sum(dtype=np.int64)
    union = np.logical_or(a, b).sum(dtype=np.int64)
    return float(inter / union) if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json")
    ap.add_argument("--ann", default="/tmp/formal377/train/Annotations")
    ap.add_argument("--base", default="/tmp/v4/a3_s2dev")
    ap.add_argument("--repaired", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    evmeta = {}
    data = json.load(open(args.events))
    for e in (data["events"] if isinstance(data, dict) else data):
        evmeta[(e["vid"], int(e["oid"]), int(e["reappear_frame"]))] = e
    rows = []
    for line in open(args.log):
        r = json.loads(line)
        if r.get("status") != "repaired":
            continue
        vid, oid, rf, ta = r["vid"], int(r["oid"]), int(r["rf"]), int(r["ta"])
        d_base, d_rep = [], []
        for t in range(rf, ta + 1):
            g = load_mask(os.path.join(args.ann, vid, f"{t:05d}.png")) == oid
            pb = pred_mask(load_mask(os.path.join(args.base, vid, f"{t:05d}.png")), oid)
            pr = pred_mask(load_mask(os.path.join(args.repaired, vid, f"{t:05d}.png")), oid)
            d_base.append(iou(g, pb))
            d_rep.append(iou(g, pr))
        mb, mr = float(np.mean(d_base)), float(np.mean(d_rep))
        rows.append({
            "vid": vid, "oid": oid, "rf": rf, "ta": ta, "gap": ta - rf + 1,
            "base_iou_rf": round(d_base[0], 4), "rep_iou_rf": round(d_rep[0], 4),
            "base_mean_gap": round(mb, 4), "rep_mean_gap": round(mr, 4),
            "delta_mean_gap": round(mr - mb, 4), "delta_rf": round(d_rep[0] - d_base[0], 4),
        })
    if not rows:
        print("no repaired events")
        return
    n = len(rows)
    improved = sum(1 for x in rows if x["delta_mean_gap"] > 0.05)
    worsened = sum(1 for x in rows if x["delta_mean_gap"] < -0.05)
    flat = n - improved - worsened
    deltas = [x["delta_mean_gap"] for x in rows]
    deltas_rf = [x["delta_rf"] for x in rows]
    summary = {
        "n": n,
        "improved_gt_0.05": improved,
        "worsened_lt_-0.05": worsened,
        "flat": flat,
        "mean_delta_gap": round(float(np.mean(deltas)), 4),
        "median_delta_gap": round(float(np.median(deltas)), 4),
        "mean_delta_rf": round(float(np.mean(deltas_rf)), 4),
        "gap_len_mean": round(float(np.mean([x["gap"] for x in rows])), 2),
        "top_gains": sorted(rows, key=lambda x: -x["delta_mean_gap"])[:10],
        "top_losses": sorted(rows, key=lambda x: x["delta_mean_gap"])[:10],
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        json.dump({"summary": summary, "events": rows}, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
