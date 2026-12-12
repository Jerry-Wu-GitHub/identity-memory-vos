#!/usr/bin/env python3
"""Aggregate per-video stats from V-CIM timeline logs (stats-only baseline runs).

Usage:
  python iver/log_stats.py --logs-dir /tmp/v2/dev60/pred_stats/_vcim_logs \
    --out /tmp/v2/dev60/stats.jsonl [--videos list.json] [--manifest manifest.json]
"""

import argparse
import glob
import json
import os

import numpy as np

from gate_features import FEATURES


def summarize(timeline):
    arr = np.array([t for t in timeline], dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    # columns: frame, v_def, need, area, obj_score, iou_head, pos16, neg_max
    if arr.shape[1] < 8:
        pad = np.zeros((arr.shape[0], 8 - arr.shape[1]))
        arr = np.concatenate([arr, pad], axis=1)
    p = arr[:, 1]
    area = arr[:, 3]
    obj_score = arr[:, 4]
    iou_head = arr[:, 5]
    pos16 = arr[:, 6]
    neg_max = arr[:, 7]
    return {
        "n_default": int(len(p)),
        "p_mean": float(p.mean()),
        "p_min": float(p.min()),
        "p_q10": float(np.quantile(p, 0.10)),
        "p_q25": float(np.quantile(p, 0.25)),
        "p_q50": float(np.quantile(p, 0.50)),
        "p_q75": float(np.quantile(p, 0.75)),
        "frac_p_lt_005": float((p < 0.05).mean()),
        "frac_p_lt_010": float((p < 0.10).mean()),
        "frac_p_lt_020": float((p < 0.20).mean()),
        "frac_p_lt_035": float((p < 0.35).mean()),
        "frac_p_lt_050": float((p < 0.50).mean()),
        "empty_rate": float((area <= 1e-8).mean()),
        "tiny_rate": float((area < 0.005).mean()),
        "small_rate": float((area < 0.03).mean()),
        "area_mean": float(area.mean()),
        "obj_score_mean": float(obj_score.mean()),
        "iou_head_mean": float(iou_head.mean()),
        "pos16_mean": float(pos16.mean()),
        "neg_max_mean": float(neg_max.mean()),
        "neg_high_rate": float((neg_max >= 0.6).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--videos", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    jf = {}
    if args.manifest:
        man = json.load(open(args.manifest))
        jf = {v["vid"]: v["jf"] for v in man["videos"]}
    if args.videos:
        videos = json.load(open(args.videos))
    else:
        videos = sorted(
            os.path.basename(f)[:-5]
            for f in glob.glob(os.path.join(args.logs_dir, "*.json"))
            if not f.endswith("_presence.json")
        )

    rows = []
    for vid in videos:
        p = os.path.join(args.logs_dir, vid + ".json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        timeline = []
        for oid, v in d.items():
            timeline.extend(v.get("timeline", []))
        if not timeline:
            continue
        row = {"vid": vid, "jf": float(jf.get(vid, float("nan"))), "n_objects": int(len(d))}
        row.update(summarize(timeline))
        row["empty_or_dark"] = float(
            ((np.array([t[3] for t in timeline]) <= 1e-8)
             | (np.array([t[1] for t in timeline]) < 0.1)).mean()
        )
        rows.append(row)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {len(rows)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
