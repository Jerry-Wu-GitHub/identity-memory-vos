#!/usr/bin/env python3
"""Compute per-video inference-time failure-detector features from collect caches.

Usage:
  python iver/video_stats.py --ckpt results/v2/iver_d/iver.pt \
    --cache-dir data/iver_cache --neg-dir data/iver_neg \
    --videos data/splits/train_pool_628.json \
    --manifest data/splits/train_pool_manifest.json --out /tmp/pool_stats.jsonl
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.iverlib import IVer  # noqa: E402
from iver.train_iver import load_video_samples  # noqa: E402


def summarize(p, area, obj_score, iou_head, anchor_area, X):
    p = np.asarray(p, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    n = max(len(p), 1)
    out = {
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
        "anchor_area_mean": float(np.mean(anchor_area)) if len(anchor_area) else 0.0,
        "obj_score_mean": float(np.mean(obj_score)) if len(obj_score) else 0.0,
        "iou_head_mean": float(np.mean(iou_head)) if len(iou_head) else 0.0,
        "pos16_mean": float(np.mean(X[:, 1056 + 8])),
        "neg_max_mean": float(np.mean(X[:, 1075])),
        "neg_high_rate": float((X[:, 1075] >= 0.6).mean()),
    }
    out["empty_or_dark"] = float(((area <= 1e-8) | (p < 0.1)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--neg-dir", default="")
    ap.add_argument("--videos", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = IVer(dim=int(ck.get("input_dim", 1078)), hidden=int(ck.get("hidden", 256)))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    T = float(ck.get("temperature", 1.0))

    if args.videos:
        videos = json.load(open(args.videos))
    else:
        videos = sorted(
            os.path.splitext(os.path.basename(f))[0]
            for f in glob.glob(os.path.join(args.cache_dir, "*.npz"))
        )
    jf = {}
    if args.manifest:
        man = json.load(open(args.manifest))
        jf = {v["vid"]: v["jf"] for v in man["videos"]}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for i, vid in enumerate(videos):
        path = os.path.join(args.cache_dir, vid + ".npz")
        if not os.path.exists(path):
            continue
        s = load_video_samples(path, vid, jf, args.neg_dir, only_default=True)
        if s is None:
            continue
        X = np.asarray(s["X"], dtype=np.float32)
        with torch.inference_mode():
            logit, _ = model(torch.as_tensor(X))
        p = torch.sigmoid(logit / T).numpy()
        if len(p) == 0:
            continue
        row = {
            "vid": vid,
            "jf": float(jf.get(vid, float("nan"))),
            "n_objects": int(len(set(s["obj"].tolist()))),
        }
        row.update(summarize(p, s["area"], s["obj_score"], s["iou_head"], s["anchor_area"], X))
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{len(videos)}] {vid}", flush=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {len(rows)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
