#!/usr/bin/env python3
"""Diagnostics for a trained IVer checkpoint.

Usage:
  python iver/eval_iver.py --ckpt results/v2/iver_v0/iver.pt \
    --cache-dir data/iver_cache \
    --split-json data/splits/train_pool_split.json \
    --manifest data/splits/train_pool_manifest.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.iverlib import IVer, INPUT_DIM  # noqa: E402
from train_iver import load_split, load_split_data, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--neg-dir", default="")
    ap.add_argument("--extra-cache", default="")
    ap.add_argument("--extra-neg-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = IVer(dim=int(ck.get("input_dim", INPUT_DIM)), hidden=int(ck.get("hidden", 256)))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    T = float(ck.get("temperature", 1.0))

    manifest = json.load(open(args.manifest))
    jf_by_vid = {v["vid"]: v["jf"] for v in manifest["videos"]}
    tr_videos, va_videos = load_split(args.split_json)
    va, _ = load_split_data(args.cache_dir, va_videos, jf_by_vid, args.neg_dir)
    X = torch.as_tensor(va["X"], dtype=torch.float32)
    with torch.inference_mode():
        logit, _ = model(X)
    p = torch.sigmoid(logit / T).numpy()
    y, st = va["y"], va["stype"]
    report = {"val": metrics(y, p, "val_")}

    def thresh_table(mask, name):
        sel = mask & ((y == 0) | (y == 1))
        good = sel & (y == 1)
        bad = sel & (y == 0)
        out = {}
        if good.sum() and bad.sum():
            out["good_p_q05"] = float(np.quantile(p[good], 0.05))
            out["good_p_q10"] = float(np.quantile(p[good], 0.10))
            out["bad_p_q50"] = float(np.quantile(p[bad], 0.50))
            out["bad_p_q90"] = float(np.quantile(p[bad], 0.90))
            for th in [0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
                out[f"th{th}_recall_bad"] = float((p[bad] < th).mean())
                out[f"th{th}_fpr_good"] = float((p[good] < th).mean())
        report[name] = out

    thresh_table(st == 0, "default")
    thresh_table(st == 5, "candidate")
    report["default_type_auroc"] = metrics(y[st == 0], p[st == 0], "default_")
    report["candidate_type_auroc"] = metrics(y[st == 5], p[st == 5], "candidate_")

    if args.extra_cache:
        import glob
        vids = [os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(args.extra_cache, "*.npz"))]
        ex, _ = load_split_data(args.extra_cache, vids, jf_by_vid, args.extra_neg_dir)
        Xe = torch.as_tensor(ex["X"], dtype=torch.float32)
        with torch.inference_mode():
            le, _ = model(Xe)
        pe = torch.sigmoid(le / T).numpy()
        report["extra"] = metrics(ex["y"], pe, "extra_")
        vids_arr = ex["vid"]
        per_video = {}
        for v in sorted(set(vids_arr.tolist())):
            m = vids_arr == v
            per_video[v] = {
                "n": int(m.sum()),
                "default_p_mean": float(pe[m & (ex["stype"] == 0)].mean()) if (m & (ex["stype"] == 0)).any() else None,
                "default_wrong_p_mean": float(pe[m & (ex["stype"] == 0) & (ex["y"] == 0)].mean()) if (m & (ex["stype"] == 0) & (ex["y"] == 0)).any() else None,
                "default_good_p_mean": float(pe[m & (ex["stype"] == 0) & (ex["y"] == 1)].mean()) if (m & (ex["stype"] == 0) & (ex["y"] == 1)).any() else None,
                "cand_pos_max_p": float(pe[m & (ex["stype"] == 5) & (ex["y"] == 1)].max()) if (m & (ex["stype"] == 5) & (ex["y"] == 1)).any() else None,
            }
        report["per_video"] = per_video

    print(json.dumps(report, indent=2))
    if args.out:
        json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()


