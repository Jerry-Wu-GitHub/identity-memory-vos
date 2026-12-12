#!/usr/bin/env python3
"""Paired bootstrap CI and win/loss analysis between two evaluated tags.

Example:
  python bootstrap.py --a /mnt/workspace/cv_group/cim/results/dev_b1_rcms \
      --b /mnt/workspace/cv_group/cim/results/dev_b2_cim_v1 \
      --videos /mnt/workspace/cv_group/cim/data/splits/s1_dev.json \
      --n 10000 --seed 42 --out /mnt/workspace/cv_group/cim/results/pair_b1_b2_s1.json
"""

import argparse
import json
import os

import numpy as np


def load_video_scores(path):
    recs = {}
    with open(os.path.join(path, "video_metrics.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error") is not None or not d.get("objects"):
                continue
            recs[d["vid"]] = {
                "JF": float(np.mean([o["J&F_new"] for o in d["objects"]])),
                "n_objects": d["num_objects"],
            }
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--videos", default=None, help="optional json list of video ids")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a = load_video_scores(args.a)
    b = load_video_scores(args.b)
    common = sorted(set(a) & set(b))
    if args.videos:
        with open(args.videos) as f:
            vids = json.load(f)
        if isinstance(vids, dict):
            vids = vids.get("videos", [])
        common = [v for v in common if v in set(vids)]
    if not common:
        raise SystemExit("no common videos")

    xa = np.array([a[v]["JF"] for v in common])
    xb = np.array([b[v]["JF"] for v in common])
    delta = xb - xa
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(common), size=(args.n, len(common)))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_two = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    wins = int((delta > 0).sum())
    losses = int((delta < 0).sum())
    ties = int((np.abs(delta) < 1e-12).sum())
    from scipy.stats import binomtest

    sign_p = binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue if wins + losses else 1.0
    report = {
        "a": args.a,
        "b": args.b,
        "num_videos": len(common),
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "mean_delta_b_minus_a": float(delta.mean()),
        "delta_ci95": [float(lo), float(hi)],
        "bootstrap_p_two_sided": float(p_two),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": float(sign_p),
        "n_bootstrap": args.n,
        "seed": args.seed,
        "per_video_delta": {v: float(d) for v, d in zip(common, delta)},
    }
    top = sorted(zip(common, delta), key=lambda t: t[1])
    report["worst5"] = [{"vid": v, "delta": float(d)} for v, d in top[:5]]
    report["best5"] = [{"vid": v, "delta": float(d)} for v, d in top[-5:][::-1]]
    print(json.dumps({k: v for k, v in report.items() if k != "per_video_delta"}, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
