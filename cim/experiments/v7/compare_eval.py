#!/usr/bin/env python3
"""Paired video-level comparison of two video_metrics.jsonl files."""
import argparse
import json

import numpy as np


def load(path):
    recs = {}
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("error") or not d.get("objects"):
            continue
        objs = d["objects"]
        jf = float(np.mean([o["J&F_new"] for o in objs]))
        rea = [o["reappear_J&F_new"] for o in objs if o.get("reappear_J&F_new") is not None]
        dis = [o["disappear_J&F_new"] for o in objs if o.get("disappear_J&F_new") is not None]
        recs[d["vid"]] = {
            "jf": jf,
            "reappear": float(np.mean(rea)) if rea else None,
            "disappear": float(np.mean(dis)) if dis else None,
        }
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--hard5", default="0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186")
    args = ap.parse_args()
    b = load(args.base)
    n = load(args.new)
    common = sorted(set(b) & set(n))
    hard5 = set(x.strip() for x in args.hard5.split(","))
    for name, sub in (("all", common), ("hard5", [v for v in common if v in hard5]),
                      ("non_hard5", [v for v in common if v not in hard5])):
        if not sub:
            continue
        dv = np.array([n[v]["jf"] - b[v]["jf"] for v in sub])
        wins = int((dv > 1e-6).sum())
        losses = int((dv < -1e-6).sum())
        ties = len(sub) - wins - losses
        worst = sorted([(round(float(n[v]["jf"] - b[v]["jf"]) * 100, 2), v) for v in sub])[:5]
        best = sorted([(round(float(n[v]["jf"] - b[v]["jf"]) * 100, 2), v) for v in sub])[-5:][::-1]
        rea_b = [b[v]["reappear"] for v in sub if b[v]["reappear"] is not None and n[v]["reappear"] is not None]
        rea_n = [n[v]["reappear"] for v in sub if b[v]["reappear"] is not None and n[v]["reappear"] is not None]
        dis_b = [b[v]["disappear"] for v in sub if b[v]["disappear"] is not None and n[v]["disappear"] is not None]
        dis_n = [n[v]["disappear"] for v in sub if b[v]["disappear"] is not None and n[v]["disappear"] is not None]
        print(json.dumps({
            "set": name, "n": len(sub),
            "base_jf": round(float(np.mean([b[v]["jf"] for v in sub])) * 100, 2),
            "new_jf": round(float(np.mean([n[v]["jf"] for v in sub])) * 100, 2),
            "delta_jf": round(float(dv.mean()) * 100, 2),
            "wins": wins, "losses": losses, "ties": ties,
            "n_drop_gt_5pt": int((dv < -0.05).sum()),
            "n_drop_gt_2pt": int((dv < -0.02).sum()),
            "worst": worst, "best": best,
            "base_reappear": round(float(np.mean(rea_b)) * 100, 2) if rea_b else None,
            "new_reappear": round(float(np.mean(rea_n)) * 100, 2) if rea_n else None,
            "delta_reappear": round(float(np.mean(np.array(rea_n) - np.array(rea_b))) * 100, 2) if rea_b else None,
            "base_disappear": round(float(np.mean(dis_b)) * 100, 2) if dis_b else None,
            "new_disappear": round(float(np.mean(dis_n)) * 100, 2) if dis_n else None,
            "delta_disappear": round(float(np.mean(np.array(dis_n) - np.array(dis_b))) * 100, 2) if dis_b else None,
        }, indent=1))


if __name__ == "__main__":
    main()
