#!/usr/bin/env python3
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    args = ap.parse_args()
    d = json.load(open(args.probe))
    rows = d["events"]
    print("n", len(rows))
    weak = [r for r in rows if r["baseline_iou"] < 0.5]
    strong = [r for r in rows if r["baseline_iou"] >= 0.5]
    print("weak", len(weak), "strong", len(strong))

    def choose(r, srcs, key):
        cands = [(r["proposals"][s][key], s, r["proposals"][s]) for s in srcs if s in r["proposals"]]
        if not cands:
            return None
        return max(cands, key=lambda x: x[0])

    for name, sub in (("all", rows), ("weak", weak), ("strong", strong)):
        for key in ("iou_mask_prompt", "iou_point_bestpred", "iou_point_any"):
            for srcs, tag in (("last", "last"), ("first", "first"), ("last,first", "lf")):
                if isinstance(srcs, str):
                    srcs = srcs.split(",")
                vals = []
                correct = 0
                for r in sub:
                    c = choose(r, srcs, key)
                    if c is None:
                        continue
                    # use predicted score to choose among sources (pred_mask / pred_point)
                    score_key = "pred_mask" if key == "iou_mask_prompt" else "pred_point"
                    best = None
                    for s in srcs:
                        if s not in r["proposals"]:
                            continue
                        p = r["proposals"][s]
                        sc = p.get(score_key, 0.0)
                        if best is None or sc > best[0]:
                            best = (sc, p[key], s)
                    if best is None:
                        continue
                    vals.append(best[1])
                    if best[1] >= 0.5:
                        correct += 1
                print(f"{name} {key} src={tag}: n={len(vals)} top1_ge0.5={correct}/{len(vals)}={correct/max(len(vals),1):.3f} mean_iou={np.mean(vals) if vals else 0:.3f}")
    print("\nweak events:")
    for r in weak:
        ps = r["proposals"]
        lm = ps.get("last", {}).get("iou_mask_prompt", 0)
        fm = ps.get("first", {}).get("iou_mask_prompt", 0)
        lp = ps.get("last", {}).get("iou_point_bestpred", 0)
        fp = ps.get("first", {}).get("iou_point_bestpred", 0)
        print(r["vid"], "oid", r["oid"], "rf", r["rf"], "ta", r["ta"], "base", r["baseline_iou"], "last_m", lm, "first_m", fm, "last_p", lp, "first_p", fp)


if __name__ == "__main__":
    main()
