#!/usr/bin/env python3
"""E1: future-recovery diagnostic for long disappearance / reappearance.

For every GT reappearance event in S2 dev, measure the baseline IoU at the
reappearance frame and whether the baseline recovers (IoU >= 0.5) within the
next W frames. This is a diagnostic on train-split data; GT is used only for
evaluation.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

HARD5 = {"0zp43ehc", "3k6x255n", "5s7d1x2b", "zlxq5x54", "e3dcd186"}


def frame_path(root, vid, idx):
    return os.path.join(root, vid, f"{idx:05d}.png")


def load_mask(path):
    return np.asarray(Image.open(path))


def pred_mask(p, oid):
    p = np.asarray(p)
    if p.max() > 1:
        return p == oid
    return p > 0


def iou_gt_pred(g, p):
    inter = np.logical_and(g, p).sum(dtype=np.int64)
    union = np.logical_or(g, p).sum(dtype=np.int64)
    return float(inter / union) if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json")
    ap.add_argument("--ann", default="/tmp/formal377/train/Annotations")
    ap.add_argument("--pred", default="/tmp/v4/a3_s2dev")
    ap.add_argument("--out", default="/mnt/workspace/cv_group/cim/results/v7/diag/future_recovery.json")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--validate", type=int, default=20)
    args = ap.parse_args()

    data = json.load(open(args.events))
    events = data["events"] if isinstance(data, dict) else data
    out_events = []
    max_diff = 0.0
    for i, e in enumerate(events):
        vid, oid, rf = e["vid"], int(e["oid"]), int(e["reappear_frame"])
        gp = frame_path(args.ann, vid, rf)
        pp = frame_path(args.pred, vid, rf)
        g = load_mask(gp) == oid
        p = pred_mask(load_mask(pp), oid)
        iou0 = iou_gt_pred(g, p)
        if i <= args.validate:
            max_diff = max(max_diff, abs(iou0 - float(e["iou_at_reappear"])))
        ious = [round(iou0, 5)]
        areas = [round(float(g.mean()), 8)]
        best_iou, best_step, best_frame = iou0, 0, rf
        for step in range(1, args.window + 1):
            t = rf + step
            gp = frame_path(args.ann, vid, t)
            pp = frame_path(args.pred, vid, t)
            if not (os.path.exists(gp) and os.path.exists(pp)):
                break
            g = load_mask(gp) == oid
            p = pred_mask(load_mask(pp), oid)
            iou = iou_gt_pred(g, p)
            area = float(g.mean())
            ious.append(round(iou, 5))
            areas.append(round(area, 8))
            if iou > best_iou:
                best_iou, best_step, best_frame = iou, step, t
        rec = {
            "vid": vid,
            "oid": oid,
            "reappear_frame": rf,
            "absent_len": int(e["absent_len"]),
            "area_at_reappear": round(float(e["area_at_reappear"]), 8),
            "iou_at_reappear": round(iou0, 5),
            "best_later_step": best_step,
            "best_later_frame": best_frame,
            "best_later_iou": round(best_iou, 5),
            "area_at_best_later": round(float(areas[best_step]), 8),
            "area_growth": round(float(areas[best_step] / max(float(areas[0]), 1e-12)), 3),
            "ious": ious,
            "areas": areas,
            "hard5": vid in HARD5,
        }
        for k in (5, 10, 20):
            rec[f"best_iou_after_{k}"] = round(max(ious[: min(len(ious), k + 1)]), 5)
            rec[f"recovered_{k}"] = bool(rec[f"best_iou_after_{k}"] >= 0.5)
        rec["failed_at_reappear"] = bool(iou0 < 0.1)
        rec["failed_0_3"] = bool(iou0 < 0.3)
        out_events.append(rec)

    def agg(evs):
        n = len(evs)
        if n == 0:
            return {"n": 0}
        d = {"n": n}
        for thr_name, key in (("fail_iou_lt_0.1", "failed_at_reappear"), ("fail_iou_lt_0.3", "failed_0_3")):
            fails = [x for x in evs if x[key]]
            d[thr_name] = {"n": len(fails)}
            for k in (5, 10, 20):
                rec = sum(1 for x in fails if x[f"recovered_{k}"])
                d[thr_name][f"recovered_{k}"] = rec
                d[thr_name][f"recovered_{k}_rate"] = round(rec / max(len(fails), 1), 4)
        d["any_recovered_20"] = sum(1 for x in evs if x["recovered_20"])
        d["mean_iou_at_reappear"] = round(float(np.mean([x["iou_at_reappear"] for x in evs])), 4)
        d["median_iou_at_reappear"] = round(float(np.median([x["iou_at_reappear"] for x in evs])), 4)
        d["mean_best_later_iou"] = round(float(np.mean([x["best_later_iou"] for x in evs])), 4)
        d["median_best_later_step"] = float(np.median([x["best_later_step"] for x in evs]))
        return d

    summary = {"all": agg(out_events)}
    for name, lo, hi in (("absent_1", 0, 1), ("absent_2_4", 2, 4), ("absent_5_9", 5, 9),
                         ("absent_10_29", 10, 29), ("absent_ge30", 30, 10**9)):
        evs = [x for x in out_events if lo <= x["absent_len"] <= hi]
        summary[name] = agg(evs)
    for name, lo, hi in (("area_lt_0.5pct", 0, 0.005), ("area_0.5_2pct", 0.005, 0.02),
                         ("area_ge_2pct", 0.02, 1.0)):
        evs = [x for x in out_events if lo <= x["area_at_reappear"] < hi]
        summary[name] = agg(evs)
    summary["hard5"] = agg([x for x in out_events if x["hard5"]])
    summary["non_hard5"] = agg([x for x in out_events if not x["hard5"]])
    summary["max_iou_meta_diff_first"] = round(max_diff, 5)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "events": out_events}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
