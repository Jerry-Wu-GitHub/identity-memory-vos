#!/usr/bin/env python3
"""D1/D4 diagnostics on S2 dev: reappear events + baseline pollution."""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

SPLIT = "/mnt/workspace/cv_group/cim/data/splits/s2_dev.json"
GT_ROOT = "/tmp/formal377/train/Annotations"
PRED_ROOT = "/tmp/formal/dev_base"
OUT_DIR = "/mnt/workspace/cv_group/cim/results/v4/diag"
os.makedirs(OUT_DIR, exist_ok=True)


def frame_name(i):
    return f"{i:05d}.png"


def load_gt(vid, i, cache):
    p = os.path.join(GT_ROOT, vid, frame_name(i))
    if p in cache:
        return cache[p]
    if not os.path.exists(p):
        cache[p] = None
        return None
    if len(cache) > 64:
        cache.clear()
    a = np.array(Image.open(p).convert("P"))
    cache[p] = a
    return a


def load_pred(vid, i, cache):
    p = os.path.join(PRED_ROOT, vid, frame_name(i))
    if p in cache:
        return cache[p]
    if not os.path.exists(p):
        cache[p] = None
        return None
    if len(cache) > 64:
        cache.clear()
    a = np.array(Image.open(p).convert("P"))
    cache[p] = a
    return a


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def main():
    videos = json.load(open(SPLIT))
    rows = []
    event_rows = []
    total_frames = 0
    total_objects = 0
    for vi, vid in enumerate(videos):
        gt_dir = os.path.join(GT_ROOT, vid)
        if not os.path.isdir(gt_dir):
            print(f"[skip] {vid}: no GT", flush=True)
            continue
        names = sorted(
            [f for f in os.listdir(gt_dir) if f.endswith(".png")],
            key=lambda x: int(os.path.splitext(x)[0]),
        )
        L = len(names)
        total_frames += L
        g0 = load_gt(vid, 0, {})
        if g0 is None:
            continue
        ids = [int(x) for x in np.unique(g0) if int(x) > 0]
        total_objects += len(ids)
        # visibility per object over eval frames
        vis = {oid: [] for oid in ids}
        areas = {oid: [] for oid in ids}
        gt_cache = {}
        for i in range(1, max(L - 1, 1)):
            g = load_gt(vid, i, gt_cache)
            if g is None:
                for oid in ids:
                    vis[oid].append(False)
                    areas[oid].append(0.0)
                continue
            H, W = g.shape
            for oid in ids:
                m = (g == oid)
                vis[oid].append(bool(m.any()))
                areas[oid].append(float(m.mean()))
        pred_cache = {}
        for oid in ids:
            v = np.asarray(vis[oid], dtype=bool)
            ar = np.asarray(areas[oid], dtype=np.float32)
            if v.size == 0:
                continue
            # run-length events on eval frames
            events = []
            i = 0
            while i < v.size:
                if not v[i]:
                    j = i
                    while j + 1 < v.size and not v[j + 1]:
                        j += 1
                    # absence [i, j]; reappear at j+1 if exists
                    if i > 0 and j + 1 < v.size and v[i - 1] and v[j + 1]:
                        events.append(
                            {
                                "event": "reappear",
                                "absent_start": i + 1,  # eval offset -> absolute frame
                                "absent_end": j + 1,
                                "absent_len": j - i + 1,
                                "reappear_frame": j + 2,
                                "area_at_reappear": float(ar[j + 1]),
                                "area_before": float(ar[i - 1]),
                            }
                        )
                    i = j + 1
                else:
                    i += 1
            # baseline stats during absence and at reappear
            pred_empty_absent = 0
            absent_count = 0
            reappear_ious = []
            for e in events:
                a0 = int(e["absent_start"])
                a1 = int(e["absent_end"])
                for i in range(a0, a1 + 1):
                    p = load_pred(vid, i, pred_cache)
                    if p is None:
                        continue
                    absent_count += 1
                    if not np.any(p == oid):
                        pred_empty_absent += 1
                r = int(e["reappear_frame"])
                p = load_pred(vid, r, pred_cache)
                g = load_gt(vid, r, gt_cache)
                if p is not None and g is not None:
                    io = iou(p == oid, g == oid)
                    reappear_ious.append(io)
                    event_rows.append(
                        {
                            "vid": vid,
                            "oid": oid,
                            "reappear_frame": r,
                            "absent_len": e["absent_len"],
                            "area_at_reappear": e["area_at_reappear"],
                            "iou_at_reappear": io,
                        }
                    )
            row = {
                "vid": vid,
                "length": L,
                "num_objects": len(ids),
                "n_reappear": len(events),
                "absence_mean": float(np.mean([e["absent_len"] for e in events])) if events else 0.0,
                "absence_max": int(max([e["absent_len"] for e in events])) if events else 0,
                "area_reappear_mean": float(np.mean([e["area_at_reappear"] for e in events])) if events else 0.0,
                "iou_reappear_mean": float(np.mean(reappear_ious)) if reappear_ious else None,
                "pred_empty_absent_rate": float(pred_empty_absent / absent_count) if absent_count else None,
            }
            rows.append(row)
        if (vi + 1) % 10 == 0:
            print(f"[{vi+1}/{len(videos)}] {vid} L={L} ids={ids} events={sum(r['n_reappear'] for r in rows if r['vid']==vid)}", flush=True)

    # aggregate
    n_re = sum(r["n_reappear"] for r in rows)
    abs_lens = [e["absent_len"] for e in event_rows]
    areas = [e["area_at_reappear"] for e in event_rows]
    ious = [e["iou_at_reappear"] for e in event_rows]
    # event buckets by absence length
    def bucket(n):
        if n <= 1:
            return "1"
        if n <= 4:
            return "2-4"
        if n <= 9:
            return "5-9"
        if n <= 29:
            return "10-29"
        return ">=30"

    buckets = defaultdict(list)
    for e in event_rows:
        buckets[bucket(e["absent_len"])].append(e)
    bucket_stats = {}
    for k in ["1", "2-4", "5-9", "10-29", ">=30"]:
        es = buckets.get(k, [])
        if not es:
            bucket_stats[k] = {"n": 0}
            continue
        ii = [e["iou_at_reappear"] for e in es if e["iou_at_reappear"] is not None]
        aa = [e["area_at_reappear"] for e in es]
        bucket_stats[k] = {
            "n": len(es),
            "iou_mean": float(np.mean(ii)) if ii else None,
            "iou_median": float(np.median(ii)) if ii else None,
            "frac_iou_lt_0_1": float(np.mean(np.array(ii) < 0.1)) if ii else None,
            "area_median": float(np.median(aa)) if aa else None,
            "videos": len(set(e["vid"] for e in es)),
        }
    agg = {
        "n_videos": len(videos),
        "n_objects": total_objects,
        "n_video_object_rows": len(rows),
        "n_unique_videos_with_reappear": len(set(e["vid"] for e in event_rows)),
        "total_frames": total_frames,
        "n_reappear_events": n_re,
        "absence_mean": float(np.mean(abs_lens)) if abs_lens else 0.0,
        "absence_median": float(np.median(abs_lens)) if abs_lens else 0.0,
        "absence_p90": float(np.percentile(abs_lens, 90)) if abs_lens else 0.0,
        "absence_max": int(max(abs_lens)) if abs_lens else 0,
        "area_reappear_mean": float(np.mean(areas)) if areas else 0.0,
        "area_reappear_median": float(np.median(areas)) if areas else 0.0,
        "frac_area_lt_0_5pct": float(np.mean(np.array(areas) < 0.005)) if areas else 0.0,
        "iou_reappear_mean": float(np.mean(ious)) if ious else 0.0,
        "iou_reappear_median": float(np.median(ious)) if ious else 0.0,
        "frac_iou_lt_0_1": float(np.mean(np.array(ious) < 0.1)) if ious else 0.0,
        "n_videos_with_reappear": len(set(e["vid"] for e in event_rows)),
        "pred_empty_absent_rate_mean": float(np.mean([r["pred_empty_absent_rate"] for r in rows if r["pred_empty_absent_rate"] is not None])),
        "by_absence_bucket": bucket_stats,
    }
    json.dump({"aggregate": agg, "videos": rows, "events": event_rows}, open(os.path.join(OUT_DIR, "s2dev_events.json"), "w"), indent=1)
    # top events by low IoU
    bad = sorted([e for e in event_rows if e["iou_at_reappear"] is not None], key=lambda x: x["iou_at_reappear"])[:40]
    json.dump(bad, open(os.path.join(OUT_DIR, "s2dev_reappear_worst.json"), "w"), indent=1)
    long_bad = sorted(
        [e for e in event_rows if e["iou_at_reappear"] is not None and e["absent_len"] >= 5],
        key=lambda x: x["iou_at_reappear"],
    )[:40]
    json.dump(long_bad, open(os.path.join(OUT_DIR, "s2dev_reappear_long_worst.json"), "w"), indent=1)
    print(json.dumps(agg, indent=1))
    print("long-absence worst 10:")
    for e in long_bad[:10]:
        print(e)


if __name__ == "__main__":
    main()
