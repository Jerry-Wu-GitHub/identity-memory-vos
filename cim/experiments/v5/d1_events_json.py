import argparse
import json
import os
from collections import defaultdict

import numpy as np


ABSENCE_BUCKETS = [
    ("1", lambda n: n == 1),
    ("2-4", lambda n: 2 <= n <= 4),
    ("5-9", lambda n: 5 <= n <= 9),
    ("10-29", lambda n: 10 <= n <= 29),
    (">=30", lambda n: n >= 30),
]
AREA_BUCKETS = [
    ("<0.5%", lambda a: a < 0.005),
    ("0.5-2%", lambda a: 0.005 <= a < 0.02),
    (">=2%", lambda a: a >= 0.02),
]


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    st = d["stype"].astype(np.int64)
    fr = d["frame"].astype(np.int64)
    ob = d["obj"].astype(np.int64)
    iou = d["iou"].astype(np.float64)
    iou_head = d["iou_head"].astype(np.float64)
    area = d["area"].astype(np.float64)
    cand = defaultdict(list)
    for i in range(len(st)):
        if int(st[i]) == 5:
            cand[(int(ob[i]), int(fr[i]))].append(
                {
                    "iou": float(iou[i]),
                    "iou_head": float(iou_head[i]),
                    "area": float(area[i]),
                }
            )
    gt_area = {}
    for i in range(len(st)):
        if int(st[i]) == 1:
            gt_area[(int(ob[i]), int(fr[i]))] = float(area[i])
    return cand, gt_area


def event_metrics(cand, gt_area, oid, t, window, iou_thr):
    n_cand = n_correct = 0
    best_iou = 0.0
    top1 = None
    for u in range(t - window, t + window + 1):
        for c in cand.get((oid, u), []):
            n_cand += 1
            if c["iou"] >= iou_thr:
                n_correct += 1
            if c["iou"] > best_iou:
                best_iou = c["iou"]
            if top1 is None or c["iou_head"] > top1["iou_head"]:
                top1 = c
    exact = cand.get((oid, t), [])
    exact_correct = [c for c in exact if c["iou"] >= iou_thr]
    return {
        "n_cand": n_cand,
        "n_correct": n_correct,
        "trigger_exact": bool(len(exact) > 0),
        "trigger_win": bool(n_cand > 0),
        "any_correct_exact": bool(len(exact_correct) > 0),
        "any_correct_win": bool(n_correct > 0),
        "best_iou": float(best_iou),
        "top1_iou": float(top1["iou"]) if top1 else None,
        "top1_iou_head": float(top1["iou_head"]) if top1 else None,
        "top1_correct": bool(top1 and top1["iou"] >= iou_thr),
    }


def summarize(rows):
    n = len(rows)
    out = {"events": n}
    if n == 0:
        return out
    for key in [
        "trigger_exact",
        "trigger_win",
        "any_correct_exact",
        "any_correct_win",
        "top1_correct",
    ]:
        out[key] = int(sum(1 for r in rows if r[key]))
        out[key + "_rate"] = out[key] / n
    out["n_cand_mean"] = float(np.mean([r["n_cand"] for r in rows]))
    out["n_correct_mean"] = float(np.mean([r["n_correct"] for r in rows]))
    wc = [r for r in rows if r["n_cand"] > 0]
    out["events_with_cand"] = len(wc)
    if wc:
        out["any_correct_given_cand"] = float(
            np.mean([r["any_correct_win"] for r in wc])
        )
        out["top1_correct_given_cand"] = float(
            np.mean([r["top1_correct"] for r in wc])
        )
    out["best_iou_mean"] = float(np.mean([r["best_iou"] for r in rows]))
    out["best_iou_median"] = float(np.median([r["best_iou"] for r in rows]))

    def bucket_stats(name, buckets):
        res = {}
        for label, fn in buckets:
            sub = [r for r in rows if fn(r[name])]
            if not sub:
                continue
            res[label] = {
                "n": len(sub),
                "trigger_win_rate": float(np.mean([r["trigger_win"] for r in sub])),
                "any_correct_win_rate": float(
                    np.mean([r["any_correct_win"] for r in sub])
                ),
                "any_correct_exact_rate": float(
                    np.mean([r["any_correct_exact"] for r in sub])
                ),
                "best_iou_mean": float(np.mean([r["best_iou"] for r in sub])),
            }
        return res

    out["by_absence"] = bucket_stats("absence", ABSENCE_BUCKETS)
    out["by_area"] = bucket_stats("area", AREA_BUCKETS)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.events_json) as f:
        ev = json.load(f)
    events = ev["events"] if isinstance(ev, dict) else ev
    by_vid = defaultdict(list)
    for e in events:
        by_vid[e["vid"]].append(e)

    cache = {}

    def get_vid(vid):
        if vid not in cache:
            p = os.path.join(args.npz_dir, vid + ".npz")
            if not os.path.exists(p):
                cache[vid] = None
            else:
                cache[vid] = load_npz(p)
        return cache[vid]

    rows = []
    missing = 0
    for vid, evs in sorted(by_vid.items()):
        pair = get_vid(vid)
        if pair is None:
            missing += len(evs)
            continue
        cand, gt_area = pair
        for e in evs:
            oid = int(e["oid"])
            t = int(e["reappear_frame"])
            m = event_metrics(cand, gt_area, oid, t, args.window, args.iou_thr)
            m.update(
                {
                    "vid": vid,
                    "oid": oid,
                    "frame": t,
                    "absence": int(e["absent_len"]),
                    "area": float(e["area_at_reappear"]),
                    "baseline_iou": float(e.get("iou_at_reappear", 0.0)),
                }
            )
            rows.append(m)

    for w in [0, 1, 2, 3, 5]:
        if w == args.window:
            continue
        wrows = []
        for vid, evs in sorted(by_vid.items()):
            pair = get_vid(vid)
            if pair is None:
                continue
            cand, gt_area = pair
            for e in evs:
                oid = int(e["oid"])
                t = int(e["reappear_frame"])
                m = event_metrics(cand, gt_area, oid, t, w, args.iou_thr)
                m["absence"] = int(e["absent_len"])
                m["area"] = float(e["area_at_reappear"])
                wrows.append(m)
        print(f"WINDOW {w}: {json.dumps(summarize(wrows))}")

    summary = summarize(rows)
    summary.update(
        {
            "window": args.window,
            "iou_thr": args.iou_thr,
            "events_json": args.events_json,
            "missing_events": int(missing),
        }
    )
    print(json.dumps(summary, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "events": rows}, f, indent=1)
        print("WROTE", args.out)


if __name__ == "__main__":
    main()
