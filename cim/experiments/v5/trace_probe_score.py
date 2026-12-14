import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import load_iver, make_geom, score_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--iver-ckpt", default="/mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    d = np.load(args.npz, allow_pickle=True)
    frames = d["frames"].astype(np.int64)
    objs = d["objs"].astype(np.int64)
    points = d["points"].astype(np.int64)
    areas = d["areas"].astype(np.float32)
    bboxes = d["bboxes"].astype(np.float32)
    cents = d["cents"].astype(np.float32)
    preds = d["preds"].astype(np.float32)
    obj_scores = d["obj_scores"].astype(np.float32)
    iou_heads = d["iou_heads"].astype(np.float32)
    ious = d["ious"].astype(np.float32)
    descs = d["descs"].astype(np.float32)
    anchors = json.loads(str(d["anchors"]))
    meta = json.loads(str(d["meta"]))
    net, temp, _ = load_iver(args.iver_ckpt)
    out = []
    for i in range(len(frames)):
        oid = int(objs[i])
        fi = int(frames[i])
        key = f"{oid}:{fi}"
        if key not in meta:
            continue
        m = meta[key]
        anchor = np.array(anchors[str(oid)], dtype=np.float32)
        anchor_area = float(m[3])
        geom = make_geom(
            float(areas[i]), anchor_area, bboxes[i], cents[i],
            float(obj_scores[i]), float(iou_heads[i]),
        )
        out.append((i, anchor, geom))
    if not out:
        print("no records")
        return
    # group by anchor to batch score
    by_anchor = {}
    for i, anchor, geom in out:
        k = anchor.tobytes()
        by_anchor.setdefault(k, []).append((i, anchor, geom))
    iver = np.zeros(len(frames), dtype=np.float32)
    for k, rows in by_anchor.items():
        idx = [r[0] for r in rows]
        anchor = rows[0][1]
        geoms = np.stack([r[2] for r in rows])
        ps = score_batch(net, descs[idx], anchor, geoms, temperature=temp)
        iver[idx] = ps
    # analyze per event
    events = {}
    for i in range(len(frames)):
        key = (int(objs[i]), int(frames[i]))
        events.setdefault(key, []).append(i)
    all_idx = np.arange(len(frames))
    y = ious >= 0.5
    print("records", len(frames), "correct", int(y.sum()), "base", float(y.mean()))

    def auc(x):
        order = np.argsort(x)
        ranks = np.empty(len(x), dtype=np.float64)
        ranks[order] = np.arange(len(x))
        pos = ranks[y]
        neg = ranks[~y]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float((pos.mean() - (len(neg) - 1) / 2) / len(neg))

    for name, x in [
        ("iver", iver),
        ("pred", preds),
    ]:
        print("AUC", name, round(auc(x), 4))
        for k in [1, 3, 5, 10, 20]:
            hit = 0
            for key, idx in events.items():
                idx = sorted(idx, key=lambda i: x[i], reverse=True)[:k]
                if any(ious[i] >= 0.5 for i in idx):
                    hit += 1
            print("  top", k, "recall", round(hit / len(events), 3), hit, "/", len(events))
    # per-event best
    print("per-event")
    for key, idx in sorted(events.items()):
        best = max(float(ious[i]) for i in idx)
        bi = max(idx, key=lambda i: iver[i])
        bp = max(idx, key=lambda i: preds[i])
        print(
            key, "n", len(idx),
            "ceiling", round(best, 3),
            "iver_top1_iou", round(float(ious[bi]), 3),
            "iver_top", round(float(iver[bi]), 3),
            "pred_top1_iou", round(float(ious[bp]), 3),
            "pred_top", round(float(preds[bp]), 3),
        )
    if args.out:
        rows = [
            {
                "frame": int(frames[i]), "obj": int(objs[i]),
                "point": points[i].tolist(), "area": float(areas[i]),
                "pred_iou": float(preds[i]), "iou_gt": float(ious[i]),
                "iver": float(iver[i]),
            }
            for i in all_idx
        ]
        json.dump(rows, open(args.out, "w"))


if __name__ == "__main__":
    main()
