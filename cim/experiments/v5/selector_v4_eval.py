import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import load_iver, make_geom, score_batch

BLOCK_SIZES = (32, 32, 32, 64, 64, 64, 256, 256, 256)
CUTS = np.cumsum(BLOCK_SIZES)[:-1]


def block_mean(desc, anchor):
    a = np.split(desc, CUTS)
    b = np.split(anchor, CUTS)
    return float(np.mean([float((x * y).sum()) for x, y in zip(a, b)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--selector", required=True)
    ap.add_argument("--iver-ckpt", default="/mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt")
    args = ap.parse_args()
    d = np.load(args.npz, allow_pickle=True)
    frames = d["frames"].astype(np.int64)
    objs = d["objs"].astype(np.int64)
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
    # iver score (0, pred geom)
    by_anchor = {}
    for i in range(len(frames)):
        key = (int(objs[i]), int(frames[i]))
        if key not in meta:
            continue
        oid = int(objs[i])
        anchor = np.array(anchors[str(oid)], dtype=np.float32)
        m = meta[f"{oid}:{frames[i]}"]
        geom = make_geom(float(areas[i]), float(m[3]), bboxes[i], cents[i], 0.0, float(preds[i]))
        by_anchor.setdefault(oid, []).append((i, anchor, geom))
    iver = np.zeros(len(frames), dtype=np.float32)
    for oid, rows in by_anchor.items():
        idx = [r[0] for r in rows]
        anchor = rows[0][1]
        geoms = np.stack([r[2] for r in rows])
        iver[idx] = score_batch(net, descs[idx], anchor, geoms, temperature=temp)
    # 11 features
    sel = json.load(open(args.selector))
    feats = []
    for i in range(len(frames)):
        oid = int(objs[i]); fi = int(frames[i]); key = f"{oid}:{fi}"
        if key not in meta:
            feats.append(None); continue
        m = meta[key]
        anchor = np.array(anchors[str(oid)], dtype=np.float32)
        area = float(areas[i]); aarea = float(m[3])
        ratio = area / max(aarea, 1e-9)
        w = float(bboxes[i][2] - bboxes[i][0])
        h = float(bboxes[i][3] - bboxes[i][1])
        cx, cy = float(cents[i][0]), float(cents[i][1])
        lx, ly = float(m[1]), float(m[2])
        dist = float(np.hypot(cx * 1920 - lx, cy * 1080 - ly) / 2200.0)
        p0 = block_mean(descs[i], anchor)
        f = [
            float(iver[i]), float(np.log(ratio + 1e-9)), float(abs(np.log(ratio + 1e-9))),
            float(np.log10(area + 1e-12)), float(obj_scores[i]), float(iou_heads[i]),
            p0, 0.0, float(np.log(w + 1e-6)), float(np.log(h + 1e-6)), dist,
        ]
        feats.append(f)
    good = [i for i in range(len(frames)) if feats[i] is not None]
    X = np.array([feats[i] for i in good], dtype=np.float32)
    mean = np.array(sel["scaler_mean"], dtype=np.float32)
    scale = np.array(sel["scaler_scale"], dtype=np.float32)
    coef = np.array(sel["coef"], dtype=np.float32)
    z = ((X - mean) / scale) @ coef + float(sel["intercept"])
    p = 1.0 / (1.0 + np.exp(-z))
    score = np.zeros(len(frames), dtype=np.float32)
    score[good] = p
    events = {}
    for i in range(len(frames)):
        events.setdefault((int(objs[i]), int(frames[i])), []).append(i)
    y = ious >= 0.5
    print("selector features shape", X.shape, "score mean", float(score[good].mean()))

    def auc(x):
        order = np.argsort(x)
        ranks = np.empty(len(x), dtype=np.float64)
        ranks[order] = np.arange(len(x))
        pos = ranks[y]
        neg = ranks[~y]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float((pos.mean() - (len(neg) - 1) / 2) / len(neg))

    print("AUC v4selector", round(auc(score), 4))
    for k in [1, 3, 5, 10, 20]:
        hit = 0
        for key, idx in events.items():
            idx = sorted(idx, key=lambda i: score[i], reverse=True)[:k]
            if any(ious[i] >= 0.5 for i in idx):
                hit += 1
        print("top", k, "recall", round(hit / len(events), 3), hit, "/", len(events))
    for key, idx in sorted(events.items()):
        bi = max(idx, key=lambda i: score[i])
        print(key, "ceiling", round(float(max(ious[i] for i in idx)), 3),
              "top1_iou", round(float(ious[bi]), 3), "p", round(float(score[bi]), 3))


if __name__ == "__main__":
    main()
