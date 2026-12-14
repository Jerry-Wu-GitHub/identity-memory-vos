import argparse
import json

import numpy as np


def block_cos(desc, anchor):
    cuts = np.cumsum((32, 32, 32, 64, 64, 64, 256, 256, 256))[:-1]
    a = np.split(desc, cuts)
    b = np.split(anchor, cuts)
    return np.array([float((x * y).sum()) for x, y in zip(a, b)], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    args = ap.parse_args()
    d = np.load(args.npz, allow_pickle=True)
    frames = d["frames"].astype(np.int64)
    objs = d["objs"].astype(np.int64)
    ious = d["ious"].astype(np.float32)
    preds = d["preds"].astype(np.float32)
    descs = d["descs"].astype(np.float32)
    anchors = json.loads(str(d["anchors"]))
    events = {}
    for i in range(len(frames)):
        events.setdefault((int(objs[i]), int(frames[i])), []).append(i)
    # compute per record block cosines to its object anchor
    bc = np.zeros((len(frames), 9), dtype=np.float32)
    for i in range(len(frames)):
        anchor = np.array(anchors[str(int(objs[i]))], dtype=np.float32)
        bc[i] = block_cos(descs[i], anchor)
    cues = {
        "bc_mean": bc.mean(1),
        "bc_min": bc.min(1),
        "bc_mask16": bc[:, 6],
        "bc_ring16": bc[:, 7],
        "bc_bbox16": bc[:, 8],
        "bc_mask16_plus_pred": bc[:, 6] + 0.2 * preds,
        "bc_mean_plus_pred": bc.mean(1) + 0.2 * preds,
        "pred": preds,
    }
    y = ious >= 0.5
    print("records", len(frames), "correct", int(y.sum()))

    def auc(x):
        order = np.argsort(x)
        ranks = np.empty(len(x), dtype=np.float64)
        ranks[order] = np.arange(len(x))
        pos = ranks[y]
        neg = ranks[~y]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float((pos.mean() - (len(neg) - 1) / 2) / len(neg))

    for name, x in cues.items():
        print("AUC", name, round(auc(x), 3))
        for k in [1, 3, 5, 10, 20]:
            hit = 0
            for key, idx in events.items():
                idx = sorted(idx, key=lambda i: x[i], reverse=True)[:k]
                if any(ious[i] >= 0.5 for i in idx):
                    hit += 1
            print("  top", k, "recall", round(hit / len(events), 3), hit, "/", len(events))
    print("per-event bc_mask16")
    for key, idx in sorted(events.items()):
        best = max(float(ious[i]) for i in idx)
        bi = max(idx, key=lambda i: bc[i, 6])
        print(key, "n", len(idx), "ceiling", round(best, 3),
              "top1_iou", round(float(ious[bi]), 3), "top1_bc", round(float(bc[bi, 6]), 3))


if __name__ == "__main__":
    main()
