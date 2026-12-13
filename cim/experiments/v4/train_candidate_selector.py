import hashlib
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import load_iver, build_input, make_geom, neg_features, block_cosine

CACHE = "/mnt/workspace/cv_group/cim/data/iver_cache"
NEG = "/mnt/workspace/cv_group/cim/data/iver_neg"
SPLIT = "/mnt/workspace/cv_group/cim/data/splits/train_pool_split.json"
OUT = "/mnt/workspace/cv_group/cim/results/v4/candidate_selector"
os.makedirs(OUT, exist_ok=True)
CKPT = "/mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt"
net, temp, th = load_iver(CKPT)

split = json.load(open(SPLIT))
val_videos = split["verifier_val"]
# deterministic split of the verifier-val videos into selector train/val
def h(v):
    return hashlib.sha256(("sel:" + v).encode()).hexdigest()

val_videos = sorted(val_videos, key=h)
sel_tr = val_videos[:133]
sel_va = val_videos[133:]
print("selector train/val videos", len(sel_tr), len(sel_va))


def video_samples(vid):
    d = np.load(os.path.join(CACHE, vid + ".npz"), allow_pickle=True)
    n = np.load(os.path.join(NEG, vid + ".npz"), allow_pickle=True)
    negs = {}
    for k in range(len(n["obj"])):
        negs[int(n["obj"][k])] = n["neg"][n["off"][k]:n["off"][k + 1]]
    anchors = {}
    for i in range(len(d["stype"])):
        if int(d["stype"][i]) == 4:
            anchors[int(d["obj"][i])] = i
    rows = []
    for i in range(len(d["stype"])):
        if int(d["stype"][i]) != 5:
            continue
        oid = int(d["obj"][i])
        if oid not in anchors:
            continue
        ai = anchors[oid]
        a = d["desc"][ai].astype(np.float32)
        area_a = float(d["area"][ai])
        g = make_geom(
            float(d["area"][i]), area_a, d["bbox"][i], d["centroid"][i],
            float(d["obj_score"][i]), float(d["iou_head"][i]),
        )
        nf = neg_features(d["desc"][i].astype(np.float32), a, negs.get(oid))
        x = build_input(d["desc"][i].astype(np.float32), a, g, nf)
        p0 = block_cosine(d["desc"][i].astype(np.float32), a)
        area = float(d["area"][i])
        lr = np.log((area + 1e-8) / (area_a + 1e-8))
        bw = float(d["bbox"][i][2] - d["bbox"][i][0])
        bh = float(d["bbox"][i][3] - d["bbox"][i][1])
        cx, cy = float(d["centroid"][i][0]), float(d["centroid"][i][1])
        ax, ay = float(d["centroid"][ai][0]), float(d["centroid"][ai][1])
        rows.append(
            {
                "vid": vid,
                "obj": oid,
                "frame": int(d["frame"][i]),
                "iou": float(d["iou"][i]),
                "x": x,
                "feat_extra": [
                    lr,
                    abs(lr),
                    float(np.log10(area + 1e-8)),
                    float(d["obj_score"][i]),
                    float(d["iou_head"][i]),
                    float(p0),
                    float(nf[0]),
                    float(np.log(bw + 1e-8)),
                    float(np.log(bh + 1e-8)),
                    float(np.sqrt((cx - ax) ** 2 + (cy - ay) ** 2)),
                ],
            }
        )
    return rows


def build(vids):
    rows = []
    for k, v in enumerate(vids):
        rows.extend(video_samples(v))
        if (k + 1) % 30 == 0:
            print("loaded", k + 1, "videos, rows", len(rows), flush=True)
    Xbase = torch.as_tensor(np.stack([r["x"] for r in rows])).cuda()
    with torch.inference_mode():
        logit, _ = net(Xbase)
    p = torch.sigmoid(logit / temp).cpu().numpy().reshape(-1)
    X = np.stack(
        [np.concatenate([[p[i]], r["feat_extra"]]) for i, r in enumerate(rows)]
    ).astype(np.float32)
    y = np.array([1 if r["iou"] >= 0.5 else 0 for r in rows], dtype=np.int64)
    return rows, X, y, p


print("load selector train")
rows_tr, Xtr, ytr, ptr = build(sel_tr)
print("train rows", len(ytr), "pos", int(ytr.sum()))
print("load selector val")
rows_va, Xva, yva, pva = build(sel_va)
print("val rows", len(yva), "pos", int(yva.sum()))

scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xva_s = scaler.transform(Xva)
clf = LogisticRegression(
    class_weight="balanced", max_iter=5000, C=1.0, solver="lbfgs"
)
clf.fit(Xtr_s, ytr)
p_sel_tr = clf.predict_proba(Xtr_s)[:, 1]
p_sel_va = clf.predict_proba(Xva_s)[:, 1]
print("train AUC", roc_auc_score(ytr, p_sel_tr) if len(np.unique(ytr)) > 1 else None)
print("val AUC", roc_auc_score(yva, p_sel_va) if len(np.unique(yva)) > 1 else None)
print("iverD val AUC", roc_auc_score(yva, pva) if len(np.unique(yva)) > 1 else None)

def pr(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    return {
        "t": t,
        "pred": int(pred.sum()),
        "tp": tp,
        "prec": float(tp / max(int(pred.sum()), 1)),
        "rec": float(tp / max(int((y == 1).sum()), 1)),
    }

print("selector val PR")
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    print(pr(yva, p_sel_va, t))
print("iverD val PR")
for t in [0.5, 0.6, 0.7, 0.8]:
    print(pr(yva, pva, t))


def top1(rows, p):
    groups = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        if k not in groups or p[i] > groups[k][0]:
            groups[k] = (p[i], r["iou"])
    n = len(groups)
    chosen = [v[1] >= 0.5 for v in groups.values()]
    has_pos = [v[1] >= 0.5 for v in groups.values()]
    # groups with any correct candidate
    anypos = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        anypos[k] = anypos.get(k, False) or (r["iou"] >= 0.5)
    precision = float(np.mean(chosen)) if n else 0.0
    recall = float(np.mean([chosen[i] for i, k in enumerate(groups) if anypos[k]])) if any(anypos.values()) else 0.0
    return {"groups": n, "top1_precision": precision, "top1_recall": recall}

print("selector top1", top1(rows_va, p_sel_va))
print("iverD top1", top1(rows_va, pva))

feat_names = [
    "iver_d_score",
    "log_area_ratio",
    "abs_log_area_ratio",
    "log10_area",
    "obj_score",
    "iou_head",
    "p0_cos",
    "neg_max",
    "log_bbox_w",
    "log_bbox_h",
    "centroid_dist",
]
model = {
    "features": feat_names,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
    "train_videos": len(sel_tr),
    "val_videos": len(sel_va),
    "val_rows": int(len(yva)),
    "val_pos": int(yva.sum()),
    "val_auc": float(roc_auc_score(yva, p_sel_va)),
    "iver_val_auc": float(roc_auc_score(yva, pva)),
}
json.dump(model, open(os.path.join(OUT, "selector.json"), "w"), indent=1)
print("saved", os.path.join(OUT, "selector.json"))
