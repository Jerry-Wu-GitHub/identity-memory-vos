import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import load_iver, build_input, make_geom, neg_features

cache = sys.argv[1]
videos_json = sys.argv[2]
neg_dir = sys.argv[3]
out = sys.argv[4]
CKPT = "/mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt"
MODEL = "/mnt/workspace/cv_group/cim/results/v4/candidate_selector/selector.json"
net, temp, th = load_iver(CKPT)
m = json.load(open(MODEL))
mean = np.array(m["scaler_mean"], dtype=np.float32)
scale = np.array(m["scaler_scale"], dtype=np.float32)
coef = np.array(m["coef"], dtype=np.float32)
intercept = float(m["intercept"])

vids = json.load(open(videos_json))
rows = []
for vid in vids:
    p = os.path.join(cache, vid + ".npz")
    if not os.path.exists(p):
        continue
    d = np.load(p, allow_pickle=True)
    n = np.load(os.path.join(neg_dir, vid + ".npz"), allow_pickle=True)
    negs = {}
    for kk in range(len(n["obj"])):
        negs[int(n["obj"][kk])] = n["neg"][n["off"][kk]:n["off"][kk + 1]]
    anchors = {}
    for i in range(len(d["stype"])):
        if int(d["stype"][i]) == 4:
            anchors[int(d["obj"][i])] = i
    for i in range(len(d["stype"])):
        if int(d["stype"][i]) != 5:
            continue
        oid = int(d["obj"][i])
        if oid not in anchors:
            continue
        ai = anchors[oid]
        a = d["desc"][ai].astype(np.float32)
        area_a = float(d["area"][ai])
        g = make_geom(float(d["area"][i]), area_a, d["bbox"][i], d["centroid"][i],
                      float(d["obj_score"][i]), float(d["iou_head"][i]))
        nf = neg_features(d["desc"][i].astype(np.float32), a, negs.get(oid))
        x = build_input(d["desc"][i].astype(np.float32), a, g, nf)
        area = float(d["area"][i])
        lr = np.log((area + 1e-8) / (area_a + 1e-8))
        bw = float(d["bbox"][i][2] - d["bbox"][i][0])
        bh = float(d["bbox"][i][3] - d["bbox"][i][1])
        cx, cy = float(d["centroid"][i][0]), float(d["centroid"][i][1])
        ax, ay = float(d["centroid"][ai][0]), float(d["centroid"][ai][1])
        rows.append({"vid": vid, "obj": oid, "frame": int(d["frame"][i]),
                     "iou": float(d["iou"][i]), "x": x,
                     "extra": [lr, abs(lr), float(np.log10(area + 1e-8)),
                               float(d["obj_score"][i]), float(d["iou_head"][i]),
                               float(np.mean(x[1056:1065])), float(nf[0]),
                               float(np.log(bw + 1e-8)), float(np.log(bh + 1e-8)),
                               float(np.sqrt((cx - ax) ** 2 + (cy - ay) ** 2))]})
print("rows", len(rows), flush=True)
Xbase = torch.as_tensor(np.stack([r["x"] for r in rows])).cuda()
with torch.inference_mode():
    logit, _ = net(Xbase)
p_iver = torch.sigmoid(logit / temp).cpu().numpy().reshape(-1)
X = np.stack([np.concatenate([[p_iver[i]], r["extra"]]) for i, r in enumerate(rows)]).astype(np.float32)
z = (X - mean) / scale
p_sel = 1.0 / (1.0 + np.exp(-(z @ coef + intercept)))
y = np.array([1 if r["iou"] >= 0.5 else 0 for r in rows], dtype=np.int64)
print("pos", int(y.sum()), "rate", float(y.mean()))
print("iver AUC", roc_auc_score(y, p_iver) if len(np.unique(y)) > 1 else None)
print("sel AUC", roc_auc_score(y, p_sel) if len(np.unique(y)) > 1 else None)


def top1(p):
    groups = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        if k not in groups or p[i] > groups[k][0]:
            groups[k] = (p[i], r["iou"])
    chosen = [v[1] >= 0.5 for v in groups.values()]
    anypos = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        anypos[k] = anypos.get(k, False) or (r["iou"] >= 0.5)
    keys = list(groups.keys())
    prec = float(np.mean(chosen)) if chosen else 0.0
    rec = float(np.mean([chosen[i] for i, k in enumerate(keys) if anypos[k]])) if any(anypos.values()) else 0.0
    return {"groups": len(groups), "top1_precision": prec, "top1_recall": rec,
            "any_rate": float(np.mean([anypos[k] for k in keys])) if keys else 0.0}


def grouped(p):
    g = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        if k not in g or p[i] > g[k][0]:
            g[k] = (p[i], r["iou"])
    return g


def trig(p, t):
    g = grouped(p)
    anypos = {}
    for i, r in enumerate(rows):
        k = (r["vid"], r["obj"], r["frame"])
        anypos[k] = anypos.get(k, False) or (r["iou"] >= 0.5)
    sel = [v for v in g.values() if v[0] >= t]
    tp = sum(1 for v in sel if v[1] >= 0.5)
    pos_any = sum(1 for k in g if anypos[k] and g[k][0] >= t and g[k][1] >= 0.5)
    denom_any = sum(1 for k in g if anypos[k])
    return {"t": t, "triggered": len(sel),
            "precision": float(tp / max(len(sel), 1)),
            "recall": float(pos_any / max(denom_any, 1))}


res = {"iver_top1": top1(p_iver), "sel_top1": top1(p_sel),
       "iver_auc": float(roc_auc_score(y, p_iver)),
       "sel_auc": float(roc_auc_score(y, p_sel)),
       "iver_trig": [trig(p_iver, t) for t in [0.5, 0.6, 0.7, 0.8, 0.9]],
       "sel_trig": [trig(p_sel, t) for t in [0.5, 0.6, 0.7, 0.8, 0.9]]}
print(json.dumps(res, indent=1))
json.dump(res, open(out, "w"), indent=1)
