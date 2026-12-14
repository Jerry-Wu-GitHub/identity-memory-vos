import argparse, json, math
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

SOURCES = ["grid_full", "grid_roi", "template", "default_refine"]


def load(paths):
    ev = []
    for p in paths:
        for line in open(p, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                ev.append(json.loads(line))
            except Exception:
                pass
    return ev


def event_arrays(e):
    c = e.get("cands") or []
    n = len(c)
    pred = np.array([x.get("pred_iou", 0.0) for x in c], dtype=np.float32)
    color = np.array([x.get("color_sim", 0.0) for x in c], dtype=np.float32)
    cdist = np.array([x.get("color_dist", 0.0) for x in c], dtype=np.float32)
    ar = np.array([x.get("area_ratio", 0.0) for x in c], dtype=np.float32)
    area = np.array([x.get("area", 0.0) for x in c], dtype=np.float32)
    dist = np.array([x.get("dist_norm", 0.0) for x in c], dtype=np.float32)
    ncc = np.array([x.get("ncc", 0.0) for x in c], dtype=np.float32)
    scale = np.array([x.get("scale", 0.0) for x in c], dtype=np.float32)
    iou = np.array([x.get("iou_gt", 0.0) for x in c], dtype=np.float32)
    src = np.array([SOURCES.index(x.get("source", "grid_full")) if x.get("source", "grid_full") in SOURCES else 0 for x in c], dtype=np.int32)
    return c, n, pred, color, cdist, ar, area, dist, ncc, scale, iou, src


def rank01(x, reverse=True):
    if len(x) == 0:
        return x
    order = np.argsort(-x if reverse else x)
    r = np.empty(len(x), dtype=np.float32)
    r[order] = np.arange(len(x), dtype=np.float32)
    return r / max(len(x) - 1, 1)


def zscore(x):
    if len(x) < 2:
        return np.zeros_like(x)
    return (x - x.mean()) / (x.std() + 1e-6)


def featurize(e):
    c, n, pred, color, cdist, ar, area, dist, ncc, scale, iou, src = event_arrays(e)
    if n == 0:
        return None, None
    r_pred = rank01(pred, True)
    r_color = rank01(color, True)
    r_dist = rank01(dist, False)
    r_ncc = rank01(ncc, True)
    r_ar = rank01(np.abs(np.log(np.clip(ar, 1e-6, 1e6))), False)
    z_pred, z_color, z_dist = zscore(pred), zscore(color), zscore(dist)
    max_pred, max_color, min_dist = pred.max(), color.max(), dist.min()
    mean_pred, std_pred = pred.mean(), pred.std()
    mean_color, std_color = color.mean(), color.std()
    med_area = np.median(area) if n else 0.0
    source_set = set(src.tolist())
    n_src = len(source_set)
    rows = []
    for i in range(n):
        same = src == src[i]
        rp_src = rank01(pred[same], True)[int((np.where(same)[0] == i).sum() * 0 + np.where(np.where(same)[0] == i)[0][0])] if same.sum() else 0.0
        rc_src = rank01(color[same], True)[int(np.where(np.where(same)[0] == i)[0][0])] if same.sum() else 0.0
        x = [
            pred[i], color[i], cdist[i] / 255.0,
            np.log(np.clip(ar[i], 1e-6, 1e6)), abs(np.log(np.clip(ar[i], 1e-6, 1e6))),
            math.log10(area[i] + 1e-9), dist[i], ncc[i], scale[i],
            r_pred[i], r_color[i], r_dist[i], r_ncc[i], r_ar[i], rp_src, rc_src,
            z_pred[i], z_color[i], z_dist[i],
            max_pred - pred[i], max_color - color[i], dist[i] - min_dist,
            0.5 * r_pred[i] + 0.5 * r_color[i],
            pred[i] / (max_pred + 1e-6), color[i] / (max_color + 1e-6),
            area[i] / (med_area + 1e-12), np.log(n + 1),
            mean_pred, std_pred, mean_color, std_color, float(n_src),
            float(e.get("absence", 0)),
        ] + [1.0 if src[i] == j else 0.0 for j in range(len(SOURCES))]
        rows.append(x)
    return np.asarray(rows, dtype=np.float32), iou


def build(events):
    X, y, groups, owner, local = [], [], [], [], []
    for e in events:
        x, yy = featurize(e)
        if x is None:
            continue
        X.append(x)
        y.append((yy >= 0.5).astype(np.int32))
        groups.append(np.full(len(x), e["vid"]))
        owner.append(np.full(len(x), len(owner)))
        local.append(np.arange(len(x), dtype=np.int64))
    return np.concatenate(X, 0), np.concatenate(y, 0), np.concatenate(groups, 0), np.concatenate(owner, 0), np.concatenate(local, 0)


def eval_scores(events, scores, threshold=None):
    top1 = top5 = committed = correct = 0
    for e, s in zip(events, scores):
        cands = e.get("cands") or []
        if not cands:
            continue
        iou = np.array([c.get("iou_gt", 0.0) for c in cands])
        order = np.argsort(-s)
        if iou[order[0]] >= 0.5: top1 += 1
        if (iou[order[:5]] >= 0.5).any(): top5 += 1
        if threshold is not None and s[order[0]] >= threshold:
            committed += 1
            if iou[order[0]] >= 0.5: correct += 1
    n = len(events)
    return {"n": n, "ceiling": int(sum(1 for e in events if any(c.get("iou_gt", 0) >= 0.5 for c in e.get("cands", [])))),
            "top1": top1, "top1_rate": top1 / max(n, 1), "top5": top5, "top5_rate": top5 / max(n, 1),
            "committed": committed, "commit_precision": correct / max(committed, 1)}


def fit_model(X, y, pos_weight=6.0, iters=250):
    w = np.where(y > 0, pos_weight, 1.0).astype(np.float32)
    clf = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    clf.fit(X, y, sample_weight=w)
    return clf


def scores_for(model, events):
    X, _, _, owner, local = build(events)
    p = model.predict_proba(X)[:, 1]
    out = []
    for i, e in enumerate(events):
        mask = owner == i
        out.append(p[mask])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--eval-jsonl", nargs="*", default=[])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=250)
    a = ap.parse_args()
    events = load(a.jsonl)
    print("train events", len(events), "videos", len(set(e["vid"] for e in events)), flush=True)
    X, y, groups, owner, local = build(events)
    print("samples", len(y), "pos", int(y.sum()), "rate", float(y.mean()), flush=True)
    # OOF
    oof = [np.zeros(len(e.get("cands") or []), dtype=np.float32) for e in events]
    gkf = GroupKFold(n_splits=a.folds)
    for tr, va in gkf.split(X, y, groups):
        clf = fit_model(X[tr], y[tr], iters=a.iters)
        p = clf.predict_proba(X[va])[:, 1]
        for idx, prob in zip(va, p):
            oof[owner[idx]][local[idx]] = prob
    print("OOF", eval_scores(events, oof), flush=True)
    for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        print("OOF th", th, eval_scores(events, oof, th), flush=True)
    if a.eval_jsonl:
        ev = load(a.eval_jsonl)
        clf = fit_model(X, y, iters=a.iters)
        sc = scores_for(clf, ev)
        print("TRANSFER", eval_scores(ev, sc), flush=True)
        for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            print("TRANSFER th", th, eval_scores(ev, sc, th), flush=True)


if __name__ == "__main__":
    main()
