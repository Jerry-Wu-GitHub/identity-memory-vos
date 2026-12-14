import argparse, json, math
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SOURCES = ["grid_full", "grid_roi", "template", "default_refine"]


def featurize_event(e):
    cands = e.get("cands") or []
    n = max(len(cands), 1)
    pred = np.array([c.get("pred_iou", 0.0) for c in cands], dtype=np.float32)
    color = np.array([c.get("color_sim", 0.0) for c in cands], dtype=np.float32)
    cdist = np.array([c.get("color_dist", 0.0) for c in cands], dtype=np.float32)
    ar = np.array([c.get("area_ratio", 0.0) for c in cands], dtype=np.float32)
    area = np.array([c.get("area", 0.0) for c in cands], dtype=np.float32)
    dist = np.array([c.get("dist_norm", 0.0) for c in cands], dtype=np.float32)
    ncc = np.array([c.get("ncc", 0.0) for c in cands], dtype=np.float32)
    scale = np.array([c.get("scale", 0.0) for c in cands], dtype=np.float32)
    iou = np.array([c.get("iou_gt", 0.0) for c in cands], dtype=np.float32)
    src = np.array([SOURCES.index(c.get("source", "grid_full")) if c.get("source", "grid_full") in SOURCES else 0 for c in cands], dtype=np.int32)

    def rank(x, reverse=True):
        order = np.argsort(-x if reverse else x)
        r = np.empty(len(x), dtype=np.float32)
        r[order] = np.arange(len(x), dtype=np.float32)
        return r / max(len(x) - 1, 1)

    r_pred = rank(pred, True)
    r_color = rank(color, True)
    r_dist = rank(dist, False)
    r_arclose = rank(np.abs(np.log(np.clip(ar, 1e-6, None))), False)
    r_ncc = rank(ncc, True)

    rows = []
    for i, c in enumerate(cands):
        x = [
            pred[i], color[i], cdist[i] / 255.0, np.log(np.clip(ar[i], 1e-6, 1e6)),
            math.log10(area[i] + 1e-9), dist[i], ncc[i], scale[i],
            abs(math.log(np.clip(ar[i], 1e-6, 1e6))),
            r_pred[i], r_color[i], r_dist[i], r_arclose[i], r_ncc[i],
            float(e.get("absence", 0)), math.log10(n + 1),
        ] + [1.0 if src[i] == j else 0.0 for j in range(len(SOURCES))]
        rows.append(x)
    return np.asarray(rows, dtype=np.float32), iou, np.full(len(cands), e["vid"]), e


def load(jsonls, max_events=0):
    events = []
    for p in jsonls:
        for line in open(p, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    if max_events:
        events = events[:max_events]
    return events


def eval_scores(events, scores, threshold=None):
    top1 = top5 = committed = correct = 0
    for e, s in zip(events, scores):
        cands = e["cands"]
        iou = np.array([c.get("iou_gt", 0.0) for c in cands])
        order = np.argsort(-s)
        if len(order):
            if iou[order[0]] >= 0.5: top1 += 1
            if (iou[order[:5]] >= 0.5).any(): top5 += 1
        if threshold is not None and len(order) and s[order[0]] >= threshold:
            committed += 1
            if iou[order[0]] >= 0.5: correct += 1
    n = len(events)
    return {"n": n, "ceiling": int(sum(1 for e in events if any(c.get("iou_gt", 0) >= 0.5 for c in e["cands"]))),
            "top1": top1, "top1_rate": top1 / max(n, 1), "top5": top5, "top5_rate": top5 / max(n, 1),
            "committed": committed, "commit_precision": correct / max(committed, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--model", default="hgb")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-events", type=int, default=0)
    a = ap.parse_args()
    events = load(a.jsonl, a.max_events)
    print("events", len(events), "videos", len(set(e["vid"] for e in events)))
    X, y, groups, owner = [], [], [], []
    for e in events:
        xx, yy, gg, _ = featurize_event(e)
        if len(xx) == 0:
            continue
        X.append(xx); y.append(yy); groups.append(gg); owner.extend([e] * len(xx))
    X = np.concatenate(X, 0); y = (np.concatenate(y, 0) >= 0.5).astype(np.int32); groups = np.concatenate(groups, 0)
    print("samples", len(y), "pos", int(y.sum()), "pos_rate", float(y.mean()))
    gkf = GroupKFold(n_splits=a.folds)
    sample_event, sample_local = [], []
    for i, e in enumerate(events):
        for j in range(len(e["cands"])):
            sample_event.append(i)
            sample_local.append(j)
    sample_event = np.asarray(sample_event, dtype=np.int64)
    sample_local = np.asarray(sample_local, dtype=np.int64)
    oof = [np.zeros(len(e["cands"]), dtype=np.float32) for e in events]
    for train_idx, val_idx in gkf.split(X, y, groups):
        if a.model == "lr":
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        else:
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
        clf.fit(X[train_idx], y[train_idx])
        p = clf.predict_proba(X[val_idx])[:, 1]
        for idx, prob in zip(val_idx, p):
            oof[sample_event[idx]][sample_local[idx]] = prob
    print("OOF", eval_scores(events, oof))
    for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        print("OOF th", th, eval_scores(events, oof, th))

if __name__ == "__main__":
    main()
