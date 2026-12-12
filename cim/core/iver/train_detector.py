#!/usr/bin/env python3
"""Train a video-level baseline-failure detector from per-video IVer stats.

Label: baseline video J&F < 30 (the regime where CIM v1 has positive expected
effect per the previous report). The detector is used to decide whether to run
CIM recovery for a whole video (video-level gating), avoiding frame-level
false switches.

Usage:
  python iver/train_detector.py --stats /tmp/pool_stats.jsonl \
    --split-json data/splits/train_pool_split.json --out results/v2/gate_v0
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.gate_features import FEATURES, SIMPLE_FEATURES  # noqa: E402

EXCLUDE = {"vid", "jf"}


def load_rows(path):
    rows = []
    for line in open(path):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def feature_names(rows, feature_set="all"):
    keys = set(rows[0].keys())
    base = SIMPLE_FEATURES if feature_set == "simple" else FEATURES
    return [k for k in base if k in keys]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--split-json", default="")
    ap.add_argument("--label-jf", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--fit-all", action="store_true", default=False)
    ap.add_argument("--feature-set", default="all", choices=["all", "simple"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.model_selection import train_test_split

    rows = load_rows(args.stats)
    by_vid = {r["vid"]: r for r in rows}
    feats = feature_names(rows, args.feature_set)
    all_v = [r["vid"] for r in rows]
    y_all = np.array([1.0 if by_vid[v]["jf"] < args.label_jf else 0.0 for v in all_v])
    if args.split_json:
        split = json.load(open(args.split_json))
        tr_v = [v for v in split["verifier_train"] if v in by_vid]
        va_v = [v for v in split["verifier_val"] if v in by_vid]
    else:
        tr_v, va_v = train_test_split(
            all_v, test_size=0.3, stratify=y_all, random_state=args.seed
        )
    print(f"rows={len(rows)} feats={len(feats)} train={len(tr_v)} val={len(va_v)}", flush=True)

    def xy(vids):
        X = np.array([[by_vid[v][k] for k in feats] for v in vids], dtype=np.float64)
        y = np.array([1.0 if by_vid[v]["jf"] < args.label_jf else 0.0 for v in vids])
        return X, y

    Xtr, ytr = xy(tr_v)
    Xva, yva = xy(va_v)
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=args.C, class_weight="balanced", max_iter=2000)
    clf.fit(scaler.transform(Xtr), ytr)
    p_tr = clf.predict_proba(scaler.transform(Xtr))[:, 1]
    p_va = clf.predict_proba(scaler.transform(Xva))[:, 1]
    report = {
        "features": feats,
        "label_jf": args.label_jf,
        "train": {"n": len(tr_v), "pos": int(ytr.sum()),
                  "auroc": float(roc_auc_score(ytr, p_tr)),
                  "auprc": float(average_precision_score(ytr, p_tr))},
        "val": {"n": len(va_v), "pos": int(yva.sum()),
                "auroc": float(roc_auc_score(yva, p_va)) if len(set(yva)) > 1 else None,
                "auprc": float(average_precision_score(yva, p_va)) if len(set(yva)) > 1 else None},
    }
    # threshold table on val
    table = {}
    for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = p_va >= th
        tp = int(((pred == 1) & (yva == 1)).sum())
        fp = int(((pred == 1) & (yva == 0)).sum())
        fn = int(((pred == 0) & (yva == 1)).sum())
        table[str(th)] = {
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "flagged": int(pred.sum()),
        }
    report["val_thresholds"] = table

    if args.fit_all:
        Xall, yall = xy(all_v)
        scaler = StandardScaler().fit(Xall)
        clf = LogisticRegression(C=args.C, class_weight="balanced", max_iter=2000)
        clf.fit(scaler.transform(Xall), yall)
        report["trained_on_all"] = True

    report["coef"] = {k: float(c) for k, c in zip(feats, clf.coef_[0])}
    report["intercept"] = float(clf.intercept_[0])
    report["mean"] = {k: float(m) for k, m in zip(feats, scaler.mean_)}
    report["std"] = {k: float(s) for k, s in zip(feats, scaler.scale_)}
    os.makedirs(args.out, exist_ok=True)
    json.dump(report, open(os.path.join(args.out, "detector.json"), "w"), indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

