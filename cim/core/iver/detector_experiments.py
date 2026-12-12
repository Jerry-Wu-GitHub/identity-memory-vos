#!/usr/bin/env python3
"""Compare video-level failure-detector variants on dev sets (offline).

Uses pool cache stats for training and stats-only logs for dev evaluation.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.gate_features import FEATURES  # noqa: E402
from iver.simulate_gate import load_eval  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-stats", required=True)
    ap.add_argument("--dev60-stats", required=True)
    ap.add_argument("--s1-stats", required=True)
    ap.add_argument("--dev60-b0", required=True)
    ap.add_argument("--dev60-cim", required=True)
    ap.add_argument("--s1-b0", required=True)
    ap.add_argument("--s1-cim", required=True)
    ap.add_argument("--label-jf", type=float, default=20.0)
    args = ap.parse_args()

    pool = {r["vid"]: r for r in load_jsonl(args.pool_stats)}
    dev = {r["vid"]: r for r in load_jsonl(args.dev60_stats)}
    s1 = {r["vid"]: r for r in load_jsonl(args.s1_stats)}
    b0d, cimd = load_eval(args.dev60_b0), load_eval(args.dev60_cim)
    b0s, cims = load_eval(args.s1_b0), load_eval(args.s1_cim)

    subsets = {
        "all": FEATURES,
        "simple": ["n_objects", "p_mean", "p_min", "frac_p_lt_010",
                   "empty_rate", "tiny_rate", "obj_score_mean", "neg_max_mean"],
        "p_only": ["n_objects", "p_mean", "p_min", "p_q10", "p_q25",
                   "frac_p_lt_005", "frac_p_lt_010", "frac_p_lt_020",
                   "frac_p_lt_035", "frac_p_lt_050"],
    }
    models = {
        "l2": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        "l1": lambda: LogisticRegression(C=0.2, penalty="l1", solver="liblinear",
                                         class_weight="balanced", max_iter=2000),
        "gb": lambda: GradientBoostingClassifier(max_depth=2, n_estimators=120,
                                                 learning_rate=0.05, random_state=42),
        "rf": lambda: RandomForestClassifier(n_estimators=200, max_depth=4,
                                             class_weight="balanced", random_state=42),
    }

    def fit_score(feats, make):
        vids = [v for v in pool]
        X = np.array([[pool[v][k] for k in feats] for v in vids])
        y = np.array([1.0 if pool[v]["jf"] < args.label_jf else 0.0 for v in vids])
        scaler = StandardScaler().fit(X)
        clf = make()
        clf.fit(scaler.transform(X), y)
        def sc(rowmap):
            vv = list(rowmap)
            Z = np.array([[rowmap[v][k] for k in feats] for v in vv])
            return vv, clf.predict_proba(scaler.transform(Z))[:, 1]
        return sc

    print("label_jf", args.label_jf)
    for sname, feats in subsets.items():
        for mname, make in models.items():
            sc = fit_score(feats, make)
            vd, pd = sc(dev)
            vs, ps = sc(s1)
            mapd = dict(zip(vd, pd))
            maps = dict(zip(vs, ps))
            for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
                gd = np.mean([cimd[v] if mapd[v] >= th else b0d[v] for v in vd])
                gs = np.mean([cims[v] if maps[v] >= th else b0s[v] for v in vs])
                comb = (gd * len(vd) + gs * len(vs)) / (len(vd) + len(vs))
                if th in (0.4, 0.5, 0.6):
                    print(f"{sname:7s} {mname:3s} th{th:.1f} dev60 {gd:7.3f} s1 {gs:7.3f} comb {comb:7.3f} "
                          f"flags {int((pd>=th).sum())}/{int((ps>=th).sum())}")


if __name__ == "__main__":
    main()
