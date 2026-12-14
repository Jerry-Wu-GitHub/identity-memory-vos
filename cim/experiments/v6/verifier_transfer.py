import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_verifier_v6c import featurize_event, load, eval_scores
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def build(events):
    X, y = [], []
    for e in events:
        x, yy, _, _ = featurize_event(e)
        if len(x) == 0:
            continue
        X.append(x)
        y.append(yy)
    return np.concatenate(X, 0), (np.concatenate(y, 0) >= 0.5).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--model", default="hgb")
    a = ap.parse_args()
    tr = load([a.train])
    ev = load([a.eval])
    print("train", len(tr), "eval", len(ev), flush=True)
    Xtr, ytr = build(tr)
    Xev, yev = build(ev)
    print("samples train", len(ytr), "pos", int(ytr.sum()), "eval", len(yev), "pos", int(yev.sum()), flush=True)
    if a.model == "lr":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    else:
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, ytr)
    scores = []
    off = 0
    for e in ev:
        n = len(e["cands"])
        if n:
            scores.append(clf.predict_proba(Xev[off:off + n])[:, 1])
        else:
            scores.append(np.zeros(0, dtype=np.float32))
        off += n
    print("TRANSFER", eval_scores(ev, scores), flush=True)
    for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        print("th", th, eval_scores(ev, scores, th), flush=True)


if __name__ == "__main__":
    main()
