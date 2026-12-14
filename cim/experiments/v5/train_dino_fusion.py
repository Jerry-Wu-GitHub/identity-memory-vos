"""Train a DINO+GridVer fusion reranker on the 628 pool image-grid candidates.

For each pool event:
  - compute GridVer p from saved FPN features
  - read dino_max (DINOv2 cosine to first/last templates)
  - label = candidate IoU >= 0.5
Train logistic regression on verifier_train videos; evaluate:
  - verifier_val videos (if present)
  - hard5 23-event D6 s24 JSON (p/dino/iou arrays)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gridver import IVer, event_features


def load_video(path, gridver, device):
    d = np.load(path, allow_pickle=True)
    frames = d["frames"].astype(np.int64)
    objs = d["objs"].astype(np.int64)
    ious = d["ious"].astype(np.float32)
    dino = d["dino_max"].astype(np.float32) if "dino_max" in d else np.zeros(len(frames), dtype=np.float32)
    groups = {}
    for i in range(len(frames)):
        groups.setdefault((int(objs[i]), int(frames[i])), []).append(i)
    v = {
        "path": path,
        "frames": frames,
        "objs": objs,
        "areas": d["areas"].astype(np.float32),
        "bboxes": d["bboxes"].astype(np.float32),
        "cents": d["cents"].astype(np.float32),
        "preds": d["preds"].astype(np.float32),
        "obj_scores": d["obj_scores"].astype(np.float32),
        "iou_heads": d["iou_heads"].astype(np.float32),
        "ious": ious,
        "descs": d["descs"].astype(np.float32),
        "anchors": json.loads(str(d["anchors"])),
        "anchor_areas": json.loads(str(d["anchor_areas"])) if "anchor_areas" in d else {},
        "meta": json.loads(str(d["meta"])),
        "groups": groups,
        "dino": dino,
    }
    rows = []
    for key, idx in groups.items():
        X, y = event_features(v, key, idx)
        with torch.inference_mode():
            p = torch.sigmoid(gridver(torch.as_tensor(X, device=device))[0] / 1.0).cpu().numpy()
        m = v["meta"].get(f"{key[0]}:{key[1]}", [0, 0, 0, 0])
        for j, i in enumerate(idx):
            cx, cy = float(v["cents"][i][0]), float(v["cents"][i][1])
            dist = float(np.hypot(cx * 1920 - m[1], cy * 1080 - m[2]) / 2200.0)
            bw = float(v["bboxes"][i][2] - v["bboxes"][i][0])
            bh = float(v["bboxes"][i][3] - v["bboxes"][i][1])
            rows.append(
                {
                    "vid": os.path.basename(path)[:-4],
                    "frame": int(key[1]),
                    "obj": int(key[0]),
                    "p": float(p[j]),
                    "dino": float(v["dino"][i]),
                    "iou": float(ious[i]),
                    "area": float(v["areas"][i]),
                    "pred": float(v["preds"][i]),
                    "dist": dist,
                    "bw": bw,
                    "bh": bh,
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--train-videos-json", required=True)
    ap.add_argument("--val-videos-json", default="")
    ap.add_argument("--gridver", required=True)
    ap.add_argument("--hard5-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    train_videos = set(json.load(open(args.train_videos_json)))
    val_videos = set(json.load(open(args.val_videos_json))) if args.val_videos_json else set()
    ck = torch.load(args.gridver, map_location="cpu", weights_only=False)
    gridver = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    gridver.load_state_dict(ck["state_dict"])
    gridver.eval()
    files = [f for f in sorted(os.listdir(args.npz_dir)) if f.endswith(".npz")]
    train_files = [f for f in files if f[:-4] in train_videos]
    val_files = [f for f in files if f[:-4] in val_videos]
    if args.max_videos > 0:
        train_files = train_files[: args.max_videos]
    print("train files", len(train_files), "val files", len(val_files), flush=True)
    train_rows = []
    for f in train_files:
        train_rows.extend(load_video(os.path.join(args.npz_dir, f), gridver, args.device))
    print("train rows", len(train_rows), "pos", sum(1 for r in train_rows if r["iou"] >= 0.5), flush=True)
    # sample negatives per event: keep all positives + 3x positives (min 50, max 300)
    by_event = {}
    for r in train_rows:
        by_event.setdefault((r["vid"], r["obj"], r["frame"]), []).append(r)
    rng = np.random.default_rng(args.seed)
    sampled = []
    for key, rows in by_event.items():
        pos = [r for r in rows if r["iou"] >= 0.5]
        neg = [r for r in rows if r["iou"] < 0.5]
        if not pos:
            continue
        rng.shuffle(neg)
        sampled.extend(pos)
        sampled.extend(neg[: max(50, min(300, 3 * len(pos)))])
    from sklearn.preprocessing import StandardScaler

    def feat(r):
        return [
            r["p"], r["dino"], float(np.log(r.get("area", 1e-8) + 1e-8)),
            r.get("pred", 0.0), r.get("dist", 0.0),
            float(np.log(r.get("bw", 1e-6) + 1e-6)), float(np.log(r.get("bh", 1e-6) + 1e-6)),
        ]

    X = np.array([feat(r) for r in sampled], dtype=np.float32)
    y = np.array([r["iou"] >= 0.5 for r in sampled], dtype=np.int32)
    print("fit rows", len(X), "pos", int(y.sum()), flush=True)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    clf.fit(Xs, y)
    print("coef", clf.coef_.tolist(), "intercept", clf.intercept_.tolist(), flush=True)

    def eval_rows(rows, name):
        if not rows:
            print(name, "no rows")
            return
        by = {}
        for r in rows:
            by.setdefault((r["vid"], r["obj"], r["frame"]), []).append(r)
        auc_y = [r["iou"] >= 0.5 for r in rows]
        auc_x = clf.predict_proba(scaler.transform(np.array([feat(r) for r in rows], dtype=np.float32)))[:, 1]
        print(name, "candidate_auc", round(float(roc_auc_score(auc_y, auc_x)), 4), flush=True)
        n = len(by); ceil = 0; hits = {1: 0, 3: 0, 5: 0}
        top_scores = []
        for key, rs in by.items():
            if any(r["iou"] >= 0.5 for r in rs):
                ceil += 1
            scores = clf.predict_proba(scaler.transform(np.array([feat(r) for r in rs], dtype=np.float32)))[:, 1]
            order = np.argsort(-scores)
            top_scores.append((float(scores[order[0]]), bool(rs[order[0]]["iou"] >= 0.5)))
            for k in hits:
                if any(rs[i]["iou"] >= 0.5 for i in order[:k]):
                    hits[k] += 1
        print(name, "events", n, "ceiling", ceil, "top1", hits[1], "top3", hits[3], "top5", hits[5], flush=True)
        # p_t baseline
        hits_p = {1: 0, 5: 0}
        for key, rs in by.items():
            order = np.argsort(-np.array([r["p"] for r in rs]))
            for k in hits_p:
                if any(rs[i]["iou"] >= 0.5 for i in order[:k]):
                    hits_p[k] += 1
        print(name, "p_t top1", hits_p[1], "top5", hits_p[5], flush=True)
        for tau in [0.5, 0.7, 0.8, 0.9, 0.95]:
            cov = [s for s in top_scores if s[0] >= tau]
            tp = sum(1 for s in cov if s[1])
            print(name, "tau", tau, "coverage", len(cov), "precision", round(tp / max(len(cov), 1), 3), flush=True)

    if val_files:
        val_rows = []
        for f in val_files:
            val_rows.extend(load_video(os.path.join(args.npz_dir, f), gridver, args.device))
        eval_rows(val_rows, "val")
    if args.hard5_json:
        h = json.load(open(args.hard5_json))
        hard_rows = []
        for r in h:
            for p, d, iou, area, pred, dist, bw, bh in zip(
                r["p"], r["dino"], r["iou"],
                r.get("area", [0] * len(r["p"])),
                r.get("pred", [0] * len(r["p"])),
                r.get("dist", [0] * len(r["p"])),
                r.get("bw", [0] * len(r["p"])),
                r.get("bh", [0] * len(r["p"])),
            ):
                hard_rows.append(
                    {
                        "vid": r["vid"], "obj": r["obj"], "frame": r["frame"],
                        "p": p, "dino": d, "iou": iou,
                        "area": area, "pred": pred, "dist": dist, "bw": bw, "bh": bh,
                    }
                )
        eval_rows(hard_rows, "hard5")
    if args.out:
        json.dump(
            {
                "coef": clf.coef_.tolist(),
                "intercept": clf.intercept_.tolist(),
                "features": ["p", "dino", "log_area", "pred", "dist", "log_bw", "log_bh"],
            },
            open(args.out, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
