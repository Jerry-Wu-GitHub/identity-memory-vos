import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import IVer, make_geom

BLOCK_SIZES = (32, 32, 32, 64, 64, 64, 256, 256, 256)
CUTS = np.cumsum(BLOCK_SIZES)[:-1]


def block_sims(desc, anchor):
    a = np.split(desc, CUTS)
    b = np.split(anchor, CUTS)
    return np.array([float((x * y).sum()) for x, y in zip(a, b)], dtype=np.float32)


def load_npz(path, max_events=0):
    d = np.load(path, allow_pickle=True)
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
    anchor_areas = json.loads(str(d["anchor_areas"])) if "anchor_areas" in d else {}
    meta = json.loads(str(d["meta"]))
    groups = {}
    for i in range(len(frames)):
        groups.setdefault((int(objs[i]), int(frames[i])), []).append(i)
    keys = sorted(groups.keys())
    if max_events > 0:
        keys = keys[:max_events]
    return {
        "path": path, "frames": frames, "objs": objs, "areas": areas,
        "bboxes": bboxes, "cents": cents, "preds": preds,
        "obj_scores": obj_scores, "iou_heads": iou_heads, "ious": ious,
        "descs": descs, "anchors": anchors, "anchor_areas": anchor_areas, "meta": meta,
        "groups": {k: groups[k] for k in keys},
    }


def event_features(v, key, idx, extras=True):
    oid, fi = key
    anchor = np.array(v["anchors"][str(oid)], dtype=np.float32)
    m = v["meta"][f"{oid}:{fi}"]
    anchor_area = float(v.get("anchor_areas", {}).get(str(oid), m[3]))
    X = []
    for i in idx:
        desc = v["descs"][i]
        blocks = block_sims(desc, anchor)
        geom = make_geom(
            float(v["areas"][i]), anchor_area, v["bboxes"][i], v["cents"][i],
            float(v["obj_scores"][i]), float(v["iou_heads"][i]),
        )
        extra = []
        if extras:
            area = float(v["areas"][i])
            pred = float(v["preds"][i])
            # last-seen center in 1024 coords: meta is original coords; use normalized dist
            cx, cy = float(v["cents"][i][0]), float(v["cents"][i][1])
            lx, ly = float(m[1]), float(m[2])
            # meta coords are original pixels; approximate normalized by dividing by 1920/1080
            dist = float(np.hypot(cx * 1920 - lx, cy * 1080 - ly) / 2200.0)
            extra = [pred, area, float(np.log(area + 1e-8)), dist, float(v["iou_heads"][i])]
        X.append(np.concatenate([desc, blocks, geom, np.zeros(3, dtype=np.float32), np.array(extra, dtype=np.float32)]))
    return np.stack(X), v["ious"][idx]


def build_dataset(npz_dir, videos, max_videos=0, max_events=0):
    files = []
    for f in sorted(os.listdir(npz_dir)):
        if not f.endswith(".npz"):
            continue
        vid = f[:-4]
        if videos is not None and vid not in videos:
            continue
        files.append(os.path.join(npz_dir, f))
    if max_videos > 0:
        files = files[:max_videos]
    events = []
    for p in files:
        v = load_npz(p, max_events=max_events)
        for key in v["groups"]:
            events.append((v, key))
    return events


def sample_train(events, neg_per_event, rng):
    Xs, ys, ious = [], [], []
    for v, key in events:
        idx = v["groups"][key]
        iou = v["ious"][idx]
        pos = [i for i in idx if v["ious"][i] >= 0.5]
        if not pos:
            continue
        negs = [i for i in idx if v["ious"][i] < 0.5]
        # hard negatives by pred_iou and by descriptor anchor cosine
        anchor = np.array(v["anchors"][str(key[0])], dtype=np.float32)
        negs_sorted = sorted(negs, key=lambda i: v["preds"][i], reverse=True)
        take = negs_sorted[: neg_per_event // 2]
        rest = [i for i in negs if i not in set(take)]
        rng.shuffle(rest)
        take += rest[: max(0, neg_per_event - len(take))]
        sel = pos + take
        x, y = event_features(v, key, sel)
        Xs.append(x)
        ys.append((y >= 0.5).astype(np.float32))
        ious.append(y.astype(np.float32))
    if not Xs:
        return None, None, None
    return np.concatenate(Xs, 0), np.concatenate(ys, 0), np.concatenate(ious, 0)


def eval_events(events, model, device, max_events=0):
    model.eval()
    rows = []
    with torch.inference_mode():
        for v, key in events:
            idx = v["groups"][key]
            x, y = event_features(v, key, idx)
            p = torch.sigmoid(model(torch.as_tensor(x, device=device))[0] / 1.0).cpu().numpy()
            order = np.argsort(-p)
            topk = {}
            for k in [1, 3, 5, 10]:
                topk[k] = bool((y[order[:k]] >= 0.5).any())
            rows.append(
                {
                    "vid": os.path.basename(v["path"])[:-4],
                    "frame": int(key[1]),
                    "obj": int(key[0]),
                    "ceiling": bool((y >= 0.5).any()),
                    "top1": topk[1],
                    "top1_iou": float(y[order[0]]) if len(order) else 0.0,
                    "top3": topk[3],
                    "top5": topk[5],
                    "top10": topk[10],
                    "top1_p": float(p[order[0]]) if len(order) else 0.0,
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz-dir", required=True)
    ap.add_argument("--val-npz-dir", required=True)
    ap.add_argument("--train-videos-json", default="")
    ap.add_argument("--val-videos-json", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-per-event", type=int, default=120)
    ap.add_argument("--max-train-videos", type=int, default=0)
    ap.add_argument("--max-val-videos", type=int, default=0)
    ap.add_argument("--max-train-events", type=int, default=0)
    ap.add_argument("--max-val-events", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_videos = set(json.load(open(args.train_videos_json))) if args.train_videos_json else None
    val_videos = set(json.load(open(args.val_videos_json))) if args.val_videos_json else None
    train_events = build_dataset(args.train_npz_dir, train_videos, args.max_train_videos, args.max_train_events)
    val_events = build_dataset(args.val_npz_dir, val_videos, args.max_val_videos, args.max_val_events)
    print("train events", len(train_events), "val events", len(val_events), flush=True)
    rng = np.random.default_rng(args.seed)
    X, y, iou = sample_train(train_events, args.neg_per_event, rng)
    if X is None:
        raise SystemExit("no train positives")
    print("train X", X.shape, "pos", float(y.mean()), flush=True)
    input_dim = X.shape[1]
    model = IVer(dim=input_dim, hidden=256).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    pos_weight = torch.tensor([(1 - y.mean()) / max(y.mean(), 1e-6)], device=args.device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xt = torch.as_tensor(X, device=args.device)
    yt = torch.as_tensor(y, device=args.device)
    it = torch.as_tensor(iou, device=args.device)
    n = len(Xt)
    best_acc = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=args.device)
        tot = 0.0
        for b in range(0, n, args.batch):
            idx = perm[b:b + args.batch]
            logit, iou_pred = model(Xt[idx])
            loss = bce(logit, yt[idx]) + 0.5 * torch.abs(iou_pred - it[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        val_rows = eval_events(val_events, model, args.device)
        ev = len(val_rows)
        acc = sum(r["top1"] for r in val_rows) / max(ev, 1)
        rec1 = sum(r["top1"] for r in val_rows) / max(sum(r["ceiling"] for r in val_rows), 1)
        rec5 = sum(r["top5"] for r in val_rows) / max(sum(r["ceiling"] for r in val_rows), 1)
        print(
            f"ep {ep} loss {tot/n:.4f} val_events {ev} top1 {acc:.3f} "
            f"top1_recall {rec1:.3f} top5_recall {rec5:.3f} ceiling {sum(r['ceiling'] for r in val_rows)}",
            flush=True,
        )
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "hidden": 256,
                    "temperature": 1.0,
                    "gridver": True,
                },
                args.out,
            )
    print("BEST", best_acc, "OUT", args.out)


if __name__ == "__main__":
    main()
