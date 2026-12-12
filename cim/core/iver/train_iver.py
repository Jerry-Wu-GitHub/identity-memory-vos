#!/usr/bin/env python3
"""Train the IVer identity verifier from collect-mode descriptor caches.

The collect cache (produced by run_batch.py --collect 1) contains one .npz per
video with rows:
  frame, obj, stype (0=default,1=gt,2=other,3=shift,4=anchor,5=candidate),
  iou (with target GT), area, bbox(4), centroid(2), obj_score, iou_head,
  desc (1056 = [mask,ring,bbox] x [1/4,1/8,1/16], each block L2-normalized).

Usage:
  python iver/train_iver.py --cache-dir /tmp/collected \
    --split-json data/splits/train_pool_split.json \
    --manifest data/splits/train_pool_manifest.json \
    --out iver_runs/v0
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iver.iverlib import IVer, INPUT_DIM, build_input, make_geom, neg_features


def load_split(path):
    obj = json.load(open(path))
    return obj["verifier_train"], obj["verifier_val"]


def load_video_samples(path, video_id, jf_by_vid, neg_dir="", only_default=False):
    """Return dict of arrays for one video (anchors used to build features)."""
    d = np.load(path)
    stype = d["stype"].astype(np.int64)
    obj = d["obj"].astype(np.int64)
    desc = d["desc"].astype(np.float32)
    anchor_by_obj = {}
    for i in np.where(stype == 4)[0]:
        anchor_by_obj[int(obj[i])] = desc[i]
    if not anchor_by_obj:
        return None
    neg_by_obj = {}
    if neg_dir:
        npath = os.path.join(neg_dir, video_id + ".npz")
        if os.path.exists(npath):
            dn = np.load(npath)
            nobj = dn["obj"].astype(np.int64)
            off = dn["off"].astype(np.int64)
            neg = dn["neg"].astype(np.float32)
            for k, o in enumerate(nobj):
                neg_by_obj[int(o)] = neg[off[k] : off[k + 1]]
    keep = stype != 4
    if only_default:
        keep = keep & (stype == 0)
    if not keep.any():
        return None
    idx = np.where(keep)[0]
    xs = []
    ys, ws, types, vids, objs, frames, areas, ious = [], [], [], [], [], [], [], []
    raw_areas, obj_scores, iou_heads = [], [], []
    for i in idx:
        o = int(obj[i])
        a = anchor_by_obj.get(o)
        if a is None:
            continue
        x = desc[i]
        area = float(d["area"][i])
        anchor_rows = np.where((stype == 4) & (obj == o))[0]
        if len(anchor_rows) == 0:
            continue
        anchor_area = float(d["area"][anchor_rows[0]])
        geom = make_geom(area, anchor_area, d["bbox"][i], d["centroid"][i],
                         float(d["obj_score"][i]), float(d["iou_head"][i]))
        nf = neg_features(x, a, neg_by_obj.get(o))
        t = int(stype[i])
        xs.append(build_input(x, a, geom, nf))
        iou = float(d["iou"][i])
        if iou >= 0.5:
            y = 1.0
        elif iou <= 0.1:
            y = 0.0
        else:
            y = 0.5  # ignore
        ys.append(y)
        w = 1.0
        if t == 0 and iou <= 0.1:
            w = 2.0
        if t == 5 and iou >= 0.5:
            w = 3.0
        if anchor_area < 0.005:
            w *= 2.0
        ws.append(w)
        types.append(t)
        vids.append(video_id)
        objs.append(o)
        frames.append(int(d["frame"][i]))
        areas.append(anchor_area)
        raw_areas.append(area)
        obj_scores.append(float(d["obj_score"][i]))
        iou_heads.append(float(d["iou_head"][i]))
        ious.append(iou)
    if not xs:
        return None
    return {
        "X": np.stack(xs),
        "y": np.array(ys, dtype=np.float32),
        "w": np.array(ws, dtype=np.float32),
        "stype": np.array(types, dtype=np.int64),
        "vid": np.array(vids),
        "obj": np.array(objs, dtype=np.int64),
        "frame": np.array(frames, dtype=np.int64),
        "anchor_area": np.array(areas, dtype=np.float32),
        "area": np.array(raw_areas, dtype=np.float32),
        "obj_score": np.array(obj_scores, dtype=np.float32),
        "iou_head": np.array(iou_heads, dtype=np.float32),
        "iou": np.array(ious, dtype=np.float32),
        "jf": np.full(len(xs), jf_by_vid.get(video_id, np.nan), dtype=np.float32),
    }


def load_split_data(cache_dir, videos, jf_by_vid, neg_dir="", only_default=False):
    chunks = []
    missing = []
    for v in videos:
        p = os.path.join(cache_dir, v + ".npz")
        if not os.path.exists(p):
            missing.append(v)
            continue
        s = load_video_samples(p, v, jf_by_vid, neg_dir, only_default)
        if s is not None:
            chunks.append(s)
        else:
            missing.append(v)
    if not chunks:
        raise SystemExit("no samples loaded")
    out = {}
    for k in chunks[0]:
        out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    return out, missing


def ece_score(p, y, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= 1.0)
        if not m.any():
            continue
        acc = y[m].mean()
        conf = p[m].mean()
        ece += abs(acc - conf) * m.mean()
    return float(ece)


def metrics(y, p, prefix=""):
    yv = np.array(y)
    pv = np.array(p)
    out = {}
    valid = (yv == 0) | (yv == 1)
    if valid.sum() > 1 and len(np.unique(yv[valid])) > 1:
        out[prefix + "auroc"] = float(roc_auc_score(yv[valid], pv[valid]))
        out[prefix + "auprc"] = float(average_precision_score(yv[valid], pv[valid]))
        out[prefix + "ece"] = ece_score(pv[valid], yv[valid])
        out[prefix + "n"] = int(valid.sum())
        out[prefix + "pos_rate"] = float(yv[valid].mean())
    return out


def fit_temperature(logits, y):
    t = torch.nn.Parameter(torch.ones(1))
    logits = torch.as_tensor(logits, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    valid = (y == 0) | (y == 1)
    logits = logits[valid]
    y = y[valid]
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=50)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(logits / t.clamp_min(1e-3), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.detach().clamp_min(1e-3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--neg-dir", default="")
    ap.add_argument("--only-default", action="store_true", default=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifest = json.load(open(args.manifest))
    jf_by_vid = {v["vid"]: v["jf"] for v in manifest["videos"]}

    tr_videos, va_videos = load_split(args.split_json)
    tr, miss_tr = load_split_data(args.cache_dir, tr_videos, jf_by_vid, args.neg_dir, args.only_default)
    va, miss_va = load_split_data(args.cache_dir, va_videos, jf_by_vid, args.neg_dir, args.only_default)
    print(f"train samples={len(tr['y'])} videos={len(tr_videos)-len(miss_tr)} "
          f"missing={len(miss_tr)}; val samples={len(va['y'])} "
          f"videos={len(va_videos)-len(miss_va)} missing={len(miss_va)}", flush=True)

    def tensors(d):
        X = torch.as_tensor(d["X"], dtype=torch.float32)
        y = torch.as_tensor(d["y"], dtype=torch.float32)
        w = torch.as_tensor(d["w"], dtype=torch.float32)
        return X, y, w

    Xtr, ytr, wtr = tensors(tr)
    Xva, yva, wva = tensors(va)
    valid_tr = (ytr == 0) | (ytr == 1)
    valid_va = (yva == 0) | (yva == 1)

    model = IVer(hidden=args.hidden)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    pos = float((ytr[valid_tr] == 1).float().mean())
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-6)], device=device) if pos < 0.5 else None

    ds = TensorDataset(Xtr, ytr, wtr, valid_tr.float())
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        nb = 0
        for xb, yb, wb, vb in dl:
            xb, yb, wb, vb = xb.to(device), yb.to(device), wb.to(device), vb.to(device)
            logit, iou_logit = model(xb)
            loss_cls = bce(logit, yb)
            if pos_weight is not None:
                loss_cls = torch.where(yb > 0.5, loss_cls * pos_weight[0], loss_cls)
            loss_cls = (loss_cls * wb * vb).sum() / (wb * vb).sum().clamp_min(1.0)
            iou_t = torch.where(yb == 0.5, torch.zeros_like(yb), yb)
            loss_iou = (torch.abs(torch.sigmoid(iou_logit) - iou_t) * wb * vb).sum() / (wb * vb).sum().clamp_min(1.0)
            loss = loss_cls + 0.2 * loss_iou
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        model.eval()
        with torch.inference_mode():
            lva, _ = model(Xva.to(device))
        pva = torch.sigmoid(lva).cpu().numpy()
        m = metrics(yva[valid_va.cpu().numpy()], pva[valid_va.cpu().numpy()], "val_")
        print(f"epoch {epoch:02d} loss={tot/max(nb,1):.4f} " +
              " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)), flush=True)
        if m.get("val_auroc", 0) > (best["auroc"] if best else -1):
            best = {"auroc": m.get("val_auroc", 0), "epoch": epoch,
                    "state": {k: v.cpu() for k, v in model.state_dict().items()}}
            torch.save(best, os.path.join(args.out, "iver_best.pt"))

    if best is None:
        raise SystemExit("training failed")
    model.load_state_dict(best["state"])
    model.eval()
    with torch.inference_mode():
        lva, iouva = model(Xva.to(device))
    pva = torch.sigmoid(lva).cpu().numpy()
    T = fit_temperature(lva.cpu().numpy(), yva.numpy())
    pva_cal = torch.sigmoid(lva.cpu() / T).numpy()

    report = {"temperature": T, "best_epoch": best["epoch"], "train_videos": len(tr_videos) - len(miss_tr),
              "val_videos": len(va_videos) - len(miss_va), "missing_train": miss_tr, "missing_val": miss_va}
    report.update(metrics(yva.numpy(), pva_cal, "val_"))
    for name, sel in [
        ("default", va["stype"] == 0),
        ("candidate", va["stype"] == 5),
        ("shift", va["stype"] == 3),
        ("gt", va["stype"] == 1),
    ]:
        sel = sel & ((va["y"] == 0) | (va["y"] == 1))
        report.update(metrics(va["y"][sel], pva_cal[sel], name + "_"))
    for name, mask_sel in [
        ("tiny", va["anchor_area"] < 0.005),
        ("small", (va["anchor_area"] >= 0.005) & (va["anchor_area"] < 0.03)),
        ("normal", va["anchor_area"] >= 0.03),
    ]:
        sel = mask_sel & ((va["y"] == 0) | (va["y"] == 1))
        report.update(metrics(va["y"][sel], pva_cal[sel], name + "_"))
    for name, mask_sel in [
        ("jf_lt30", va["jf"] < 30),
        ("jf_30_50", (va["jf"] >= 30) & (va["jf"] < 50)),
        ("jf_50_70", (va["jf"] >= 50) & (va["jf"] < 70)),
        ("jf_ge70", va["jf"] >= 70),
    ]:
        sel = mask_sel & ((va["y"] == 0) | (va["y"] == 1))
        report.update(metrics(va["y"][sel], pva_cal[sel], name + "_"))

    # thresholds: tau_lo controls false trigger on healthy defaults
    defaults_ok = (va["stype"] == 0) & (va["y"] == 1)
    defaults_bad = (va["stype"] == 0) & (va["y"] == 0)
    if defaults_ok.sum() > 0:
        ps = np.sort(pva_cal[defaults_ok])
        report["tau_lo_fpr05"] = float(ps[int(0.05 * (len(ps) - 1))])
        report["tau_lo_fpr10"] = float(ps[int(0.10 * (len(ps) - 1))])
    if defaults_bad.sum() > 0:
        report["defaults_bad_p_mean"] = float(pva_cal[defaults_bad].mean())
    cands_ok = (va["stype"] == 5) & (va["y"] == 1)
    if cands_ok.sum() > 0:
        ps = np.sort(pva_cal[cands_ok])
        report["tau_hi_tpr80"] = float(ps[int(0.20 * (len(ps) - 1))])
        report["tau_hi_tpr90"] = float(ps[int(0.10 * (len(ps) - 1))])
    report["verifier_input_dim"] = INPUT_DIM
    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=2)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "input_dim": INPUT_DIM, "hidden": args.hidden, "temperature": T,
                "tau_lo_fpr05": report.get("tau_lo_fpr05"),
                "tau_lo_fpr10": report.get("tau_lo_fpr10"),
                "tau_hi_tpr80": report.get("tau_hi_tpr80"),
                "tau_hi_tpr90": report.get("tau_hi_tpr90")},
               os.path.join(args.out, "iver.pt"))
    print("REPORT " + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()


