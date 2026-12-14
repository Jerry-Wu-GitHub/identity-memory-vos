"""D5: W=3 appearance-conditioned shadow-chain probe.

For each GT reappearance event, generate image-grid candidates at t, t+1, t+2,
score them with GridVer, and build chains by mask IoU matching (>=0.25 per step).
Chain scores use GridVer + target-template color similarity, not raw IoU alone.
Compares:
  - p_t (single-frame top-1)
  - mean_p (chain mean GridVer)
  - mean_p + 0.3*mean_color_last
  - mean_p + 0.3*mean_color_first
  - mean_p + 0.3*mean_color_last + 0.2*mean_temp_iou
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")

from make_image_grid import desc_for_masks, feat_levels, geom, iou, load_frame, load_gt
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor
from train_gridver import IVer, block_sims
from iver.iverlib import make_geom
from types import SimpleNamespace

_DESC_SELF = SimpleNamespace(_collect_l2=SAM2VideoPredictor._collect_l2)
torch.set_grad_enabled(False)


def color_hist(frame, mask):
    fs = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    if ms.sum() < 2:
        return None
    h = cv2.calcHist([fs], [0, 1, 2], ms.astype(np.uint8), [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
    s = h.sum()
    return h / s if s > 0 else None


def hist_sim(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.sum(np.sqrt(a * b)))


def build_input(desc, anchor, area, anchor_area, bbox, centroid, pred, dist):
    blocks = block_sims(desc, anchor)
    g = make_geom(float(area), float(anchor_area), bbox, centroid, 0.0, float(pred))
    extras = np.array(
        [float(pred), float(area), float(np.log(area + 1e-8)), float(dist), float(pred)],
        dtype=np.float32,
    )
    return np.concatenate(
        [desc, blocks, np.asarray(g, dtype=np.float32), np.zeros(3, dtype=np.float32), extras]
    ).astype(np.float32)


def gen(
    predictor, frame, gt, oid, ls_cx, ls_cy, radius, stride,
    anchor, anchor_area, model, device, last_hist, first_hist,
):
    H, W = gt.shape
    predictor.set_image(frame)
    full_feats = feat_levels(predictor)
    x0, x1 = max(0, int(ls_cx - radius)), min(W, int(ls_cx + radius))
    y0, y1 = max(0, int(ls_cy - radius)), min(H, int(ls_cy + radius))
    masks, metas = [], []
    for yy in range(y0, y1, stride):
        for xx in range(x0, x1, stride):
            pt = np.array([[xx, yy]], dtype=np.float32)
            lb = np.array([1], dtype=np.int32)
            m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
            for k in range(len(m)):
                mask = m[k] > 0
                if mask.sum() < 4:
                    continue
                area, bbox, cen = geom(mask, W, H)
                ch = color_hist(frame, mask)
                masks.append(mask)
                metas.append(
                    {
                        "area": float(area), "bbox": bbox, "centroid": cen,
                        "pred": float(pi[k]) if pi.size else 0.0,
                        "iou_gt": iou(mask, gt),
                        "dist": float(np.hypot(cen[0] * W - ls_cx, cen[1] * H - ls_cy) / max(W, H)),
                        "color_last": hist_sim(ch, last_hist),
                        "color_first": hist_sim(ch, first_hist),
                    }
                )
    descs = []
    if masks:
        flat, sizes = full_feats
        for i in range(0, len(masks), 16):
            batch = masks[i:i + 16]
            mt = torch.from_numpy(np.stack([b.astype(np.float32) for b in batch]))[:, None].cuda()
            mt = F.interpolate(mt, size=(1024, 1024), mode="nearest")
            d = SAM2VideoPredictor._collect_descriptors(_DESC_SELF, flat, sizes, mt).cpu().numpy()
            descs.append(d)
        descs = np.concatenate(descs, 0)
    out = []
    for i, meta in enumerate(metas):
        x = build_input(
            descs[i], anchor, meta["area"], anchor_area, meta["bbox"],
            meta["centroid"], meta["pred"], meta["dist"],
        )
        p = float(torch.sigmoid(model(torch.as_tensor(x[None], device=device))[0]).item())
        meta["p"] = p
        meta["mask"] = masks[i]
        meta["mask_small"] = cv2.resize(
            masks[i].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
        ) > 0
        out.append(meta)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186")
    ap.add_argument("--gridver", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    events = [e for e in json.load(open(args.events_json))["events"] if e["vid"] in vs]
    ck = torch.load(args.gridver, map_location="cpu", weights_only=False)
    model = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    predictor = SAM2ImagePredictor(build_sam2(args.cfg, args.ckpt, device=args.device))
    cache = {}
    rows = []
    for e in events:
        vid = e["vid"]; oid = int(e["oid"]); t = int(e["reappear_frame"])
        key = (vid, oid)
        if key not in cache:
            gt0 = load_gt(args.data_root, vid, 0)
            m0 = gt0 == oid
            if m0.sum() == 0:
                cache[key] = None
            else:
                f0 = load_frame(args.data_root, vid, 0)
                predictor.set_image(f0)
                anchor = desc_for_masks(predictor, [m0], batch=1)[0]
                cache[key] = (anchor, float(m0.mean()), color_hist(f0, m0))
        pair = cache[key]
        if pair is None:
            continue
        anchor, anchor_area, first_hist = pair
        ls = max(0, t - int(e["absent_len"]) - 1)
        gt_ls = load_gt(args.data_root, vid, ls)
        mls = gt_ls == oid
        if mls.sum() == 0:
            continue
        ys, xs = np.where(mls)
        ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
        last_frame = load_frame(args.data_root, vid, ls)
        last_hist = color_hist(last_frame, mls)
        frames = []
        for u in [t, t + 1, t + 2]:
            jp = os.path.join(args.data_root, "JPEGImages", vid, f"{u:05d}.jpg")
            if not os.path.exists(jp):
                break
            gt = load_gt(args.data_root, vid, u) == oid
            frames.append((u, load_frame(args.data_root, vid, u), gt))
        if len(frames) < 3:
            continue
        cs = []
        for (u, fr, gt) in frames:
            cs.append(
                gen(
                    predictor, fr, gt, oid, ls_cx, ls_cy, args.radius, args.stride,
                    anchor, anchor_area, model, args.device, last_hist, first_hist,
                )
            )
        if not cs[0]:
            continue
        # chains
        for c0 in cs[0]:
            c1 = max(cs[1], key=lambda c: iou(c0["mask_small"], c["mask_small"]))
            i1 = iou(c0["mask_small"], c1["mask_small"])
            c2 = max(cs[2], key=lambda c: iou(c1["mask_small"], c["mask_small"]))
            i2 = iou(c1["mask_small"], c2["mask_small"])
            c0["chain"] = [c0, c1, c2]
            c0["chain_iou"] = [float(i1), float(i2)]
            c0["chain_ok"] = bool(i1 >= 0.25 and i2 >= 0.25)
        cues = {
            "p_t": lambda c: c["p"],
            "mean_p": lambda c: np.mean([x["p"] for x in c["chain"]]) if c["chain_ok"] else -1,
            "mean_p_color_last": lambda c: (
                np.mean([x["p"] for x in c["chain"]]) + 0.3 * np.mean([x["color_last"] for x in c["chain"]])
                if c["chain_ok"] else -1
            ),
            "mean_p_color_first": lambda c: (
                np.mean([x["p"] for x in c["chain"]]) + 0.3 * np.mean([x["color_first"] for x in c["chain"]])
                if c["chain_ok"] else -1
            ),
            "mean_p_color_last_iou": lambda c: (
                np.mean([x["p"] for x in c["chain"]])
                + 0.3 * np.mean([x["color_last"] for x in c["chain"]])
                + 0.2 * np.mean(c["chain_iou"])
                if c["chain_ok"] else -1
            ),
        }
        res = {"vid": vid, "frame": t, "obj": oid, "ceiling": any(c["iou_gt"] >= 0.5 for c in cs[0])}
        for name, fn in cues.items():
            sel = max(cs[0], key=fn)
            res[name] = {"iou": float(sel["iou_gt"]), "correct": bool(sel["iou_gt"] >= 0.5)}
        rows.append(res)
        print(res, flush=True)
    if rows:
        n = len(rows); ceil = sum(r["ceiling"] for r in rows)
        print("events", n, "ceiling", ceil)
        for name in ["p_t", "mean_p", "mean_p_color_last", "mean_p_color_first", "mean_p_color_last_iou"]:
            hit = sum(r[name]["correct"] for r in rows)
            print(name, hit, "/", n, "rate", round(hit / n, 3), "recall", round(hit / max(ceil, 1), 3))
        if args.out:
            json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
