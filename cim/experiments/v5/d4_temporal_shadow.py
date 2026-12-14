"""D4: top-k candidate + 1-step temporal (shadow) consistency probe.

For each GT reappearance event, generate image-grid candidates at frame t and t+1,
score them with GridVer, match candidates across frames by mask IoU, and compare:
  - top-1 by p_t (single-frame baseline)
  - top-1 by p_t + 0.5*p_next + 0.5*temp_iou (temporal)
  - top-1 by p_t + temp_iou
This is a cheap diagnostic for the shadow-track idea; it does not modify the
video predictor. Run on the 5 hard videos / 0zp first.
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


def gen_candidates(
    predictor, frame, gt_t, oid, ls_cx, ls_cy, radius, stride,
    anchor, anchor_area, model, device, prefix="",
):
    H, W = gt_t.shape
    predictor.set_image(frame)
    full_feats = feat_levels(predictor)
    x0, x1 = max(0, int(ls_cx - radius)), min(W, int(ls_cx + radius))
    y0, y1 = max(0, int(ls_cy - radius)), min(H, int(ls_cy + radius))
    masks = []
    metas = []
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
                masks.append(mask)
                metas.append(
                    {
                        "frame": prefix,
                        "point": [int(xx), int(yy)],
                        "area": float(area),
                        "bbox": bbox,
                        "centroid": cen,
                        "pred": float(pi[k]) if pi.size else 0.0,
                        "iou_gt": iou(mask, gt_t),
                        "dist": float(np.hypot(cen[0] * W - ls_cx, cen[1] * H - ls_cy) / max(W, H)),
                    }
                )
    descs = []
    if masks:
        flat, sizes = full_feats
        for i in range(0, len(masks), 16):
            batch = masks[i:i + 16]
            mt = torch.from_numpy(np.stack([b.astype(np.float32) for b in batch]))[:, None].cuda()
            mt = F.interpolate(mt, size=(1024, 1024), mode="nearest")
            d = SAM2VideoPredictor._collect_descriptors(
                _DESC_SELF, flat, sizes, mt
            ).cpu().numpy()
            descs.append(d)
        descs = np.concatenate(descs, 0)
    cands = []
    for i, meta in enumerate(metas):
        x = build_input(
            descs[i], anchor, meta["area"], anchor_area, meta["bbox"],
            meta["centroid"], meta["pred"], meta["dist"],
        )
        x = torch.as_tensor(x[None], device=device)
        p = float(torch.sigmoid(model(x)[0]).item())
        meta["p"] = p
        meta["mask"] = masks[i]
        cands.append(meta)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--gridver", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    ev = json.load(open(args.events_json))["events"]
    events = [e for e in ev if e["vid"] in vs]
    if args.max_events > 0:
        events = events[: args.max_events]

    ck = torch.load(args.gridver, map_location="cpu", weights_only=False)
    model = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    predictor = SAM2ImagePredictor(build_sam2(args.cfg, args.ckpt, device=args.device))
    anchor_cache = {}
    rows = []
    for e in events:
        vid = e["vid"]; oid = int(e["oid"]); t = int(e["reappear_frame"])
        if vid not in anchor_cache:
            gt0 = load_gt(args.data_root, vid, 0)
            m0 = gt0 == oid
            if m0.sum() == 0:
                anchor_cache[vid] = None
            else:
                predictor.set_image(load_frame(args.data_root, vid, 0))
                anchor_cache[vid] = (
                    desc_for_masks(predictor, [m0], batch=1)[0],
                    float(m0.mean()),
                )
        pair = anchor_cache[vid]
        if pair is None:
            continue
        anchor, anchor_area = pair
        ls = max(0, t - int(e["absent_len"]) - 1)
        gt_ls = load_gt(args.data_root, vid, ls)
        mls = gt_ls == oid
        if mls.sum() == 0:
            continue
        ys, xs = np.where(mls)
        ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
        gt_t = load_gt(args.data_root, vid, t) == oid
        if gt_t.sum() == 0:
            continue
        f_t = load_frame(args.data_root, vid, t)
        nxt = t + 1
        jp = os.path.join(args.data_root, "JPEGImages", vid, f"{nxt:05d}.jpg")
        if not os.path.exists(jp):
            nxt = t
        f_t1 = load_frame(args.data_root, vid, nxt)
        gt_t1 = load_gt(args.data_root, vid, nxt) == oid
        c_t = gen_candidates(
            predictor, f_t, gt_t, oid, ls_cx, ls_cy, args.radius, args.stride,
            anchor, anchor_area, model, args.device, prefix=t,
        )
        c_t1 = gen_candidates(
            predictor, f_t1, gt_t1, oid, ls_cx, ls_cy, args.radius, args.stride,
            anchor, anchor_area, model, args.device, prefix=t + 1,
        )
        if not c_t:
            continue
        # match by downsampled mask IoU
        for c in c_t:
            c["mask_small"] = cv2.resize(c["mask"].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        for c in c_t1:
            c["mask_small"] = cv2.resize(c["mask"].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        for c in c_t:
            best = None
            for d in c_t1:
                v = iou(c["mask_small"], d["mask_small"])
                if best is None or v > best[0]:
                    best = (v, d)
            c["temp_iou"] = float(best[0]) if best else 0.0
            c["p_next"] = float(best[1]["p"]) if best else 0.0
        def pick(key):
            return max(c_t, key=key)
        cues = {
            "p_t": lambda c: c["p"],
            "p_t_plus_temp": lambda c: c["p"] + c["temp_iou"],
            "p_t_plus_next_temp": lambda c: c["p"] + 0.5 * c["p_next"] + 0.5 * c["temp_iou"],
            "temp_iou": lambda c: c["temp_iou"],
        }
        res = {
            "vid": vid, "frame": t, "obj": oid,
            "ceiling": any(c["iou_gt"] >= 0.5 for c in c_t),
            "n_t": len(c_t), "n_t1": len(c_t1),
        }
        for name, fn in cues.items():
            sel = pick(fn)
            res[name] = {
                "iou": float(sel["iou_gt"]),
                "correct": bool(sel["iou_gt"] >= 0.5),
                "p": float(sel["p"]),
                "temp": float(sel["temp_iou"]),
            }
        rows.append(res)
        print(res, flush=True)
    if rows:
        n = len(rows)
        ceil = sum(r["ceiling"] for r in rows)
        print("events", n, "ceiling", ceil)
        for name in ["p_t", "p_t_plus_temp", "p_t_plus_next_temp", "temp_iou"]:
            hit = sum(r[name]["correct"] for r in rows)
            print(name, hit, "/", n, "rate", round(hit / n, 3), "recall", round(hit / max(ceil, 1), 3))
        if args.out:
            json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
