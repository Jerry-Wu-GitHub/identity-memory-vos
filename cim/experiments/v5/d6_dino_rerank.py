"""D6: DINOv2 appearance reranking of image-grid candidates.

Uses DINOv2 ViT-S/14 (torch.hub) as a stronger identity feature:
  - target templates: first-frame GT crop, last-seen GT crop
  - candidate crops: bbox + 20% padding, background masked by foreground mean
  - score: max cosine to templates; combine with GridVer p
Evaluates top-1/top-k on the 5 hard videos / 23 events.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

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
TFM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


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


def crop_dino(frame, mask, pad=0.2):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    H, W = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ph = max(2, int((y1 - y0) * pad))
    pw = max(2, int((x1 - x0) * pad))
    y0, y1 = max(0, y0 - ph), min(H, y1 + ph)
    x0, x1 = max(0, x0 - pw), min(W, x1 + pw)
    crop = frame[y0:y1, x0:x1].copy()
    cm = mask[y0:y1, x0:x1]
    if cm.sum() == 0:
        return None
    mean = crop[cm].mean(0)
    crop[~cm] = mean
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)


def dino_feats(model, crops):
    if not crops:
        return np.zeros((0, 384), dtype=np.float32)
    x = torch.stack([TFM(Image.fromarray(c)) for c in crops]).cuda()
    with torch.no_grad():
        f = model(x)
    return F.normalize(f.float(), dim=-1).cpu().numpy()


def gen_t(predictor, frame, gt, oid, ls_cx, ls_cy, radius, stride, anchor, anchor_area, model, device):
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
                masks.append(mask)
                metas.append(
                    {
                        "area": float(area), "bbox": bbox, "centroid": cen,
                        "pred": float(pi[k]) if pi.size else 0.0,
                        "iou_gt": iou(mask, gt),
                        "dist": float(np.hypot(cen[0] * W - ls_cx, cen[1] * H - ls_cy) / max(W, H)),
                    }
                )
    # ROI crop grid (high-resolution local proposals)
    crop = frame[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch >= 8 and cw >= 8:
        scale = 1024.0 / max(ch, cw)
        nh, nw = int(round(ch * scale)), int(round(cw * scale))
        crop_r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
        predictor.set_image(crop_r)
        for yy in range(0, nh, 64):
            for xx in range(0, nw, 64):
                pt = np.array([[xx, yy]], dtype=np.float32)
                lb = np.array([1], dtype=np.int32)
                m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
                for k in range(len(m)):
                    mm = m[k] > 0
                    mm = cv2.resize(mm.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                    full = np.zeros((H, W), dtype=bool)
                    full[y0:y1, x0:x1] = mm
                    if full.sum() < 4:
                        continue
                    area, bbox, cen = geom(full, W, H)
                    masks.append(full)
                    metas.append(
                        {
                            "area": float(area), "bbox": bbox, "centroid": cen,
                            "pred": float(pi[k]) if pi.size else 0.0,
                            "iou_gt": iou(full, gt),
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
    gridver = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    gridver.load_state_dict(ck["state_dict"])
    gridver.eval()
    try:
        dino = torch.hub.load(
            "/root/.cache/torch/hub/facebookresearch_dinov2_main",
            "dinov2_vits14",
            source="local",
        ).to(args.device).eval()
    except Exception:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(args.device).eval()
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
                c0 = crop_dino(f0, m0)
                cache[key] = (anchor, float(m0.mean()), c0)
        pair = cache[key]
        if pair is None:
            continue
        anchor, anchor_area, first_crop = pair
        ls = max(0, t - int(e["absent_len"]) - 1)
        gt_ls = load_gt(args.data_root, vid, ls)
        mls = gt_ls == oid
        if mls.sum() == 0:
            continue
        ys, xs = np.where(mls)
        ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
        last_frame = load_frame(args.data_root, vid, ls)
        last_crop = crop_dino(last_frame, mls)
        gt_t = load_gt(args.data_root, vid, t) == oid
        if gt_t.sum() == 0:
            continue
        frame = load_frame(args.data_root, vid, t)
        cands = gen_t(
            predictor, frame, gt_t, oid, ls_cx, ls_cy, args.radius, args.stride,
            anchor, anchor_area, gridver, args.device,
        )
        if not cands:
            continue
        crops = [crop_dino(frame, c["mask"]) for c in cands]
        keep = [i for i, c in enumerate(crops) if c is not None]
        cands = [cands[i] for i in keep]
        crops = [crops[i] for i in keep]
        feats = dino_feats(dino, crops)
        tfeats = dino_feats(dino, [c for c in [first_crop, last_crop] if c is not None])
        if len(tfeats) == 0:
            continue
        sims = feats @ tfeats.T
        dsim = sims.max(1)
        for c, s in zip(cands, dsim):
            c["dino_sim"] = float(s)
        res = {
            "vid": vid, "frame": t, "obj": oid,
            "ceiling": any(c["iou_gt"] >= 0.5 for c in cands),
            "p": [float(c["p"]) for c in cands],
            "dino": [float(c["dino_sim"]) for c in cands],
            "iou": [float(c["iou_gt"]) for c in cands],
            "area": [float(c["area"]) for c in cands],
            "pred": [float(c["pred"]) for c in cands],
            "dist": [float(c["dist"]) for c in cands],
            "bw": [float(c["bbox"][2] - c["bbox"][0]) for c in cands],
            "bh": [float(c["bbox"][3] - c["bbox"][1]) for c in cands],
        }
        rows.append(res)
        print(vid, t, "ceiling", res["ceiling"], "n", len(cands), flush=True)
    if rows:
        n = len(rows); ceil = sum(r["ceiling"] for r in rows)
        print("events", n, "ceiling", ceil)

        def evaluate(wp, wd, topk=1):
            hit = 0
            for r in rows:
                scores = [wp * p + wd * d for p, d in zip(r["p"], r["dino"])]
                order = sorted(range(len(scores)), key=lambda i: -scores[i])[:topk]
                if any(r["iou"][i] >= 0.5 for i in order):
                    hit += 1
            return hit

        combos = [
            (1.0, 0.0), (0.0, 1.0),
            (1.0, 0.2), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0),
            (0.2, 1.0), (0.1, 1.0), (0.05, 1.0), (0.0, 1.0),
            (0.3, 1.0), (0.5, 1.0),
        ]
        for wp, wd in combos:
            h1 = evaluate(wp, wd, 1)
            h5 = evaluate(wp, wd, 5)
            print(
                f"w_p={wp:.2f} w_dino={wd:.2f} top1 {h1}/{n} rate {h1/n:.3f} "
                f"top5 {h5}/{n} recall {h5/max(ceil,1):.3f}",
                flush=True,
            )
        if args.out:
            json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
