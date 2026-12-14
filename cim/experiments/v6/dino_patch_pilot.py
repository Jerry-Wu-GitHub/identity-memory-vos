import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
for p in [os.path.join(HERE, "..", "v5"), "/tmp/v5"]:
    if os.path.isdir(p):
        sys.path.insert(0, p)
for p in [os.path.join(HERE, "..", "..", "core"), "/mnt/workspace/cv_group/cim/core"]:
    if os.path.isdir(p):
        sys.path.insert(0, p)
from d6_dino_rerank import gen_t, crop_dino, load_frame, load_gt, desc_for_masks, TFM
from train_gridver import IVer

torch.set_grad_enabled(False)


def crop_dino_mask(frame, mask, pad=0.2, size=224):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None
    H, W = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ph = max(2, int((y1 - y0) * pad))
    pw = max(2, int((x1 - x0) * pad))
    y0, y1 = max(0, y0 - ph), min(H, y1 + ph)
    x0, x1 = max(0, x0 - pw), min(W, x1 + pw)
    crop = frame[y0:y1, x0:x1].copy()
    cm = mask[y0:y1, x0:x1]
    if cm.sum() == 0:
        return None, None
    mean = crop[cm].mean(0)
    crop[~cm] = mean
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    cm = cv2.resize(cm.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    return crop, cm


def ring_crop(frame, mask, factor=2.0, size=224):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None
    H, W = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    h, w = max(4, int((y1 - y0) * factor)), max(4, int((x1 - x0) * factor))
    y0, y1 = max(0, cy - h // 2), min(H, cy + h // 2)
    x0, x1 = max(0, cx - w // 2), min(W, cx + w // 2)
    crop = frame[y0:y1, x0:x1].copy()
    cm = mask[y0:y1, x0:x1]
    ring = ~cm
    if ring.sum() < 16:
        return None, None
    mean = crop[ring].mean(0)
    crop[~ring] = mean
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    ring = cv2.resize(ring.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    return crop, ring


def patch_feats(model, crops, masks):
    if not crops:
        return None
    x = torch.stack([TFM(Image.fromarray(c)) for c in crops]).cuda()
    out = model.forward_features(x)
    cls = F.normalize(out["x_norm_clstoken"].float(), dim=-1)
    patch = F.normalize(out["x_norm_patchtokens"].float(), dim=-1)  # B,256,384
    B = patch.shape[0]
    side = int(patch.shape[1] ** 0.5)
    p = patch.reshape(B, side, side, -1)
    m = torch.from_numpy(np.stack(masks).astype(np.float32)).cuda()
    m16 = F.adaptive_avg_pool2d(m[:, None], (side, side))[:, 0] > 0.5
    denom = m16.sum((1, 2)).clamp(min=1.0)
    masked = (p * m16[..., None]).sum((1, 2)) / denom[:, None]
    masked = F.normalize(masked, dim=-1)
    # 4x4 grid
    g = F.adaptive_avg_pool2d(p.permute(0, 3, 1, 2), (4, 4))
    g = F.normalize(g.reshape(B, -1, 16), dim=1).reshape(B, -1, 4, 4)
    return {"cls": cls, "masked": masked, "grid": g, "patch": p, "m16": m16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc")
    ap.add_argument("--frames", default="")
    ap.add_argument("--gridver", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ev = json.load(open(args.events_json))["events"]
    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    ff = set()
    for part in args.frames.split(","):
        if ":" in part:
            v, f = part.split(":")
            ff.add((v.strip(), int(f)))
    events = [e for e in ev if e["vid"] in vs and (not ff or (e["vid"], int(e["reappear_frame"])) in ff)]
    if not events:
        raise SystemExit("no events")

    ck = torch.load(args.gridver, map_location="cpu", weights_only=False)
    gridver = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    gridver.load_state_dict(ck["state_dict"])
    gridver.eval()
    try:
        dino = torch.hub.load("/root/.cache/torch/hub/facebookresearch_dinov2_main", "dinov2_vits14", source="local").to(args.device).eval()
    except Exception:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(args.device).eval()
    predictor = SAM2ImagePredictor(build_sam2(args.cfg, args.ckpt, device=args.device))

    rows = []
    for e in events:
        vid = e["vid"]; oid = int(e["oid"]); t = int(e["reappear_frame"])
        gt0 = load_gt(args.data_root, vid, 0) == oid
        if gt0.sum() == 0:
            continue
        f0 = load_frame(args.data_root, vid, 0)
        predictor.set_image(f0)
        anchor = desc_for_masks(predictor, [gt0], batch=1)[0]
        first_crop, first_mask = crop_dino_mask(f0, gt0)
        ls = max(0, t - int(e["absent_len"]) - 1)
        gt_ls = load_gt(args.data_root, vid, ls) == oid
        if gt_ls.sum() == 0:
            continue
        ys, xs = np.where(gt_ls)
        ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
        last_frame = load_frame(args.data_root, vid, ls)
        last_crop, last_mask = crop_dino_mask(last_frame, gt_ls)
        neg_crop, neg_mask = ring_crop(last_frame, gt_ls)
        gt_t = load_gt(args.data_root, vid, t) == oid
        if gt_t.sum() == 0:
            continue
        frame = load_frame(args.data_root, vid, t)
        cands = gen_t(predictor, frame, gt_t, oid, ls_cx, ls_cy, 200, 32, anchor, float(gt0.mean()), gridver, args.device)
        crops, masks, cm = [], [], []
        for c in cands:
            cr, mm = crop_dino_mask(frame, c["mask"])
            if cr is None:
                continue
            crops.append(cr); masks.append(mm); cm.append(c)
        if not crops:
            continue
        cf = patch_feats(dino, crops, masks)
        tf = patch_feats(dino, [first_crop, last_crop], [first_mask, last_mask])
        nf = patch_feats(dino, [neg_crop], [neg_mask]) if neg_crop is not None else None
        # similarities
        cls_sim = (cf["cls"] @ tf["cls"].T).max(1).values.cpu().numpy()
        masked_sim = (cf["masked"] @ tf["masked"].T).max(1).values.cpu().numpy()
        grid_sim = (cf["grid"][:, None] * tf["grid"][None]).sum(2).mean((-1, -2)).max(1).values.cpu().numpy()
        if nf is not None:
            neg_sim = (cf["masked"] @ nf["masked"].T).max(1).values.cpu().numpy()
        else:
            neg_sim = np.zeros(len(cands), dtype=np.float32)
        p = np.array([c["p"] for c in cm], dtype=np.float32)
        iou = np.array([c["iou_gt"] for c in cm], dtype=np.float32)
        rows.append({
            "vid": vid, "frame": t, "obj": oid,
            "p": p.tolist(), "cls": cls_sim.tolist(), "masked": masked_sim.tolist(),
            "grid": grid_sim.tolist(), "neg": neg_sim.tolist(), "iou": iou.tolist(),
            "area": [float(c["area"]) for c in cm],
        })
        print(vid, t, "n", len(cm), "ceiling", bool((iou >= 0.5).any()), flush=True)

    if rows:
        n = len(rows); ceil = sum(1 for r in rows if max(r["iou"]) >= 0.5)
        print("events", n, "ceiling", ceil)
        def ev(wp, wc, wm, wg, wn):
            hit1 = hit5 = 0
            for r in rows:
                s = [wp * p + wc * c + wm * m + wg * g - wn * ng for p, c, m, g, ng in zip(r["p"], r["cls"], r["masked"], r["grid"], r["neg"])]
                order = sorted(range(len(s)), key=lambda i: -s[i])
                if any(r["iou"][i] >= 0.5 for i in order[:1]): hit1 += 1
                if any(r["iou"][i] >= 0.5 for i in order[:5]): hit5 += 1
            return hit1, hit5
        for combo in [(1,0,0,0,0),(0,1,0,0,0),(0,0,1,0,0),(0,0,0,1,0),(1,0,1,0,0),(1,0,0,1,0),(1,0,1,1,0),(1,0.5,1,0,0.5),(1,1,1,0,0.5),(1,0,1,1,0.5)]:
            print("combo", combo, "top1", ev(*combo)[0], "top5", ev(*combo)[1], flush=True)
        if args.out:
            json.dump(rows, open(args.out, "w"), indent=1)

if __name__ == "__main__":
    main()
