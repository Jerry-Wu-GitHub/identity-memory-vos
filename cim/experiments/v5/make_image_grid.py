import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

_DESC_SELF = SimpleNamespace(_collect_l2=SAM2VideoPredictor._collect_l2)
TFM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


def load_frame(root, vid, idx):
    p = os.path.join(root, "JPEGImages", vid, f"{idx:05d}.jpg")
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_gt(root, vid, idx):
    p = os.path.join(root, "Annotations", vid, f"{idx:05d}.png")
    return np.array(Image.open(p).convert("P"))


def iou(a, b):
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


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


def dino_feats(dino, crops):
    if not crops:
        return np.zeros((0, 384), dtype=np.float32)
    x = torch.stack([TFM(Image.fromarray(c)) for c in crops]).cuda()
    with torch.no_grad():
        f = dino(x)
    return F.normalize(f.float(), dim=-1).cpu().numpy()


def feat_levels(predictor):
    f = predictor._features
    high = f["high_res_feats"]
    emb = f["image_embed"]
    levels = [high[0], high[1], emb]
    sizes = []
    flat = []
    for x in levels:
        h, w = int(x.shape[2]), int(x.shape[3])
        c = int(x.shape[1])
        sizes.append((h, w))
        flat.append(x.permute(2, 3, 0, 1).reshape(h * w, 1, c).squeeze(1).contiguous())
    return flat, sizes


def desc_for_masks(predictor, masks, batch=16):
    flat, sizes = feat_levels(predictor)
    out = []
    for i in range(0, len(masks), batch):
        ms = masks[i:i + batch]
        mt = torch.from_numpy(np.stack([m.astype(np.float32) for m in ms]))[:, None].cuda()
        mt = F.interpolate(mt, size=(1024, 1024), mode="nearest")
        d = SAM2VideoPredictor._collect_descriptors(_DESC_SELF, flat, sizes, mt)
        out.append(d.cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 1056), dtype=np.float32)


def geom(mask, W, H):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0, [0.0, 0.0, 0.0, 0.0], [0.0, 0.0]
    return (
        float(mask.mean()),
        [float(xs.min()) / W, float(ys.min()) / H, float(xs.max() + 1) / W, float(ys.max() + 1) / H],
        [float(xs.mean()) / W, float(ys.mean()) / H],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--max-events-per-video", type=int, default=3)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    vids = json.load(open(args.videos_json))
    if args.max_videos > 0:
        vids = vids[: args.max_videos]
    vset = set(vids)
    ev = json.load(open(args.events_json))["events"]
    by = {}
    for e in ev:
        if e["vid"] in vset:
            by.setdefault(e["vid"], []).append(e)
    os.makedirs(args.out_dir, exist_ok=True)
    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    try:
        dino = torch.hub.load(
            "/root/.cache/torch/hub/facebookresearch_dinov2_main",
            "dinov2_vits14",
            source="local",
        ).to(args.device).eval()
    except Exception:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(args.device).eval()
    t0 = time.time()
    for vi, vid in enumerate(vids):
        if vid not in by:
            continue
        evs = by[vid]
        if args.max_events_per_video > 0 and len(evs) > args.max_events_per_video:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(evs), size=args.max_events_per_video, replace=False)
            evs = [evs[i] for i in sorted(idx.tolist())]
        gt0 = load_gt(args.data_root, vid, 0)
        oids = [int(v) for v in np.unique(gt0) if int(v) > 0]
        if not oids:
            continue
        first = load_frame(args.data_root, vid, 0)
        predictor.set_image(first)
        anchors = {}
        anchor_areas = {}
        first_feats = {}
        for oid in oids:
            m = gt0 == oid
            if m.sum() == 0:
                continue
            d = desc_for_masks(predictor, [m], batch=1)[0]
            anchors[str(oid)] = d.astype(np.float16)
            anchor_areas[str(oid)] = float(m.mean())
            c0 = crop_dino(first, m)
            if c0 is not None:
                first_feats[str(oid)] = dino_feats(dino, [c0])[0]
        frames, objs, points, areas, bboxes, cents, preds, ious, descs = [], [], [], [], [], [], [], [], []
        dino_first, dino_last, dino_max = [], [], []
        metas = {}
        for e in evs:
            oid = int(e["oid"])
            if str(oid) not in anchors:
                continue
            t = int(e["reappear_frame"])
            ls = max(0, t - int(e["absent_len"]) - 1)
            gt_t = load_gt(args.data_root, vid, t)
            tgt = gt_t == oid
            gt_ls = load_gt(args.data_root, vid, ls)
            mls = gt_ls == oid
            if tgt.sum() == 0 or mls.sum() == 0:
                continue
            ys, xs = np.where(mls)
            cx, cy = float(xs.mean()), float(ys.mean())
            last_area = float(mls.mean())
            metas[f"{oid}:{t}"] = [ls, cx, cy, last_area]
            last_frame = load_frame(args.data_root, vid, ls)
            last_crop = crop_dino(last_frame, mls)
            last_feat = dino_feats(dino, [last_crop])[0] if last_crop is not None else None
            ff = first_feats.get(str(oid))
            frame = load_frame(args.data_root, vid, t)
            H, W = tgt.shape
            predictor.set_image(frame)
            full_feats = feat_levels(predictor)
            x0 = max(0, int(cx - args.radius))
            x1 = min(W, int(cx + args.radius))
            y0 = max(0, int(cy - args.radius))
            y1 = min(H, int(cy + args.radius))
            pend_masks = []
            pend_meta = []
            for yy in range(y0, y1, args.stride):
                for xx in range(x0, x1, args.stride):
                    pt = np.array([[xx, yy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
                    for k in range(len(m)):
                        mask = m[k] > 0
                        if mask.sum() < 4:
                            continue
                        area, bbox, cen = geom(mask, W, H)
                        pend_masks.append(mask)
                        pend_meta.append(
                            {
                                "frame": t, "obj": oid, "point": [int(xx), int(yy)],
                                "area": float(area), "bbox": bbox, "centroid": cen,
                                "pred_iou": float(pi[k]) if pi.size else 0.0,
                                "obj_score": 0.0, "iou_head": float(pi[k]) if pi.size else 0.0,
                                "iou_gt": iou(mask, tgt),
                            }
                        )
            dino_crops = [crop_dino(frame, m) for m in pend_masks]
            keep = [i for i, c in enumerate(dino_crops) if c is not None]
            if keep:
                cf = dino_feats(dino, [dino_crops[i] for i in keep])
                dfirst = cf @ ff.reshape(-1) if ff is not None else np.zeros(len(keep))
                dlast = cf @ last_feat.reshape(-1) if last_feat is not None else np.zeros(len(keep))
                dmax = np.maximum(dfirst, dlast)
            else:
                dfirst = dlast = dmax = np.zeros(0)
            dfirst_full = np.zeros(len(pend_masks), dtype=np.float32)
            dlast_full = np.zeros(len(pend_masks), dtype=np.float32)
            dmax_full = np.zeros(len(pend_masks), dtype=np.float32)
            for jj, ii in enumerate(keep):
                dfirst_full[ii] = dfirst[jj]
                dlast_full[ii] = dlast[jj]
                dmax_full[ii] = dmax[jj]
            for i in range(0, len(pend_masks), 16):
                batch = pend_masks[i:i + 16]
                flat, sizes = full_feats
                mt = torch.from_numpy(np.stack([b.astype(np.float32) for b in batch]))[:, None].cuda()
                mt = F.interpolate(mt, size=(1024, 1024), mode="nearest")
                d = SAM2VideoPredictor._collect_descriptors(_DESC_SELF, flat, sizes, mt).cpu().numpy()
                for j, rec in enumerate(pend_meta[i:i + 16]):
                    frames.append(rec["frame"]); objs.append(rec["obj"]); points.append(rec["point"])
                    areas.append(rec["area"]); bboxes.append(rec["bbox"]); cents.append(rec["centroid"])
                    preds.append(rec["pred_iou"]); ious.append(rec["iou_gt"])
                    descs.append(d[j].astype(np.float16))
                    dino_first.append(dfirst_full[i + j]); dino_last.append(dlast_full[i + j]); dino_max.append(dmax_full[i + j])
        if not frames:
            continue
        np.savez_compressed(
            os.path.join(args.out_dir, vid + ".npz"),
            frames=np.array(frames, dtype=np.int64),
            objs=np.array(objs, dtype=np.int64),
            points=np.array(points, dtype=np.int64),
            areas=np.array(areas, dtype=np.float32),
            bboxes=np.array(bboxes, dtype=np.float32),
            cents=np.array(cents, dtype=np.float32),
            preds=np.array(preds, dtype=np.float32),
            obj_scores=np.zeros(len(frames), dtype=np.float32),
            iou_heads=np.array(preds, dtype=np.float32),
            ious=np.array(ious, dtype=np.float32),
            dino_first=np.array(dino_first, dtype=np.float32),
            dino_last=np.array(dino_last, dtype=np.float32),
            dino_max=np.array(dino_max, dtype=np.float32),
            descs=np.stack(descs).astype(np.float16),
            anchors=json.dumps({k: v.tolist() for k, v in anchors.items()}),
            anchor_areas=json.dumps(anchor_areas),
            meta=json.dumps(metas),
        )
        print(vid, "events", len(evs), "records", len(frames), "time", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

