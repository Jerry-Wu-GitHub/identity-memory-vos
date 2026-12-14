import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from iver.iverlib import load_iver, make_geom, score_batch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor
from types import SimpleNamespace

_DESC_SELF = SimpleNamespace(_collect_l2=SAM2VideoPredictor._collect_l2)

SCALES = [0.5, 0.75, 1.0, 1.33, 1.77, 2.0]


def load_frame(root, vid, idx):
    p = os.path.join(root, "JPEGImages", vid, f"{idx:05d}.jpg")
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_gt(root, vid, idx, oid):
    p = os.path.join(root, "Annotations", vid, f"{idx:05d}.png")
    return np.array(Image.open(p).convert("P")) == oid


def iou(a, b):
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def color_feats(frame, mask):
    if mask.sum() < 4:
        return None
    fs = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    if ms.sum() < 2:
        return None
    hist = cv2.calcHist([fs], [0, 1, 2], ms.astype(np.uint8), [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
    s = hist.sum()
    if s <= 0:
        return None
    hist = hist / s
    mean = fs[ms].mean(0)
    return hist, mean


def hist_sim(h1, h2):
    if h1 is None or h2 is None:
        return 0.0
    return float(np.sum(np.sqrt(h1 * h2)))


def match_map(img, tmpl):
    gimg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gtmpl = cv2.cvtColor(tmpl, cv2.COLOR_RGB2GRAY)
    r1 = cv2.matchTemplate(gimg, gtmpl, cv2.TM_CCOEFF_NORMED)
    gx1 = cv2.Sobel(gimg, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(gimg, cv2.CV_32F, 0, 1, ksize=3)
    gx2 = cv2.Sobel(gtmpl, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(gtmpl, cv2.CV_32F, 0, 1, ksize=3)
    g1 = cv2.magnitude(gx1, gy1)
    g2 = cv2.magnitude(gx2, gy2)
    r2 = cv2.matchTemplate(g1, g2, cv2.TM_CCOEFF_NORMED)
    return np.nan_to_num(0.6 * r1 + 0.4 * r2, nan=-1.0, posinf=-1.0, neginf=-1.0)


def topk_peaks(res, k, radius):
    out = []
    r = res.copy()
    for _ in range(k):
        idx = int(np.argmax(r))
        y, x = divmod(idx, r.shape[1])
        v = float(r[y, x])
        if v <= -0.5:
            break
        out.append((x, y, v))
        y0, y1 = max(0, y - radius), min(r.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(r.shape[1], x + radius + 1)
        r[y0:y1, x0:x1] = -1.0
    return out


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc")
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--iver-ckpt", default="/mnt/workspace/cv_group/cim/results/v2/iver_d/iver.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--grid-stride", type=int, default=24)
    ap.add_argument("--roi-stride", type=int, default=64)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--crop-size", type=int, default=1024)
    ap.add_argument("--max-masks", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ev = json.load(open(args.events_json))
    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    ff = set()
    if args.frames:
        for part in args.frames.split(","):
            if ":" in part:
                v, f = part.split(":")
                ff.add((v.strip(), int(f)))
    by = {}
    for e in ev["events"]:
        if e["vid"] in vs and (not ff or (e["vid"], int(e["reappear_frame"])) in ff):
            by.setdefault(e["vid"], []).append(e)
    if not by:
        raise SystemExit("no events")

    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    iver, temp, _ = load_iver(args.iver_ckpt)
    out_events = []
    t0 = time.time()
    for vid, evs in sorted(by.items()):
        for e in evs:
            oid = int(e["oid"])
            t = int(e["reappear_frame"])
            abs_len = int(e["absent_len"])
            ls = max(0, t - abs_len - 1)
            gt_t = load_gt(args.data_root, vid, t, oid)
            gt_ls = load_gt(args.data_root, vid, ls, oid)
            if gt_t.sum() == 0 or gt_ls.sum() == 0:
                continue
            ys, xs = np.where(gt_ls)
            ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
            last_area = float(gt_ls.mean())
            last_hist, last_mean = color_feats(load_frame(args.data_root, vid, ls), gt_ls)
            # anchor descriptor from last-seen frame
            last_frame = load_frame(args.data_root, vid, ls)
            predictor.set_image(last_frame)
            anchor_desc = desc_for_masks(predictor, [gt_ls], batch=1)[0]
            anchor_area = float(gt_ls.mean())
            first_frame = load_frame(args.data_root, vid, 0)
            gt0 = load_gt(args.data_root, vid, 0, oid)
            predictor.set_image(first_frame)
            first_desc = desc_for_masks(predictor, [gt0], batch=1)[0]
            first_area = float(gt0.mean())

            frame = load_frame(args.data_root, vid, t)
            H, W = gt_t.shape
            predictor.set_image(frame)
            full_feats = feat_levels(predictor)
            banks = []  # (rec, mask)
            rad = args.radius
            x0, x1 = max(0, int(ls_cx - rad)), min(W, int(ls_cx + rad))
            y0, y1 = max(0, int(ls_cy - rad)), min(H, int(ls_cy + rad))

            def add(mask, source, extra):
                if mask is None or mask.sum() < 4:
                    return
                if len(banks) >= args.max_masks:
                    return
                area = float(mask.mean())
                ys2, xs2 = np.where(mask)
                cx, cy = float(xs2.mean()), float(ys2.mean())
                cf = color_feats(frame, mask)
                if cf is None:
                    return
                hist, mean = cf
                rec = {
                    "source": source,
                    "area": area,
                    "area_ratio": float(area / max(last_area, 1e-9)),
                    "pred_iou": float(extra.get("pred_iou", 0.0)),
                    "color_sim": hist_sim(hist, last_hist),
                    "color_dist": float(np.linalg.norm(mean - last_mean)),
                    "dist": float(np.hypot(cx - ls_cx, cy - ls_cy)),
                    "dist_norm": float(np.hypot(cx - ls_cx, cy - ls_cy) / max(H, W)),
                    "iou_gt": iou(mask, gt_t),
                    "point": extra.get("point"),
                    "ncc": float(extra.get("ncc", 0.0)),
                    "scale": float(extra.get("scale", 0.0)),
                }
                banks.append((rec, mask))

            # full-frame grid
            for yy in range(y0, y1, args.grid_stride):
                for xx in range(x0, x1, args.grid_stride):
                    pt = np.array([[xx, yy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
                    for k in range(len(m)):
                        add(m[k] > 0, "grid_full", {"pred_iou": float(pi[k]) if pi.size else 0.0, "point": [int(xx), int(yy)]})
            # ROI crop grid
            crop = frame[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if ch >= 8 and cw >= 8:
                scale = args.crop_size / max(ch, cw)
                nh, nw = int(round(ch * scale)), int(round(cw * scale))
                crop_r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
                predictor.set_image(crop_r)
                for yy in range(0, nh, args.roi_stride):
                    for xx in range(0, nw, args.roi_stride):
                        pt = np.array([[xx, yy]], dtype=np.float32)
                        lb = np.array([1], dtype=np.int32)
                        m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
                        for k in range(len(m)):
                            mm = m[k] > 0
                            mm = cv2.resize(mm.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                            full = np.zeros((H, W), dtype=bool)
                            full[y0:y1, x0:x1] = mm
                            add(full, "grid_roi", {"pred_iou": float(pi[k]) if pi.size else 0.0, "point": [int(xx), int(yy)]})
            # template local
            tmpl_frame = load_frame(args.data_root, vid, ls)
            ty, tx = np.where(gt_ls)
            ty0, ty1, tx0, tx1 = ty.min(), ty.max() + 1, tx.min(), tx.max() + 1
            pad = max(2, int(0.2 * max(ty1 - ty0, tx1 - tx0)))
            ty0, tx0 = max(0, ty0 - pad), max(0, tx0 - pad)
            ty1, tx1 = min(H, ty1 + pad), min(W, tx1 + pad)
            tmpl_rgb = tmpl_frame[ty0:ty1, tx0:tx1]
            tmpl_mask = gt_ls[ty0:ty1, tx0:tx1]
            predictor.set_image(frame)
            for sc in SCALES:
                th, tw = int(round(tmpl_mask.shape[0] * sc)), int(round(tmpl_mask.shape[1] * sc))
                if th < 4 or tw < 4 or th > H or tw > W:
                    continue
                tr = cv2.resize(tmpl_rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                tm = cv2.resize(tmpl_mask.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                if tm.sum() < 4:
                    continue
                res = match_map(frame, tr)
                yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
                res = res - (((xx - (ls_cx - tw / 2)) ** 2 + (yy - (ls_cy - th / 2)) ** 2) > rad ** 2) * 2.0
                for (px, py, ncc) in topk_peaks(res, 3, max(4, min(tw, th) // 2)):
                    prompt = np.zeros((H, W), dtype=np.uint8)
                    prompt[py:py + th, px:px + tw] = tm.astype(np.uint8)
                    low = cv2.resize(prompt, (256, 256), interpolation=cv2.INTER_NEAREST)
                    pt = np.array([[px + tw / 2, py + th / 2]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, mask_input=low[None], multimask_output=False)
                    add(m[0] > 0, "template", {"pred_iou": float(pi[0]) if pi.size else 0.0, "point": [int(px + tw / 2), int(py + th / 2)], "ncc": ncc, "scale": sc})

            # score IVer in batches using full-frame features
            flat, sizes = full_feats
            descs = []
            geoms = []
            geoms_first = []
            for i in range(0, len(banks), 16):
                batch = banks[i:i + 16]
                ms = [b[1] for b in batch]
                mt = torch.from_numpy(np.stack([m.astype(np.float32) for m in ms]))[:, None].cuda()
                mt = F.interpolate(mt, size=(1024, 1024), mode="nearest")
                d = SAM2VideoPredictor._collect_descriptors(_DESC_SELF, flat, sizes, mt).cpu().numpy()
                for j, (rec, mask) in enumerate(batch):
                    a, bbox, cen = SAM2VideoPredictor._collect_geom(mt[j, 0] > 0.5)
                    geoms.append(make_geom(a, anchor_area, bbox, cen, 0.0, rec["pred_iou"]))
                    geoms_first.append(make_geom(a, first_area, bbox, cen, 0.0, rec["pred_iou"]))
                descs.append(d)
            descs = np.concatenate(descs, 0) if descs else np.zeros((0, 1056), dtype=np.float32)
            if len(descs):
                ps = score_batch(iver, descs, anchor_desc, np.stack(geoms), temperature=temp)
                ps_first = score_batch(iver, descs, first_desc, np.stack(geoms_first), temperature=temp)
                for (rec, mask), p, pf in zip(banks, ps, ps_first):
                    rec["iver"] = float(p)
                    rec["iver_first"] = float(pf)
            else:
                for rec, mask in banks:
                    rec["iver"] = 0.0
                    rec["iver_first"] = 0.0
            recs = [r for r, m in banks]
            # keep at most 400: all correct + top iver + top ncc + random
            correct = [r for r in recs if r["iou_gt"] >= 0.5]
            rest = [r for r in recs if r["iou_gt"] < 0.5]
            rest.sort(key=lambda r: r["iver"], reverse=True)
            a = rest[:130]
            aids = set(id(x) for x in a)
            rest2 = [r for r in rest if id(r) not in aids]
            rest2.sort(key=lambda r: r["ncc"], reverse=True)
            b = rest2[:130]
            bids = set(id(x) for x in b)
            rest3 = [r for r in rest2 if id(r) not in bids]
            np.random.default_rng(0).shuffle(rest3)
            c = rest3[: max(0, 400 - len(a) - len(b) - len(correct))]
            keep = correct + a + b + c
            best = max([r["iou_gt"] for r in recs], default=0.0)
            print(
                f"{vid} f{t} abs{abs_len} area{e['area_at_reappear']:.5f} base{e['iou_at_reappear']:.3f} "
                f"n{len(recs)} keep{len(keep)} correct{sum(1 for r in recs if r['iou_gt']>=0.5)} best{best:.3f} "
                f"elapsed{time.time()-t0:.1f}s",
                flush=True,
            )
            out_events.append(
                {
                    "vid": vid,
                    "oid": oid,
                    "frame": t,
                    "absence": abs_len,
                    "area": float(e["area_at_reappear"]),
                    "baseline_iou": float(e.get("iou_at_reappear", 0.0)),
                    "ls": [ls_cx, ls_cy],
                    "cands": keep,
                }
            )
            del banks
        print(f"{vid}: done", flush=True)

    summary = {"events": len(out_events), "videos": len(by)}
    summary["any_correct"] = int(sum(1 for e in out_events if any(c["iou_gt"] >= 0.5 for c in e["cands"])))
    summary["any_correct_rate"] = summary["any_correct"] / max(len(out_events), 1)
    summary["total_candidates"] = int(sum(len(e["cands"]) for e in out_events))
    print(json.dumps(summary, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "events": out_events}, open(args.out, "w"))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
