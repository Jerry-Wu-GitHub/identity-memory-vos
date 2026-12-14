import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

SCALES = [0.5, 0.75, 1.0, 1.33, 1.77, 2.0]


def load_frame(root, vid, idx):
    p = os.path.join(root, "JPEGImages", vid, f"{idx:05d}.jpg")
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_gt(root, vid, idx, oid):
    p = os.path.join(root, "Annotations", vid, f"{idx:05d}.png")
    return np.array(Image.open(p).convert("P")) == oid


def load_pred(pred_root, vid, idx, oid):
    p = os.path.join(pred_root, vid, f"{idx:05d}.png")
    if not os.path.exists(p):
        return None
    a = np.array(Image.open(p).convert("P"))
    return a == oid


def iou(a, b):
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def color_feats(frame, mask, frame_small=None, mask_small=None):
    if mask.sum() < 4:
        return None
    if frame_small is None:
        frame_small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
    if mask_small is None:
        mask_small = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    if mask_small.sum() < 2:
        return None
    hist = cv2.calcHist([frame_small], [0, 1, 2], mask_small.astype(np.uint8), [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist = hist.flatten()
    s = hist.sum()
    if s <= 0:
        return None
    hist = hist / s
    mean = frame_small[mask_small].mean(0)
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
    res = 0.6 * r1 + 0.4 * r2
    return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)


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


SHAPE_GT = None


def shape_iou_at(gt_mask, cand_mask, scales=(1.0, 0.75, 1.33)):
    if gt_mask is None:
        return 0.0
    ys, xs = np.where(cand_mask)
    if len(xs) == 0:
        return 0.0
    cx, cy = float(xs.mean()), float(ys.mean())
    ys2, xs2 = np.where(gt_mask)
    if len(xs2) == 0:
        return 0.0
    y0, y1, x0, x1 = ys2.min(), ys2.max() + 1, xs2.min(), xs2.max() + 1
    crop = gt_mask[y0:y1, x0:x1]
    best = 0.0
    for sc in scales:
        nh = max(2, int(round((y1 - y0) * sc)))
        nw = max(2, int(round((x1 - x0) * sc)))
        r = cv2.resize(crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        full = np.zeros_like(gt_mask)
        px = int(round(cx - nw / 2.0))
        py = int(round(cy - nh / 2.0))
        x0c, y0c = max(0, px), max(0, py)
        x1c, y1c = min(full.shape[1], px + nw), min(full.shape[0], py + nh)
        if x1c <= x0c or y1c <= y0c:
            continue
        full[y0c:y1c, x0c:x1c] = r[y0c - py:y1c - py, x0c - px:x1c - px]
        best = max(best, iou(full, cand_mask))
    return best


def add_cand(cands, frame, mask, gt_t, last_h, last_mean, last_area, last_cx, last_cy, source, extra):
    if mask is None or mask.sum() < 4:
        return
    area = float(mask.mean())
    ys, xs = np.where(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    cf = color_feats(frame, mask)
    if cf is None:
        return
    hist, mean = cf
    hsim = hist_sim(hist, last_h)
    cdist = float(np.linalg.norm(mean - last_mean))
    dist = float(np.hypot(cx - last_cx, cy - last_cy))
    rec = {
        "source": source,
        "area": area,
        "area_ratio": float(area / max(last_area, 1e-9)),
        "pred_iou": float(extra.get("pred_iou", 0.0)),
        "color_sim": float(hsim),
        "color_dist": float(cdist),
        "dist": dist,
        "dist_norm": float(dist / max(frame.shape[0], frame.shape[1])),
        "iou_gt": iou(mask, gt_t),
        "shape_iou": float(shape_iou_at(SHAPE_GT, mask)),
        "point": extra.get("point"),
        "ncc": float(extra.get("ncc", 0.0)),
        "scale": float(extra.get("scale", 0.0)),
    }
    cands.append(rec)


def dedup(cands, max_keep=400):
    if len(cands) <= max_keep:
        return cands
    # keep top by pred_iou, color_sim, correct, and random
    correct = [c for c in cands if c["iou_gt"] >= 0.5]
    rest = [c for c in cands if c["iou_gt"] < 0.5]
    rest.sort(key=lambda c: c["pred_iou"], reverse=True)
    a = rest[: max_keep // 3]
    aids = set(id(x) for x in a)
    rest2 = [c for c in rest if id(c) not in aids]
    rest2.sort(key=lambda c: c["color_sim"], reverse=True)
    b = rest2[: max_keep // 3]
    bids = set(id(x) for x in b)
    rest3 = [c for c in rest2 if id(c) not in bids]
    rng = np.random.default_rng(0)
    rng.shuffle(rest3)
    room = max(0, max_keep - len(a) - len(b) - len(correct))
    c = rest3[:room]
    return correct + a + b + c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pred-root", default="")
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,e3dcd186,zlxq5x54")
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--grid-stride", type=int, default=24)
    ap.add_argument("--roi-stride", type=int, default=64)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--crop-size", type=int, default=1024)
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
            global SHAPE_GT
            SHAPE_GT = gt_ls
            ys, xs = np.where(gt_ls)
            ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
            last_area = float(gt_ls.mean())
            frame = load_frame(args.data_root, vid, t)
            H, W = gt_t.shape
            last_frame = load_frame(args.data_root, vid, ls)
            last_hist, last_mean = color_feats(last_frame, gt_ls)
            cands = []
            rad = args.radius
            x0, x1 = max(0, int(ls_cx - rad)), min(W, int(ls_cx + rad))
            y0, y1 = max(0, int(ls_cy - rad)), min(H, int(ls_cy + rad))

            predictor.set_image(frame)
            # full-frame grid
            for yy in range(y0, y1, args.grid_stride):
                for xx in range(x0, x1, args.grid_stride):
                    pt = np.array([[xx, yy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, _ = predictor.predict(point_coords=pt, point_labels=lb, multimask_output=True)
                    for k in range(len(m)):
                        add_cand(
                            cands, frame, m[k] > 0, gt_t, last_hist, last_mean, last_area,
                            ls_cx, ls_cy, "grid_full",
                            {"pred_iou": float(pi[k]) if pi.size else 0.0, "point": [int(xx), int(yy)]},
                        )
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
                            add_cand(
                                cands, frame, full, gt_t, last_hist, last_mean, last_area,
                                ls_cx, ls_cy, "grid_roi",
                                {"pred_iou": float(pi[k]) if pi.size else 0.0, "point": [int(xx), int(yy)]},
                            )
            # template local
            tmpl_rgb_full = load_frame(args.data_root, vid, ls)
            tmask_full = gt_ls
            ys2, xs2 = np.where(tmask_full)
            ty0, ty1 = ys2.min(), ys2.max() + 1
            tx0, tx1 = xs2.min(), xs2.max() + 1
            pad = max(2, int(0.2 * max(ty1 - ty0, tx1 - tx0)))
            ty0, tx0 = max(0, ty0 - pad), max(0, tx0 - pad)
            ty1, tx1 = min(H, ty1 + pad), min(W, tx1 + pad)
            tmpl_rgb = tmpl_rgb_full[ty0:ty1, tx0:tx1]
            tmpl_mask = tmask_full[ty0:ty1, tx0:tx1]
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
                ccx = ls_cx - tw / 2.0
                ccy = ls_cy - th / 2.0
                res = res - (((xx - ccx) ** 2 + (yy - ccy) ** 2) > rad ** 2) * 2.0
                peaks = topk_peaks(res, 3, max(4, min(tw, th) // 2))
                for (px, py, ncc) in peaks:
                    prompt = np.zeros((H, W), dtype=np.uint8)
                    prompt[py:py + th, px:px + tw] = tm.astype(np.uint8)
                    if prompt.sum() == 0:
                        continue
                    low = cv2.resize(prompt, (256, 256), interpolation=cv2.INTER_NEAREST)
                    pt = np.array([[px + tw / 2, py + th / 2]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, lo = predictor.predict(
                        point_coords=pt, point_labels=lb, mask_input=low[None], multimask_output=False
                    )
                    add_cand(
                        cands, frame, m[0] > 0, gt_t, last_hist, last_mean, last_area,
                        ls_cx, ls_cy, "template",
                        {"pred_iou": float(pi[0]) if pi.size else 0.0, "point": [int(px + tw / 2), int(py + th / 2)], "ncc": ncc, "scale": sc},
                    )
            # default refine
            if args.pred_root:
                dm = load_pred(args.pred_root, vid, t, oid)
                if dm is not None and dm.sum() > 4:
                    ys3, xs3 = np.where(dm)
                    dcx, dcy = float(xs3.mean()), float(ys3.mean())
                    low = cv2.resize(dm.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
                    pt = np.array([[dcx, dcy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, pi, _ = predictor.predict(
                        point_coords=pt, point_labels=lb, mask_input=low[None], multimask_output=False
                    )
                    add_cand(
                        cands, frame, m[0] > 0, gt_t, last_hist, last_mean, last_area,
                        ls_cx, ls_cy, "default_refine",
                        {"pred_iou": float(pi[0]) if pi.size else 0.0, "point": [int(dcx), int(dcy)]},
                    )

            cands = dedup(cands, 400)
            best = max([c["iou_gt"] for c in cands], default=0.0)
            correct = [c for c in cands if c["iou_gt"] >= 0.5]
            print(
                f"{vid} f{t} abs{abs_len} area{e['area_at_reappear']:.5f} "
                f"base{e['iou_at_reappear']:.3f} cand{len(cands)} correct{len(correct)} best{best:.3f} "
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
                    "cands": cands,
                }
            )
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
