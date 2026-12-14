#!/usr/bin/env python3
"""Save template proposals for delayed anchors where baseline anchor is weak.

Diagnostic E4b: uses oracle ta (from anchors log) and oracle weak gating
(baseline_iou < 0.5). Proposal templates are first-frame GT mask (given in
one-shot VOS) and the last-seen baseline prediction mask (deployable). Scale/
source selection is by template NCC (not SAM2 predicted IoU); the final mask is
produced by SAM2 mask-prompt/point decoding at the NCC peak.
"""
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


def load_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path):
    return np.asarray(Image.open(path))


def pred_mask(p, oid):
    p = np.asarray(p)
    if p.max() > 1:
        return p == oid
    return p > 0


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum(dtype=np.int64)
    union = np.logical_or(a, b).sum(dtype=np.int64)
    return float(inter / union) if union > 0 else 0.0


def template_crop(rgb, mask):
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None, None, None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = max(2, int(0.20 * max(y1 - y0, x1 - x0)))
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(mask.shape[0], y1 + pad)
    x1 = min(mask.shape[1], x1 + pad)
    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1], (float(np.mean(xs)), float(np.mean(ys)))


def match_map(img, tmpl):
    gimg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gtmpl = cv2.cvtColor(tmpl, cv2.COLOR_RGB2GRAY)
    r_gray = cv2.matchTemplate(gimg, gtmpl, cv2.TM_CCOEFF_NORMED)
    gx1 = cv2.Sobel(gimg, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(gimg, cv2.CV_32F, 0, 1, ksize=3)
    gx2 = cv2.Sobel(gtmpl, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(gtmpl, cv2.CV_32F, 0, 1, ksize=3)
    g1 = cv2.magnitude(gx1, gy1)
    g2 = cv2.magnitude(gx2, gy2)
    r_grad = cv2.matchTemplate(g1, g2, cv2.TM_CCOEFF_NORMED)
    res = 0.6 * r_gray + 0.4 * r_grad
    return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)


def best_peak(res, center, radius):
    if center is not None and radius > 0:
        yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
        dist2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
        res = res - (dist2 > radius ** 2) * 2.0
    idx = int(np.argmax(res))
    y, x = divmod(idx, res.shape[1])
    return x, y, float(res[y, x])


def place_mask(shape, tmpl_mask, x, y):
    H, W = shape
    th, tw = tmpl_mask.shape
    out = np.zeros((H, W), dtype=np.uint8)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + tw), min(H, y + th)
    if x1 <= x0 or y1 <= y0:
        return out
    out[y0:y1, x0:x1] = tmpl_mask[y0 - y:y1 - y, x0 - x:x1 - x]
    return out


def best_candidate(frame, rgb_s, mask_s, local_radius):
    crop_rgb, crop_mask, center = template_crop(rgb_s, mask_s)
    if crop_rgb is None:
        return None
    H, W = frame.shape[:2]
    best = None
    for scale in SCALES:
        h, w = crop_mask.shape
        nh, nw = max(2, int(round(h * scale))), max(2, int(round(w * scale)))
        if nh > H or nw > W or nh > 900 or nw > 900:
            continue
        trgb = cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        tmask = cv2.resize(crop_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        if tmask.sum() < 4:
            continue
        res = match_map(frame, trgb)
        x, y, score = best_peak(res, center, local_radius)
        if best is None or score > best["ncc"]:
            best = {"ncc": score, "scale": scale, "x": x, "y": y, "tmask": tmask,
                    "cx": x + tmask.shape[1] / 2.0, "cy": y + tmask.shape[0] / 2.0}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json")
    ap.add_argument("--anchors", default="/tmp/v7/oracle_delayed_s2dev.jsonl")
    ap.add_argument("--data-root", default="/tmp/formal377/train")
    ap.add_argument("--base-pred", default="/tmp/v4/a3_s2dev")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--meta-out", required=True)
    ap.add_argument("--ckpt", default="/mnt/workspace/models/sam2/sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--local-radius", type=float, default=250.0)
    ap.add_argument("--videos", default="")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    events = json.load(open(args.events))
    events = events["events"] if isinstance(events, dict) else events
    if args.videos:
        keep = set(x.strip() for x in args.videos.split(",") if x.strip())
        events = [e for e in events if e["vid"] in keep]
    ta_by_key = {}
    for line in open(args.anchors):
        r = json.loads(line)
        if r.get("status") == "repaired":
            ta_by_key[(r["vid"], int(r["oid"]), int(r["rf"]))] = (int(r["ta"]), float(r["anchor_iou_baseline"]))
    os.makedirs(args.out_dir, exist_ok=True)
    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    meta = []
    n_done = 0
    t0 = time.time()
    for ei, e in enumerate(events):
        vid, oid, rf = e["vid"], int(e["oid"]), int(e["reappear_frame"])
        pair = ta_by_key.get((vid, oid, rf))
        if pair is None:
            continue
        ta, base_iou = pair
        if base_iou >= args.threshold:
            continue
        if args.max_events > 0 and n_done >= args.max_events:
            break
        adir = os.path.join(args.data_root, "Annotations", vid)
        jdir = os.path.join(args.data_root, "JPEGImages", vid)
        bdir = os.path.join(args.base_pred, vid)
        gt_ta = load_mask(os.path.join(adir, f"{ta:05d}.png")) == oid
        if gt_ta.sum() == 0:
            continue
        frame = load_rgb(os.path.join(jdir, f"{ta:05d}.jpg"))
        H, W = frame.shape[:2]
        predictor.set_image(frame)
        cands = []
        # source 1: first-frame GT mask
        gt0 = load_mask(os.path.join(adir, "00000.png")) == oid
        if gt0.sum() > 0:
            b = best_candidate(frame, load_rgb(os.path.join(jdir, "00000.jpg")), gt0, args.local_radius)
            if b is not None:
                b["source"] = "first"
                cands.append(b)
        # source 2: last-seen baseline prediction mask (or earlier non-empty baseline)
        abs_len = int(e["absent_len"])
        ls0 = max(0, rf - abs_len - 1)
        for ls in range(ls0, max(-1, ls0 - 10), -1):
            bp = os.path.join(bdir, f"{ls:05d}.png")
            if not os.path.exists(bp):
                continue
            bm = pred_mask(load_mask(bp), oid)
            if bm.sum() == 0:
                continue
            b = best_candidate(frame, load_rgb(os.path.join(jdir, f"{ls:05d}.jpg")), bm, args.local_radius)
            if b is not None:
                b["source"] = f"lastpred{ls}"
                cands.append(b)
            break
        if not cands:
            continue
        cands.sort(key=lambda z: -z["ncc"])
        b = cands[0]
        prompt = place_mask((H, W), b["tmask"].astype(np.uint8), b["x"], b["y"])
        if prompt.sum() == 0:
            continue
        pts = np.array([[b["cx"], b["cy"]]], dtype=np.float32)
        lbs = np.array([1], dtype=np.int32)
        mask = None
        pred_iou = 0.0
        try:
            prompt_low = cv2.resize(prompt, (256, 256), interpolation=cv2.INTER_NEAREST)
            m1, i1, l1 = predictor.predict(
                point_coords=pts, point_labels=lbs,
                mask_input=prompt_low[None, :, :], multimask_output=False,
            )
            mask = m1[0] > 0
            pred_iou = float(i1[0]) if i1.size else 0.0
        except Exception:
            pass
        if mask is None:
            try:
                ms, is_, _ = predictor.predict(point_coords=pts, point_labels=lbs, multimask_output=True)
                j = int(np.argmax(is_)) if is_.size else 0
                mask = ms[j] > 0
                pred_iou = float(is_[j]) if is_.size else 0.0
            except Exception:
                continue
        fn = f"{vid}_{oid}_{rf}_{ta}.png"
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(os.path.join(args.out_dir, fn))
        rec = {"vid": vid, "oid": oid, "rf": rf, "ta": ta, "baseline_iou": round(base_iou, 4),
               "source": b["source"], "scale": b["scale"], "ncc": round(b["ncc"], 4),
               "pred_mask": round(pred_iou, 4), "mask_file": fn,
               "iou_gt_anchor": round(mask_iou(mask > 0, gt_ta), 4),
               "area": round(float(mask.mean()), 6)}
        meta.append(rec)
        n_done += 1
        if n_done % 10 == 0:
            print(f"[{n_done}] {time.time()-t0:.1f}s", flush=True)
    json.dump({"summary": {"n": len(meta), "elapsed_s": round(time.time() - t0, 1)}, "events": meta},
              open(args.meta_out, "w"), indent=1)
    ious = [m["iou_gt_anchor"] for m in meta]
    print(json.dumps({"n": len(meta), "anchor_ge0.5": round(sum(x >= 0.5 for x in ious) / max(len(ious), 1), 4),
                      "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    print("wrote", args.meta_out)


if __name__ == "__main__":
    main()
