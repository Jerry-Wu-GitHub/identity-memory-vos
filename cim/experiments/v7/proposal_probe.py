#!/usr/bin/env python3
"""E4a pilot: identity-conditioned proposals at delayed anchors (hard5/S2 dev).

For each event, at its delayed anchor frame ta:
  - template = last-seen GT mask (or first-frame GT mask) + RGB crop;
  - template NCC (gray+grad, multi-scale, local radius) -> top peak;
  - proposals:
      P_NCC: placed template mask at peak
      P_mask: SAM2 mask prompt (placed mask) + point at peak center, refined
      P_point: SAM2 point prompt at peak center (best-of-3 by predicted IoU)
  - compare IoU with GT at ta against the baseline anchor IoU.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

SCALES = [0.5, 0.75, 1.0, 1.33, 1.77, 2.0]


def load_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_gt(path):
    return np.asarray(Image.open(path).convert("P"))


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum(dtype=np.int64)
    union = np.logical_or(a, b).sum(dtype=np.int64)
    return float(inter / union) if union > 0 else 0.0


def resize_template(rgb, mask, scale):
    h, w = mask.shape
    nh, nw = max(2, int(round(h * scale))), max(2, int(round(w * scale)))
    if nh > 900 or nw > 900:
        return None, None
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() < 4:
        return None, None
    return r, m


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
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return res


def best_peak(res, local_center=None, local_radius=0.0):
    if local_center is not None and local_radius > 0:
        yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
        dist2 = (xx - local_center[0]) ** 2 + (yy - local_center[1]) ** 2
        res = res - (dist2 > local_radius ** 2) * 2.0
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json")
    ap.add_argument("--anchors", default="/tmp/v7/oracle_delayed_s2dev.jsonl")
    ap.add_argument("--data-root", default="/tmp/formal377/train")
    ap.add_argument("--videos", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="/mnt/workspace/models/sam2/sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--local-radius", type=float, default=250.0)
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    events = json.load(open(args.events))
    events = events["events"] if isinstance(events, dict) else events
    ta_by_key = {}
    for line in open(args.anchors):
        r = json.loads(line)
        if r.get("status") == "repaired":
            ta_by_key[(r["vid"], int(r["oid"]), int(r["rf"]))] = (
                int(r["ta"]), float(r.get("anchor_iou_baseline", 0.0))
            )
    if args.videos:
        keep = set(x.strip() for x in args.videos.split(",") if x.strip())
        events = [e for e in events if e["vid"] in keep]
    if args.max_events > 0:
        events = events[: args.max_events]

    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    rows = []
    t0 = time.time()
    for ei, e in enumerate(events):
        vid, oid, rf = e["vid"], int(e["oid"]), int(e["reappear_frame"])
        ta_pair = ta_by_key.get((vid, oid, rf))
        if ta_pair is None:
            continue
        ta, base_iou = ta_pair
        abs_len = int(e["absent_len"])
        ls = max(0, rf - abs_len - 1)
        jdir = os.path.join(args.data_root, "JPEGImages", vid)
        adir = os.path.join(args.data_root, "Annotations", vid)
        gt_ta = load_gt(os.path.join(adir, f"{ta:05d}.png")) == oid
        if gt_ta.sum() == 0:
            continue
        frame = load_rgb(os.path.join(jdir, f"{ta:05d}.jpg"))
        H, W = frame.shape[:2]
        predictor.set_image(frame)
        res_row = {"vid": vid, "oid": oid, "rf": rf, "ta": ta, "abs_len": abs_len,
                   "baseline_iou": round(base_iou, 4), "proposals": {}}
        for src_name, sframe in (("last", ls), ("first", 0)):
            gt_s = load_gt(os.path.join(adir, f"{sframe:05d}.png")) == oid
            if gt_s.sum() == 0:
                continue
            rgb_s = load_rgb(os.path.join(jdir, f"{sframe:05d}.jpg"))
            crop_rgb, crop_mask, center = template_crop(rgb_s, gt_s)
            if crop_rgb is None:
                continue
            # local center in target frame: use same coordinates as template source
            local_center = center
            best = None
            for scale in SCALES:
                trgb, tmask = resize_template(crop_rgb, crop_mask, scale)
                if trgb is None:
                    continue
                if trgb.shape[0] > frame.shape[0] or trgb.shape[1] > frame.shape[1]:
                    continue
                res = match_map(frame, trgb)
                x, y, score = best_peak(res, local_center=local_center, local_radius=args.local_radius)
                if best is None or score > best["ncc"]:
                    best = {"scale": scale, "x": x, "y": y, "ncc": score, "tmask": tmask,
                            "cx": x + tmask.shape[1] / 2.0, "cy": y + tmask.shape[0] / 2.0}
            if best is None:
                continue
            tmask = best["tmask"].astype(np.uint8)
            prompt = place_mask((H, W), tmask, best["x"], best["y"])
            iou_ncc = mask_iou(prompt > 0, gt_ta)
            # SAM2 mask-prompt + point
            pt = np.array([[best["cx"], best["cy"]]], dtype=np.float32)
            lb = np.array([1], dtype=np.int32)
            iou_mask = 0.0
            pred_mask = 0.0
            try:
                prompt_low = cv2.resize(prompt, (256, 256), interpolation=cv2.INTER_NEAREST)
                m1, i1, l1 = predictor.predict(
                    point_coords=pt, point_labels=lb,
                    mask_input=prompt_low[None, :, :], multimask_output=False,
                )
                m1 = m1[0] > 0
                iou_mask = mask_iou(m1, gt_ta)
                pred_mask = float(i1[0]) if i1.size else 0.0
            except Exception as ex:
                pass
            # point only
            iou_point_best = 0.0
            iou_point_any = 0.0
            pred_point = 0.0
            try:
                ms, is_, _ = predictor.predict(
                    point_coords=pt, point_labels=lb, multimask_output=True,
                )
                ious = [mask_iou(m > 0, gt_ta) for m in ms]
                j = int(np.argmax(is_)) if is_.size else 0
                pred_point = float(is_[j]) if is_.size else 0.0
                iou_point_best = float(ious[j]) if ious else 0.0
                iou_point_any = float(max(ious)) if ious else 0.0
            except Exception:
                pass
            res_row["proposals"][src_name] = {
                "scale": best["scale"], "ncc": round(best["ncc"], 4),
                "iou_ncc": round(iou_ncc, 4),
                "iou_mask_prompt": round(iou_mask, 4),
                "pred_mask": round(pred_mask, 4),
                "iou_point_bestpred": round(iou_point_best, 4),
                "iou_point_any": round(iou_point_any, 4),
                "pred_point": round(pred_point, 4),
            }
        if a := res_row["proposals"]:
            rows.append(res_row)
        if (ei + 1) % 20 == 0:
            print(f"[{ei+1}/{len(events)}] {time.time()-t0:.1f}s", flush=True)
    # aggregate
    def rate(rows, key, thr=0.5):
        vals = [r[key] for r in rows if key in r]
        return round(sum(v >= thr for v in vals) / max(len(vals), 1), 4), len(vals)

    summary = {"n": len(rows)}
    for src in ("last", "first"):
        for key in ("iou_ncc", "iou_mask_prompt", "iou_point_bestpred", "iou_point_any"):
            s = [r["proposals"][src] for r in rows if src in r["proposals"]]
            summary[f"{src}_{key}_ge0.5"] = round(sum(x[key] >= 0.5 for x in s) / max(len(s), 1), 4)
            summary[f"{src}_{key}_n"] = len(s)
            summary[f"{src}_{key}_mean"] = round(float(np.mean([x[key] for x in s])) if s else 0.0, 4)
    # combined oracle: best of last/first for each proposal type
    for key in ("iou_ncc", "iou_mask_prompt", "iou_point_any"):
        vals = []
        for r in rows:
            ps = list(r["proposals"].values())
            if ps:
                vals.append(max(p.get(key, 0.0) for p in ps))
        summary[f"oracle_best_{key}_ge0.5"] = round(sum(v >= 0.5 for v in vals) / max(len(vals), 1), 4)
        summary[f"oracle_best_{key}_mean"] = round(float(np.mean(vals)) if vals else 0.0, 4)
    summary["baseline_anchor_ge0.5"] = round(sum(r["baseline_iou"] >= 0.5 for r in rows) / max(len(rows), 1), 4)
    summary["baseline_anchor_mean"] = round(float(np.mean([r["baseline_iou"] for r in rows])) if rows else 0.0, 4)
    weak = [r for r in rows if r["baseline_iou"] < 0.5]
    strong = [r for r in rows if r["baseline_iou"] >= 0.5]
    summary["weak_baseline_n"] = len(weak)
    summary["strong_baseline_n"] = len(strong)
    for name, sub in (("weak", weak), ("strong", strong)):
        for key in ("iou_ncc", "iou_mask_prompt", "iou_point_bestpred", "iou_point_any"):
            vals = []
            for r in sub:
                ps = list(r["proposals"].values())
                if ps:
                    vals.append(max(p.get(key, 0.0) for p in ps))
            summary[f"{name}_oraclebest_{key}_ge0.5"] = round(sum(v >= 0.5 for v in vals) / max(len(vals), 1), 4)
            summary[f"{name}_oraclebest_{key}_mean"] = round(float(np.mean(vals)) if vals else 0.0, 4)
    print(json.dumps(summary, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "events": rows}, open(args.out, "w"), indent=1)
    print("wrote", args.out, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
