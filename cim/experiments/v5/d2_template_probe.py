import argparse
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

SCALES = [0.5, 0.75, 1.0, 1.33, 1.77, 2.0]


def load_frame(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_gt(path):
    return np.array(Image.open(path).convert("P"))


def frame_path(root, vid, idx, sub):
    return os.path.join(root, sub, vid, f"{idx:05d}.{'jpg' if sub == 'JPEGImages' else 'png'}")


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / max(union, 1))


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


def match_map(img, tmpl, mask):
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


def topk_peaks(res, k, radius):
    out = []
    r = res.copy()
    for _ in range(k):
        idx = int(np.argmax(r))
        y, x = divmod(idx, r.shape[1])
        v = float(r[y, x])
        if v <= 0:
            break
        out.append((x, y, v))
        y0, y1 = max(0, y - radius), min(r.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(r.shape[1], x + radius + 1)
        r[y0:y1, x0:x1] = -1.0
    return out


def place_mask(shape, tmpl_mask, x, y):
    h, w = shape
    th, tw = tmpl_mask.shape
    out = np.zeros((h, w), dtype=np.uint8)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + tw), min(h, y + th)
    if x1 <= x0 or y1 <= y0:
        return out
    out[y0:y1, x0:x1] = tmpl_mask[y0 - y:y1 - y, x0 - x:x1 - x]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186")
    ap.add_argument("--max-events-per-video", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--scales", default=",".join(str(x) for x in SCALES))
    ap.add_argument("--local-radius", type=float, default=0.0)
    args = ap.parse_args()

    scales = [float(x) for x in args.scales.split(",")]
    videos = set(v.strip() for v in args.videos.split(",") if v.strip())
    with open(args.events_json) as f:
        ev = json.load(f)
    events = [e for e in ev["events"] if e["vid"] in videos]
    by_vid = defaultdict(list)
    for e in events:
        by_vid[e["vid"]].append(e)
    if args.max_events_per_video > 0:
        by_vid = {k: v[: args.max_events_per_video] for k, v in by_vid.items()}

    print(f"events={sum(len(v) for v in by_vid.values())} videos={len(by_vid)}", flush=True)
    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)

    results = []
    t0 = time.time()
    for vid, evs in sorted(by_vid.items()):
        jdir = os.path.join(args.data_root, "JPEGImages", vid)
        adir = os.path.join(args.data_root, "Annotations", vid)
        n_frames = len([p for p in os.listdir(jdir) if p.endswith(".jpg")])
        for e in evs:
            oid = int(e["oid"])
            t = int(e["reappear_frame"])
            abs_len = int(e["absent_len"])
            ls = t - abs_len - 1
            if ls < 0:
                ls = 0
            gt_t = load_gt(frame_path(args.data_root, vid, t, "Annotations"))
            gt_t = gt_t == oid
            gt_ls = load_gt(frame_path(args.data_root, vid, ls, "Annotations"))
            gt_ls = gt_ls == oid
            if gt_ls.sum() == 0 or gt_t.sum() == 0:
                continue
            ys, xs = np.where(gt_ls)
            y0, y1 = ys.min(), ys.max() + 1
            x0, x1 = xs.min(), xs.max() + 1
            pad = max(2, int(0.20 * max(y1 - y0, x1 - x0)))
            y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
            y1 = min(gt_ls.shape[0], y1 + pad); x1 = min(gt_ls.shape[1], x1 + pad)
            tmpl_rgb_full = load_frame(frame_path(args.data_root, vid, ls, "JPEGImages"))
            tmpl_rgb = tmpl_rgb_full[y0:y1, x0:x1]
            tmpl_mask = gt_ls[y0:y1, x0:x1]
            ls_cy, ls_cx = float(np.mean(ys)), float(np.mean(xs))
            frame_t = load_frame(frame_path(args.data_root, vid, t, "JPEGImages"))
            H, W = frame_t.shape[:2]

            predictor.set_image(frame_t)
            cands = []
            peak_hits = 0
            for scale in scales:
                trgb, tmask = resize_template(tmpl_rgb, tmpl_mask, scale)
                if trgb is None:
                    continue
                res = match_map(frame_t, trgb, tmask)
                if args.local_radius > 0:
                    yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
                    ccx = ls_cx - tmask.shape[1] / 2.0
                    ccy = ls_cy - tmask.shape[0] / 2.0
                    dist2 = (xx - ccx) ** 2 + (yy - ccy) ** 2
                    res = res - (dist2 > args.local_radius ** 2) * 2.0
                rad = max(4, min(tmask.shape) // 2)
                peaks = topk_peaks(res, args.topk, rad)
                for (x, y, score) in peaks:
                    cx, cy = x + tmask.shape[1] / 2.0, y + tmask.shape[0] / 2.0
                    hit = bool(gt_t[int(min(H - 1, max(0, cy))), int(min(W - 1, max(0, cx)))])
                    if hit:
                        peak_hits += 1
                    prompt = place_mask((H, W), tmask.astype(np.uint8), x, y)
                    if prompt.sum() == 0:
                        continue
                    prompt_low = cv2.resize(prompt, (256, 256), interpolation=cv2.INTER_NEAREST)
                    pt = np.array([[cx, cy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    try:
                        m1, i1, l1 = predictor.predict(
                            point_coords=pt,
                            point_labels=lb,
                            mask_input=prompt_low[None, :, :],
                            multimask_output=False,
                        )
                        m1 = m1[0] > 0
                        iou1 = mask_iou(m1, gt_t)
                        pred1 = float(i1[0]) if i1.size else 0.0
                        m2, i2, l2 = predictor.predict(
                            point_coords=pt,
                            point_labels=lb,
                            mask_input=l1,
                            multimask_output=False,
                        )
                        m2 = m2[0] > 0
                        iou2 = mask_iou(m2, gt_t)
                        pred2 = float(i2[0]) if i2.size else 0.0
                    except Exception as ex:
                        iou1 = iou2 = 0.0
                        pred1 = pred2 = 0.0
                        m1 = m2 = None
                    try:
                        mp_all, ip, _ = predictor.predict(
                            point_coords=pt,
                            point_labels=lb,
                            multimask_output=True,
                        )
                        best_j = int(np.argmax(ip)) if ip.size else 0
                        ious = [mask_iou(m > 0, gt_t) for m in mp_all]
                        ioup = float(ious[best_j]) if ious else 0.0
                        anyp = float(max(ious)) if ious else 0.0
                        predp = float(ip[best_j]) if ip.size else 0.0
                    except Exception:
                        ioup = anyp = predp = 0.0
                    cands.append(
                        {
                            "scale": scale,
                            "ncc": score,
                            "x": int(x),
                            "y": int(y),
                            "hit": hit,
                            "prompt_iou": float(iou1),
                            "refine_iou": float(iou2),
                            "point_iou": float(ioup),
                            "prompt_pred": pred1,
                            "refine_pred": pred2,
                            "point_pred": predp,
                        }
                    )
            if not cands:
                continue
            best_prompt = max(c["prompt_iou"] for c in cands)
            best_refine = max(c["refine_iou"] for c in cands)
            best_point = max(c["point_iou"] for c in cands)
            best = max(best_prompt, best_refine, best_point)
            print(
                f"  ev {vid} f{t} abs{abs_len} area{e['area_at_reappear']:.5f} "
                f"n{len(cands)} hits{peak_hits} best{best:.3f} "
                f"prompt{best_prompt:.3f} point{best_point:.3f}",
                flush=True,
            )
            results.append(
                {
                    "vid": vid,
                    "oid": oid,
                    "frame": t,
                    "absence": abs_len,
                    "area": float(e["area_at_reappear"]),
                    "baseline_iou": float(e.get("iou_at_reappear", 0.0)),
                    "n_cand": len(cands),
                    "peak_hits": int(peak_hits),
                    "any_prompt": bool(best_prompt >= 0.5),
                    "any_refine": bool(best_refine >= 0.5),
                    "any_point": bool(best_point >= 0.5),
                    "any_any": bool(best >= 0.5),
                    "best_prompt_iou": float(best_prompt),
                    "best_refine_iou": float(best_refine),
                    "best_point_iou": float(best_point),
                    "best_iou": float(best),
                    "cands": cands,
                }
            )
        print(f"{vid}: events={len(evs)} done elapsed={time.time()-t0:.1f}s", flush=True)

    n = len(results)
    summary = {"events": n, "videos": len(by_vid)}
    if n:
        for key in ["any_prompt", "any_refine", "any_point", "any_any"]:
            summary[key] = int(sum(1 for r in results if r[key]))
            summary[key + "_rate"] = summary[key] / n
        summary["best_iou_mean"] = float(np.mean([r["best_iou"] for r in results]))
        summary["best_iou_median"] = float(np.median([r["best_iou"] for r in results]))
        summary["peak_hit_mean"] = float(np.mean([r["peak_hits"] for r in results]))
        summary["n_cand_mean"] = float(np.mean([r["n_cand"] for r in results]))
        hit_results = [r for r in results if r["peak_hits"] > 0]
        summary["events_with_peak_hit"] = len(hit_results)
        if hit_results:
            summary["hit_best_iou_median"] = float(
                np.median([r["best_iou"] for r in hit_results])
            )
    print(json.dumps(summary, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "events": results}, f, indent=1)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
