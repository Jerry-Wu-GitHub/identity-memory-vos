import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def load_frame(root, vid, idx):
    p = os.path.join(root, "JPEGImages", vid, f"{idx:05d}.jpg")
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_gt(root, vid, idx, oid):
    p = os.path.join(root, "Annotations", vid, f"{idx:05d}.png")
    return np.array(Image.open(p).convert("P")) == oid


def iou(a, b):
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,e3dcd186,zlxq5x54")
    ap.add_argument("--frames", default="")
    ap.add_argument("--max-events-per-video", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--crop-size", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ev = json.load(open(args.events_json))
    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    frame_filter = set()
    if args.frames:
        for part in args.frames.split(","):
            if ":" in part:
                v, f = part.split(":")
                frame_filter.add((v.strip(), int(f)))
    by = {}
    for e in ev["events"]:
        if e["vid"] in vs:
            if frame_filter and (e["vid"], int(e["reappear_frame"])) not in frame_filter:
                continue
            by.setdefault(e["vid"], []).append(e)
    if args.max_events_per_video > 0:
        by = {k: v[: args.max_events_per_video] for k, v in by.items()}
    if not by:
        raise SystemExit("no events selected")

    model = build_sam2(args.cfg, args.ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    rows = []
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
            cx, cy = float(xs.mean()), float(ys.mean())
            H, W = gt_t.shape
            rad = args.radius
            x0, x1 = max(0, int(cx - rad)), min(W, int(cx + rad))
            y0, y1 = max(0, int(cy - rad)), min(H, int(cy + rad))
            frame = load_frame(args.data_root, vid, t)
            crop = frame[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if ch < 8 or cw < 8:
                continue
            scale = args.crop_size / max(ch, cw)
            nh, nw = int(round(ch * scale)), int(round(cw * scale))
            crop_r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            predictor.set_image(crop_r)
            best_iou = 0.0
            best_sel = 0.0
            best_pt = None
            n_tried = 0
            hit_idx = -1
            for yy in range(0, nh, args.stride):
                for xx in range(0, nw, args.stride):
                    n_tried += 1
                    pt = np.array([[xx, yy]], dtype=np.float32)
                    lb = np.array([1], dtype=np.int32)
                    m, i, _ = predictor.predict(
                        point_coords=pt, point_labels=lb, multimask_output=True
                    )
                    ious = []
                    for mm in m:
                        mm = mm > 0
                        mm = cv2.resize(mm.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                        full = np.zeros((H, W), dtype=bool)
                        full[y0:y1, x0:x1] = mm
                        ious.append(iou(full, gt_t))
                    b = max(ious)
                    if b > best_iou:
                        best_iou = b
                        best_pt = (xx, yy)
                    if i.size:
                        j = int(np.argmax(i))
                        best_sel = max(best_sel, float(ious[j]))
                    if b >= 0.5:
                        hit_idx = n_tried
                        break
                if hit_idx > 0:
                    break
            rows.append(
                {
                    "vid": vid,
                    "oid": oid,
                    "frame": t,
                    "absence": abs_len,
                    "area": float(e["area_at_reappear"]),
                    "baseline_iou": float(e.get("iou_at_reappear", 0.0)),
                    "n_tried": n_tried,
                    "hit": bool(best_iou >= 0.5),
                    "hit_idx": hit_idx,
                    "best_iou": float(best_iou),
                    "best_sel_iou": float(best_sel),
                    "best_pt": best_pt,
                    "roi": [x0, y0, x1, y1],
                    "crop_hw": [ch, cw],
                }
            )
            print(
                f"{vid} f{t} abs{abs_len} area{e['area_at_reappear']:.5f} "
                f"base{e['iou_at_reappear']:.3f} tried{n_tried} hit{best_iou >= 0.5} "
                f"best{best_iou:.3f} sel{best_sel:.3f} pt{best_pt}",
                flush=True,
            )
        print(f"{vid}: done elapsed={time.time()-t0:.1f}s", flush=True)

    n = len(rows)
    summary = {"events": n, "videos": len(by)}
    if n:
        summary["hit"] = int(sum(1 for r in rows if r["hit"]))
        summary["hit_rate"] = summary["hit"] / n
        summary["best_iou_mean"] = float(np.mean([r["best_iou"] for r in rows]))
        summary["best_iou_median"] = float(np.median([r["best_iou"] for r in rows]))
        summary["best_sel_iou_mean"] = float(np.mean([r["best_sel_iou"] for r in rows]))
        summary["n_tried_mean"] = float(np.mean([r["n_tried"] for r in rows]))
    print(json.dumps(summary, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "events": rows}, open(args.out, "w"), indent=1)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
