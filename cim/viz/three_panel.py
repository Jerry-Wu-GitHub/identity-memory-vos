#!/usr/bin/env python3
"""GT | baseline | ours three-panel contact sheet.

Supports train GT layouts:
  gt_root/<video>/<obj_id>/<frame>.png   (per-object)
  gt_root/<video>/<frame>.png            (palette multi-object; obj via --obj)
and valid (no per-frame GT): pass --gt '' to leave the GT column as raw frame.

Usage:
  python three_panel.py --video 36cc4055 --frames-dir /data/train/JPEGImages/36cc4055 \
    --gt-root /data/train/Annotations --baseline pred_b1/36cc4055 --ours pred_b2/36cc4055 \
    --frames 0,10,20,30,40 --obj 1 --out demo/36cc4055_three.png
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

RED = (255, 60, 60)
GREEN = (40, 220, 90)


def load_mask(path, obj, palette=False):
    if not path or not os.path.exists(path):
        return None
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    if palette:
        return m == obj
    hi = int(m.max()) if m.size else 0
    if hi > 16:  # binary 0/255 mask
        return m > 0
    return m == obj  # object-id encoded prediction


def overlay(img, mask, color, alpha=0.35):
    out = img.copy()
    if mask is None:
        return out
    col = np.array(color, np.uint8)
    m = mask.astype(bool)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)
    b = np.zeros_like(m)
    b[1:, :] |= m[1:, :] & ~m[:-1, :]
    b[:-1, :] |= m[:-1, :] & ~m[1:, :]
    b[:, 1:] |= m[:, 1:] & ~m[:, :-1]
    b[:, :-1] |= m[:, :-1] & ~m[:, 1:]
    out[b] = col
    return out


def get_mask(root, video, obj, frame_stem, palette):
    if not root:
        return None
    p_obj = os.path.join(root, video, str(obj), frame_stem + ".png")
    if os.path.exists(p_obj):
        return load_mask(p_obj, obj, False)
    p_flat = os.path.join(root, video, frame_stem + ".png")
    if os.path.exists(p_flat):
        return load_mask(p_flat, obj, True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--gt-root", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--ours", default="")
    ap.add_argument("--frames", default="", help="comma separated stems; default 6 evenly spaced")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--obj", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.55)
    ap.add_argument("--palette-gt", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    all_frames = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(args.frames_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if args.frames:
        stems = [s.strip() for s in args.frames.split(",") if s.strip()]
        width = len(all_frames[0]) if all_frames else 5
        fixed = []
        for s in stems:
            if s.isdigit() and s not in all_frames:
                fixed.append(s.zfill(width))
            else:
                fixed.append(s)
        stems = fixed
    else:
        idx = np.linspace(0, len(all_frames) - 1, min(args.n, len(all_frames))).astype(int)
        stems = [all_frames[i] for i in idx]

    cols = []
    for stem in stems:
        img = np.array(
            Image.open(os.path.join(args.frames_dir, stem + ".jpg")).convert("RGB")
        )
        gtm = get_mask(args.gt_root, args.video, args.obj, stem, args.palette_gt)
        bm = get_mask(args.baseline, args.video, args.obj, stem, False) if args.baseline else None
        om = get_mask(args.ours, args.video, args.obj, stem, False) if args.ours else None
        row = [
            overlay(img, gtm, GREEN),
            overlay(img, bm, RED),
            overlay(img, om, RED),
        ]
        cols.append((stem, row))

    h, w = cols[0][1][0].shape[:2]
    sw, sh = int(w * args.scale), int(h * args.scale)
    label_h = 22
    canvas = Image.new("RGB", (sw * 3, (sh + label_h) * len(cols)), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)
    for r, (stem, row) in enumerate(cols):
        for c, im in enumerate(row):
            canvas.paste(Image.fromarray(im).resize((sw, sh), Image.LANCZOS), (c * sw, r * (sh + label_h)))
        title = f"{args.video} obj{args.obj} frame {stem}   GT | baseline | ours"
        draw.text((6, r * (sh + label_h) + 4), title, fill=(255, 255, 255))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    canvas.save(args.out)
    print("wrote", args.out, canvas.size)


if __name__ == "__main__":
    main()
