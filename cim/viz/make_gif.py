#!/usr/bin/env python3
"""Overlay predictions on frames and export GIF/WebP (offline demo asset).

Usage:
  python make_gif.py --frames-dir .../JPEGImages/2smf7uq9 --masks-dir pred/2smf7uq9 \
    --out demo/2smf7uq9_ours.gif --fps 8 --scale 0.5
"""

import argparse
import os

import numpy as np
from PIL import Image

COLOR = (255, 60, 60)


def overlay(img, mask):
    out = img.copy()
    if mask is None:
        return out
    m = mask.astype(bool)
    col = np.array(COLOR, np.uint8)
    out[m] = (out[m].astype(np.float32) * 0.65 + col * 0.35).astype(np.uint8)
    b = np.zeros_like(m)
    b[1:, :] |= m[1:, :] & ~m[:-1, :]
    b[:-1, :] |= m[:-1, :] & ~m[1:, :]
    b[:, 1:] |= m[:, 1:] & ~m[:, :-1]
    b[:, :-1] |= m[:, :-1] & ~m[:, 1:]
    out[b] = col
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--masks-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--format", choices=["gif", "webp"], default="gif")
    ap.add_argument("--obj", type=int, default=1)
    args = ap.parse_args()

    frames = sorted(
        f for f in os.listdir(args.frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if args.max_frames:
        frames = frames[: args.max_frames]
    imgs = []
    for f in frames:
        stem = os.path.splitext(f)[0]
        img = np.array(Image.open(os.path.join(args.frames_dir, f)).convert("RGB"))
        m = None
        if args.masks_dir:
            p = os.path.join(args.masks_dir, stem + ".png")
            if os.path.exists(p):
                m = np.array(Image.open(p))
                if m.ndim == 3:
                    m = m[..., 0]
                hi = int(m.max()) if m.size else 0
                m = (m > 0) if hi > 16 else (m == args.obj)
        out = overlay(img, m)
        im = Image.fromarray(out)
        im = im.resize((int(im.width * args.scale), int(im.height * args.scale)), Image.LANCZOS)
        imgs.append(im)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    duration = int(round(1000 / max(args.fps, 1)))
    if args.format == "gif":
        imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=duration, loop=0)
    else:
        imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=duration, loop=0, format="WEBP")
    print("wrote", args.out, len(imgs), "frames")


if __name__ == "__main__":
    main()
