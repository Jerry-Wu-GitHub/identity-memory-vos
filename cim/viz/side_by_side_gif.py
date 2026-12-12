#!/usr/bin/env python3
"""Side-by-side GIF: frames overlaid with two prediction sets.

Usage:
  python side_by_side_gif.py --frames-dir .../36cc4055 \
    --left base_det/36cc4055 --right cim_gate1/36cc4055 \
    --left-label baseline --right-label CIM \
    --obj 1 --scale 0.4 --fps 8 --out demo/36cc_compare.gif
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

C_LEFT = (255, 70, 70)
C_RIGHT = (50, 220, 90)


def load_mask(path, obj):
    if not path or not os.path.exists(path):
        return None
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    hi = int(m.max()) if m.size else 0
    return (m > 0) if hi > 16 else (m == obj)


def overlay(img, mask, color):
    out = img.copy()
    if mask is None or not mask.any():
        return out
    m = mask.astype(bool)
    col = np.array(color, np.uint8)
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
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--left-label", default="baseline")
    ap.add_argument("--right-label", default="ours")
    ap.add_argument("--obj", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames = sorted(
        f for f in os.listdir(args.frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    imgs = []
    for f in frames:
        stem = os.path.splitext(f)[0]
        img = np.array(Image.open(os.path.join(args.frames_dir, f)).convert("RGB"))
        left = overlay(img, load_mask(os.path.join(args.left, stem + ".png"), args.obj), C_LEFT)
        right = overlay(img, load_mask(os.path.join(args.right, stem + ".png"), args.obj), C_RIGHT)
        pair = np.concatenate([left, right], axis=1)
        im = Image.fromarray(pair)
        im = im.resize((int(im.width * args.scale), int(im.height * args.scale)), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, im.width // 2, 20], fill=(0, 0, 0))
        draw.rectangle([im.width // 2, 0, im.width, 20], fill=(0, 0, 0))
        draw.text((6, 4), f"{args.left_label} | {stem}", fill=(255, 255, 255))
        draw.text((im.width // 2 + 6, 4), f"{args.right_label} | {stem}", fill=(255, 255, 255))
        imgs.append(im)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    dur = int(round(1000 / max(args.fps, 1)))
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=dur, loop=0)
    print("wrote", args.out, len(imgs), "frames")


if __name__ == "__main__":
    main()
