#!/usr/bin/env python3
"""First-frame competitor visualization panel.

For each video: target overlay + competitor overlays + similarity table.
Usage:
  python first_frame_panel.py --videos 2smf7uq9 c8lutf29 --out out/viz
"""

import argparse
import html
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = "/mnt/workspace/cv_group/data/valid"
CACHE = "/mnt/workspace/cv_group/cim/mining/out"

PALETTE = [
    (230, 60, 60), (60, 90, 230), (250, 190, 40), (60, 200, 120),
    (200, 80, 220), (0, 200, 220), (250, 130, 40), (150, 220, 60),
    (255, 105, 180), (120, 120, 255),
]


def boundary(mask):
    m = mask.astype(bool)
    d = np.zeros_like(m)
    d[1:, :] |= m[1:, :] & ~m[:-1, :]
    d[:-1, :] |= m[:-1, :] & ~m[1:, :]
    d[:, 1:] |= m[:, 1:] & ~m[:, :-1]
    d[:, :-1] |= m[:, :-1] & ~m[:, 1:]
    return d


def overlay(img, mask, color, alpha=0.35, width=2):
    img = img.copy()
    b = boundary(mask)
    if width > 1:
        bb = b.copy()
        for _ in range(width - 1):
            bb[1:, :] |= bb[:-1, :]
            bb[:-1, :] |= bb[1:, :]
            bb[:, 1:] |= bb[:, :-1]
            bb[:, :-1] |= bb[:, 1:]
        b = bb
    col = np.array(color, np.uint8)
    img[mask.astype(bool)] = (
        img[mask.astype(bool)].astype(np.float32) * (1 - alpha) + col * alpha
    ).astype(np.uint8)
    img[b] = col
    return img


def load_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


def make_panel(video, obj, cache=CACHE, data=DATA, scale=0.35):
    entry = json.load(open(os.path.join(cache, "competitors", f"{video}.json")))
    tgt = entry["targets"][str(obj)]
    img_path = os.path.join(data, "JPEGImages", video, "00000.jpg")
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    out = img.copy()
    tmask = load_mask(os.path.join(cache, tgt["target_mask_png"]))
    out = overlay(out, tmask, (40, 255, 80), alpha=0.40)
    for i, c in enumerate(tgt["competitors"]):
        m = load_mask(os.path.join(cache, c["mask_png"]))
        out = overlay(out, m, PALETTE[i % len(PALETTE)], alpha=0.30)
    im = Image.fromarray(out)
    im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    lines = [f"{video} obj{obj} | target area {tgt['area']} ({100*tgt['area']/(h*w):.2f}%)"]
    for i, c in enumerate(tgt["competitors"]):
        lines.append(
            f"{i}: {c['source']:<11s} sim={c['sim']:.3f} area_ratio={c['area_ratio']:.2f}"
        )
    box_h = 16 * len(lines) + 6
    canvas = Image.new("RGB", (im.width, im.height + box_h), (0, 0, 0))
    canvas.paste(im, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y0 = im.height + 2
    for ln in lines:
        draw.text((6, y0), ln, fill=(255, 255, 255))
        y0 += 16
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(CACHE, "viz"))
    ap.add_argument("--scale", type=float, default=0.35)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    videos = args.videos
    if not videos:
        videos = [p[:-5] for p in sorted(os.listdir(os.path.join(args.cache, "competitors"))) if p.endswith(".json")]
    items = []
    for v in videos:
        entry = json.load(open(os.path.join(args.cache, "competitors", f"{v}.json")))
        for obj in entry["targets"]:
            panel = make_panel(v, obj, args.cache, args.data, args.scale)
            p = os.path.join(args.out, f"{v}_obj{obj}.png")
            panel.save(p)
            items.append((f"{v}_obj{obj}", os.path.basename(p)))
            print("wrote", p)
    html_parts = ["<html><head><meta charset='utf-8'><title>CIM first-frame competitors</title></head><body>"]
    for name, fn in items:
        html_parts.append(f"<h3>{html.escape(name)}</h3><img src='{html.escape(fn)}' style='max-width:100%'>")
    html_parts.append("</body></html>")
    with open(os.path.join(args.out, "gallery.html"), "w") as f:
        f.write("\n".join(html_parts))
    print("gallery", os.path.join(args.out, "gallery.html"))


if __name__ == "__main__":
    main()
