#!/usr/bin/env python3
"""One-pass selective extraction from split train.tar.gz parts.

Intended for Agent A's machine (has full MOSEv2 train parts). Produces:
  1) dev subset (188 videos): JPEGImages/<vid>/*.jpg + Annotations/<vid>/<obj>/*.png
  2) S1 first-frame pack (177 videos): JPEGImages/<vid>/00000.jpg +
     Annotations/<vid>/00000.png (palette merge of per-object folders)
  3) independent tar.gz chunks <= --chunk-mb for dev (for file-transfer / lan)

Usage on A:
  python extract_subset_for_b.py \
    --parts /mnt/workspace/datasets/MOSEv2/parts \
    --s1 /path/b_handoff_v3/data/splits/s1_dev.json \
    --s2 /path/b_handoff_v3/data/splits/s2_dev.json \
    --out /mnt/workspace/lan/mose_dev \
    --chunk-mb 55

Then share /mnt/workspace/lan/mose_dev/chunks/*.tar.gz (B pulls via m1:2001)
and /mnt/workspace/lan/mose_dev/s1_firstframes.tar.gz (C pulls).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np
from PIL import Image


def load_ids(*paths):
    out = []
    for p in paths:
        d = json.load(open(p))
        if isinstance(d, dict):
            out += list(d.keys()) if "videos" not in d else list(d["videos"])
        else:
            out += list(d)
    # keep order, dedup
    seen = set()
    return [v for v in out if not (v in seen or seen.add(v))]


def part_files(parts_dir):
    parts = sorted(
        f for f in os.listdir(parts_dir) if f.startswith("train.tar.gz")
    )
    if not parts:
        sys.exit(f"no train.tar.gz* in {parts_dir}")
    return [os.path.join(parts_dir, p) for p in parts]


def stream_extract(parts, patterns, dest):
    """cat parts | tar xzf - --wildcards <patterns> ; returns elapsed."""
    os.makedirs(dest, exist_ok=True)
    cat = subprocess.Popen(["cat"] + parts, stdout=subprocess.PIPE)
    t0 = time.time()
    tar = subprocess.Popen(
        ["tar", "xzf", "-", "-C", dest, "--wildcards", "--no-anchored"] + patterns,
        stdin=cat.stdout,
    )
    cat.stdout.close()
    rc = tar.wait()
    cat.wait()
    if rc != 0:
        sys.exit(f"tar failed rc={rc}")
    return time.time() - t0


def merge_first_frame(ann_dir, out_png):
    """ann_dir contains <obj_id>/00000.png per-object masks -> palette png."""
    masks = []
    for name in os.listdir(ann_dir):
        p = os.path.join(ann_dir, name, "00000.png")
        if os.path.isfile(p):
            masks.append((int(name) if name.isdigit() else len(masks) + 1, p))
    if not masks:
        return False
    masks.sort()
    m0 = np.array(Image.open(masks[0][1]))
    h, w = m0.shape[:2]
    out = np.zeros((h, w), np.uint8)
    for oid, p in masks:
        m = np.array(Image.open(p))
        if m.ndim == 3:
            m = m[..., 0]
        out[m > 127] = oid
    Image.fromarray(out).save(out_png)
    return True


def pack_chunks(src_root, video_ids, chunks_dir, chunk_mb):
    os.makedirs(chunks_dir, exist_ok=True)
    limit = chunk_mb * 1024 * 1024
    shards, cur, cur_size = [], [], 0
    for vid in video_ids:
        size = 0
        for sub in ["JPEGImages", "Annotations"]:
            d = os.path.join(src_root, sub, vid)
            if not os.path.isdir(d):
                continue
            for root, _, files in os.walk(d):
                for f in files:
                    size += os.path.getsize(os.path.join(root, f))
        if cur and cur_size + size > limit:
            shards.append(cur)
            cur, cur_size = [], 0
        cur.append(vid)
        cur_size += size
    if cur:
        shards.append(cur)
    links = []
    for i, vids in enumerate(shards):
        name = f"dev_{i:02d}of{len(shards):02d}.tar.gz"
        path = os.path.join(chunks_dir, name)
        with tarfile.open(path, "w:gz") as tf:
            for vid in vids:
                for sub in ["JPEGImages", "Annotations"]:
                    d = os.path.join(src_root, sub, vid)
                    if os.path.isdir(d):
                        tf.add(d, arcname=os.path.join(sub, vid))
        links.append((name, os.path.getsize(path), len(vids)))
        print(f"  {name} {os.path.getsize(path)/1e6:.1f}MB videos={len(vids)}")
    return links


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-mb", type=int, default=55)
    ap.add_argument("--dev-ids-out", default=None)
    args = ap.parse_args()

    dev_ids = load_ids(args.s1, args.s2)
    s1_ids = load_ids(args.s1)
    print(f"dev {len(dev_ids)} videos, s1 {len(s1_ids)} videos")
    parts = part_files(args.parts)
    print("parts:", [os.path.basename(p) for p in parts])

    dev_root = os.path.join(args.out, "dev")
    s1_root = os.path.join(args.out, "s1_firstframes")
    os.makedirs(dev_root, exist_ok=True)
    os.makedirs(s1_root, exist_ok=True)

    dev_patterns = []
    for v in dev_ids:
        dev_patterns += [f"train/JPEGImages/{v}/*", f"train/Annotations/{v}/*"]
    s1_only = [v for v in s1_ids if v not in dev_ids]
    s1_patterns = []
    for v in s1_only:
        s1_patterns += [
            f"train/JPEGImages/{v}/00000.*",
            f"train/Annotations/{v}/*/00000.png",
            f"train/Annotations/{v}/00000.png",
        ]

    print("stream extract (single pass: dev + s1 first frames) ...", flush=True)
    t = stream_extract(parts, dev_patterns + s1_patterns, dev_root)
    print(f"extracted in {t/60:.1f} min", flush=True)

    # Build S1 first-frame package (palette + jpg), reusing dev extraction when possible
    sf_out = os.path.join(args.out, "s1_pack")
    for v in s1_ids:
        jpg_candidates = [
            os.path.join(dev_root, "JPEGImages", v, "00000.jpg"),
            os.path.join(s1_root, "JPEGImages", v, "00000.jpg"),
        ]
        jpg = next((p for p in jpg_candidates if os.path.exists(p)), None)
        ann_candidates = [
            os.path.join(dev_root, "Annotations", v),
            os.path.join(s1_root, "Annotations", v),
        ]
        ann = next((p for p in ann_candidates if os.path.isdir(p)), None)
        if not jpg or not ann:
            print("  missing", v, bool(jpg), bool(ann))
            continue
        os.makedirs(os.path.join(sf_out, "JPEGImages", v), exist_ok=True)
        shutil.copy(jpg, os.path.join(sf_out, "JPEGImages", v, "00000.jpg"))
        os.makedirs(os.path.join(sf_out, "Annotations", v), exist_ok=True)
        out_png = os.path.join(sf_out, "Annotations", v, "00000.png")
        if os.path.exists(os.path.join(ann, "00000.png")):
            shutil.copy(os.path.join(ann, "00000.png"), out_png)
        else:
            merge_first_frame(ann, out_png)
    sf_tar = os.path.join(args.out, "s1_firstframes.tar.gz")
    with tarfile.open(sf_tar, "w:gz") as tf:
        tf.add(os.path.join(sf_out, "JPEGImages"), arcname="JPEGImages")
        tf.add(os.path.join(sf_out, "Annotations"), arcname="Annotations")
    print("s1 firstframe pack:", sf_tar, f"{os.path.getsize(sf_tar)/1e6:.1f}MB")

    print("packing dev chunks ...", flush=True)
    links = pack_chunks(dev_root, dev_ids, os.path.join(args.out, "chunks"), args.chunk_mb)
    with open(os.path.join(args.out, "links.txt"), "w") as f:
        for name, size, n in links:
            f.write(f"{name}\t{size}\t{n}\n")
    print("done:", args.out)


if __name__ == "__main__":
    main()
