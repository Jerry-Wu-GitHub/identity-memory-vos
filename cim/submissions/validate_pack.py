#!/usr/bin/env python3
"""Validate (and optionally zip) a MOSEv2 valid prediction directory.

Checks:
  - one folder per valid video (meta_valid.json), no extra/missing
  - frame names match input frames (frame count + names)
  - PNG decodable, binary-ish foreground values supported (0/255 or 0/1)
  - optional --zip produces root-level video folders

Usage:
  python validate_pack.py --pred /path/pred_root --meta /mnt/workspace/datasets/MOSEv2/meta_valid.json
  python validate_pack.py --pred pred_root --meta meta_valid.json --zip /tmp/submission.zip
"""

import argparse
import io
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image


def frame_names(meta_video):
    return [os.path.splitext(f)[0] for f in meta_video["frames"]]


def check_video(pred_root, vid, expected, errors, decode_limit=3):
    vdir = os.path.join(pred_root, vid)
    if not os.path.isdir(vdir):
        errors.append(f"{vid}: missing folder")
        return
    got = sorted(f for f in os.listdir(vdir) if f.lower().endswith(".png"))
    got_stems = {os.path.splitext(f)[0] for f in got}
    exp = sorted(expected)
    missing = sorted(set(exp) - got_stems)
    extra = sorted(got_stems - set(exp))
    nonpng = [f for f in os.listdir(vdir) if not f.lower().endswith(".png")]
    if missing:
        errors.append(f"{vid}: {len(missing)} missing frames, e.g. {missing[:3]}")
    if extra:
        errors.append(f"{vid}: {len(extra)} extra files, e.g. {extra[:3]}")
    if nonpng:
        errors.append(f"{vid}: non-png files, e.g. {nonpng[:3]}")
    for fn in got[:decode_limit]:
        p = os.path.join(vdir, fn)
        try:
            im = Image.open(p)
            im.load()
            arr = np.array(im)
            if arr.ndim != 2 and arr.shape[-1] not in (1, 3):
                errors.append(f"{vid}/{fn}: unexpected shape {arr.shape}")
        except Exception as exc:
            errors.append(f"{vid}/{fn}: decode error {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_valid.json")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--limit", type=int, default=0, help="validate only first N videos")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    meta = json.load(open(args.meta))
    videos = meta["videos"]
    vids = sorted(videos)
    if args.limit:
        vids = vids[: args.limit]
    errors = []
    total_frames = 0
    for i, vid in enumerate(vids):
        exp = frame_names(videos[vid])
        total_frames += len(exp)
        check_video(args.pred, vid, exp, errors, decode_limit=0 if args.skip_decode else 3)
        if (i + 1) % 100 == 0:
            print(f"  checked {i+1}/{len(vids)}", flush=True)
    print(f"videos={len(vids)} frames={total_frames} errors={len(errors)}")
    for e in errors[:50]:
        print("ERR", e)
    if args.zip and not errors:
        print("zipping", args.zip)
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for vid in vids:
                vdir = os.path.join(args.pred, vid)
                for fn in sorted(os.listdir(vdir)):
                    if fn.endswith(".png"):
                        zf.write(os.path.join(vdir, fn), arcname=f"{vid}/{fn}")
        print("zip size", os.path.getsize(args.zip))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
