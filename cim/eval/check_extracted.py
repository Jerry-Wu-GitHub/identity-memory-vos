#!/usr/bin/env python3
"""Verify an extracted subset has complete frames/GT for the requested videos.

Checks per video: expected count of JPG frames and PNG annotations equals
meta['length'], frame stems match meta['frames'], GT frame count matches.

Usage:
  python check_extracted.py --data-root /tmp/mose_work/MOSEv2_train \
    --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
    --videos data/splits/s1_dev.json data/splits/s2_dev.json [--out report.json]
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = json.load(open(args.meta))["videos"]
    wanted = set()
    for p in args.videos:
        v = json.load(open(p))
        if isinstance(v, dict):
            v = v.get("videos", [])
        wanted.update(v)
    wanted = sorted(wanted)

    root_j = os.path.join(args.data_root, "JPEGImages")
    root_a = os.path.join(args.data_root, "Annotations")
    report = {"ok": 0, "bad": [], "total": len(wanted)}
    for vid in wanted:
        m = meta.get(vid)
        if m is None:
            report["bad"].append({"vid": vid, "error": "not in meta"})
            continue
        stems = [os.path.splitext(f)[0] for f in m["frames"]]
        jdir = os.path.join(root_j, vid)
        adir = os.path.join(root_a, vid)
        problems = []
        if not os.path.isdir(jdir):
            problems.append("missing JPEGImages")
        else:
            got = {os.path.splitext(f)[0] for f in os.listdir(jdir) if f.endswith(".jpg")}
            miss = [s for s in stems if s not in got]
            if miss:
                problems.append(f"missing jpg {len(miss)}: {miss[:3]}")
        if not os.path.isdir(adir):
            problems.append("missing Annotations")
        else:
            got = {os.path.splitext(f)[0] for f in os.listdir(adir) if f.endswith(".png")}
            miss = [s for s in stems if s not in got]
            if miss:
                problems.append(f"missing png {len(miss)}: {miss[:3]}")
            else:
                try:
                    im = np.asarray(Image.open(os.path.join(adir, stems[0] + ".png")).convert("P"))
                    if im.shape != (int(m["height"]), int(m["width"])):
                        problems.append(f"gt shape {im.shape} != {(m['height'], m['width'])}")
                except Exception as e:
                    problems.append(f"gt read: {e}")
        if problems:
            report["bad"].append({"vid": vid, "problems": problems})
        else:
            report["ok"] += 1
    report["passed"] = len(report["bad"]) == 0
    print(
        f"checked={report['total']} ok={report['ok']} bad={len(report['bad'])} "
        f"PASSED={report['passed']}"
    )
    for b in report["bad"][:20]:
        print(" ", b)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report -> {args.out}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
