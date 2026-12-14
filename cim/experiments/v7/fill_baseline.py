#!/usr/bin/env python3
"""Create baseline symlinks for videos missing from a repair output dir."""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="/mnt/workspace/cv_group/cim/data/splits/s2_dev.json")
    ap.add_argument("--base", default="/tmp/v4/a3_s2dev")
    ap.add_argument("--frames", default="/tmp/formal377/train/JPEGImages")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    vids = json.load(open(args.videos))
    n_added = 0
    for vid in vids:
        odir = os.path.join(args.out, vid)
        bdir = os.path.join(args.base, vid)
        if not os.path.isdir(bdir):
            continue
        if os.path.isdir(odir) and len(os.listdir(odir)) > 0:
            continue
        os.makedirs(odir, exist_ok=True)
        for fn in os.listdir(bdir):
            if not fn.lower().endswith(".png"):
                continue
            src = os.path.join(bdir, fn)
            dst = os.path.join(odir, fn)
            if not os.path.lexists(dst):
                os.symlink(src, dst)
        n_added += 1
        print("linked", vid)
    print("n_added", n_added)


if __name__ == "__main__":
    main()
