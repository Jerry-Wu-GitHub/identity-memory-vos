#!/usr/bin/env python3
"""Build a SHA256 manifest for CIM assets (data/cache/models/submissions).

Usage:
  python asset_manifest.py --out /mnt/workspace/cv_group/cim/submissions/assets_sha256.txt
"""

import argparse
import hashlib
import os
import time

DEFAULTS = {
    "valid_raw": "/mnt/workspace/cv_group/data/valid",
    "meta_valid": "/mnt/workspace/datasets/MOSEv2/meta_valid.json",
    "mining_cache": "/mnt/workspace/cv_group/cim/mining/out",
    "mining_crop1": "/mnt/workspace/cv_group/cim/mining/out_crop1",
    "report_figs": "/mnt/workspace/cv_group/cim/viz/report_figs",
    "submission_zips": "/mnt/workspace/cv_group/cim/submissions/valid",
    "sam2L_zs": "/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt",
    "sam2L_mose": "/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt",
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dir_manifest(root):
    entries = []
    for r, _, files in os.walk(root):
        for f in sorted(files):
            p = os.path.join(r, f)
            entries.append((os.path.relpath(p, root), os.path.getsize(p)))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/workspace/cv_group/cim/submissions/assets_sha256.txt")
    args = ap.parse_args()
    lines = [f"# CIM asset manifest, generated {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for name, path in DEFAULTS.items():
        if not os.path.exists(path):
            lines.append(f"MISSING\t{name}\t{path}")
            continue
        if os.path.isdir(path):
            entries = dir_manifest(path)
            total = sum(s for _, s in entries)
            lines.append(f"DIR\t{name}\t{path}\tfiles={len(entries)}\tbytes={total}")
            for rel, size in entries:
                if rel.endswith((".pt", ".zip", ".tar.gz", ".npz")):
                    lines.append(f"SHA256\t{name}/{rel}\t{sha256(os.path.join(path, rel))}\t{size}")
            # manifest of small tree: hash the sorted name/size list
            h = hashlib.sha256()
            for rel, size in entries:
                h.update(f"{rel}\t{size}\n".encode())
            lines.append(f"TREE_SHA256\t{name}\t{h.hexdigest()}")
        else:
            lines.append(f"SHA256\t{name}\t{sha256(path)}\t{os.path.getsize(path)}\t{path}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", args.out, len(lines), "lines")


if __name__ == "__main__":
    main()
