#!/usr/bin/env python3
"""Validate a MOSEv2 valid submission directory (or zip) against meta_valid.json.

Checks:
  - video folder set == meta valid keys
  - each video has exactly meta['length'] PNGs named after meta['frames']
  - every PNG is decodable, palette/grayscale mode, shape == (height, width)
  - sampled frames (default 2 per video) contain only ids in meta['objects']
Options:
  --zip OUT builds <OUT> from the checked directory (zip root = video dirs),
  which matches the official submission format.

Exit code 0 if all hard checks pass (warnings allowed).
"""

import argparse
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image


def check_video(args):
    vid, meta, root, sample_n = args
    res = {"vid": vid, "error": None, "warnings": []}
    vdir = os.path.join(root, vid)
    if not os.path.isdir(vdir):
        res["error"] = "missing video dir"
        return res
    expected = [os.path.splitext(f)[0] + ".png" for f in meta["frames"]]
    present = [f for f in os.listdir(vdir) if f.endswith(".png")]
    if len(present) != len(expected):
        res["error"] = f"png count {len(present)} != meta length {len(expected)}"
        return res
    missing = set(expected) - set(present)
    extra = set(present) - set(expected)
    if missing:
        res["error"] = f"missing frames: {sorted(missing)[:5]}..."
        return res
    if extra:
        res["warnings"].append(f"extra frames: {sorted(extra)[:5]}")
    H, W = int(meta["height"]), int(meta["width"])
    objs = set(int(o) for o in meta["objects"])
    sample = sorted(set([expected[0], expected[len(expected) // 2]]))
    for i, name in enumerate(expected):
        path = os.path.join(vdir, name)
        try:
            im = Image.open(path)
            im.verify()
            im = Image.open(path)
            if im.size != (W, H):
                res["error"] = f"{name}: size {im.size} != {(W, H)}"
                return res
            if im.mode not in ("P", "L"):
                res["warnings"].append(f"{name}: mode {im.mode}")
            if name in sample or (sample_n and i % max(1, len(expected) // sample_n) == 0):
                arr = np.asarray(im.convert("P"))
                vals = set(int(x) for x in np.unique(arr) if x != 0)
                bad = vals - objs
                if bad:
                    res["warnings"].append(f"{name}: ids not in meta: {sorted(bad)[:6]}")
        except Exception as e:
            res["error"] = f"{name}: {type(e).__name__}: {e}"
            return res
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="submission dir with video subfolders")
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_valid.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample-ids-per-video", type=int, default=2)
    ap.add_argument("--zip", default=None, help="also build zip at this path")
    ap.add_argument("--out", default=None, help="report json path")
    args = ap.parse_args()

    meta_all = json.load(open(args.meta))["videos"]
    vids = sorted(meta_all)
    got = sorted(
        d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d))
    )
    report = {
        "root": os.path.abspath(args.root),
        "meta_videos": len(vids),
        "found_videos": len(got),
        "missing_videos": sorted(set(vids) - set(got))[:50],
        "extra_videos": sorted(set(got) - set(vids))[:50],
        "videos": {},
    }
    ok = True
    if report["missing_videos"] or report["extra_videos"]:
        ok = False
        print(
            f"MISMATCH videos: missing={len(report['missing_videos'])} "
            f"extra={len(report['extra_videos'])}",
            flush=True,
        )
    tasks = [(v, meta_all[v], args.root, args.sample_ids_per_video) for v in vids if v in set(got)]
    n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(check_video, tasks, chunksize=4):
            report["videos"][res["vid"]] = res
            if res["error"]:
                n_fail += 1
                print(f"FAIL {res['vid']}: {res['error']}", flush=True)
            else:
                n_ok += 1
    report["video_checks_ok"] = n_ok
    report["video_checks_failed"] = n_fail
    ok = ok and n_fail == 0
    report["passed"] = ok
    warn_vids = [v for v, r in report["videos"].items() if r.get("warnings")]
    report["videos_with_warnings"] = len(warn_vids)
    print(
        f"videos ok={n_ok} failed={n_fail} warnings={len(warn_vids)} "
        f"PASSED={ok}",
        flush=True,
    )
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.root)), "submission_check.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"report -> {out}", flush=True)

    if args.zip:
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for vid in vids:
                vdir = os.path.join(args.root, vid)
                if not os.path.isdir(vdir):
                    continue
                for name in sorted(os.listdir(vdir)):
                    if name.endswith(".png"):
                        zf.write(os.path.join(vdir, name), f"{vid}/{name}")
        size = os.path.getsize(args.zip)
        print(f"zip -> {args.zip} ({size / 1e9:.2f} GB)", flush=True)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
