#!/usr/bin/env python3
"""Stream-extract a selected subset of videos from split MOSEv2 train.tar.gz.

The archive is a single .tar.gz split into parts (aa, ab, ac). Parts are read
in order as one concatenated gzip stream; only members whose video id is in the
requested set are written. No full extraction is performed.

Usage:
  python extract_subset.py \
    --parts /mnt/workspace/datasets/MOSEv2/parts/train.tar.gz.aa \
            /mnt/workspace/datasets/MOSEv2/parts/train.tar.gz.ab \
            /mnt/workspace/datasets/MOSEv2/parts/train.tar.gz.ac \
    --splits /mnt/workspace/cv_group/cim/data/splits/s1_dev.json \
             /mnt/workspace/cv_group/cim/data/splits/s2_dev.json ... \
    --out-root /tmp/mose_work/MOSEv2_train \
    --kinds frames annotations
"""

import argparse
import gzip
import json
import os
import shutil
import sys
import tarfile
import time


class ConcatReader:
    def __init__(self, paths):
        self.paths = paths
        self.files = [open(p, "rb") for p in paths]
        self.idx = 0

    def read(self, size=-1):
        while self.idx < len(self.files):
            data = self.files[self.idx].read(size)
            if data:
                return data
            self.files[self.idx].close()
            self.idx += 1
        return b""

    def close(self):
        for f in self.files:
            try:
                f.close()
            except Exception:
                pass


KIND_DIR = {"frames": "JPEGImages", "annotations": "Annotations"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument(
        "--kinds", nargs="+", choices=["frames", "annotations"], default=["frames", "annotations"]
    )
    ap.add_argument("--limit-members", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=2000)
    args = ap.parse_args()

    want = set()
    for path in args.splits:
        with open(path) as f:
            vids = json.load(f)
        if isinstance(vids, dict):
            vids = vids.get("videos", [])
        want.update(vids)
    if not want:
        raise SystemExit("empty video set")
    want_dirs = {KIND_DIR[k] for k in args.kinds}
    print(f"want {len(want)} videos, kinds={sorted(want_dirs)}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    reader = ConcatReader(args.parts)
    gz = gzip.GzipFile(fileobj=reader, mode="rb")
    tf = tarfile.open(fileobj=gz, mode="r|")
    t0 = time.time()
    n_members = n_written = 0
    n_bytes = 0
    last_log = t0
    try:
        for m in tf:
            n_members += 1
            if args.limit_members and n_members > args.limit_members:
                break
            parts = [p for p in m.name.split("/") if p]
            if len(parts) < 3:
                continue
            kind = parts[-3]
            if kind not in want_dirs:
                continue
            vid = parts[-2]
            if vid not in want:
                continue
            rel = os.path.join(kind, vid, parts[-1])
            if m.isdir():
                os.makedirs(os.path.join(args.out_root, rel), exist_ok=True)
                continue
            dest = os.path.join(args.out_root, rel)
            if os.path.exists(dest) and os.path.getsize(dest) == m.size:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            src = tf.extractfile(m)
            tmp = dest + ".part"
            with open(tmp, "wb") as out:
                shutil.copyfileobj(src, out)
            os.replace(tmp, dest)
            n_written += 1
            n_bytes += m.size
            if n_written % args.log_every == 0:
                now = time.time()
                print(
                    f"members={n_members} written={n_written} "
                    f"bytes={n_bytes/1e9:.2f}GB elapsed={now-t0:.0f}s "
                    f"last_member={m.name}",
                    flush=True,
                )
    except (EOFError, OSError, tarfile.TarError) as e:
        print(f"stream stopped: {type(e).__name__}: {e}", flush=True)
    finally:
        try:
            tf.close()
        except Exception:
            pass
        reader.close()
    summary = {
        "videos_requested": len(want),
        "members_seen": n_members,
        "files_written": n_written,
        "bytes_written": n_bytes,
        "seconds": time.time() - t0,
        "out_root": os.path.abspath(args.out_root),
        "kinds": args.kinds,
    }
    print("EXTRACT_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
