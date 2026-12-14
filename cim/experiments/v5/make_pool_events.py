import argparse
import json
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-json", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-absent", type=int, default=1)
    args = ap.parse_args()
    vids = json.load(open(args.pool_json))
    events = []
    missing = 0
    for vi, vid in enumerate(vids):
        adir = os.path.join(args.data_root, "Annotations", vid)
        if not os.path.isdir(adir):
            missing += 1
            continue
        files = sorted(
            [f for f in os.listdir(adir) if f.endswith(".png")],
            key=lambda s: int(os.path.splitext(s)[0]),
        )
        if not files:
            continue
        first = np.array(Image.open(os.path.join(adir, files[0])).convert("P"))
        oids = [int(v) for v in np.unique(first) if int(v) > 0]
        if not oids:
            continue
        # visibility per oid
        vis = {o: [] for o in oids}
        frames = []
        for f in files:
            fi = int(os.path.splitext(f)[0])
            frames.append(fi)
            gt = np.array(Image.open(os.path.join(adir, f)).convert("P"))
            for o in oids:
                m = gt == o
                vis[o].append(float(m.mean()))
        frames = np.array(frames)
        for o in oids:
            a = np.array(vis[o], dtype=np.float32)
            for i in range(1, len(a)):
                if a[i] > 0 and a[i - 1] == 0:
                    n_abs = 0
                    j = i - 1
                    while j >= 0 and a[j] == 0:
                        n_abs += 1
                        j -= 1
                    if n_abs < args.min_absent:
                        continue
                    events.append(
                        {
                            "vid": vid,
                            "oid": o,
                            "reappear_frame": int(frames[i]),
                            "absent_len": int(n_abs),
                            "area_at_reappear": float(a[i]),
                        }
                    )
        if (vi + 1) % 20 == 0:
            print(f"videos {vi+1}/{len(vids)} events {len(events)}", flush=True)
    out = {"total_videos": len(vids), "missing": missing, "events": events}
    json.dump(out, open(args.out, "w"))
    print("WROTE", args.out, "events", len(events), "missing", missing)


if __name__ == "__main__":
    main()
