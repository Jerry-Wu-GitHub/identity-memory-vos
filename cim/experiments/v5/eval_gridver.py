import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/tmp/v5")
sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")
from train_gridver import build_dataset, eval_events, IVer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--videos-json", default="")
    ap.add_argument("--events-json", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    videos = set(json.load(open(args.videos_json))) if args.videos_json else None
    events = build_dataset(args.npz_dir, videos)
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    model = IVer(dim=int(ckpt["input_dim"]), hidden=int(ckpt.get("hidden", 256))).to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    rows = eval_events(events, model, args.device)
    n = len(rows)
    ceil = sum(r["ceiling"] for r in rows)
    print("events", n, "ceiling", ceil)
    for k in ["top1", "top3", "top5", "top10"]:
        hit = sum(r[k] for r in rows)
        print(k, hit, "/", n, "rate", round(hit / max(n, 1), 3), "recall", round(hit / max(ceil, 1), 3))
    if args.events_json:
        ev = json.load(open(args.events_json))["events"]
        base = {(e["vid"], int(e["oid"]), int(e["reappear_frame"])): float(e.get("iou_at_reappear", 0.0)) for e in ev}
        fail = [r for r in rows if base.get((r["vid"], r["obj"], r["frame"]), 1.0) < 0.5]
        fc = sum(r["ceiling"] for r in fail)
        print("baseline_fail events", len(fail), "ceiling", fc)
        for k in ["top1", "top3", "top5", "top10"]:
            hit = sum(r[k] for r in fail)
            print(" fail", k, hit, "/", len(fail), "recall", round(hit / max(fc, 1), 3))
    for r in rows:
        print(r)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
