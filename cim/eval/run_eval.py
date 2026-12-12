#!/usr/bin/env python3
"""Batch evaluation runner for MOSEv2 train-style splits.

Usage:
  python run_eval.py --tag dev_b0_zs_l --videos /path/to/videos.json \
      --pred-root /path/to/preds/dev_b0_zs_l \
      --data-root /mnt/workspace/datasets/MOSEv2 \
      --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
      --out /mnt/workspace/cv_group/cim/results/dev_b0_zs_l \
      --workers 6 --id-switch
"""

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate_video  # noqa: E402


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("error") is None and d.get("objects"):
                    done[d["vid"]] = d
    return done


def append_line(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", required=True, help="JSON list of video ids")
    ap.add_argument(
        "--pred-root",
        required=True,
        help="directory with <vid>/<frame>.png palette masks",
    )
    ap.add_argument("--data-root", default="/mnt/workspace/datasets/MOSEv2")
    ap.add_argument("--ann-root", default=None, help="GT dir (default <data-root>/Annotations)")
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--id-switch", action="store_true", default=False)
    ap.add_argument("--force", action="store_true", default=False)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    metrics_path = os.path.join(args.out, "video_metrics.jsonl")
    failed_path = os.path.join(args.out, "video_failed.jsonl")
    with open(args.meta) as f:
        meta_all = json.load(f)["videos"]
    with open(args.videos) as f:
        videos = json.load(f)
    if isinstance(videos, dict):
        videos = videos.get("videos", list(videos))
    videos = [v for v in videos if v in meta_all]
    ann_root = args.ann_root or os.path.join(args.data_root, "Annotations")

    done = load_done(metrics_path)
    todo = [v for v in videos if args.force or v not in done]
    print(
        f"tag={args.tag} videos={len(videos)} done={len(done)} todo={len(todo)} "
        f"id_switch={args.id_switch} workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    n_done = n_fail = 0
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for vid in todo:
            task = (vid, meta_all[vid], ann_root, args.pred_root, args.id_switch)
            futs[pool.submit(evaluate_video, task)] = vid
        for fut in as_completed(futs):
            vid = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    "vid": vid,
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-2000:],
                    "objects": [],
                }
            if res.get("error") is not None:
                n_fail += 1
                append_line(failed_path, res)
                print(f"FAIL {vid}: {res['error']}", flush=True)
                continue
            n_done += 1
            append_line(metrics_path, res)
            results[vid] = res
            jf = np.mean([o["J&F_new"] for o in res["objects"]]) if res["objects"] else float("nan")
            print(
                f"SCORED {vid} J&F={jf * 100:.2f} len={res['length']} "
                f"objs={res['num_objects']} ({n_done + n_fail}/{len(todo)})",
                flush=True,
            )

    summary = {
        "tag": args.tag,
        "videos": len(videos),
        "evaluated": n_done,
        "failed": n_fail,
        "id_switch": bool(args.id_switch),
        "pred_root": os.path.abspath(args.pred_root),
        "wall_seconds": time.time() - t0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("RUN_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
