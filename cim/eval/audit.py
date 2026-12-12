#!/usr/bin/env python3
"""Anti-leakage / consistency audit for evaluated tags (H14-15.5).

Checks per tag:
  - run_summary.json dtype is fp16 (or documented); model_cfg/ckpt recorded
  - prediction count per video == meta length; pred ids subset of meta objects
  - first-frame prediction equals first-frame GT (input-mask sanity)
  - split files: dev/test disjoint, SHA256 matches split_stats.json
  - optional recompute spot-check of N videos vs video_metrics.jsonl
Emits a markdown report.

Usage:
  python audit.py --results-root results --splits-dir data/splits \
    --data-root /tmp/mose_work/MOSEv2_train --meta meta_train.json \
    --tags dev_b0_zs_l dev_b1_rcms --spot-check 3 \
    --out docs/eval_audit.md
"""

import argparse
import glob
import hashlib
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate_video  # noqa: E402


def load_jsonl(path):
    recs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error") is None and d.get("objects"):
                recs[d["vid"]] = d
    return recs


def first_frame_ids(gt_path):
    arr = np.asarray(Image.open(gt_path).convert("P"))
    return set(int(x) for x in np.unique(arr) if x > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--spot-check", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.load(open(args.meta))["videos"]
    lines = ["# 评测审计（eval_audit）", ""]

    split_hashes = {}
    stats_path = os.path.join(args.splits_dir, "split_stats.json")
    if os.path.exists(stats_path):
        stats = json.load(open(stats_path))
        for key in ("s1_dev", "s1_test", "s2_dev", "s2_test"):
            if key in stats:
                split_hashes[key] = stats[key].get("sha256_sorted_ids")
    lines.append("## Split 冻结校验")
    ok = True
    for dev, test in (("s1_dev", "s1_test"), ("s2_dev", "s2_test")):
        dpath = os.path.join(args.splits_dir, f"{dev}.json")
        tpath = os.path.join(args.splits_dir, f"{test}.json")
        if not (os.path.exists(dpath) and os.path.exists(tpath)):
            lines.append(f"- {dev}/{test}: 文件缺失")
            ok = False
            continue
        d = json.load(open(dpath))
        t = json.load(open(tpath))
        inter = set(d) & set(t)
        hd = hashlib.sha256("\n".join(sorted(d)).encode()).hexdigest()
        ht = hashlib.sha256("\n".join(sorted(t)).encode()).hexdigest()
        same_d = hd == split_hashes.get(dev)
        same_t = ht == split_hashes.get(test)
        lines.append(
            f"- {dev}/{test}: n={len(d)}/{len(t)} 交集={len(inter)} "
            f"SHA匹配={same_d}/{same_t}"
        )
        ok = ok and not inter and same_d and same_t
    lines.append(f"- 结论：{'PASS' if ok else 'FAIL'}")
    lines.append("")

    for tag in args.tags:
        tdir = os.path.join(args.results_root, tag)
        lines.append(f"## {tag}")
        summary_paths = [
            os.path.join(tdir, "run_summary.json"),
            os.path.join(args.results_root, "preds", tag, "run_summary.json"),
        ]
        for summary_path in summary_paths:
            if not os.path.exists(summary_path):
                continue
            s = json.load(open(summary_path))
            lines.append(
                f"- run_summary({os.path.basename(os.path.dirname(summary_path))}): "
                f"dtype={s.get('dtype', 'n/a')} cfg={s.get('model_cfg', 'n/a')} "
                f"ckpt={os.path.basename(str(s.get('ckpt', 'n/a')))} "
                f"videos={s.get('videos')} timestamp={s.get('timestamp', 'n/a')}"
            )
            if s.get("dtype") and s["dtype"] != "fp16":
                lines.append(f"- **WARN**: dtype={s['dtype']} 不是 FP16")
        metrics_path = os.path.join(tdir, "video_metrics.jsonl")
        if not os.path.exists(metrics_path):
            lines.append("- **缺少 video_metrics.jsonl**")
            lines.append("")
            continue
        recs = load_jsonl(metrics_path)
        pred_root = os.path.join(args.results_root, "preds", tag)
        n_missing = n_count = n_idbad = n_ff = 0
        checked = 0
        for vid, rec in recs.items():
            m = meta[vid]
            stems = [os.path.splitext(f)[0] for f in m["frames"]]
            pdir = os.path.join(pred_root, vid)
            if not os.path.isdir(pdir):
                n_missing += 1
                continue
            pngs = [f for f in os.listdir(pdir) if f.endswith(".png")]
            if len(pngs) != m["length"]:
                n_count += 1
            checked += 1
            gtp = os.path.join(args.data_root, "Annotations", vid, stems[0] + ".png")
            p0 = os.path.join(pdir, stems[0] + ".png")
            if os.path.exists(gtp) and os.path.exists(p0):
                try:
                    a = np.asarray(Image.open(gtp).convert("P"))
                    b = np.asarray(Image.open(p0).convert("P"))
                    inter = ((a > 0) & (b > 0)).sum()
                    union = ((a > 0) | (b > 0)).sum()
                    iou = 1.0 if union == 0 else inter / union
                    if iou < 0.85:
                        n_ff += 1
                    ids = set(int(x) for x in np.unique(b) if x > 0)
                    if ids - set(int(x) for x in m["objects"]):
                        n_idbad += 1
                except Exception:
                    n_ff += 1
        lines.append(
            f"- 预测目录：{checked} 个视频可查，缺目录 {n_missing}，帧数不符 {n_count}，"
            f"首帧预测≠GT {n_ff}，预测 id 越界 {n_idbad}"
        )
        if n_missing or n_count or n_ff or n_idbad:
            lines.append("- **WARN**: 见上")

        if args.spot_check > 0:
            vids = sorted(recs)
            random.seed(42)
            sample = random.sample(vids, min(args.spot_check, len(vids)))
            max_err = 0.0
            for vid in sample:
                res = evaluate_video(
                    (vid, meta[vid], os.path.join(args.data_root, "Annotations"), pred_root, False)
                )
                if res.get("error") is not None:
                    lines.append(f"- 抽查 {vid}: ERROR {res['error']}")
                    continue
                ref = {o["obj_id"]: o for o in recs[vid]["objects"]}
                for o in res["objects"]:
                    r = ref.get(o["obj_id"])
                    if r is None:
                        max_err = max(max_err, 1.0)
                        continue
                    max_err = max(
                        max_err,
                        abs(o["J"] - r["J"]),
                        abs(o["F_new"] - r["F_new"]),
                    )
            lines.append(
                f"- 抽查 {len(sample)} 视频重算最大误差 = {max_err:.2e} "
                f"({'PASS' if max_err < 1e-6 else 'FAIL'})"
            )
        lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
