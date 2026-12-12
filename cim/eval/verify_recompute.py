#!/usr/bin/env python3
"""H0-1.5 acceptance: recompute metrics for N videos from raw masks and compare
with an existing video_metrics.jsonl (must match to < 1e-6).

Example:
  python verify_recompute.py \
    --data-root /tmp/mose_work/data5 \
    --pred-root /tmp/mose_work/preds5 \
    --reference /mnt/workspace/cv_group/cim/eval_baseline/results/video_metrics.jsonl \
    --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
    --videos 001ca3cb 002b4dce ... --out /tmp/mose_work/verify_report.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import evaluate_video  # noqa: E402

TOL = 1e-6


def load_reference(path, vids):
    ref = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("vid") in vids and d.get("error") is None:
                ref[d["vid"]] = d
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ann-root", default=None, help="GT dir (default <data-root>/Annotations)")
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta_all = json.load(open(args.meta))["videos"]
    ref = load_reference(args.reference, set(args.videos))
    ann_root = args.ann_root or os.path.join(args.data_root, "Annotations")

    report = {"tolerance": TOL, "videos": {}, "passed": True}
    for vid in args.videos:
        if vid not in meta_all:
            report["videos"][vid] = {"error": "not in meta"}
            report["passed"] = False
            continue
        if vid not in ref:
            report["videos"][vid] = {"error": "not in reference metrics"}
            report["passed"] = False
            continue
        res = evaluate_video((vid, meta_all[vid], ann_root, args.pred_root, False))
        if res.get("error") is not None:
            report["videos"][vid] = {"error": res["error"]}
            report["passed"] = False
            continue
        refd = ref[vid]
        per_obj = []
        max_err = 0.0
        for o_new, o_ref in zip(res["objects"], refd["objects"]):
            for key in ("J", "F_new", "J&F_new"):
                err = abs(float(o_new[key]) - float(o_ref[key]))
                max_err = max(max_err, err)
            per_obj.append(
                {
                    "obj_id": o_new["obj_id"],
                    "J": o_new["J"],
                    "J_ref": o_ref["J"],
                    "F_new": o_new["F_new"],
                    "F_new_ref": o_ref["F_new"],
                }
            )
        j_new = float(np.mean([o["J"] for o in res["objects"]]))
        f_new = float(np.mean([o["F_new"] for o in res["objects"]]))
        j_ref = float(np.mean([o["J"] for o in refd["objects"]]))
        f_ref = float(np.mean([o["F_new"] for o in refd["objects"]]))
        err_vid = max(abs(j_new - j_ref), abs(f_new - f_ref))
        ok = max_err < TOL and err_vid < TOL
        report["videos"][vid] = {
            "ok": ok,
            "max_abs_err_object": max_err,
            "video_J_new": j_new,
            "video_J_ref": j_ref,
            "video_F_new": f_new,
            "video_F_ref": f_ref,
            "objects": per_obj,
        }
        report["passed"] = report["passed"] and ok

    print(json.dumps({k: v for k, v in report.items() if k != "videos"}, indent=2))
    for vid, r in report["videos"].items():
        if r.get("error"):
            print(f"{vid}: ERROR {r['error']}")
        else:
            print(
                f"{vid}: {'PASS' if r['ok'] else 'FAIL'} "
                f"max_obj_err={r['max_abs_err_object']:.2e} "
                f"video_err=({abs(r['video_J_new'] - r['video_J_ref']):.2e},"
                f"{abs(r['video_F_new'] - r['video_F_ref']):.2e})"
            )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report -> {args.out}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
