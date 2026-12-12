#!/usr/bin/env python3
"""Aggregate video_metrics.jsonl into summary statistics and markdown tables.

Example:
  python aggregate.py --results /mnt/workspace/cv_group/cim/results/dev_b0_zs_l \
      --splits-dir /mnt/workspace/cv_group/cim/data/splits \
      --out /mnt/workspace/cv_group/cim/results/dev_b0_zs_l
"""

import argparse
import glob
import json
import os

import numpy as np


def load_jsonl(path):
    recs = {}
    if not os.path.exists(path):
        return recs
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("error") is not None or not d.get("objects"):
                continue
            recs[d["vid"]] = d
    return recs


def video_row(d):
    objs = d["objects"]
    j = float(np.mean([o["J"] for o in objs]))
    f = float(np.mean([o["F_new"] for o in objs]))
    jf = float(np.mean([o["J&F_new"] for o in objs]))
    dis = [o["disappear_J&F_new"] for o in objs if o.get("disappear_J&F_new") is not None]
    rea = [o["reappear_J&F_new"] for o in objs if o.get("reappear_J&F_new") is not None]
    n_eval = int(objs[0]["n_eval_frames"]) if objs else 0
    vis = sum(int(o["visible_frames"]) for o in objs)
    invis = n_eval * len(objs) - vis
    empty_vis = sum(int(o["empty_pred_on_visible"]) for o in objs)
    pred_invis = sum(int(o["pred_on_invisible"]) for o in objs)
    switch_frames = sum(int(o.get("id_switch_frames", 0)) for o in objs)
    switch_rate = (
        float(np.mean([o["id_switch_rate"] for o in objs]))
        if objs and "id_switch_rate" in objs[0]
        else 0.0
    )
    margins = [o["margin_mean"] for o in objs if o.get("margin_mean") is not None]
    return {
        "vid": d["vid"],
        "length": d["length"],
        "num_objects": d["num_objects"],
        "J": j,
        "F_new": f,
        "JF_new": jf,
        "disappear_JF": float(np.mean(dis)) if dis else None,
        "reappear_JF": float(np.mean(rea)) if rea else None,
        "empty_pred_rate": empty_vis / max(vis, 1),
        "pred_on_invisible_rate": pred_invis / max(invis, 1),
        "id_switch_rate": switch_rate,
        "id_switch_frames": switch_frames,
        "margin_mean": float(np.mean(margins)) if margins else None,
        "gt_area_frac_mean": float(np.mean([o["gt_area_frac_mean"] for o in objs])),
        "visible_frames": vis,
        "invisible_frames": invis,
        "disappear_events": sum(int(o["disappear_events"]) for o in objs),
        "reappear_events": sum(int(o["reappear_events"]) for o in objs),
    }


def summarize(recs, name):
    if not recs:
        return {"name": name, "num_videos": 0}
    rows = [video_row(d) for d in recs.values()]
    objs = [o for d in recs.values() for o in d["objects"]]
    jf = np.array([r["JF_new"] for r in rows])
    switch_rates = [r["id_switch_rate"] for r in rows if r["num_objects"] > 1]
    multi = [r for r in rows if r["num_objects"] > 1]
    multi_objs = [
        o for d in recs.values() if d["num_objects"] > 1 for o in d["objects"]
    ]
    summary = {
        "name": name,
        "num_videos": len(rows),
        "num_objects": len(objs),
        "total_frames": int(sum(r["length"] for r in rows)),
        "object_level": {
            "J": float(np.mean([o["J"] for o in objs])),
            "F_new": float(np.mean([o["F_new"] for o in objs])),
            "J&F_new": float(np.mean([o["J&F_new"] for o in objs])),
            "disappear_J&F_new": float(
                np.mean([o["disappear_J&F_new"] for o in objs if o.get("disappear_J&F_new") is not None])
            )
            if any(o.get("disappear_J&F_new") is not None for o in objs)
            else None,
            "reappear_J&F_new": float(
                np.mean([o["reappear_J&F_new"] for o in objs if o.get("reappear_J&F_new") is not None])
            )
            if any(o.get("reappear_J&F_new") is not None for o in objs)
            else None,
            "n_disappear_objs": sum(1 for o in objs if o.get("disappear_J&F_new") is not None),
            "n_reappear_objs": sum(1 for o in objs if o.get("reappear_J&F_new") is not None),
            "id_switch_rate": float(np.mean([o.get("id_switch_rate", 0.0) for o in multi_objs]))
            if multi_objs
            else None,
        },
        "video_level": {
            "J&F_new": float(jf.mean()),
            "J&F_new_median": float(np.median(jf)),
            "J&F_new_std": float(jf.std()),
            "J&F_new_p10": float(np.quantile(jf, 0.1)),
            "J&F_new_p25": float(np.quantile(jf, 0.25)),
            "J&F_new_p75": float(np.quantile(jf, 0.75)),
            "J&F_new_p90": float(np.quantile(jf, 0.9)),
            "win_videos_multiobj": sum(1 for r in rows if r["num_objects"] > 1),
            "id_switch_video_rate": float(np.mean([r["id_switch_frames"] > 0 for r in multi]))
            if multi
            else None,
            "id_switch_frame_rate": float(np.mean(switch_rates)) if switch_rates else None,
        },
    }
    margins = [r["margin_mean"] for r in rows if r["margin_mean"] is not None]
    if margins:
        summary["cim"] = {"margin_mean": float(np.mean(margins))}
    return summary


def markdown_row(s):
    ol = s.get("object_level", {})
    vl = s.get("video_level", {})
    def fmt(x):
        return f"{x * 100:.2f}" if isinstance(x, (int, float)) else "—"
    return (
        f"| {s['name']} | {s.get('num_videos', 0)} | {s.get('num_objects', 0)} | "
        f"{fmt(ol.get('J'))} | {fmt(ol.get('F_new'))} | {fmt(ol.get('J&F_new'))} | "
        f"{fmt(ol.get('disappear_J&F_new'))} | {fmt(ol.get('reappear_J&F_new'))} | "
        f"{fmt(ol.get('id_switch_rate'))} | {fmt(vl.get('id_switch_frame_rate'))} |"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results dir with video_metrics.jsonl")
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    out = args.out or args.results
    name = args.name or os.path.basename(os.path.normpath(args.results))
    recs = load_jsonl(os.path.join(args.results, "video_metrics.jsonl"))
    stats = {"overall": summarize(recs, name)}
    if args.splits_dir:
        for path in sorted(glob.glob(os.path.join(args.splits_dir, "*.json"))):
            split_name = os.path.splitext(os.path.basename(path))[0]
            try:
                with open(path) as f:
                    vids = json.load(f)
                if isinstance(vids, dict):
                    if "videos" not in vids:
                        continue
                    vids = vids["videos"]
                if not isinstance(vids, list):
                    continue
                vids = set(vids)
            except Exception:
                continue
            sub = {k: v for k, v in recs.items() if k in vids}
            stats[split_name] = summarize(sub, split_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"summary_{name}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    header = (
        "| set | #videos | #objects | J | F_new | J&F_new | disappear | reappear | id_switch | id_switch(vid) |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for key in ["overall"] + [k for k in stats if k != "overall"]:
        lines.append(markdown_row(stats[key]))
    md = "\n".join(lines)
    with open(os.path.join(out, f"tables_{name}.md"), "w") as f:
        f.write(md + "\n")
    print(md)
    print(f"summary -> {out}/summary_{name}.json")


if __name__ == "__main__":
    main()
