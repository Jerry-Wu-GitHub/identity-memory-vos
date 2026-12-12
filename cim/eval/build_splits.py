#!/usr/bin/env python3
"""Build frozen S1 (small & crowded) / S2 (reappear) candidate pools and
dev/test splits from baseline metrics + meta. Deterministic (seed=42).

S1 pre-AMG criteria (defaults):
  length 40-200, num_objects>=2, video gt_area_frac_mean<0.03, baseline
  zero-shot SAM2.1-L video J&F_new<0.70.
Optional AMG crowding filter (C's competitors cache):
  --amg-dir DIR with <vid>.json containing per-target competitor proposals;
  require total competitor count >= --amg-min.

S2 criteria: reappear_events>0 and length>=50; stratified sample of --s2-n
(proportional over length buckets), rest reported in pool csv.

dev/test: split by sha256("<seed>:<vid>") parity -> roughly balanced.

Outputs in --outdir:
  s1_dev.json s1_test.json s2_dev.json s2_test.json (sorted video id lists)
  s1_candidates.csv s2_pool.csv split_stats.json
"""

import argparse
import csv
import hashlib
import json
import os

import numpy as np


def vid_hash(vid, seed):
    return hashlib.sha256(f"{seed}:{vid}".encode()).hexdigest()


def load_video_metrics(path):
    recs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error") is not None or not d.get("objects"):
                continue
            objs = d["objects"]
            dis = [
                o["disappear_J&F_new"]
                for o in objs
                if o.get("disappear_J&F_new") is not None
            ]
            rea = [
                o["reappear_J&F_new"]
                for o in objs
                if o.get("reappear_J&F_new") is not None
            ]
            recs[d["vid"]] = {
                "vid": d["vid"],
                "length": int(d["length"]),
                "num_objects": int(d["num_objects"]),
                "width": d["width"],
                "height": d["height"],
                "JF": float(np.mean([o["J&F_new"] for o in objs])),
                "J": float(np.mean([o["J"] for o in objs])),
                "F_new": float(np.mean([o["F_new"] for o in objs])),
                "gt_area_frac_mean": float(
                    np.mean([o["gt_area_frac_mean"] for o in objs])
                ),
                "objects_absent_first_frame": int(
                    d.get("objects_absent_first_frame", 0)
                ),
                "disappear_events": int(
                    sum(o.get("disappear_events", 0) for o in objs)
                ),
                "reappear_events": int(
                    sum(o.get("reappear_events", 0) for o in objs)
                ),
                "disappear_JF": float(np.mean(dis)) if dis else None,
                "reappear_JF": float(np.mean(rea)) if rea else None,
            }
    return recs


def amg_counts(amg_dir):
    """Parse C's competitors/<vid>.json (schema: targets.<obj>.crowding)."""
    counts = {}
    if not amg_dir or not os.path.isdir(amg_dir):
        return counts
    for name in os.listdir(amg_dir):
        if not name.endswith(".json"):
            continue
        vid = name[:-5]
        try:
            with open(os.path.join(amg_dir, name)) as f:
                d = json.load(f)
        except Exception:
            continue
        targets = d.get("targets", {})
        if isinstance(targets, list):
            targets = {str(i): t for i, t in enumerate(targets)}
        n_cand, n_prop, sims = [], [], []
        for t in targets.values():
            crowd = t.get("crowding") or {}
            if "n_candidates" in crowd:
                n_cand.append(int(crowd["n_candidates"]))
            elif t.get("competitors"):
                n_cand.append(len(t["competitors"]))
            if "n_amg_proposals" in t:
                n_prop.append(int(t["n_amg_proposals"]))
            if "sim_top1" in crowd:
                sims.append(float(crowd["sim_top1"]))
        counts[vid] = {
            "amg_n_candidates_mean": float(np.mean(n_cand)) if n_cand else 0.0,
            "amg_n_candidates_max": int(max(n_cand)) if n_cand else 0,
            "amg_n_proposals_sum": int(sum(n_prop)),
            "amg_sim_top1_max": float(max(sims)) if sims else 0.0,
        }
    return counts


def split_dev_test(vids, seed, strat_key=None, n_bins=4):
    if strat_key is None:
        ordered = sorted(vids, key=lambda v: vid_hash(v, seed))
        dev, test = [], []
        for i, vid in enumerate(ordered):
            (dev if i % 2 == 0 else test).append(vid)
        return sorted(dev), sorted(test)
    keys = {v: strat_key(v) for v in vids}
    vals = sorted(keys.values())
    import numpy as _np

    qs = _np.quantile(vals, [i / n_bins for i in range(1, n_bins)]) if vals else []
    def bin_of(v):
        k = keys[v]
        return sum(1 for q in qs if k > q)
    bins = {}
    for v in vids:
        bins.setdefault(bin_of(v), []).append(v)
    dev, test = [], []
    for b in sorted(bins):
        ordered = sorted(bins[b], key=lambda v: vid_hash(v, seed))
        for i, v in enumerate(ordered):
            (dev if i % 2 == 0 else test).append(v)
    return sorted(dev), sorted(test)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s1-min-len", type=int, default=40)
    ap.add_argument("--s1-max-len", type=int, default=200)
    ap.add_argument("--s1-min-objs", type=int, default=2)
    ap.add_argument("--s1-max-area", type=float, default=0.03)
    ap.add_argument("--s1-max-jf", type=float, default=0.70)
    ap.add_argument("--s2-min-len", type=int, default=50)
    ap.add_argument("--s2-n", type=int, default=200)
    ap.add_argument("--amg-dir", default=None)
    ap.add_argument("--amg-min", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    meta = json.load(open(args.meta))["videos"]
    recs = load_video_metrics(args.metrics)
    amg = amg_counts(args.amg_dir)

    def meta_objects(vid):
        return len(meta[vid]["objects"]) if vid in meta else None

    s1_pool = []
    for vid, r in recs.items():
        if vid not in meta:
            continue
        if not (args.s1_min_len <= r["length"] <= args.s1_max_len):
            continue
        if len(meta[vid]["objects"]) < args.s1_min_objs:
            continue
        if r["gt_area_frac_mean"] >= args.s1_max_area:
            continue
        if r["JF"] >= args.s1_max_jf:
            continue
        amg_stats = amg.get(vid, {})
        if args.amg_min > 0:
            if amg_stats.get("amg_n_candidates_mean", 0.0) < args.amg_min:
                continue
        row = dict(r)
        row.update(amg_stats)
        s1_pool.append(row)
    s1_pool.sort(key=lambda x: (x["JF"], x["vid"]))

    s2_pool = []
    for vid, r in recs.items():
        if vid not in meta:
            continue
        if r["length"] < args.s2_min_len or r["reappear_events"] <= 0:
            continue
        s2_pool.append(r)
    s2_pool.sort(key=lambda x: (x["reappear_JF"] if x["reappear_JF"] is not None else 1.0, x["vid"]))

    rng = np.random.default_rng(args.seed)
    s2_selected = []
    if args.s2_n >= len(s2_pool):
        s2_selected = [r["vid"] for r in s2_pool]
    else:
        buckets = [(50, 70), (71, 100), (101, 150), (151, 10**9)]
        groups = {i: [] for i in range(len(buckets))}
        for r in s2_pool:
            for i, (lo, hi) in enumerate(buckets):
                if lo <= r["length"] <= hi:
                    groups[i].append(r["vid"])
                    break
        total = sum(len(g) for g in groups.values())
        picked = []
        for i, g in groups.items():
            k = int(round(args.s2_n * len(g) / total))
            if k > 0:
                picked.extend(rng.choice(sorted(g), size=min(k, len(g)), replace=False).tolist())
        remaining = [r["vid"] for r in s2_pool if r["vid"] not in picked]
        need = args.s2_n - len(picked)
        if need > 0:
            picked.extend(rng.choice(sorted(remaining), size=min(need, len(remaining)), replace=False).tolist())
        s2_selected = sorted(set(picked))

    s1_vids = [r["vid"] for r in s1_pool]
    s1_dev, s1_test = split_dev_test(
        s1_vids, args.seed, strat_key=lambda v: recs[v]["JF"]
    )
    s2_dev, s2_test = split_dev_test(
        s2_selected,
        args.seed,
        strat_key=lambda v: recs[v]["reappear_JF"] if recs[v]["reappear_JF"] is not None else 1.0,
    )

    write_json(os.path.join(args.outdir, "s1_dev.json"), s1_dev)
    write_json(os.path.join(args.outdir, "s1_test.json"), s1_test)
    write_json(os.path.join(args.outdir, "s2_dev.json"), s2_dev)
    write_json(os.path.join(args.outdir, "s2_test.json"), s2_test)
    write_json(
        os.path.join(args.outdir, "s1_candidates.json"),
        [r["vid"] for r in s1_pool],
    )
    with open(os.path.join(args.outdir, "s1_candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s1_pool[0].keys()) if s1_pool else ["vid"])
        w.writeheader()
        for r in s1_pool:
            w.writerow(r)
    with open(os.path.join(args.outdir, "s2_pool.csv"), "w", newline="") as f:
        fields = list(s2_pool[0].keys()) if s2_pool else ["vid"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in s2_pool:
            w.writerow(r)

    def stats(vids):
        rows = [recs[v] for v in vids if v in recs]
        return {
            "num_videos": len(vids),
            "num_objects": int(sum(meta[v]["objects"].__len__() for v in vids if v in meta)),
            "total_frames": int(sum(r["length"] for r in rows)),
            "baseline_JF_mean": float(np.mean([r["JF"] for r in rows])) if rows else None,
            "gt_area_frac_mean": float(np.mean([r["gt_area_frac_mean"] for r in rows])) if rows else None,
            "reappear_JF_mean": (
                float(np.mean([r["reappear_JF"] for r in rows if r["reappear_JF"] is not None]))
                if any(r["reappear_JF"] is not None for r in rows)
                else None
            ),
            "sha256_sorted_ids": hashlib.sha256("\n".join(sorted(vids)).encode()).hexdigest(),
        }

    stats_out = {
        "seed": args.seed,
        "criteria": {
            "s1": {
                "length": [args.s1_min_len, args.s1_max_len],
                "min_objects": args.s1_min_objs,
                "max_gt_area_frac_mean": args.s1_max_area,
                "max_baseline_JF": args.s1_max_jf,
                "amg_min_competitors": args.amg_min,
            },
            "s2": {"min_length": args.s2_min_len, "min_reappear_events": 1, "n": args.s2_n},
        },
        "s1_pool_size": len(s1_vids),
        "s2_pool_size": len(s2_pool),
        "s2_selected_size": len(s2_selected),
        "s1_overlap_s2_selected": len(set(s1_vids) & set(s2_selected)),
        "s1_dev": stats(s1_dev),
        "s1_test": stats(s1_test),
        "s2_dev": stats(s2_dev),
        "s2_test": stats(s2_test),
    }
    write_json(os.path.join(args.outdir, "split_stats.json"), stats_out)
    print(json.dumps(stats_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
