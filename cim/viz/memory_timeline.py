#!/usr/bin/env python3
"""Memory-bank / margin timeline plot from CIM logs.

Supports two sidecar schemas:
1. Agent A redetect logs: {"<oid>": [{"frame","event","score_default",
   "score_redetect","map_default","map_peak","p0_default","p0_redetect",
   "neg_default","neg_redetect","motion_dist","empty_run","area_ratio",
   "obj_score"}]}
2. Legacy / eval rows: jsonl or {"<oid>": logs} with frame, s_pos_max,
   s_neg_max, margin, chosen, default, ambiguous, restore, n_pos, n_neg.

Usage:
  python memory_timeline.py --log logs/36cc4055.json --out demo/timeline.png
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path, obj=None):
    if path.endswith(".json"):
        d = json.load(open(path))
        key = str(obj) if obj is not None else str(next(iter(d)))
        rows = [dict(r) for r in d.get(key, [])]
        for r in rows:
            r["obj_id"] = int(key)
    else:
        rows = []
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                if obj is not None and int(r.get("obj_id", 1)) != int(obj):
                    continue
                rows.append(r)
    rows.sort(key=lambda r: r.get("frame", 0))
    return rows


def series(rows, key, default=np.nan):
    v = np.array([r.get(key, default) for r in rows], dtype=float)
    v[~np.isfinite(v)] = np.nan
    v[v <= -100.0] = np.nan  # sentinel for "no candidate"
    return v


def plot_redetect(rows, out, title):
    frames = series(rows, "frame")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    for key, label, color in [
        ("score_default", "score default", "tab:gray"),
        ("score_redetect", "score redetect", "tab:blue"),
        ("map_default", "map default", "tab:orange"),
        ("map_peak", "map peak", "tab:green"),
    ]:
        v = series(rows, key)
        if np.isfinite(v).any():
            ax.plot(frames, v, label=label, color=color, marker="o", ms=3)
    ax.set_ylabel("score")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for key, label, color in [
        ("p0_default", "p0 default", "tab:gray"),
        ("p0_redetect", "p0 redetect", "tab:green"),
        ("neg_default", "neg default", "tab:red"),
        ("neg_redetect", "neg redetect", "tab:purple"),
    ]:
        v = series(rows, key)
        if np.isfinite(v).any():
            ax.plot(frames, v, label=label, color=color, marker="o", ms=3)
    ax.set_ylabel("prototype sim")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    area = series(rows, "area_ratio")
    if np.isfinite(area).any():
        ax.plot(frames, area, label="area ratio (vs default)", color="tab:brown", marker="o", ms=3)
    empty = series(rows, "empty_run", 0)
    ax2 = ax.twinx()
    ax2.plot(frames, empty, label="empty_run", color="tab:blue", ls="--")
    ax.set_ylabel("area ratio")
    ax2.set_ylabel("empty run")
    ax.set_xlabel("frame")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=140)
    print("wrote", out)


def plot_legacy(rows, out, title):
    frames = series(rows, "frame")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    ax = axes[0]
    for key, label, color in [
        ("s_pos_max", "s_pos max", "tab:green"),
        ("s_neg_max", "s_neg max", "tab:red"),
        ("margin", "margin", "tab:blue"),
    ]:
        v = series(rows, key)
        if np.isfinite(v).any():
            ax.plot(frames, v, label=label, color=color)
    ax.set_ylabel("score")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1]
    for key, label, color in [
        ("n_pos", "#pos", "tab:green"),
        ("n_neg", "#neg", "tab:red"),
        ("n_anchors", "#anchors", "tab:purple"),
    ]:
        v = series(rows, key)
        if np.isfinite(v).any():
            ax.plot(frames, v, label=label, color=color)
    ax.set_ylabel("bank size")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[2]
    restore = series(rows, "restore", 0) > 0
    chosen = series(rows, "chosen", 0).astype(int)
    default = series(rows, "default", 0).astype(int)
    switched = chosen != default
    if restore.any():
        ax.scatter(frames[restore], np.ones(restore.sum()), s=8, c="tab:orange", label="restore")
    if switched.any():
        ax.scatter(frames[switched], np.ones(switched.sum()) * 0.5, s=12, c="tab:red", label="mask switched")
    ax.set_ylim(0.2, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("frame")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=140)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--obj", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    rows = load(args.log, args.obj)
    if not rows:
        raise SystemExit("empty log")
    title = args.title or os.path.basename(args.log)
    if any("score_default" in r for r in rows):
        plot_redetect(rows, args.out, title)
    else:
        plot_legacy(rows, args.out, title)


if __name__ == "__main__":
    main()
