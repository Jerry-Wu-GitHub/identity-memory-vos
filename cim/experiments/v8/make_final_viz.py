#!/usr/bin/env python3
"""Generate final v8 summary/audit figures from canonical results."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SUM_DIR = os.path.join(ROOT, "cim", "results", "v8", "summary")
OUT_DIR = os.path.join(ROOT, "cim", "viz", "v8_final")
os.makedirs(OUT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def main():
    d = json.load(open(os.path.join(SUM_DIR, "canonical_summary.json"), encoding="utf-8"))
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. valid trajectory
    subs = d["valid_submissions"]
    labels = ["base\n1099071", "CIM\n1099256", "base\n1102402", "TrustGate\n1102394", "v3 a0.5\n1104039", "v3 a0.7\n1104065", "control\n1104053"]
    vals = [s["J&F"] for s in subs]
    colors = ["#9e9e9e", "#e57373", "#9e9e9e", "#e57373", "#e57373", "#9e9e9e", "#2e7d32"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars = ax.bar(labels, vals, color=colors)
    ax.set_ylim(52.5, 55.0)
    ax.set_ylabel("MOSEv2 valid J&F_new (%)")
    ax.set_title("Official valid submissions: final best is control 54.40 (no more submissions)")
    ax.axhline(54.40, color="#2e7d32", ls="--", lw=1, alpha=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    save(fig, "fig_v8_valid_trajectory.png")

    # 2. oracle vs deployable S2 dev
    items = [
        ("B0", 72.09, "deployable"),
        ("Oracle per-obj\n(+10.55)", 82.64, "oracle"),
        ("Oracle delayed\n(+5.47)", 77.57, "oracle"),
        ("Self-anchor\n(+0.59)", 72.68, "deployable"),
        ("A6 ms+sel+W3\n(-0.49)", 71.60, "deployable"),
        ("A7 +repair\n(-1.01)", 71.08, "deployable"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    xs = np.arange(len(items))
    cols = ["#1565c0" if c == "deployable" else "#ef6c00" for _, _, c in items]
    bars = ax.bar(xs, [v for _, v, _ in items], color=cols)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _, _ in items], fontsize=8.5)
    ax.set_ylim(68, 85)
    ax.set_ylabel("S2 dev video-level J&F (%)")
    ax.set_title("Oracle upper bounds vs deployable variants (blue=deployable, orange=ORACLE diagnostic)")
    for b, (_, v, _) in zip(bars, items):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    save(fig, "fig_v8_oracle_vs_deployable.png")

    # 3. bottleneck chart
    names = [
        "no-GT 1,200\nceiling (v6)",
        "GT-dedup OOF\ntop-1 (LEAKED)",
        "v5 D8 DINO\nbest top-1",
        "v6 DINO patch\ntop-1 (hard5)",
        "v6 metadata\nA->B top-1",
        "v7 weak anchor\ndeployable >=0.5",
    ]
    vals = [62.6, 64.5, 30.4, 26.1, 19.4, 6.84]
    cols = ["#546e7a", "#b0bec5", "#1565c0", "#1565c0", "#1565c0", "#c62828"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bars = ax.bar(np.arange(len(vals)), vals, color=cols)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 80)
    ax.set_ylabel("rate / precision (%)")
    ax.axhline(70, color="#c62828", ls="--", lw=1.2)
    ax.text(0.2, 71.2, "anchor precision gate 70%", color="#c62828", fontsize=9)
    ax.axhline(40, color="#ef6c00", ls=":", lw=1.2)
    ax.text(0.2, 41.2, "top-1 target >=40% (v5 G2)", color="#ef6c00", fontsize=9)
    ax.set_title("Selection / anchor bottleneck: candidate ceiling is high, identity precision stays low")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    save(fig, "fig_v8_bottleneck.png")

    # 4. anchor IoU histogram for 117 weak events
    anchors = json.load(open(os.path.join(ROOT, "cim", "results", "v7", "proposals", "proposal_anchors_first_s2dev.json"), encoding="utf-8"))["events"]
    ious = np.array([e.get("iou_gt_anchor", 0.0) for e in anchors])
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.hist(ious, bins=20, color="#90caf9", edgecolor="#1565c0")
    ax.axvline(0.5, color="#c62828", ls="--", lw=1.2)
    ax.set_xlabel("anchor mask IoU with GT at t_a")
    ax.set_ylabel("number of weak events")
    ax.set_title(f"v7 deployable proposals on 117 weak events: only {(ious >= 0.5).sum()}/117 >= 0.5 (mean {ious.mean():.4f})")
    ax.text(0.52, ax.get_ylim()[1] * 0.85, "IoU 0.5", color="#c62828")
    save(fig, "fig_v8_anchor_quality.png")

    # 5. TrustGate decisions on representative cases
    cases = [
        ("36cc4055", 0.5539, True, 1.25, 16.44),
        ("2bc0bba4", 0.7997, True, 30.04, 50.43),
        ("f415f9ad", 0.5170, True, 1.60, 3.17),
        ("qhykjzwc", 0.2052, False, 66.28, 44.72),
        ("w17yj4f5", 0.1274, False, 76.29, 64.89),
        ("2461z6fp", 0.1695, False, 72.04, 72.90),
        ("v0tdsk6c", 0.1849, False, 3.16, 2.12),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ys = np.arange(len(cases))
    ps = [c[1] for c in cases]
    cols = ["#2e7d32" if c[2] else "#757575" for c in cases]
    ax.barh(ys, ps, color=cols)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{c[0]}  ({'flag' if c[2] else 'no flag'}; {c[3]:.1f}->{c[4]:.1f})" for c in cases], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0.55, color="#c62828", ls="--", lw=1.2)
    ax.axvline(0.50, color="#ef6c00", ls=":", lw=1.2)
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("TrustGate failure-detector score p")
    ax.set_title("TrustGate video-level decisions (green=flag/CIM allowed, gray=keep baseline)")
    save(fig, "fig_v8_gate_decisions.png")

    # 6. future recovery
    e1 = d["v7"]["e1_future_recovery"]["fail_iou_lt_0.1"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = ["within 5", "within 10", "within 20"]
    rates = [e1["recovered_5_rate"] * 100, e1["recovered_10_rate"] * 100, e1["recovered_20_rate"] * 100]
    bars = ax.bar(names, rates, color="#7e57c2")
    ax.set_ylim(0, 50)
    ax.set_ylabel("% of failed events recovered by baseline")
    ax.set_title("Future recovery of baseline on 180 failed reappear events (E1)")
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 1, f"{r:.1f}%", ha="center")
    save(fig, "fig_v8_future_recovery.png")


if __name__ == "__main__":
    main()
