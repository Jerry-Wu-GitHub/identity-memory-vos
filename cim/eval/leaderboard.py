#!/usr/bin/env python3
"""Dev leaderboard: scan results/*/summary_*.json and emit a markdown table.

Usage:
  python leaderboard.py --results-root /mnt/workspace/cv_group/cim/results \
    --out /mnt/workspace/cv_group/cim/results/dev_leaderboard.md
"""

import argparse
import glob
import json
import os


def fmt(x):
    return f"{x * 100:.2f}" if isinstance(x, (int, float)) else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_root, "*", "summary_*.json"))):
        tag = os.path.basename(os.path.dirname(path))
        try:
            d = json.load(open(path))
        except Exception:
            continue
        overall = d.get("overall", {})
        ol = overall.get("object_level", {})
        vl = overall.get("video_level", {})
        row = {
            "tag": tag,
            "videos": overall.get("num_videos"),
            "JF": ol.get("J&F_new"),
            "J": ol.get("J"),
            "F": ol.get("F_new"),
            "disappear": ol.get("disappear_J&F_new"),
            "reappear": ol.get("reappear_J&F_new"),
            "id_switch": vl.get("id_switch_frame_rate"),
            "id_switch_vid": vl.get("id_switch_video_rate"),
        }
        for key in ("s1_dev", "s2_dev"):
            sub = d.get(key, {}).get("object_level", {})
            row[key] = sub.get("J&F_new")
        rows.append(row)
    rows.sort(key=lambda r: (r["JF"] is None, -(r["JF"] or 0)))
    lines = [
        "| tag | #videos | J&F | J | F_new | disappear | reappear | id_switch | S1 dev | S2 dev |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['tag']} | {r['videos']} | {fmt(r['JF'])} | {fmt(r['J'])} | "
            f"{fmt(r['F'])} | {fmt(r['disappear'])} | {fmt(r['reappear'])} | "
            f"{fmt(r['id_switch'])} | {fmt(r['s1_dev'])} | {fmt(r['s2_dev'])} |"
        )
    md = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
