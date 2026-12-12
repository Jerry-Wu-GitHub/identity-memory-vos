#!/usr/bin/env python3
"""Batch demo builder: three-panel sheets + GIFs + offline HTML gallery.

Manifest (JSON):
{
  "cases": [
    {"name": "36cc4055_b2", "video": "36cc4055",
     "frames_dir": "/data/train/JPEGImages/36cc4055",
     "gt_root": "/data/train/Annotations",
     "baseline": "/preds/b1_rcms/36cc4055",
     "ours": "/preds/b2_cim_v1/36cc4055",
     "obj": 1, "frames": "0,20,40,60", "palette_gt": false,
     "gif": true, "gif_ours_only": true}
  ]
}

Usage:
  python make_demo.py --manifest cases.json --out /mnt/workspace/cv_group/cim/viz/demo
"""

import argparse
import html
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL", " ".join(cmd))
        print(r.stdout[-1000:])
        print(r.stderr[-2000:])
        return False
    print(r.stdout.strip()[-300:])
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(args.manifest))
    items = []
    for case in man["cases"]:
        name = case["name"]
        panel = os.path.join(args.out, f"{name}_three.png")
        cmd = [
            args.python, os.path.join(HERE, "three_panel.py"),
            "--video", case["video"],
            "--frames-dir", case["frames_dir"],
            "--gt-root", case.get("gt_root", ""),
            "--baseline", case.get("baseline", ""),
            "--ours", case.get("ours", ""),
            "--obj", str(case.get("obj", 1)),
            "--frames", case.get("frames", ""),
            "--n", str(case.get("n", 6)),
            "--scale", str(case.get("scale", args.scale)),
            "--out", panel,
        ]
        if case.get("palette_gt"):
            cmd.append("--palette-gt")
        if run(cmd):
            items.append({"name": name, "panel": os.path.basename(panel), "gif": None})
        if case.get("gif"):
            gif = os.path.join(args.out, f"{name}.gif")
            gcmd = [
                args.python, os.path.join(HERE, "make_gif.py"),
                "--frames-dir", case["frames_dir"],
                "--masks-dir", case.get("ours", ""),
                "--fps", str(case.get("fps", 8)),
                "--scale", str(case.get("gif_scale", 0.4)),
                "--out", gif,
            ]
            if case.get("baseline") and not case.get("gif_ours_only"):
                gcmd[gcmd.index("--masks-dir") + 1] = case.get("ours") or case["baseline"]
            if run(gcmd):
                items[-1]["gif"] = os.path.basename(gif)

    parts = [
        "<html><head><meta charset='utf-8'><title>CIM qualitative demos</title>",
        "<style>body{background:#111;color:#eee;font-family:sans-serif}img{max-width:100%;margin:8px 0}</style></head><body>",
        "<h1>CIM qualitative demos</h1>",
    ]
    for it in items:
        parts.append(f"<h2>{html.escape(it['name'])}</h2>")
        parts.append(f"<img src='{html.escape(it['panel'])}'>")
        if it.get("gif"):
            parts.append(f"<br><img src='{html.escape(it['gif'])}'>")
    parts.append("</body></html>")
    with open(os.path.join(args.out, "gallery.html"), "w") as f:
        f.write("\n".join(parts))
    print("wrote", os.path.join(args.out, "gallery.html"))


if __name__ == "__main__":
    main()
