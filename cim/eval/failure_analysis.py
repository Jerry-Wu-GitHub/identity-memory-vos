#!/usr/bin/env python3
"""Failure analysis tables from a results/video_metrics.jsonl.

Outputs markdown-ready tables:
  - video J&F by length bucket and object-count bucket
  - object J&F by GT area quartile
  - reappear/disappear coverage and scores
  - Spearman correlations of video J&F with difficulty proxies
  - id_switch summary (if fields present)
  - best/worst videos

Usage:
  python failure_analysis.py --results results/dev_b0_zs_l \
    --out results/dev_b0_zs_l/failure_analysis
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load(path):
    vids, objs = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error") is not None or not d.get("objects"):
                continue
            o = d["objects"]
            vids.append(
                {
                    "vid": d["vid"],
                    "length": d["length"],
                    "num_objects": d["num_objects"],
                    "JF": float(np.mean([x["J&F_new"] for x in o])),
                    "J": float(np.mean([x["J"] for x in o])),
                    "F_new": float(np.mean([x["F_new"] for x in o])),
                    "empty_pred_rate": float(
                        sum(x["empty_pred_on_visible"] for x in o)
                        / max(sum(x["visible_frames"] for x in o), 1)
                    ),
                    "pred_on_invisible_rate": float(
                        sum(x["pred_on_invisible"] for x in o)
                        / max(
                            sum(x["n_eval_frames"] for x in o)
                            - sum(x["visible_frames"] for x in o),
                            1,
                        )
                    ),
                    "gt_area_frac_mean": float(
                        np.mean([x["gt_area_frac_mean"] for x in o])
                    ),
                    "id_switch_rate": float(
                        np.mean([x["id_switch_rate"] for x in o if "id_switch_rate" in x])
                    )
                    if any("id_switch_rate" in x for x in o)
                    else np.nan,
                }
            )
            for x in o:
                objs.append(
                    {
                        "vid": d["vid"],
                        "obj_id": x["obj_id"],
                        "JF": x["J&F_new"],
                        "J": x["J"],
                        "F_new": x["F_new"],
                        "gt_area_frac_mean": x["gt_area_frac_mean"],
                        "visible_frames": x["visible_frames"],
                        "reappear": x.get("reappear_J&F_new") is not None,
                        "disappear": x.get("disappear_J&F_new") is not None,
                        "disappear_JF": x.get("disappear_J&F_new"),
                        "reappear_JF": x.get("reappear_J&F_new"),
                        "id_switch_rate": x.get("id_switch_rate", np.nan),
                    }
                )
    return pd.DataFrame(vids), pd.DataFrame(objs)


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    vids, objs = load(os.path.join(args.results, "video_metrics.jsonl"))
    if vids.empty:
        raise SystemExit("no valid records")
    os.makedirs(args.out, exist_ok=True)
    lines = ["# 失败分析（failure analysis）", ""]
    lines.append(f"样本：{len(vids)} 视频 / {len(objs)} 目标")
    lines.append("")

    vids["length_bucket"] = pd.cut(
        vids["length"],
        [0, 30, 60, 100, 200, 10**9],
        labels=["≤30", "31-60", "61-100", "101-200", "201+"],
    )
    vids["obj_bucket"] = pd.cut(
        vids["num_objects"], [0, 1, 2, 4, 10**9], labels=["1", "2", "3-4", "5+"]
    )
    lines.append("## 视频 J&F 按长度")
    t = vids.groupby("length_bucket", observed=True).agg(
        n=("vid", "size"), JF=("JF", "mean")
    )
    lines.append("| 长度 | #视频 | J&F |")
    lines.append("|---|---|---|")
    for idx, r in t.iterrows():
        lines.append(f"| {idx} | {int(r['n'])} | {pct(r['JF'])} |")
    lines.append("")

    lines.append("## 视频 J&F 按目标数")
    t = vids.groupby("obj_bucket", observed=True).agg(
        n=("vid", "size"), JF=("JF", "mean"), idsw=("id_switch_rate", "mean")
    )
    lines.append("| 目标数 | #视频 | J&F | id_switch 率 |")
    lines.append("|---|---|---|---|")
    for idx, r in t.iterrows():
        lines.append(f"| {idx} | {int(r['n'])} | {pct(r['JF'])} | {pct(r['idsw'])} |")
    lines.append("")

    objs["area_q"] = pd.qcut(
        objs["gt_area_frac_mean"].replace(0, np.nan).fillna(1e-9),
        4,
        labels=["Q1 最小", "Q2", "Q3", "Q4 最大"],
        duplicates="drop",
    )
    lines.append("## 目标 J&F 按 GT 面积四分位")
    t = objs.groupby("area_q", observed=True).agg(
        n=("obj_id", "size"),
        area=("gt_area_frac_mean", "mean"),
        JF=("JF", "mean"),
    )
    lines.append("| 面积组 | #目标 | 平均面积占比 | J&F |")
    lines.append("|---|---|---|---|")
    for idx, r in t.iterrows():
        lines.append(
            f"| {idx} | {int(r['n'])} | {r['area']*100:.3f}% | {pct(r['JF'])} |"
        )
    lines.append("")

    lines.append("## 消失/重现覆盖")
    for flag, name in (("disappear", "消失"), ("reappear", "重现")):
        sub = objs[objs[flag]]
        score_col = f"{flag}_JF"
        lines.append(
            f"- {name}目标数：{len(sub)} / {len(objs)}；"
            f"{name}段 J&F 均值：{pct(sub[score_col].dropna().mean() if len(sub) else None)}"
        )
    lines.append("")

    lines.append("## 相关性（视频级 Spearman vs J&F）")
    lines.append("| 变量 | rho | p |")
    lines.append("|---|---|---|")
    for col in [
        "length",
        "num_objects",
        "gt_area_frac_mean",
        "empty_pred_rate",
        "pred_on_invisible_rate",
        "id_switch_rate",
    ]:
        sub = vids[[col, "JF"]].replace([np.inf, -np.inf], np.nan).dropna()
        if sub[col].nunique() < 2:
            continue
        rho, p = spearmanr(sub[col], sub["JF"])
        lines.append(f"| {col} | {rho:.3f} | {p:.2e} |")
    lines.append("")

    has_switch = vids["id_switch_rate"].notna().any()
    if has_switch and (vids["id_switch_rate"] > 0).any():
        lines.append("## ID-switch 摘要")
        lines.append(
            f"- 平均 id_switch 帧率：{pct(vids['id_switch_rate'].mean())}；"
            f"有切换的视频占比：{pct((vids['id_switch_rate'] > 0).mean())}"
        )
        lines.append("")
        top = vids.nlargest(10, "id_switch_rate")[["vid", "id_switch_rate", "JF", "length", "num_objects"]]
        lines.append("| vid | id_switch 率 | J&F | 长度 | 目标数 |")
        lines.append("|---|---|---|---|---|")
        for _, r in top.iterrows():
            lines.append(
                f"| {r['vid']} | {pct(r['id_switch_rate'])} | {pct(r['JF'])} | "
                f"{int(r['length'])} | {int(r['num_objects'])} |"
            )
        lines.append("")

    long_vids = vids[vids["length"] >= 10]
    n_short = len(vids) - len(long_vids)
    lines.append("## 最差/最好 10 个视频（排除 length<10 的 {} 个短视频）".format(n_short))
    for title, sub in (
        ("最差", long_vids.nsmallest(10, "JF")),
        ("最好", long_vids.nlargest(10, "JF")),
    ):
        lines.append(f"### {title}")
        lines.append("| vid | J&F | 长度 | 目标数 |")
        lines.append("|---|---|---|---|")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['vid']} | {pct(r['JF'])} | {int(r['length'])} | {int(r['num_objects'])} |"
            )
        lines.append("")

    md = "\n".join(lines)
    with open(os.path.join(args.out, "failure_analysis.md"), "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
