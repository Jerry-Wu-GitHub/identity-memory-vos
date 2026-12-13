import json
import os
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "/tmp/v4/eval_base_s2dev/video_metrics.jsonl"
ORACLE = sys.argv[2] if len(sys.argv) > 2 else "/tmp/v4/eval_oracle_s2dev/video_metrics.jsonl"
OUT = sys.argv[3] if len(sys.argv) > 3 else "/mnt/workspace/cv_group/cim/results/v4/diag/oracle_s2dev_analysis.json"
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def load(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        objs = r.get("objects") or []
        if not objs:
            continue
        def m(key):
            vals = [o[key] for o in objs if o.get(key) is not None]
            return sum(vals) / len(vals) if vals else None
        d[r["vid"]] = {
            "J&F": m("J&F_new"),
            "J": m("J"),
            "F": m("F_new"),
            "reappear": m("reappear_J&F_new"),
            "disappear": m("disappear_J&F_new"),
            "length": r.get("length"),
            "num_objects": r.get("num_objects"),
        }
    return d


b = load(BASE)
o = load(ORACLE)
vids = sorted(set(b) & set(o))


def mean(key, d):
    vals = [d[v][key] for v in vids if d[v].get(key) is not None]
    return sum(vals) / len(vals) if vals else None


rows = []
for v in vids:
    rows.append({
        "vid": v,
        "base": b[v]["J&F"],
        "oracle": o[v]["J&F"],
        "delta": o[v]["J&F"] - b[v]["J&F"],
        "base_re": b[v]["reappear"],
        "oracle_re": o[v]["reappear"],
        "delta_re": (o[v]["reappear"] - b[v]["reappear"]) if (b[v]["reappear"] is not None and o[v]["reappear"] is not None) else None,
        "length": b[v]["length"],
        "num_objects": b[v]["num_objects"],
    })

# buckets
def bucket(x):
    if x < 0.10:
        return "0-10"
    if x < 0.30:
        return "10-30"
    if x < 0.50:
        return "30-50"
    if x < 0.70:
        return "50-70"
    return "70-101"

buckets = {}
for r in rows:
    k = bucket(r["base"])
    buckets.setdefault(k, []).append(r)

bucket_stats = {}
for k, rs in buckets.items():
    bucket_stats[k] = {
        "n": len(rs),
        "base_mean": sum(r["base"] for r in rs) / len(rs),
        "oracle_mean": sum(r["oracle"] for r in rs) / len(rs),
        "delta_mean": sum(r["delta"] for r in rs) / len(rs),
        "wins": sum(1 for r in rs if r["delta"] > 0.5),
        "losses": sum(1 for r in rs if r["delta"] < -0.5),
    }

deltas = [r["delta"] for r in rows]
wins = sum(1 for d in deltas if d > 0.005)
losses = sum(1 for d in deltas if d < -0.005)
neutral = len(deltas) - wins - losses
res = {
    "n": len(rows),
    "base_JF": mean("J&F", b),
    "oracle_JF": mean("J&F", o),
    "delta_JF": mean("J&F", o) - mean("J&F", b),
    "base_reappear": mean("reappear", b),
    "oracle_reappear": mean("reappear", o),
    "delta_reappear": mean("reappear", o) - mean("reappear", b),
    "base_disappear": mean("disappear", b),
    "oracle_disappear": mean("disappear", o),
    "wins_gt_0.5": wins,
    "losses_lt_-0.5": losses,
    "neutral": neutral,
    "bucket_stats": bucket_stats,
    "top_gains": sorted(rows, key=lambda r: -r["delta"])[:15],
    "top_losses": sorted(rows, key=lambda r: r["delta"])[:15],
    "rows": rows,
}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: res[k] for k in ["n", "base_JF", "oracle_JF", "delta_JF",
                                      "base_reappear", "oracle_reappear", "delta_reappear",
                                      "wins_gt_0.5", "losses_lt_-0.5", "neutral"]}, indent=1))
print("buckets:")
for k, v in bucket_stats.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
print("top gains:")
for r in res["top_gains"]:
    print(r["vid"], round(r["base"], 2), "->", round(r["oracle"], 2), "d", round(r["delta"], 2))
print("top losses:")
for r in res["top_losses"]:
    print(r["vid"], round(r["base"], 2), "->", round(r["oracle"], 2), "d", round(r["delta"], 2))
