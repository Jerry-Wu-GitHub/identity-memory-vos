import json
import os
import sys

import numpy as np

cache = sys.argv[1]
videos_json = sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else ""
vids = json.load(open(videos_json))
tot = corr = groups = anyg = 0
per_video = {}
for vid in vids:
    p = os.path.join(cache, vid + ".npz")
    if not os.path.exists(p):
        continue
    d = np.load(p, allow_pickle=True)
    st = d["stype"]
    g = {}
    n_c = 0
    c_c = 0
    for i in range(len(st)):
        if int(st[i]) != 5:
            continue
        key = (int(d["obj"][i]), int(d["frame"][i]))
        g.setdefault(key, []).append(float(d["iou"][i]))
        n_c += 1
        tot += 1
        if float(d["iou"][i]) >= 0.5:
            corr += 1
            c_c += 1
    groups += len(g)
    anyg += sum(1 for v in g.values() if max(v) >= 0.5)
    per_video[vid] = {
        "candidates": n_c,
        "correct": c_c,
        "groups": len(g),
        "any_correct": sum(1 for v in g.values() if max(v) >= 0.5),
    }
res = {
    "total_candidates": tot,
    "correct": corr,
    "base_rate": corr / max(tot, 1),
    "trigger_groups": groups,
    "any_correct": anyg,
    "any_rate": anyg / max(groups, 1),
    "per_video": per_video,
}
print(json.dumps(res, indent=1))
if out:
    json.dump(res, open(out, "w"), indent=1)
