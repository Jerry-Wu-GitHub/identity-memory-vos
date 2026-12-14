import json, sys, collections

def load(paths):
    ev = []
    for p in paths:
        for line in open(p, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                ev.append(json.loads(line))
            except Exception:
                pass
    return ev

def bucket_abs(a):
    if a <= 1: return "1"
    if a <= 4: return "2-4"
    if a <= 9: return "5-9"
    if a <= 29: return "10-29"
    return ">=30"

def bucket_area(a):
    if a < 0.005: return "<0.5%"
    if a < 0.02: return "0.5-2%"
    return ">=2%"

def main():
    ev = load(sys.argv[1:])
    n = len(ev)
    ok = [e for e in ev if any(c.get("iou_gt", 0) >= 0.5 for c in e.get("cands", []))]
    default = [e for e in ev if e.get("baseline_iou", 0) < 0.1]
    default_ok = [e for e in default if any(c.get("iou_gt", 0) >= 0.5 for c in e.get("cands", []))]
    print("events", n, "videos", len(set(e["vid"] for e in ev)), "any_correct", len(ok), len(ok) / max(n, 1))
    print("default_failure", len(default), "any_correct", len(default_ok), len(default_ok) / max(len(default), 1))
    for name, fn, key in [("absence", bucket_abs, "absence"), ("area", bucket_area, "area")]:
        print("--", name)
        d = collections.defaultdict(lambda: [0, 0, 0])
        for e in ev:
            b = fn(float(e.get(key, 0)))
            d[b][0] += 1
            if any(c.get("iou_gt", 0) >= 0.5 for c in e.get("cands", [])):
                d[b][1] += 1
            d[b][2] += len(e.get("cands", []))
        for b in sorted(d):
            c, k, nt = d[b]
            print(b, c, "any", k, k / max(c, 1), "avg_cands", nt / max(c, 1))
    cands = [len(e.get("cands", [])) for e in ev]
    print("avg_cands", sum(cands) / max(len(cands), 1), "min", min(cands), "max", max(cands))

if __name__ == "__main__":
    main()
