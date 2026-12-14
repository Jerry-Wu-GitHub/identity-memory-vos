import json
import sys

src = json.load(open(sys.argv[1]))
keep = set(json.load(open(sys.argv[2])))
events = [e for e in src["events"] if e["vid"] in keep]
out = {"total_videos": len(keep), "events": events}
json.dump(out, open(sys.argv[3], "w"))
print("events", len(events), "videos", len(keep))
