#!/usr/bin/env python3
"""Codabench 3-step submit with curl for the S3 PUT (httpx write-timeout workaround)."""

import argparse
import json
import os
import subprocess
import sys
import time

import httpx

BASE = "https://www.codabench.org"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--description", default=None)
    ap.add_argument("--token", default=os.environ.get("CODABENCH_API_TOKEN", ""))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--records", default="/mnt/workspace/cv_group/cim/submissions/records")
    args = ap.parse_args()
    if not args.token:
        sys.exit("missing CODABENCH_API_TOKEN")
    size = os.path.getsize(args.bundle)
    name = os.path.basename(args.bundle)
    print(f"bundle={name} size={size}", flush=True)
    headers = {"Authorization": f"Token {args.token}"}
    with httpx.Client(base_url=args.base, timeout=httpx.Timeout(120.0, connect=30.0)) as c:
        t0 = time.time()
        r = c.post("/api/datasets/", headers=headers,
                   json={"type": "submission", "file_size": size,
                         "request_sassy_file_name": name})
        r.raise_for_status()
        rec = r.json()
        key = rec["key"]
        sassy = rec["sassy_url"]
        print(f"[1/4] dataset key={key} ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        cmd = [
            "curl", "-sS", "--http1.1", "--max-time", "7200",
            "--retry", "5", "--retry-delay", "30",
            "-T", args.bundle, "-H", "Content-Type: application/zip", sassy,
        ]
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"curl PUT failed rc={rc}")
        print(f"[2/4] uploaded ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        r = c.put(f"/api/datasets/completed/{key}/", headers=headers)
        r.raise_for_status()
        print(f"[3/4] completed ({time.time()-t0:.1f}s)", flush=True)

        body = {"data": key, "phase": args.phase}
        if args.description:
            body["description"] = args.description
        t0 = time.time()
        r = c.post("/api/submissions/", headers=headers, json=body)
        r.raise_for_status()
        sub = r.json()
        print(f"[4/4] submission created ({time.time()-t0:.1f}s)", flush=True)
        print(json.dumps(sub, ensure_ascii=False, indent=2)[:2000], flush=True)
        os.makedirs(args.records, exist_ok=True)
        out = os.path.join(args.records, f"submit_{sub.get('id','unknown')}.json")
        json.dump({"bundle": name, "size": size, "dataset_key": key, "response": sub},
                  open(out, "w"), indent=2)
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
