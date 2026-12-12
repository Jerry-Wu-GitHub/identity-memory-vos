#!/usr/bin/env python3
"""Submit a zip to Codabench using the platform's current 3-step upload API.

The bundled codabench-mcp v0.1.1 still posts to the legacy /api/data/
endpoint, which this Codabench returns 404 for. This script follows the
OpenAPI schema exposed at https://www.codabench.org/api/api/schema/ :

  1. POST /api/datasets/               {type, file_size, request_sassy_file_name}
  2. PUT  <sassy_url>                  raw bytes (presigned S3 URL, no auth)
  3. PUT  /api/datasets/completed/{key}/
  4. POST /api/submissions/            {data: key, phase: phase_id, description}

Token: --token or $CODABENCH_API_TOKEN (never write it into the repo).

Usage:
  CODABENCH_API_TOKEN=... python codabench_submit.py \
      --phase 16401 --bundle /path/submission.zip --description "valid_o0_rcms_l"
"""

import argparse
import json
import os
import sys
import time

import httpx

BASE = "https://www.codabench.org"
TIMEOUT = httpx.Timeout(1800.0, connect=30.0, write=1800.0, read=1800.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--description", default=None)
    ap.add_argument("--token", default=os.environ.get("CODABENCH_API_TOKEN", ""))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--records", default="/mnt/workspace/cv_group/cim/submissions/records")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.token:
        sys.exit("missing CODABENCH_API_TOKEN")
    if not os.path.isfile(args.bundle):
        sys.exit(f"bundle not found: {args.bundle}")
    size = os.path.getsize(args.bundle)
    name = os.path.basename(args.bundle)
    print(f"bundle={name} size={size} phase={args.phase}")
    if args.dry_run:
        print("dry run, stop before upload")
        return

    headers = {"Authorization": f"Token {args.token}"}
    with httpx.Client(base_url=args.base, timeout=TIMEOUT) as c:
        t0 = time.time()
        r = c.post(
            "/api/datasets/",
            headers=headers,
            json={"type": "submission", "file_size": size, "request_sassy_file_name": name},
        )
        r.raise_for_status()
        rec = r.json()
        key = rec["key"]
        sassy = rec["sassy_url"]
        print(f"[1/4] dataset key={key} ({time.time()-t0:.1f}s)")

        t0 = time.time()
        with open(args.bundle, "rb") as f:
            up = httpx.put(sassy, content=f.read(), headers={"Content-Type": "application/zip"}, timeout=TIMEOUT)
        up.raise_for_status()
        print(f"[2/4] uploaded to sassy url ({time.time()-t0:.1f}s)")

        t0 = time.time()
        r = c.put(f"/api/datasets/completed/{key}/", headers=headers)
        r.raise_for_status()
        print(f"[3/4] marked completed ({time.time()-t0:.1f}s)")

        body = {"data": key, "phase": args.phase}
        if args.description:
            body["description"] = args.description
        t0 = time.time()
        r = c.post("/api/submissions/", headers=headers, json=body)
        r.raise_for_status()
        sub = r.json()
        print(f"[4/4] submission created ({time.time()-t0:.1f}s)")
        print(json.dumps(sub, ensure_ascii=False, indent=2)[:2000])

        os.makedirs(args.records, exist_ok=True)
        out = os.path.join(args.records, f"submit_{sub.get('id', 'unknown')}.json")
        with open(out, "w") as f:
            json.dump(
                {"bundle": name, "size": size, "dataset_key": key, "response": sub},
                f,
                indent=2,
            )
        print("saved", out)


if __name__ == "__main__":
    main()
