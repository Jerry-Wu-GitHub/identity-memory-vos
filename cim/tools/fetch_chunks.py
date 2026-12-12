#!/usr/bin/env python3
"""Parallel downloader for file-transfer-api chunks (curl-based, HTTP/2).

Each URL is downloaded as its own file into --out-dir. Uses multiple range
connections per file and a thread pool across files; resumable via .pieceN files.

Usage:
  python fetch_chunks.py --urls urls.txt --out-dir /tmp/mose_work/chunks --workers 3 --conn-per-file 6
  python fetch_chunks.py --links URL1 URL2 ... --out-dir ...
urls.txt: one URL per line; optional "<url> <filename>" to override name.
"""

import argparse
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def curl(args, timeout=1800):
    return subprocess.run(
        ["curl", "-sL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "--max-time", str(timeout)] + args,
        capture_output=True,
        text=True,
    )


def get_size(url):
    r = curl(["-r", "0-0", "-o", "/dev/null", "-D", "-", url], timeout=60)
    for line in r.stdout.splitlines():
        if line.lower().startswith("content-range:"):
            return int(line.split("/")[-1])
    raise RuntimeError(f"cannot determine size: {url}\n{r.stdout[:300]}")


def download_range(url, start, end, dest):
    cmd = [
        "-r", f"{start}-{end}",
        "-o", dest,
        "-w", "%{http_code}",
        url,
    ]
    r = curl(cmd)
    expected = end - start + 1
    got = os.path.getsize(dest) if os.path.exists(dest) else 0
    if r.stdout.strip() not in ("200", "206") or got != expected:
        raise RuntimeError(
            f"range {start}-{end}: http={r.stdout.strip()} got={got} want={expected}"
        )


def download_file(url, dest, conns, retries=10):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        try:
            if os.path.getsize(dest) == get_size(url):
                return dest, os.path.getsize(dest)
        except Exception:
            pass
    for attempt in range(1, retries + 1):
        try:
            size = get_size(url)
            ranges = []
            step = (size + conns - 1) // conns
            for i in range(conns):
                s = i * step
                e = min(size - 1, (i + 1) * step - 1)
                if s <= e:
                    ranges.append((i, s, e))
            pieces = [f"{dest}.piece{i}" for i, _, _ in ranges]
            todo = []
            for (i, s, e), piece in zip(ranges, pieces):
                want = e - s + 1
                if os.path.exists(piece) and os.path.getsize(piece) == want:
                    continue
                todo.append((url, s, e, piece))
            with ThreadPoolExecutor(max_workers=max(1, conns)) as pool:
                list(pool.map(lambda a: download_range(*a), todo))
            tmp = dest + ".tmp"
            with open(tmp, "wb") as out:
                for piece in pieces:
                    with open(piece, "rb") as f:
                        while True:
                            buf = f.read(1024 * 1024)
                            if not buf:
                                break
                            out.write(buf)
            os.replace(tmp, dest)
            for piece in pieces:
                os.remove(piece)
            return dest, size
        except Exception as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries} {os.path.basename(dest)}: {e}", flush=True)
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError("unreachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default=None, help="file with one URL per line")
    ap.add_argument("--links", nargs="*", default=[], help="URLs inline")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--conn-per-file", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    entries = []
    if args.urls:
        with open(args.urls) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                url = parts[0]
                name = parts[1] if len(parts) > 1 else url.rstrip("/").split("/")[-1]
                entries.append((url, name))
    for url in args.links:
        entries.append((url, url.rstrip("/").split("/")[-1]))
    if not entries:
        raise SystemExit("no urls")
    print(f"downloading {len(entries)} files -> {args.out_dir}", flush=True)

    lock = threading.Lock()
    done = [0]
    total_bytes = [0]
    t_start = time.time()

    def task(entry):
        url, name = entry
        dest = os.path.join(args.out_dir, name)
        path, size = download_file(url, dest, args.conn_per_file)
        with lock:
            done[0] += 1
            total_bytes[0] += size
            elapsed = max(time.time() - t_start, 1e-9)
            print(
                f"[{done[0]}/{len(entries)}] {name} {size/1e6:.1f}MB "
                f"(total {total_bytes[0]/1e9:.2f}GB, avg {total_bytes[0]/1e6/elapsed:.2f}MB/s)",
                flush=True,
            )
        return dest

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(task, entries))
    print(
        f"DONE {done[0]} files, {total_bytes[0]/1e9:.2f}GB, {time.time()-t_start:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
