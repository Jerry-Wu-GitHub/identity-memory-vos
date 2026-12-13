#!/usr/bin/env python3
"""Oracle re-init diagnostic: inject GT masks at every GT reappear event.

This is an upper-bound experiment on train data (GT available). It is NOT a
deployable method; it measures how much a perfect re-acquisition at reappearance
could improve J&F.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import sys

import numpy as np
import torch
from PIL import Image

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

from sam2.build_sam import build_sam2_video_predictor


def frame_name(i):
    return f"{i:05d}.png"


def load_frames(vdir):
    fs = [p for p in os.listdir(vdir) if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")]
    fs.sort(key=lambda p: int(os.path.splitext(p)[0]))
    return fs


def get_events(adir, L, ids, min_absent=1):
    """Return {frame_idx: [(oid, mask_bool)]} for reappear events on eval frames."""
    gt = {}
    def g(i):
        p = os.path.join(adir, frame_name(i))
        if p not in gt:
            if len(gt) > 96:
                gt.clear()
            gt[p] = np.array(Image.open(p).convert("P"))
        return gt[p]

    vis = {oid: [] for oid in ids}
    for i in range(1, max(L - 1, 1)):
        a = g(i)
        for oid in ids:
            vis[oid].append(bool(np.any(a == oid)))
    events = {}
    for oid in ids:
        v = np.asarray(vis[oid], dtype=bool)
        i = 0
        while i < v.size:
            if not v[i]:
                j = i
                while j + 1 < v.size and not v[j + 1]:
                    j += 1
                if i > 0 and j + 1 < v.size and v[i - 1] and v[j + 1]:
                    if (j - i + 1) < min_absent:
                        i = j + 1
                        continue
                    rf = j + 2  # absolute frame
                    m = (g(rf) == oid)
                    if m.any():
                        events.setdefault(rf, []).append((oid, m))
                i = j + 1
            else:
                i += 1
    return events


def run_video(predictor, video, args):
    vdir = os.path.join(args.video_dir, video)
    adir = os.path.join(args.ann_dir, video)
    odir = os.path.join(args.out_dir, video)
    os.makedirs(odir, exist_ok=True)
    frames = load_frames(vdir)
    L = len(frames)
    mask0 = np.array(Image.open(os.path.join(adir, frame_name(0))).convert("P"))
    ids = [int(x) for x in np.unique(mask0) if int(x) > 0]
    state = predictor.init_state(video_path=vdir, async_loading_frames=False)
    h, w = state["video_height"], state["video_width"]
    for oid in ids:
        predictor.add_new_mask(state, frame_idx=0, obj_id=oid, mask=(mask0 == oid))
    events = get_events(adir, L, ids, args.min_absent)
    event_frames = sorted(events)
    if args.limit_events:
        event_frames = event_frames[: args.limit_events]

    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if args.dtype == "fp16" else torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    nframes = 0

    def save_frame(idx, scores):
        nonlocal nframes
        if scores.shape[0] > 1:
            scores = predictor._apply_non_overlapping_constraints(scores)
        m = np.zeros((h, w), dtype=np.uint8)
        for j in range(min(len(ids), scores.shape[0])):
            m[(scores[j, 0] > 0).cpu().numpy()] = ids[j]
        Image.fromarray(m).save(os.path.join(odir, frame_name(idx)))
        nframes += 1

    def consume(start, maxn):
        if maxn < 0:
            return
        for idx, obj_ids, logits in predictor.propagate_in_video(
            state, start_frame_idx=start, max_frame_num_to_track=maxn
        ):
            save_frame(idx, logits.float())

    cur = 0
    with torch.inference_mode(), ctx:
        for ef in event_frames:
            if ef <= cur:
                continue
            # propagate cur .. ef-1
            consume(cur, ef - 1 - cur)
            # inject GT masks at ef and clear only this object's stale memory
            rr = max(
                int(getattr(predictor, "num_maskmem", 7))
                * int(getattr(predictor, "memory_temporal_stride_for_eval", 1)),
                2,
            )
            for oid, m in events[ef]:
                predictor.add_new_mask(state, frame_idx=ef, obj_id=oid, mask=m)
                oi = predictor._obj_id_to_idx(state, oid)
                od = state["output_dict_per_obj"][oi]
                nc = od.get("non_cond_frame_outputs")
                if nc:
                    for t in range(ef - rr, ef + rr + 1):
                        nc.pop(t, None)
            cur = ef
        if cur <= L - 1:
            consume(cur, L - 1 - cur)

    print(f"[oracle] {video} L={L} ids={len(ids)} events={sum(len(v) for v in events.values())} frames={nframes}", flush=True)
    return len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--ann_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--limit_events", type=int, default=0)
    ap.add_argument("--min_absent", type=int, default=1)
    ap.add_argument("--promote", type=float, default=4)
    ap.add_argument("--lq", type=float, default=0.6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    videos = json.load(open(args.videos))
    if args.limit:
        videos = videos[: args.limit]
    predictor = build_sam2_video_predictor(
        config_file=args.cfg,
        ckpt_path=args.ckpt,
        apply_postprocessing=False,
        vos_optimized=False,
        hydra_overrides_extra=["++model.non_overlap_masks=true"],
        num_prev_frames_to_promote=args.promote,
        low_quality_threshold=args.lq,
        clear_non_cond_mem_around_input=True,
    )
    import time
    t0 = time.time()
    for i, v in enumerate(videos):
        try:
            t = time.time()
            run_video(predictor, v, args)
            print(f"[{i+1}/{len(videos)}] {v} {time.time()-t:.1f}s", flush=True)
        except Exception as e:
            print(f"[{i+1}/{len(videos)}] {v} FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
