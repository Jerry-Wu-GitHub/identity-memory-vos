import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor


def load_gt(adir, idx):
    p = os.path.join(adir, f"{idx:05d}.png")
    if not os.path.exists(p):
        return None
    return np.array(Image.open(p).convert("P"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc")
    ap.add_argument("--videos-json", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--max-events-per-video", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ev = json.load(open(args.events_json))
    if args.videos_json:
        vs = set(json.load(open(args.videos_json)))
    else:
        vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    by = {}
    for e in ev["events"]:
        if e["vid"] in vs:
            by.setdefault(e["vid"], []).append(e)
    if not by:
        raise SystemExit("no events")

    os.makedirs(args.out_dir, exist_ok=True)
    predictor = build_sam2_video_predictor(
        args.cfg,
        args.ckpt,
        device=args.device,
        apply_postprocessing=False,
    )
    predictor.trace_probe = True
    predictor.trace_probe_stride = args.stride
    predictor.trace_probe_radius = args.radius

    for vid, evs in sorted(by.items()):
        if args.max_events_per_video > 0 and len(evs) > args.max_events_per_video:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(evs), size=args.max_events_per_video, replace=False)
            evs = [evs[i] for i in sorted(idx.tolist())]
        vdir = os.path.join(args.data_root, "JPEGImages", vid)
        adir = os.path.join(args.data_root, "Annotations", vid)
        predictor.trace_probe_meta = {}
        predictor.trace_probe_anchor = {}
        predictor.trace_probe_records = []
        predictor.collect_reset(vid, adir, stride=10**9)
        for e in evs:
            oid = int(e["oid"])
            t = int(e["reappear_frame"])
            ls = max(0, t - int(e["absent_len"]) - 1)
            gt_ls = load_gt(adir, ls)
            if gt_ls is None:
                continue
            m = gt_ls == oid
            if m.sum() == 0:
                continue
            ys, xs = np.where(m)
            predictor.trace_probe_meta[(oid, t)] = (
                ls,
                float(xs.mean()),
                float(ys.mean()),
                float(m.mean()),
            )
        state = predictor.init_state(video_path=vdir, async_loading_frames=False)
        mask0 = load_gt(adir, 0)
        for oid in [int(v) for v in np.unique(mask0) if int(v) > 0]:
            predictor.add_new_mask(state, 0, oid, mask0 == oid)
        n = 0
        for _ in predictor.propagate_in_video(state):
            n += 1
        recs = predictor.trace_probe_records
        print(vid, "frames", n, "records", len(recs), flush=True)
        if recs:
            frames = np.array([r["frame"] for r in recs], dtype=np.int64)
            objs = np.array([r["obj"] for r in recs], dtype=np.int64)
            points = np.array([r["point"] for r in recs], dtype=np.int64)
            areas = np.array([r["area"] for r in recs], dtype=np.float32)
            bboxes = np.array([r["bbox"] for r in recs], dtype=np.float32)
            cents = np.array([r["centroid"] for r in recs], dtype=np.float32)
            preds = np.array([r["pred_iou"] for r in recs], dtype=np.float32)
            obj_scores = np.array([r.get("obj_score", 0.0) for r in recs], dtype=np.float32)
            iou_heads = np.array([r.get("iou_head", 0.0) for r in recs], dtype=np.float32)
            ious = np.array([r["iou_gt"] for r in recs], dtype=np.float32)
            descs = np.stack([r["desc"] for r in recs]).astype(np.float16)
            anchors = {str(k): v.astype(np.float16).tolist() for k, v in predictor.trace_probe_anchor.items()}
            meta = {f"{k[0]}:{k[1]}": list(v) for k, v in predictor.trace_probe_meta.items()}
            np.savez_compressed(
                os.path.join(args.out_dir, vid + ".npz"),
                frames=frames, objs=objs, points=points, areas=areas,
                bboxes=bboxes, cents=cents, preds=preds,
                obj_scores=obj_scores, iou_heads=iou_heads, ious=ious,
                descs=descs, anchors=json.dumps(anchors), meta=json.dumps(meta),
            )
        predictor.trace_probe_records = []
        del state


if __name__ == "__main__":
    main()
