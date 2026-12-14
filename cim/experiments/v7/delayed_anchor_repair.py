#!/usr/bin/env python3
"""E2/E3: delayed-anchor repair diagnostic.

For each GT reappearance event:
  1) choose a delayed anchor frame t_a in [reappear, reappear + W] (oracle frame
     selection: max baseline IoU with GT among frames with GT area >= min_area;
     fallback max GT area);
  2) inject the anchor mask at t_a (E2: GT mask; E3: baseline mask at t_a);
  3) run SAM2 backward from t_a to reappear on reversed frames;
  4) merge the reversed masks into the baseline predictions only on
     [reappear, t_a].

This is an upper-bound / diagnostic script on train-split data (GT is used for
frame selection and E2 anchor). It is NOT a deployable method.
"""
import argparse
import json
import os
import shutil
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import Image

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

from sam2.build_sam import build_sam2_video_predictor


def list_frames(vdir):
    fs = [p for p in os.listdir(vdir) if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")]
    fs.sort(key=lambda p: int(os.path.splitext(p)[0]))
    return fs


def load_mask(path):
    return np.asarray(Image.open(path))


def pred_mask(p, oid):
    p = np.asarray(p)
    if p.max() > 1:
        return p == oid
    return p > 0


def iou(a, b):
    inter = np.logical_and(a, b).sum(dtype=np.int64)
    union = np.logical_or(a, b).sum(dtype=np.int64)
    return float(inter / union) if union > 0 else 0.0


def make_rev_dir(rev_root, frame_paths, rev_names):
    if os.path.isdir(rev_root):
        shutil.rmtree(rev_root)
    os.makedirs(rev_root, exist_ok=True)
    for name, src in zip(rev_names, frame_paths):
        os.symlink(src, os.path.join(rev_root, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json")
    ap.add_argument("--ann", default="/tmp/formal377/train/Annotations")
    ap.add_argument("--frames", default="/tmp/formal377/train/JPEGImages")
    ap.add_argument("--pred-base", default="/tmp/v4/a3_s2dev")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--videos", default="")
    ap.add_argument("--anchor-source", choices=["gt", "pred", "proposal"], required=True)
    ap.add_argument("--proposal-dir", default="/mnt/workspace/cv_group/cim/results/v7/proposals/anchors_first")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--min-area", type=float, default=0.002)
    ap.add_argument("--min-anchor-iou", type=float, default=0.5)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--ckpt", default="/mnt/workspace/models/sam2/sam2.1_hiera_large.pt")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--rev-root", default="/tmp/v7/rev_tmp")
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    events = json.load(open(args.events))
    events = events["events"] if isinstance(events, dict) else events
    if args.videos:
        keep = set(x.strip() for x in args.videos.split(",") if x.strip())
        events = [e for e in events if e["vid"] in keep]
    if args.max_events > 0:
        events = events[: args.max_events]

    os.makedirs(args.out_dir, exist_ok=True)
    predictor = build_sam2_video_predictor(
        config_file=args.cfg,
        ckpt_path=args.ckpt,
        apply_postprocessing=False,
        vos_optimized=False,
        hydra_overrides_extra=["++model.non_overlap_masks=true"],
    )
    log_f = open(args.log, "w") if args.log else None
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if args.dtype == "fp16" else torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    done_videos = set()
    stats = {"events": 0, "repaired": 0, "skipped": 0}

    for ei, e in enumerate(events):
        vid, oid, rf = e["vid"], int(e["oid"]), int(e["reappear_frame"])
        vdir = os.path.join(args.frames, vid)
        adir = os.path.join(args.ann, vid)
        bdir = os.path.join(args.pred_base, vid)
        odir = os.path.join(args.out_dir, vid)
        if not (os.path.isdir(vdir) and os.path.isdir(adir) and os.path.isdir(bdir)):
            continue
        frames = list_frames(vdir)
        L = len(frames)
        stems = [os.path.splitext(f)[0] for f in frames]
        # initialize output dir with symlinks to baseline predictions
        if vid not in done_videos:
            os.makedirs(odir, exist_ok=True)
            for st in stems:
                src = os.path.join(bdir, st + ".png")
                dst = os.path.join(odir, st + ".png")
                if not os.path.lexists(dst):
                    os.symlink(src, dst)
            done_videos.add(vid)
        if rf >= L or oid <= 0:
            continue
        win_end = min(L - 1, rf + args.window)
        cand = []
        for t in range(rf, win_end + 1):
            ap_ = os.path.join(adir, f"{t:05d}.png")
            bp = os.path.join(bdir, f"{t:05d}.png")
            if not (os.path.exists(ap_) and os.path.exists(bp)):
                continue
            g = load_mask(ap_) == oid
            area = float(g.mean())
            if area <= 0:
                continue
            pm = pred_mask(load_mask(bp), oid)
            biou = iou(g, pm)
            cand.append((t, area, biou))
        if not cand:
            stats["skipped"] += 1
            rec = {"vid": vid, "oid": oid, "rf": rf, "status": "skipped", "reason": "no_gt_in_window"}
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
            continue
        good = [c for c in cand if c[1] >= args.min_area]
        pool = good if good else cand
        # max baseline IoU, then max area
        ta, anchor_area, anchor_iou = max(pool, key=lambda x: (x[2], x[1]))
        if args.anchor_source == "pred" and anchor_iou < args.min_anchor_iou:
            stats["skipped"] += 1
            rec = {"vid": vid, "oid": oid, "rf": rf, "ta": ta, "anchor_iou": round(anchor_iou, 4),
                   "status": "skipped", "reason": "anchor_pred_iou_lt_threshold"}
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
            continue
        g_ta = load_mask(os.path.join(adir, f"{ta:05d}.png")) == oid
        p_ta = pred_mask(load_mask(os.path.join(bdir, f"{ta:05d}.png")), oid)
        anchor_kind = args.anchor_source
        if args.anchor_source == "gt":
            anchor_mask = g_ta
        elif args.anchor_source == "pred":
            anchor_mask = p_ta
        else:
            prop_path = os.path.join(args.proposal_dir, f"{vid}_{oid}_{rf}_{ta}.png")
            if os.path.exists(prop_path):
                pm = load_mask(prop_path)
                if pm.ndim == 3:
                    pm = pm[:, :, 0]
                anchor_mask = pm > 0
                anchor_kind = "proposal"
            else:
                anchor_mask = p_ta
                anchor_kind = "pred_fallback"
        if not anchor_mask.any():
            stats["skipped"] += 1
            rec = {"vid": vid, "oid": oid, "rf": rf, "ta": ta, "status": "skipped",
                   "reason": "empty_anchor"}
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
            continue
        # reversed segment: ta, ta-1, ..., rf
        rev_indices = list(range(ta, rf - 1, -1))
        rev_names = []
        rev_paths = []
        for j, t in enumerate(rev_indices):
            ext = os.path.splitext(frames[t])[1]
            rev_names.append(f"{j:05d}{ext}")
            rev_paths.append(os.path.join(vdir, frames[t]))
        make_rev_dir(args.rev_root, rev_paths, rev_names)
        repaired = {}
        try:
            with torch.inference_mode(), ctx:
                state = predictor.init_state(video_path=args.rev_root, async_loading_frames=False)
                predictor.add_new_mask(state, frame_idx=0, obj_id=oid, mask=anchor_mask)
                for ridx, obj_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=0, max_frame_num_to_track=len(rev_indices) - 1
                ):
                    if ridx < 0 or ridx >= len(rev_indices):
                        continue
                    t = rev_indices[ridx]
                    if t < rf or t > ta:
                        continue
                    scores = logits.float()
                    if scores.shape[0] > 1:
                        scores = predictor._apply_non_overlapping_constraints(scores)
                    # single object in this pass: use the first mask
                    mask = (scores[0, 0] > 0).cpu().numpy()
                    repaired[t] = mask
                predictor.reset_state(state)
        except Exception as ex:
            print(f"[warn] {vid} oid={oid} rf={rf} ta={ta}: {type(ex).__name__}: {ex}", flush=True)
        # ensure ta uses anchor mask
        repaired[ta] = anchor_mask
        # merge into output
        n_written = 0
        for t in range(rf, ta + 1):
            if t not in repaired:
                continue
            dst = os.path.join(odir, f"{t:05d}.png")
            m = repaired[t]
            base = load_mask(os.path.join(bdir, f"{t:05d}.png"))
            if base.ndim == 3:
                base = base[:, :, 0]
            if m.shape != base.shape:
                print(f"[warn] shape mismatch {vid} oid={oid} t={t} mask={m.shape} base={base.shape}", flush=True)
                if not os.path.exists(dst):
                    if os.path.islink(dst):
                        os.unlink(dst)
                    Image.fromarray(base.astype(np.uint8), mode="L").save(dst)
                continue
            if os.path.exists(dst) and not os.path.islink(dst):
                cur = load_mask(dst).copy()
                if cur.ndim == 3:
                    cur = cur[:, :, 0]
            else:
                cur = base.copy()
            cur[cur == oid] = 0
            setm = m & (cur == 0)
            cur[setm] = oid
            if os.path.islink(dst):
                os.unlink(dst)
            Image.fromarray(cur.astype(np.uint8), mode="L").save(dst)
            n_written += 1
        stats["events"] += 1
        stats["repaired"] += 1
        rec = {
            "vid": vid, "oid": oid, "rf": rf, "ta": ta,
            "anchor_source": args.anchor_source,
            "anchor_kind": anchor_kind,
            "anchor_area": round(float(anchor_mask.mean()), 8),
            "anchor_iou_baseline": round(float(anchor_iou), 4),
            "status": "repaired", "n_written": n_written,
            "rev_len": len(rev_indices),
        }
        if log_f:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
        if (ei + 1) % 5 == 0:
            print(f"[{ei+1}/{len(events)}] {vid} oid={oid} rf={rf} ta={ta} wrote={n_written}", flush=True)
    if log_f:
        log_f.close()
    print(json.dumps(stats), flush=True)
    print("wrote", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
