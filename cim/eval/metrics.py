"""Per-video MOSE metrics with CIM extensions (ID-switch rate, margins).

Core J / F_new definitions are bit-identical to the official MOSEv2
`tools/metricsv2.py` (area-mode F with bound_th=0.1, first/last frame excluded).
Extensions:
  - id_switch_rate: fraction of evaluated frames in which the prediction of
    target object o has higher IoU with another GT instance in the same video
    than with the target's own GT mask.
  - margin_mean (optional): mean CIM positive-minus-negative margin, read from
    a sidecar JSON when available.
"""

import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "official"))
import metricsv2 as mm  # noqa: E402

CHUNK = 15


def _load_p(path):
    return np.asarray(Image.open(path).convert("P"))


def _f_new_single(fg, gt, bound_th=0.1):
    cap = 0.008 * np.linalg.norm(fg.shape)
    if np.any(gt):
        area = np.sum(gt > 0)
        bp = np.ceil(bound_th * np.sqrt(area))
    else:
        bp = np.ceil(bound_th * np.linalg.norm(fg.shape))
    bp = min(cap, bp)
    return float(mm.f_measure_func(fg, gt, bound_pix=bp))


def _interval_stats(j_arr, f_arr, empty):
    disappear_frames = np.where(~empty[:-1] & empty[1:])[0] + 1
    if empty[0] == 1:
        disappear_frames = np.insert(disappear_frames, 0, 0)
    reappear_frames = np.where(empty[:-1] & ~empty[1:])[0] + 1
    disappear_j = disappear_f = None
    if len(disappear_frames) > 0:
        segs = []
        for i, st in enumerate(disappear_frames):
            en = reappear_frames[i] if i < len(reappear_frames) else len(empty)
            if st > 0:
                segs.append((j_arr[st:en].mean(), f_arr[st:en].mean()))
        if segs:
            disappear_j = float(np.mean([x[0] for x in segs]))
            disappear_f = float(np.mean([x[1] for x in segs]))
    reappear_j = reappear_f = None
    if len(reappear_frames) > 0:
        segs = []
        for i, st in enumerate(reappear_frames):
            en = (
                disappear_frames[i + 1]
                if i + 1 < len(disappear_frames)
                else len(empty)
            )
            segs.append((j_arr[st:en].mean(), f_arr[st:en].mean()))
        if segs:
            reappear_j = float(np.mean([x[0] for x in segs]))
            reappear_f = float(np.mean([x[1] for x in segs]))
    return disappear_frames, reappear_frames, disappear_j, disappear_f, reappear_j, reappear_f


def _load_margins(pred_root, vid, meta_len):
    """Optional sidecar: <pred_root>/<vid>/cim_margins.jsonl with rows
    {"frame": int, "obj_id": int, "margin": float}."""
    path = os.path.join(pred_root, vid, "cim_margins.jsonl")
    if not os.path.isfile(path):
        return None
    per_obj = {}
    try:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                per_obj.setdefault(int(d["obj_id"]), []).append(
                    (int(d["frame"]), float(d["margin"]))
                )
    except Exception:
        return None
    return per_obj


def evaluate_video(task):
    vid, meta, ann_root, pred_root, compute_id_switch = task
    try:
        objs = [int(x) for x in meta["objects"]]
        n = int(meta["length"])
        frame_stems = [os.path.splitext(f)[0] for f in meta["frames"]]
        idxs = list(range(1, n - 1))
        if len(idxs) == 0:
            return {"vid": vid, "error": "too short for evaluation", "objects": []}
        first_img = _load_p(os.path.join(ann_root, vid, frame_stems[0] + ".png"))
        h, w = first_img.shape
        first_ids = [int(x) for x in np.unique(first_img) if x > 0]
        margins = _load_margins(pred_root, vid, n)

        out_objs = []
        for oid in objs:
            j_list, f_list, empty_list = [], [], []
            gt_area_list, pred_area_list = [], []
            gt_area_other_list, other_ids_per_frame = [], []
            id_switch_frames = 0
            for s in range(0, len(idxs), CHUNK):
                frames = idxs[s : s + CHUNK]
                gt_anns = np.zeros((len(frames), h, w), dtype=np.uint8)
                pr_anns = np.zeros((len(frames), h, w), dtype=np.uint8)
                for k, fi in enumerate(frames):
                    stem = frame_stems[fi]
                    gt_anns[k] = _load_p(os.path.join(ann_root, vid, stem + ".png"))
                    pr_anns[k] = _load_p(os.path.join(pred_root, vid, stem + ".png"))
                gt_masks = (gt_anns == oid).astype(np.uint8)
                pr_masks = (pr_anns == oid).astype(np.uint8)
                j, empty = mm.db_eval_iou(gt_masks, pr_masks)
                fnew = np.array(
                    [_f_new_single(pr_masks[k], gt_masks[k]) for k in range(len(frames))]
                )
                j_list.extend(j.tolist())
                f_list.extend(fnew.tolist())
                empty_list.extend(empty.tolist())
                gt_area_list.extend(gt_masks.sum(axis=(1, 2)).tolist())
                pred_area_list.extend(pr_masks.sum(axis=(1, 2)).tolist())

                if compute_id_switch and len(objs) > 1:
                    other_ids = [int(x) for x in np.unique(gt_anns) if x != 0 and int(x) != oid]
                    for k in range(len(frames)):
                        po = pr_masks[k].astype(bool)
                        if not po.any():
                            continue
                        inter_self = np.logical_and(po, gt_masks[k].astype(bool)).sum()
                        union_self = np.logical_or(po, gt_masks[k].astype(bool)).sum()
                        iou_self = inter_self / union_self if union_self else 0.0
                        best_other = 0.0
                        for oid2 in other_ids:
                            g2 = gt_anns[k] == oid2
                            inter = np.logical_and(po, g2).sum()
                            if inter == 0:
                                continue
                            union = np.logical_or(po, g2).sum()
                            iou2 = inter / union if union else 0.0
                            if iou2 > best_other:
                                best_other = iou2
                        if best_other > iou_self:
                            id_switch_frames += 1
            j_arr = np.array(j_list)
            f_arr = np.array(f_list)
            empty = np.array(empty_list, dtype=bool)
            gt_area = np.array(gt_area_list, dtype=np.float64)
            pred_area = np.array(pred_area_list, dtype=np.float64)
            j = float(j_arr.mean())
            f = float(f_arr.mean())
            (
                disappear_frames,
                reappear_frames,
                disappear_j,
                disappear_f,
                reappear_j,
                reappear_f,
            ) = _interval_stats(j_arr, f_arr, empty)
            visible = ~empty
            margin_mean = None
            if margins is not None and oid in margins:
                frame_set = set(idxs)
                vals = [m for (fi, m) in margins[oid] if fi in frame_set]
                if vals:
                    margin_mean = float(np.mean(vals))
            out_objs.append(
                {
                    "obj_id": oid,
                    "J": j,
                    "F_new": f,
                    "J&F_new": (j + f) / 2,
                    "disappear_J&F_new": None
                    if disappear_j is None
                    else (disappear_j + disappear_f) / 2,
                    "reappear_J&F_new": None
                    if reappear_j is None
                    else (reappear_j + reappear_f) / 2,
                    "n_eval_frames": len(idxs),
                    "visible_frames": int(visible.sum()),
                    "empty_pred_on_visible": int(((visible) & (pred_area == 0)).sum()),
                    "pred_on_invisible": int(((~visible) & (pred_area > 0)).sum()),
                    "disappear_events": int(len(disappear_frames)),
                    "reappear_events": int(len(reappear_frames)),
                    "gt_area_frac_mean": float(gt_area.mean() / (h * w)),
                    "gt_area_frac_max": float(gt_area.max() / (h * w)),
                    "gt_area_frac_median": float(np.median(gt_area) / (h * w)),
                    "pred_area_frac_mean": float(pred_area.mean() / (h * w)),
                    "id_switch_frames": int(id_switch_frames),
                    "id_switch_rate": float(id_switch_frames / len(idxs)),
                    "margin_mean": margin_mean,
                }
            )
        return {
            "vid": vid,
            "width": int(w),
            "height": int(h),
            "length": n,
            "num_objects": len(objs),
            "first_frame_ids": first_ids,
            "objects_absent_first_frame": len(set(objs) - set(first_ids)),
            "objects": out_objs,
            "error": None,
        }
    except Exception as e:
        import traceback

        return {
            "vid": vid,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-3000:],
            "objects": [],
        }
