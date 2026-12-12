"""Load Agent C competitor cache into Agent A's CIM predictor.

IMPORTANT call order (verified on 2smf7uq9 with sam2_rcms_dev):
  state = predictor.init_state(...)
  apply_to_state(predictor, state, cache_root, video_id)   # BEFORE add_new_mask
  predictor.add_new_mask(...)  # per object

If set_cim_competitor_masks runs after add_new_mask, the first-frame encoding has
already happened; competitors are silently ignored (_cim already initialized).

Expected cache layout (produced by amg_cache.py):
  <cache_root>/competitors/<video_id>.json
  <cache_root>/masks/<video_id>/<obj>_comp<k>_<source>.png
"""

import json
import os

import numpy as np
from PIL import Image


def load_competitors(cache_root, video_id, obj_id=None):
    """Return {obj_id(int): [bool mask ndarray, ...]} (video resolution)."""
    entry = json.load(
        open(os.path.join(cache_root, "competitors", f"{video_id}.json"))
    )
    out = {}
    for oid, tgt in entry["targets"].items():
        if obj_id is not None and int(oid) != int(obj_id):
            continue
        masks = []
        for c in tgt["competitors"]:
            m = np.array(Image.open(os.path.join(cache_root, c["mask_png"])))
            if m.ndim == 3:
                m = m[..., 0]
            masks.append(m > 127)
        out[int(oid)] = masks
    return out


def apply_to_state(predictor, inference_state, cache_root, video_id, obj_id=None):
    comps = load_competitors(cache_root, video_id, obj_id)
    for oid, masks in comps.items():
        predictor.set_cim_competitor_masks(inference_state, oid, masks)
    return {k: len(v) for k, v in comps.items()}
