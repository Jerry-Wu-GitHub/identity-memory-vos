import shutil
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if "trace_probe_meta" in src:
    print("ALREADY_PATCHED")
    raise SystemExit(0)
shutil.copy(path, path + ".orig_trace")

attrs = '''        # ---- trace probe (dense grid candidate generation) ----
        self.trace_probe = False
        self.trace_probe_meta = {}
        self.trace_probe_anchor = {}
        self.trace_probe_records = []
        self.trace_probe_stride = 24
        self.trace_probe_radius = 200
'''
needle = "        self._collect_feat_sizes = None\n"
if needle not in src:
    raise SystemExit("no collect_feat_sizes needle")
src = src.replace(needle, needle + attrs, 1)

hook = '''        if getattr(self, "trace_probe", False):
            try:
                self._trace_probe_step(
                    frame_idx,
                    output_dict,
                    sam_outputs,
                    current_vision_feats,
                    feat_sizes,
                    pix_feat,
                    high_res_features,
                )
            except Exception as exc:
                print(
                    f"[trace_probe] frame {frame_idx} obj {output_dict.get('_obj_id')} "
                    f"failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
'''
idx = src.find('        current_out["_verimem_skip_write"] = bool(')
if idx < 0:
    idx = src.find("        return current_out, sam_outputs, high_res_features, pix_feat")
if idx < 0:
    raise SystemExit("no hook insertion point")
src = src[:idx] + hook + src[idx:]

method = '''    def _trace_probe_step(
        self,
        frame_idx,
        output_dict,
        sam_outputs,
        vision_feats,
        feat_sizes,
        pix_feat,
        high_res_features,
    ):
        oid = int(output_dict.get("_obj_id", -1))
        if oid < 0:
            return
        fi = int(frame_idx)
        S = int(self.image_size)
        meta = self.trace_probe_meta.get((oid, fi))
        if fi != 0 and meta is None:
            return
        gt = self._collect_load_gt(fi)
        if gt is None:
            return
        tgt = torch.from_numpy((gt == oid).astype("uint8")).cuda()[None, None].float()
        tgt = F.interpolate(tgt, size=(S, S), mode="nearest")[0, 0] > 0.5
        if fi == 0:
            desc = self._collect_descriptors(
                vision_feats, feat_sizes, tgt[None, None].float()
            )
            self.trace_probe_anchor[oid] = desc[0].half().cpu().numpy()
            return
        _ls, cx, cy, _last_area = meta
        H, W = gt.shape
        sx, sy = S / float(W), S / float(H)
        cxs, cys = cx * sx, cy * sy
        radx = float(self.trace_probe_radius) * sx
        rady = float(self.trace_probe_radius) * sy
        stepx = max(1, int(round(float(self.trace_probe_stride) * sx)))
        stepy = max(1, int(round(float(self.trace_probe_stride) * sy)))
        x0 = max(0, int(cxs - radx))
        x1 = min(S, int(cxs + radx) + 1)
        y0 = max(0, int(cys - rady))
        y1 = min(S, int(cys + rady) + 1)
        obj_score_def = float(sam_outputs[6].max())
        iou_head_def = float(sam_outputs[2].max())
        for yy in range(y0, y1, stepy):
            for xx in range(x0, x1, stepx):
                point_inputs = {
                    "point_coords": torch.tensor(
                        [[[float(xx), float(yy)]]],
                        device=tgt.device,
                        dtype=torch.float32,
                    ),
                    "point_labels": torch.ones(
                        (1, 1), device=tgt.device, dtype=torch.int32
                    ),
                }
                re = self._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs=point_inputs,
                    mask_inputs=None,
                    high_res_features=high_res_features,
                    multimask_output=True,
                )
                cand = re[1].float()[0] > 0
                pred_ious = re[2].float()[0]
                for k in range(int(cand.shape[0])):
                    mask = cand[k]
                    area, bbox, cen = self._collect_geom(mask)
                    inter = float((mask & tgt).sum())
                    union = float((mask | tgt).sum())
                    iou_gt = inter / max(union, 1.0)
                    desc = self._collect_descriptors(
                        vision_feats, feat_sizes, mask[None, None].float()
                    )
                    self.trace_probe_records.append(
                        {
                            "frame": fi,
                            "obj": oid,
                            "point": [int(xx), int(yy)],
                            "area": float(area),
                            "bbox": [float(v) for v in bbox],
                            "centroid": [float(v) for v in cen],
                            "pred_iou": float(pred_ious[k])
                            if pred_ious.numel() > k
                            else 0.0,
                            "obj_score": obj_score_def,
                            "iou_head": iou_head_def,
                            "iou_gt": float(iou_gt),
                            "desc": desc[0].half().cpu().numpy(),
                        }
                    )

'''
idx = src.find("    def _encode_memory_in_output(")
if idx < 0:
    raise SystemExit("no method insertion point")
src = src[:idx] + method + src[idx:]
open(path, "w", encoding="utf-8").write(src)
print("PATCHED", path, len(src))
