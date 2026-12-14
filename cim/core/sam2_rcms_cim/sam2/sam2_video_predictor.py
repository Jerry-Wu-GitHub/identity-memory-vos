# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import warnings
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm

from sam2.modeling.sam2_base import NO_OBJ_SCORE, SAM2Base
from sam2.utils.misc import concat_points, fill_holes_in_mask_scores, load_video_frames


class SAM2VideoPredictor(SAM2Base):
    """The predictor class to handle user interactions and manage inference states."""

    def __init__(
        self,
        fill_hole_area=0,
        # whether to apply non-overlapping constraints on the output object masks
        non_overlap_masks=False,
        # whether to clear non-conditioning memory of the surrounding frames (which may contain outdated information) after adding correction clicks;
        # note that this would only apply to *single-object tracking* unless `clear_non_cond_mem_for_multi_obj` is also set to True)
        clear_non_cond_mem_around_input=False,
        # if `add_all_frames_to_correct_as_cond` is True, we also append to the conditioning frame list any frame that receives a later correction click
        # if `add_all_frames_to_correct_as_cond` is False, we conditioning frame list to only use those initial conditioning frames
        add_all_frames_to_correct_as_cond=False,
        # number of previous frames to promote to conditioning memory when disappearance is detected
        num_prev_frames_to_promote=3,
        low_quality_threshold=0.6,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond
        self.num_prev_frames_to_promote = num_prev_frames_to_promote
        self.low_quality_threshold = low_quality_threshold
        # ---- CIM (Competition-aware Identity Memory) defaults; set after build ----
        self.cim_enabled = False
        self.cim_readout_enabled = False
        self.cim_lambda_pos = 0.3
        self.cim_lambda_neg = 0.5
        self.cim_delta_amb = 0.05
        self.cim_delta_mask = 0.9
        self.cim_tau_restore = 0.15
        self.cim_readout_margin = 0.05
        self.cim_tau_q = 0.5
        self.cim_neg_topk = 8
        self.cim_neg_max = 16
        self.cim_grid = 8
        self.cim_use_anchors = True
        self.cim_anchor_max = 8
        self.cim_redetect_enabled = False
        self.cim_redetect_stride = 2
        self.cim_redetect_tau_low = 0.10
        self.cim_redetect_tau_gap = 0.25
        self.cim_redetect_max = 20
        self.cim_redetect_radius = 8
        self.cim_redetect_min_area_ratio = 0.5
        self.cim_redetect_max_area_ratio = 2.0
        self.cim_redetect_min_p0 = 0.55
        self.cim_redetect_max_motion = 8.0
        self.cim_redetect_min_md = 0.30
        self.cim_redetect_max_neg = 0.60
        self.cim_redetect_min_obj = -0.60
        self.cim_switch_margin = 0.15
        self.cim_raw_candidates = False
        self.cim_refine_candidate = False
        self.cim_template_candidate = False
        self.cim_multiscale_candidate = False
        self.cim_selector = False
        self.cim_selector_mean = None
        self.cim_selector_scale = None
        self.cim_selector_coef = None
        self.cim_selector_intercept = 0.0
        self.cim_selector_tau = 0.8
        self.cim_confirm_w = 0
        self.cim_confirm_gap = 4
        self.cim_raw_repair = False
        self.cim_map_neg_weight = 0.5
        self._cim_in_redetect = False
        self._cim_raw_hw = None
        self._cim_raw_shape = None
        self._cim_output_dict = None
        self._cim_frame_idx = None
        # ---- collect mode (verifier data engine) ----
        self.collect_enabled = False
        self.collect_stride = 2
        self.collect_video_id = None
        self.collect_ann_dir = None
        self.collect_ann_index = {}
        self.collect_gt_cache = {}
        self.collect_samples = []
        self.collect_image_size = None
        self.collect_candidates = False
        self.collect_no_switch = False
        self._collect_vision_feats = None
        self._collect_feat_sizes = None
        # ---- trace probe (dense grid candidate generation) ----
        self.trace_probe = False
        self.trace_probe_meta = {}
        self.trace_probe_anchor = {}
        self.trace_probe_records = []
        self.trace_probe_stride = 24
        self.trace_probe_radius = 200
        # ---- V-CIM (identity verifier gated recovery) ----
        self.vcim_enabled = False
        self.vcim_veto = False
        self.vcim_veto_tau = 0.75
        self.vcim_accept_tau = -1.0
        self.vcim_stats_only = False
        self.vcim_net = None
        self.vcim_temperature = 1.0
        self.vcim_tau_lo = 0.30
        self.vcim_tau_hi = 0.80
        self.vcim_delta = 0.15
        self.vcim_stride = 1
        self.vcim_max_trigger = 40
        self.vcim_anchor_add = 0.90
        self.vcim_anchor_max = 8
        self.vcim_min_area_ratio = 0.3
        self.vcim_max_area_ratio = 3.0
        # VeriMem-R: absence-aware global re-acquisition
        self.verimem_global = False
        self.verimem_absent_n = 3
        self.verimem_global_stride = 5
        self.verimem_repair = True
        self.verimem_write_absent = False
        self.verimem_use_anchors = True
        self._iverlib = None

    @torch.inference_mode()
    def init_state(
        self,
        video_path,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        async_loading_frames=False,
    ):
        """Initialize an inference state."""
        compute_device = self.device  # device of the model
        images, video_height, video_width = load_video_frames(
            video_path=video_path,
            image_size=self.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            async_loading_frames=async_loading_frames,
            compute_device=compute_device,
        )
        inference_state = {}
        inference_state["images"] = images
        inference_state["num_frames"] = len(images)
        # whether to offload the video frames to CPU memory
        # turning on this option saves the GPU memory with only a very small overhead
        inference_state["offload_video_to_cpu"] = offload_video_to_cpu
        # whether to offload the inference state to CPU memory
        # turning on this option saves the GPU memory at the cost of a lower tracking fps
        # (e.g. in a test case of 768x768 model, fps dropped from 27 to 24 when tracking one object
        # and from 24 to 21 when tracking two objects)
        inference_state["offload_state_to_cpu"] = offload_state_to_cpu
        # the original video height and width, used for resizing final output scores
        inference_state["video_height"] = video_height
        inference_state["video_width"] = video_width
        inference_state["device"] = compute_device
        if offload_state_to_cpu:
            inference_state["storage_device"] = torch.device("cpu")
        else:
            inference_state["storage_device"] = compute_device
        # inputs on each frame
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        # visual features on a small number of recently visited frames for quick interactions
        inference_state["cached_features"] = {}
        # values that don't change across frames (so we only need to hold one copy of them)
        inference_state["constants"] = {}
        # mapping between client-side object id and model-side object index
        inference_state["obj_id_to_idx"] = OrderedDict()
        inference_state["obj_idx_to_id"] = OrderedDict()
        inference_state["obj_ids"] = []
        # Slice (view) of each object tracking results, sharing the same memory with "output_dict"
        inference_state["output_dict_per_obj"] = {}
        # A temporary storage to hold new outputs when user interact with a frame
        # to add clicks or mask (it's merged into "output_dict" before propagation starts)
        inference_state["temp_output_dict_per_obj"] = {}
        # Frames that already holds consolidated outputs from click or mask inputs
        # (we directly use their consolidated outputs during tracking)
        # metadata for each tracking frame (e.g. which direction it's tracked)
        inference_state["frames_tracked_per_obj"] = {}
        # Warm up the visual backbone and cache the image feature on frame 0
        self._get_image_feature(inference_state, frame_idx=0, batch_size=1)
        return inference_state

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs) -> "SAM2VideoPredictor":
        """
        Load a pretrained model from the Hugging Face hub.

        Arguments:
          model_id (str): The Hugging Face repository ID.
          **kwargs: Additional arguments to pass to the model constructor.

        Returns:
          (SAM2VideoPredictor): The loaded model.
        """
        from sam2.build_sam import build_sam2_video_predictor_hf

        sam_model = build_sam2_video_predictor_hf(model_id, **kwargs)
        return sam_model

    def _obj_id_to_idx(self, inference_state, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # We always allow adding new objects (including after tracking starts).
        allow_new_object = True
        if allow_new_object:
            # get the next object slot
            obj_idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id
            inference_state["obj_ids"] = list(inference_state["obj_id_to_idx"])
            # set up input and output structures for this object
            inference_state["point_inputs_per_obj"][obj_idx] = {}
            inference_state["mask_inputs_per_obj"][obj_idx] = {}
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "_obj_id": int(obj_id),  # client-side object id (for collect/verify)
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            inference_state["frames_tracked_per_obj"][obj_idx] = {}
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {inference_state['obj_ids']}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _obj_idx_to_id(self, inference_state, obj_idx):
        """Map model-side object index to client-side object id."""
        return inference_state["obj_idx_to_id"][obj_idx]

    def _get_obj_num(self, inference_state):
        """Get the total number of unique object ids received so far in this session."""
        return len(inference_state["obj_idx_to_id"])

    @torch.inference_mode()
    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points=None,
        labels=None,
        clear_old_points=True,
        normalize_coords=True,
        box=None,
    ):
        """Add new points to a frame."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if (points is not None) != (labels is not None):
            raise ValueError("points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("at least one of points or box must be provided as input")

        if points is None:
            points = torch.zeros(0, 2, dtype=torch.float32)
        elif not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        if labels is None:
            labels = torch.zeros(0, dtype=torch.int32)
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.int32)
        if points.dim() == 2:
            points = points.unsqueeze(0)  # add batch dimension
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)  # add batch dimension

        # If `box` is provided, we add it as the first two points with labels 2 and 3
        # along with the user-provided points (consistent with how SAM 2 is trained).
        if box is not None:
            if not clear_old_points:
                raise ValueError(
                    "cannot add box without clearing old points, since "
                    "box prompt must be provided before any point prompt "
                    "(please use clear_old_points=True instead)"
                )
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=points.device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=labels.device)
            box_labels = box_labels.reshape(1, 2)
            points = torch.cat([box_coords, points], dim=1)
            labels = torch.cat([box_labels, labels], dim=1)

        if normalize_coords:
            video_H = inference_state["video_height"]
            video_W = inference_state["video_width"]
            points = points / torch.tensor([video_W, video_H]).to(points.device)
        # scale the (normalized) coordinates by the model's internal image size
        points = points * self.image_size
        points = points.to(inference_state["device"])
        labels = labels.to(inference_state["device"])

        if not clear_old_points:
            point_inputs = point_inputs_per_frame.get(frame_idx, None)
        else:
            point_inputs = None
        point_inputs = concat_points(point_inputs, points, labels)

        point_inputs_per_frame[frame_idx] = point_inputs
        mask_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        obj_frames_tracked = inference_state["frames_tracked_per_obj"][obj_idx]
        is_init_cond_frame = frame_idx not in obj_frames_tracked
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = obj_frames_tracked[frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        # Get any previously predicted mask logits on this object and feed it along with
        # the new clicks into the SAM mask decoder.
        prev_sam_mask_logits = None
        # lookup temporary output dict first, which contains the most recent output
        # (if not found, then lookup conditioning and non-conditioning frame output)
        prev_out = obj_temp_output_dict[storage_key].get(frame_idx)
        if prev_out is None:
            prev_out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if prev_out is None:
                prev_out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)

        if prev_out is not None and prev_out["pred_masks"] is not None:
            device = inference_state["device"]
            prev_sam_mask_logits = prev_out["pred_masks"].to(device, non_blocking=True)
            # Clamp the scale of prev_sam_mask_logits to avoid rare numerical issues.
            prev_sam_mask_logits = torch.clamp(prev_sam_mask_logits, -32.0, 32.0)
        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=point_inputs,
            mask_inputs=None,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    def add_new_points(self, *args, **kwargs):
        """Deprecated method. Please use `add_new_points_or_box` instead."""
        return self.add_new_points_or_box(*args, **kwargs)

    @torch.inference_mode()
    def add_new_mask(
        self,
        inference_state,
        frame_idx,
        obj_id,
        mask,
    ):
        """Add new mask to a frame."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool)
        assert mask.dim() == 2
        mask_H, mask_W = mask.shape
        mask_inputs_orig = mask[None, None]  # add batch and channel dimension
        mask_inputs_orig = mask_inputs_orig.float().to(inference_state["device"])

        # resize the mask if it doesn't match the model's image size
        if mask_H != self.image_size or mask_W != self.image_size:
            mask_inputs = torch.nn.functional.interpolate(
                mask_inputs_orig,
                size=(self.image_size, self.image_size),
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
            )
            mask_inputs = (mask_inputs >= 0.5).float()
        else:
            mask_inputs = mask_inputs_orig

        mask_inputs_per_frame[frame_idx] = mask_inputs
        point_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        obj_frames_tracked = inference_state["frames_tracked_per_obj"][obj_idx]
        is_init_cond_frame = frame_idx not in obj_frames_tracked
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = obj_frames_tracked[frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=None,
            mask_inputs=mask_inputs,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    def _get_orig_video_res_output(self, inference_state, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        device = inference_state["device"]
        video_H = inference_state["video_height"]
        video_W = inference_state["video_width"]
        any_res_masks = any_res_masks.to(device, non_blocking=True)
        if any_res_masks.shape[-2:] == (video_H, video_W):
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(video_H, video_W),
                mode="bilinear",
                align_corners=False,
            )
        if self.non_overlap_masks:
            video_res_masks = self._apply_non_overlapping_constraints(video_res_masks)
        return any_res_masks, video_res_masks

    def _consolidate_temp_output_across_obj(
        self,
        inference_state,
        frame_idx,
        is_cond,
        consolidate_at_video_res=False,
    ):
        """
        Consolidate the per-object temporary outputs in `temp_output_dict_per_obj` on
        a frame into a single output for all objects, including
        1) fill any missing objects either from `output_dict_per_obj` (if they exist in
           `output_dict_per_obj` for this frame) or leave them as placeholder values
           (if they don't exist in `output_dict_per_obj` for this frame);
        2) if specified, rerun memory encoder after apply non-overlapping constraints
           on the object scores.
        """
        batch_size = self._get_obj_num(inference_state)
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
        # Optionally, we allow consolidating the temporary outputs at the original
        # video resolution (to provide a better editing experience for mask prompts).
        if consolidate_at_video_res:
            consolidated_H = inference_state["video_height"]
            consolidated_W = inference_state["video_width"]
            consolidated_mask_key = "pred_masks_video_res"
        else:
            consolidated_H = consolidated_W = self.image_size // 4
            consolidated_mask_key = "pred_masks"

        # Initialize `consolidated_out`. Its "maskmem_features" and "maskmem_pos_enc"
        # will be added when rerunning the memory encoder after applying non-overlapping
        # constraints to object scores. Its "pred_masks" are prefilled with a large
        # negative value (NO_OBJ_SCORE) to represent missing objects.
        consolidated_out = {
            consolidated_mask_key: torch.full(
                size=(batch_size, 1, consolidated_H, consolidated_W),
                fill_value=NO_OBJ_SCORE,
                dtype=torch.float32,
                device=inference_state["storage_device"],
            ),
        }
        for obj_idx in range(batch_size):
            obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            out = obj_temp_output_dict[storage_key].get(frame_idx, None)
            # If the object doesn't appear in "temp_output_dict_per_obj" on this frame,
            # we fall back and look up its previous output in "output_dict_per_obj".
            # We look up both "cond_frame_outputs" and "non_cond_frame_outputs" in
            # "output_dict_per_obj" to find a previous output for this object.
            if out is None:
                out = obj_output_dict["cond_frame_outputs"].get(frame_idx, None)
            if out is None:
                out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx, None)
            # If the object doesn't appear in "output_dict_per_obj" either, we skip it
            # and leave its mask scores to the default scores (i.e. the NO_OBJ_SCORE
            # placeholder above) and set its object pointer to be a dummy pointer.
            if out is None:
                continue
            # Add the temporary object output mask to consolidated output mask
            obj_mask = out["pred_masks"]
            consolidated_pred_masks = consolidated_out[consolidated_mask_key]
            if obj_mask.shape[-2:] == consolidated_pred_masks.shape[-2:]:
                consolidated_pred_masks[obj_idx : obj_idx + 1] = obj_mask
            else:
                # Resize first if temporary object mask has a different resolution
                resized_obj_mask = torch.nn.functional.interpolate(
                    obj_mask,
                    size=consolidated_pred_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                consolidated_pred_masks[obj_idx : obj_idx + 1] = resized_obj_mask

        return consolidated_out

    @torch.inference_mode()
    def propagate_in_video_preflight(self, inference_state):
        """Prepare inference_state and consolidate temporary outputs before tracking."""
        # Check and make sure that every object has received input points or masks.
        batch_size = self._get_obj_num(inference_state)
        if batch_size == 0:
            raise RuntimeError(
                "No input points or masks are provided for any object; please add inputs first."
            )

        # Consolidate per-object temporary outputs in "temp_output_dict_per_obj" and
        # add them into "output_dict".
        for obj_idx in range(batch_size):
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
            for is_cond in [False, True]:
                # Separately consolidate conditioning and non-conditioning temp outputs
                storage_key = (
                    "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
                )
                # Find all the frames that contain temporary outputs for any objects
                # (these should be the frames that have just received clicks for mask inputs
                # via `add_new_points_or_box` or `add_new_mask`)
                for frame_idx, out in obj_temp_output_dict[storage_key].items():
                    # Run memory encoder on the temporary outputs (if the memory feature is missing)
                    if out["maskmem_features"] is None:
                        high_res_masks = torch.nn.functional.interpolate(
                            out["pred_masks"].to(inference_state["device"]),
                            size=(self.image_size, self.image_size),
                            mode="bilinear",
                            align_corners=False,
                        )
                        maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                            inference_state=inference_state,
                            frame_idx=frame_idx,
                            batch_size=1,  # run on the slice of a single object
                            high_res_masks=high_res_masks,
                            object_score_logits=out["object_score_logits"],
                            # these frames are what the user interacted with
                            is_mask_from_pts=True,
                        )
                        out["maskmem_features"] = maskmem_features
                        out["maskmem_pos_enc"] = maskmem_pos_enc

                    obj_output_dict[storage_key][frame_idx] = out
                    if self.clear_non_cond_mem_around_input:
                        # clear non-conditioning memory of the surrounding frames
                        self._clear_obj_non_cond_mem_around_input(
                            inference_state, frame_idx, obj_idx
                        )

                # clear temporary outputs in `temp_output_dict_per_obj`
                obj_temp_output_dict[storage_key].clear()

            # check and make sure that every object has received input points or masks
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            if len(obj_output_dict["cond_frame_outputs"]) == 0:
                obj_id = self._obj_idx_to_id(inference_state, obj_idx)
                raise RuntimeError(
                    f"No input points or masks are provided for object id {obj_id}; please add inputs first."
                )
            # edge case: if an output is added to "cond_frame_outputs", we remove any prior
            # output on the same frame in "non_cond_frame_outputs"
            for frame_idx in obj_output_dict["cond_frame_outputs"]:
                obj_output_dict["non_cond_frame_outputs"].pop(frame_idx, None)

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """Propagate the input points across frames to track in the entire video."""
        self.propagate_in_video_preflight(inference_state)

        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = self._get_obj_num(inference_state)

        # set start index, end index, and processing order
        if start_frame_idx is None:
            # default: start from the earliest frame with input points
            start_frame_idx = min(
                t
                for obj_output_dict in inference_state["output_dict_per_obj"].values()
                for t in obj_output_dict["cond_frame_outputs"]
            )
        if max_frame_num_to_track is None:
            # default: track all the frames in the video
            max_frame_num_to_track = num_frames
        if reverse:
            end_frame_idx = max(start_frame_idx - max_frame_num_to_track, 0)
            if start_frame_idx > 0:
                processing_order = range(start_frame_idx, end_frame_idx - 1, -1)
            else:
                processing_order = []  # skip reverse tracking if starting from frame 0
        else:
            end_frame_idx = min(
                start_frame_idx + max_frame_num_to_track, num_frames - 1
            )
            processing_order = range(start_frame_idx, end_frame_idx + 1)

        for frame_idx in tqdm(processing_order, desc="propagate in video"):
            pred_masks_per_obj = [None] * batch_size
            for obj_idx in range(batch_size):
                obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
                # We skip those frames already in consolidated outputs (these are frames
                # that received input clicks or mask). Note that we cannot directly run
                # batched forward on them via `_run_single_frame_inference` because the
                # number of clicks on each object might be different.
                if frame_idx in obj_output_dict["cond_frame_outputs"]:
                    storage_key = "cond_frame_outputs"
                    current_out = obj_output_dict[storage_key][frame_idx]
                    device = inference_state["device"]
                    pred_masks = current_out["pred_masks"].to(device, non_blocking=True)
                    if self.clear_non_cond_mem_around_input:
                        # clear non-conditioning memory of the surrounding frames
                        self._clear_obj_non_cond_mem_around_input(
                            inference_state, frame_idx, obj_idx
                        )
                else:
                    storage_key = "non_cond_frame_outputs"
                    current_out, pred_masks = self._run_single_frame_inference(
                        inference_state=inference_state,
                        output_dict=obj_output_dict,
                        frame_idx=frame_idx,
                        batch_size=1,  # run on the slice of a single object
                        is_init_cond_frame=False,
                        point_inputs=None,
                        mask_inputs=None,
                        reverse=reverse,
                        run_mem_encoder=True,
                    )
                    obj_output_dict[storage_key][frame_idx] = current_out

                    if not obj_output_dict.get("_disappear_detected", False):
                        obj_logits = current_out.get("object_score_logits", None)
                        if obj_logits is not None:
                            is_disappearing = torch.max(obj_logits) <= 0
                            if is_disappearing:
                                obj_output_dict["_disappear_detected"] = True
                                obj_output_dict["_disappear_frame_idx"] = frame_idx
                                # Promote a configurable number of recent frames to conditioning memory
                                promoted = 0
                                k = 1
                                max_promote = int(getattr(self, "num_prev_frames_to_promote", 4))
                                while promoted < max_promote and k < frame_idx:
                                    prev_idx = frame_idx - k
                                    if prev_idx in obj_output_dict["non_cond_frame_outputs"]:
                                        prev_out = obj_output_dict["non_cond_frame_outputs"][prev_idx]
                                        if prev_out.get("quality", 1.0) > self.low_quality_threshold:
                                            obj_output_dict["cond_frame_outputs"][prev_idx] = obj_output_dict["non_cond_frame_outputs"].pop(prev_idx)
                                            promoted += 1
                                    k += 1
                    
                inference_state["frames_tracked_per_obj"][obj_idx][frame_idx] = {
                    "reverse": reverse
                }
                pred_masks_per_obj[obj_idx] = pred_masks

            # Resize the output mask to the original video resolution (we directly use
            # the mask scores on GPU for output to avoid any CPU conversion in between)
            if len(pred_masks_per_obj) > 1:
                all_pred_masks = torch.cat(pred_masks_per_obj, dim=0)
            else:
                all_pred_masks = pred_masks_per_obj[0]
            _, video_res_masks = self._get_orig_video_res_output(
                inference_state, all_pred_masks
            )
            yield frame_idx, obj_ids, video_res_masks

    @torch.inference_mode()
    def clear_all_prompts_in_frame(
        self, inference_state, frame_idx, obj_id, need_output=True
    ):
        """Remove all input points or mask in a specific frame for a given object."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)

        # Clear the conditioning information on the given frame
        inference_state["point_inputs_per_obj"][obj_idx].pop(frame_idx, None)
        inference_state["mask_inputs_per_obj"][obj_idx].pop(frame_idx, None)

        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        temp_output_dict_per_obj[obj_idx]["cond_frame_outputs"].pop(frame_idx, None)
        temp_output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(frame_idx, None)

        # Remove the frame's conditioning output (possibly downgrading it to non-conditioning)
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        out = obj_output_dict["cond_frame_outputs"].pop(frame_idx, None)
        if out is not None:
            # The frame is not a conditioning frame anymore since it's not receiving inputs,
            # so we "downgrade" its output (if exists) to a non-conditioning frame output.
            obj_output_dict["non_cond_frame_outputs"][frame_idx] = out
            inference_state["frames_tracked_per_obj"][obj_idx].pop(frame_idx, None)

        if not need_output:
            return
        # Finally, output updated masks per object (after removing the inputs above)
        obj_ids = inference_state["obj_ids"]
        is_cond = any(
            frame_idx in obj_temp_output_dict["cond_frame_outputs"]
            for obj_temp_output_dict in temp_output_dict_per_obj.values()
        )
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    @torch.inference_mode()
    def reset_state(self, inference_state):
        """Remove all input points or mask in all frames throughout the video."""
        self._reset_tracking_results(inference_state)
        # Remove all object ids
        inference_state["obj_id_to_idx"].clear()
        inference_state["obj_idx_to_id"].clear()
        inference_state["obj_ids"].clear()
        inference_state["point_inputs_per_obj"].clear()
        inference_state["mask_inputs_per_obj"].clear()
        inference_state["output_dict_per_obj"].clear()
        inference_state["temp_output_dict_per_obj"].clear()
        inference_state["frames_tracked_per_obj"].clear()

    def _reset_tracking_results(self, inference_state):
        """Reset all tracking inputs and results across the videos."""
        for v in inference_state["point_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["mask_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        for v in inference_state["temp_output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        for v in inference_state["frames_tracked_per_obj"].values():
            v.clear()

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        """Compute the image features on a given frame."""
        # Look up in the cache first
        image, backbone_out = inference_state["cached_features"].get(
            frame_idx, (None, None)
        )
        if backbone_out is None:
            # Cache miss -- we will run inference on a single image
            device = inference_state["device"]
            image = inference_state["images"][frame_idx].to(device).float().unsqueeze(0)
            backbone_out = self.forward_image(image)
            # Cache the most recent frame's feature (for repeated interactions with
            # a frame; we can use an LRU cache for more frames in the future).
            inference_state["cached_features"] = {frame_idx: (image, backbone_out)}

        # expand the features to have the same dimension as the number of objects
        expanded_image = image.expand(batch_size, -1, -1, -1)
        expanded_backbone_out = {
            "backbone_fpn": backbone_out["backbone_fpn"].copy(),
            "vision_pos_enc": backbone_out["vision_pos_enc"].copy(),
        }
        for i, feat in enumerate(expanded_backbone_out["backbone_fpn"]):
            expanded_backbone_out["backbone_fpn"][i] = feat.expand(
                batch_size, -1, -1, -1
            )
        for i, pos in enumerate(expanded_backbone_out["vision_pos_enc"]):
            pos = pos.expand(batch_size, -1, -1, -1)
            expanded_backbone_out["vision_pos_enc"][i] = pos

        features = self._prepare_backbone_features(expanded_backbone_out)
        features = (expanded_image,) + features
        return features

    def _run_single_frame_inference(
        self,
        inference_state,
        output_dict,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
    ):
        """Run tracking on a single frame based on current inputs and previous memory."""
        # Retrieve correct image features
        (
            _,
            _,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
        ) = self._get_image_feature(inference_state, frame_idx, batch_size)

        # point and mask should not appear as input simultaneously on the same frame
        assert point_inputs is None or mask_inputs is None
        current_out = self.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            output_dict=output_dict,
            num_frames=inference_state["num_frames"],
            track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = current_out["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
            maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        pred_masks_gpu = current_out["pred_masks"]
        # potentially fill holes in the predicted masks
        if self.fill_hole_area > 0:
            pred_masks_gpu = fill_holes_in_mask_scores(
                pred_masks_gpu, self.fill_hole_area
            )
        pred_masks = pred_masks_gpu.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(inference_state, current_out)
        # object pointer is a small tensor, so we always keep it on GPU memory for fast access
        obj_ptr = current_out["obj_ptr"]
        object_score_logits = current_out["object_score_logits"]
        mask_quality = pred_masks.sigmoid()[pred_masks > 0.].sum() / (pred_masks > 0.).sum()
        # make a compact version of this frame's output to reduce the state size
        compact_current_out = {
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": maskmem_pos_enc,
            "pred_masks": pred_masks,
            "obj_ptr": obj_ptr,
            "object_score_logits": object_score_logits,
            "ious": current_out["ious"],
            "quality": object_score_logits.sigmoid().item() * current_out["ious"].max().item() * mask_quality.item()
        }
        return compact_current_out, pred_masks_gpu

    def _run_memory_encoder(
        self,
        inference_state,
        frame_idx,
        batch_size,
        high_res_masks,
        object_score_logits,
        is_mask_from_pts,
    ):
        """
        Run the memory encoder on `high_res_masks`. This is usually after applying
        non-overlapping constraints to object scores. Since their scores changed, their
        memory also need to be computed again with the memory encoder.
        """
        # Retrieve correct image features
        _, _, current_vision_feats, _, feat_sizes = self._get_image_feature(
            inference_state, frame_idx, batch_size
        )
        maskmem_features, maskmem_pos_enc = self._encode_new_memory(
            current_vision_feats=current_vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=high_res_masks,
            object_score_logits=object_score_logits,
            is_mask_from_pts=is_mask_from_pts,
        )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = maskmem_features.to(torch.bfloat16)
        maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(
            inference_state, {"maskmem_pos_enc": maskmem_pos_enc}
        )
        return maskmem_features, maskmem_pos_enc

    def _get_maskmem_pos_enc(self, inference_state, current_out):
        """
        `maskmem_pos_enc` is the same across frames and objects, so we cache it as
        a constant in the inference session to reduce session storage size.
        """
        model_constants = inference_state["constants"]
        # "out_maskmem_pos_enc" should be either a list of tensors or None
        out_maskmem_pos_enc = current_out["maskmem_pos_enc"]
        if out_maskmem_pos_enc is not None:
            if "maskmem_pos_enc" not in model_constants:
                assert isinstance(out_maskmem_pos_enc, list)
                # only take the slice for one object, since it's same across objects
                maskmem_pos_enc = [x[0:1].clone() for x in out_maskmem_pos_enc]
                model_constants["maskmem_pos_enc"] = maskmem_pos_enc
            else:
                maskmem_pos_enc = model_constants["maskmem_pos_enc"]
            # expand the cached maskmem_pos_enc to the actual batch size
            batch_size = out_maskmem_pos_enc[0].size(0)
            expanded_maskmem_pos_enc = [
                x.expand(batch_size, -1, -1, -1) for x in maskmem_pos_enc
            ]
        else:
            expanded_maskmem_pos_enc = None
        return expanded_maskmem_pos_enc

    @torch.inference_mode()
    def remove_object(self, inference_state, obj_id, strict=False, need_output=True):
        """
        Remove an object id from the tracking state. If strict is True, we check whether
        the object id actually exists and raise an error if it doesn't exist.
        """
        old_obj_idx_to_rm = inference_state["obj_id_to_idx"].get(obj_id, None)
        updated_frames = []
        # Check whether this object_id to remove actually exists and possibly raise an error.
        if old_obj_idx_to_rm is None:
            if not strict:
                return inference_state["obj_ids"], updated_frames
            raise RuntimeError(
                f"Cannot remove object id {obj_id} as it doesn't exist. "
                f"All existing object ids: {inference_state['obj_ids']}."
            )

        # If this is the only remaining object id, we simply reset the state.
        if len(inference_state["obj_id_to_idx"]) == 1:
            self.reset_state(inference_state)
            return inference_state["obj_ids"], updated_frames

        # There are still remaining objects after removing this object id. In this case,
        # we need to delete the object storage from inference state tensors.
        # Step 0: clear the input on those frames where this object id has point or mask input
        # (note that this step is required as it might downgrade conditioning frames to
        # non-conditioning ones)
        obj_input_frames_inds = set()
        obj_input_frames_inds.update(
            inference_state["point_inputs_per_obj"][old_obj_idx_to_rm]
        )
        obj_input_frames_inds.update(
            inference_state["mask_inputs_per_obj"][old_obj_idx_to_rm]
        )
        for frame_idx in obj_input_frames_inds:
            self.clear_all_prompts_in_frame(
                inference_state, frame_idx, obj_id, need_output=False
            )

        # Step 1: Update the object id mapping (note that it must be done after Step 0,
        # since Step 0 still requires the old object id mappings in inference_state)
        old_obj_ids = inference_state["obj_ids"]
        old_obj_inds = list(range(len(old_obj_ids)))
        remain_old_obj_inds = old_obj_inds.copy()
        remain_old_obj_inds.remove(old_obj_idx_to_rm)
        new_obj_ids = [old_obj_ids[old_idx] for old_idx in remain_old_obj_inds]
        new_obj_inds = list(range(len(new_obj_ids)))
        # build new mappings
        old_idx_to_new_idx = dict(zip(remain_old_obj_inds, new_obj_inds))
        inference_state["obj_id_to_idx"] = dict(zip(new_obj_ids, new_obj_inds))
        inference_state["obj_idx_to_id"] = dict(zip(new_obj_inds, new_obj_ids))
        inference_state["obj_ids"] = new_obj_ids

        # Step 2: For per-object tensor storage, we shift their obj_idx in the dict keys.
        def _map_keys(container):
            new_kvs = []
            for k in old_obj_inds:
                v = container.pop(k)
                if k in old_idx_to_new_idx:
                    new_kvs.append((old_idx_to_new_idx[k], v))
            container.update(new_kvs)

        _map_keys(inference_state["point_inputs_per_obj"])
        _map_keys(inference_state["mask_inputs_per_obj"])
        _map_keys(inference_state["output_dict_per_obj"])
        _map_keys(inference_state["temp_output_dict_per_obj"])
        _map_keys(inference_state["frames_tracked_per_obj"])

        # Step 3: Further collect the outputs on those frames in `obj_input_frames_inds`, which
        # could show an updated mask for objects previously occluded by the object being removed
        if need_output:
            temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
            for frame_idx in obj_input_frames_inds:
                is_cond = any(
                    frame_idx in obj_temp_output_dict["cond_frame_outputs"]
                    for obj_temp_output_dict in temp_output_dict_per_obj.values()
                )
                consolidated_out = self._consolidate_temp_output_across_obj(
                    inference_state,
                    frame_idx,
                    is_cond=is_cond,
                    consolidate_at_video_res=True,
                )
                _, video_res_masks = self._get_orig_video_res_output(
                    inference_state, consolidated_out["pred_masks_video_res"]
                )
                updated_frames.append((frame_idx, video_res_masks))

        return inference_state["obj_ids"], updated_frames

    def _clear_non_cond_mem_around_input(self, inference_state, frame_idx):
        """
        Remove the non-conditioning memory around the input frame. When users provide
        correction clicks, the surrounding frames' non-conditioning memories can still
        contain outdated object appearance information and could confuse the model.

        This method clears those non-conditioning memories surrounding the interacted
        frame to avoid giving the model both old and new information about the object.
        """
        r = self.memory_temporal_stride_for_eval
        frame_idx_begin = frame_idx - r * self.num_maskmem
        frame_idx_end = frame_idx + r * self.num_maskmem
        batch_size = self._get_obj_num(inference_state)
        for obj_idx in range(batch_size):
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            non_cond_frame_outputs = obj_output_dict["non_cond_frame_outputs"]
            for t in range(frame_idx_begin, frame_idx_end + 1):
                non_cond_frame_outputs.pop(t, None)


    # ===================== CIM helpers =====================
    @staticmethod
    def _cim_l2(x, eps=1e-6):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    def _cim_pool(self, feats, masks, binary_thresh=0.0):
        """feats: (B,C,H,W); masks: (B,M,h,w) logits or binary -> (B,M,C)."""
        B, C, H, W = feats.shape
        m = F.interpolate(
            masks.float(), size=(H, W), mode="bilinear", align_corners=False
        )
        m = (m > binary_thresh).float().reshape(B, m.shape[1], H * W)
        f = feats.reshape(B, C, H * W)
        denom = m.sum(-1).clamp_min(1.0)
        pooled = torch.bmm(m, f.transpose(1, 2)) / denom[..., None]
        return pooled

    def set_cim_competitor_masks(self, inference_state, obj_id, masks):
        """Attach first-frame competitor masks (video or model resolution).

        masks: list of 2D bool/uint8 numpy arrays or torch tensors.
        They are used once, when the object's first conditioning frame is encoded.
        """
        if masks is None or len(masks) == 0:
            return
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        out = inference_state["output_dict_per_obj"][obj_idx]
        out["_cim_competitor_masks"] = [
            torch.as_tensor(m) for m in masks
        ]

    def _cim_init_state(self, output_dict, mask_inputs):
        raw = self._cim_raw_hw  # (HW, B, C)
        B = raw.shape[1]
        H, W = self._cim_raw_shape
        C = raw.shape[-1]
        feats = raw.permute(1, 2, 0).view(B, C, H, W)
        pos = self._cim_l2(self._cim_pool(feats, mask_inputs))  # (B,1,C)
        # hard-negative mining on a coarse feature grid (exclude target cells)
        g = max(int(self.cim_grid), 1)
        kh, kw = max(H // g, 1), max(W // g, 1)
        cell_feat = F.avg_pool2d(feats, kernel_size=(kh, kw), stride=(kh, kw))
        Bc, Cc, gh, gw = cell_feat.shape
        cell_feat = cell_feat.permute(0, 2, 3, 1).reshape(B, gh * gw, Cc)
        tgt = F.interpolate(
            mask_inputs.float(), size=(H, W), mode="bilinear", align_corners=False
        )
        tgt = (tgt > 0.5).float()
        overlap = F.avg_pool2d(tgt, kernel_size=(kh, kw), stride=(kh, kw)).reshape(B, -1)
        cell_n = self._cim_l2(cell_feat)
        sims = (cell_n * pos).sum(-1)  # (B, gh*gw)
        neg_list = []
        for b in range(B):
            s = sims[b].clone()
            s[overlap[b] >= 0.1] = -2.0
            k = min(int(self.cim_neg_topk), int((overlap[b] < 0.1).sum().item()))
            if k > 0:
                idx = torch.topk(s, k).indices
                neg_list.append(cell_feat[b, idx])
        comp = output_dict.get("_cim_competitor_masks")
        if comp:
            cm = []
            for civ in comp:
                t = torch.as_tensor(civ, device=feats.device).float()
                while t.dim() > 2:
                    t = t.squeeze(0)
                cm.append(t)
            cm = torch.stack(cm, dim=0).unsqueeze(0)  # (1,M,h,w)
            if cm.shape[0] != B:
                cm = cm.expand(B, -1, -1, -1)
            neg_list.append(self._cim_pool(feats, cm, binary_thresh=0.5).squeeze(0))
        if neg_list:
            neg = self._cim_l2(torch.cat(neg_list, dim=0))
        else:
            neg = feats.new_zeros(0, C)
        pos_lvls = []
        for f, size in zip(self._collect_vision_feats, self._collect_feat_sizes):
            h, w = int(size[0]), int(size[1])
            c = int(f.shape[-1])
            fmap = f.reshape(h, w, c).permute(2, 0, 1).float()
            m = (
                F.interpolate(mask_inputs.float(), size=(h, w), mode="area")
                > 0.5
            )
            cnt = m.float().sum((-2, -1)).clamp_min(1.0)
            v = (fmap * m).sum((-2, -1)) / cnt
            v = v / v.norm().clamp_min(1e-6)
            pos_lvls.append(v)
        output_dict["_cim"] = {
            "p0": pos.clone(),
            "pos": pos,
            "pos_lvls": pos_lvls,
            "neg": neg,
            "anchors": pos.clone() if self.cim_use_anchors else pos.new_zeros(B, 0, C),
            "logs": [],
        }
        output_dict.pop("_cim_competitor_masks", None)

    def _cim_mask_iou(self, masks, i, j):
        a = masks[torch.arange(masks.shape[0]), i] > 0
        b = masks[torch.arange(masks.shape[0]), j] > 0
        inter = (a & b).flatten(1).sum(1).float()
        union = (a | b).flatten(1).sum(1).float().clamp_min(1.0)
        return inter / union

    def _cim_maybe_select(self, best_inds, low_res_multimasks, ious):
        """Competition-aware readout: choose among the multimask candidates."""
        od = self._cim_output_dict
        if (
            not getattr(self, "cim_readout_enabled", False)
            or od is None
            or "_cim" not in od
            or self._cim_raw_hw is None
        ):
            return best_inds
        st = od["_cim"]
        raw = self._cim_raw_hw
        B = raw.shape[1]
        C = raw.shape[-1]
        H, W = self._cim_raw_shape
        feats = raw.permute(1, 2, 0).view(B, C, H, W)
        cand = self._cim_l2(self._cim_pool(feats, low_res_multimasks))
        pos = st["pos"]
        s_pos = (cand * pos).sum(-1)
        if (
            getattr(self, "cim_use_anchors", False)
            and st.get("anchors") is not None
            and st["anchors"].numel() > 0
        ):
            s_pos = torch.max(
                s_pos,
                (cand.unsqueeze(2) * st["anchors"].unsqueeze(1)).sum(-1).max(-1).values,
            )
        neg = st["neg"]
        if neg.dim() == 2:
            neg = neg.unsqueeze(0).expand(B, -1, -1)
        if neg.shape[1] > 0:
            s_neg = (cand.unsqueeze(2) * neg.unsqueeze(1)).sum(-1).max(-1).values
        else:
            s_neg = torch.zeros_like(s_pos)
        scores = ious + self.cim_lambda_pos * s_pos - self.cim_lambda_neg * s_neg
        M = low_res_multimasks.shape[1]
        if M > 1:
            top2 = torch.topk(ious, 2, dim=-1).values
            gap = top2[:, 0] - top2[:, 1]
            order = torch.argsort(ious, dim=-1, descending=True)
            second = order[:, 1]
            mask_iou = self._cim_mask_iou(low_res_multimasks, best_inds, second)
            ambiguous = (gap < self.cim_delta_amb) | (mask_iou < self.cim_delta_mask)
        else:
            ambiguous = torch.zeros(ious.shape[0], dtype=torch.bool, device=ious.device)
        d_default = (
            s_pos.gather(1, best_inds[:, None]).squeeze(1)
            - s_neg.gather(1, best_inds[:, None]).squeeze(1)
        )
        restore = (~ambiguous) | (d_default > self.cim_tau_restore)
        chosen = torch.argmax(scores, dim=-1)
        gain = scores.gather(1, chosen[:, None]).squeeze(1) - scores.gather(
            1, best_inds[:, None]
        ).squeeze(1)
        restore = restore | (gain < self.cim_readout_margin)
        chosen = torch.where(restore, best_inds, chosen)
        if getattr(self, "_cim_in_redetect", False):
            return chosen
        # state update (B=1 in video tracking)
        for b in range(B):
            ci = int(chosen[b])
            di = int(best_inds[b])
            d_chosen = float(s_pos[b, ci] - s_neg[b, ci])
            st["logs"].append(
                {
                    "frame": int(self._cim_frame_idx if self._cim_frame_idx is not None else -1),
                    "ious": [round(float(v), 4) for v in ious[b]],
                    "s_pos": [round(float(v), 4) for v in s_pos[b]],
                    "s_neg": [round(float(v), 4) for v in s_neg[b]],
                    "chosen": ci,
                    "default": di,
                    "ambiguous": bool(ambiguous[b]),
                    "restore": bool(restore[b]),
                }
            )
            if float(ious[b, ci]) > self.cim_tau_q and d_chosen > 0:
                newp = self._cim_l2(cand[b, ci : ci + 1])
                st["pos"][b : b + 1] = self._cim_l2(
                    0.9 * st["pos"][b : b + 1] + 0.1 * newp
                )
                if self.cim_use_anchors:
                    st["anchors"] = torch.cat(
                        [st["anchors"][b : b + 1], newp.unsqueeze(1)], dim=1
                    )[:, -self.cim_anchor_max :]
        return chosen

    def _use_multimask(self, is_init_cond_frame, point_inputs):
        if (
            getattr(self, "cim_enabled", False)
            and not is_init_cond_frame
            and point_inputs is None
        ):
            return True
        return super()._use_multimask(is_init_cond_frame, point_inputs)

    def _track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dict,
        num_frames,
        track_in_reverse,
        prev_sam_mask_logits,
    ):
        self._cim_raw_hw = current_vision_feats[-1]
        self._cim_raw_shape = feat_sizes[-1]
        self._cim_output_dict = output_dict
        self._cim_frame_idx = frame_idx
        self._collect_vision_feats = current_vision_feats
        self._collect_feat_sizes = feat_sizes
        if self.cim_enabled and mask_inputs is not None and "_cim" not in output_dict:
            self._cim_init_state(output_dict, mask_inputs)
        if getattr(self, "vcim_enabled", False) and mask_inputs is not None:
            if "_cim" not in output_dict:
                self._cim_init_state(output_dict, mask_inputs)
            if "_vcim" not in output_dict:
                self._vcim_init_state(output_dict, mask_inputs)
        current_out, sam_outputs, high_res_features, pix_feat = super()._track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            output_dict=output_dict,
            num_frames=num_frames,
            track_in_reverse=track_in_reverse,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        if self.cim_enabled and "_cim" in output_dict:
            st0 = output_dict["_cim"]
            st0.setdefault("presence", []).append(
                (int(frame_idx), round(float(sam_outputs[6].max()), 3),
                 int((sam_outputs[3] > 0).sum()))
            )
            dflt_area = (sam_outputs[3] > 0).float().sum()
            st0["empty_run"] = int(st0.get("empty_run", 0)) + 1 if float(dflt_area) == 0.0 else 0
        if (
            self.cim_enabled
            and not (
                getattr(self, "vcim_enabled", False)
                and not getattr(self, "vcim_veto", False)
            )
            and getattr(self, "cim_redetect_enabled", False)
            and mask_inputs is None
            and not is_init_cond_frame
            and point_inputs is None
            and "_cim" in output_dict
            and (frame_idx % max(int(self.cim_redetect_stride), 1) == 0)
        ):
            sam_outputs = self._cim_redetect(
                output_dict, sam_outputs, pix_feat, high_res_features
            )
        if (
            getattr(self, "vcim_enabled", False)
            and not getattr(self, "vcim_veto", False)
            and "_vcim" in output_dict
        ):
            sam_outputs = self._vcim_step(
                frame_idx,
                mask_inputs,
                point_inputs,
                is_init_cond_frame,
                output_dict,
                sam_outputs,
                current_vision_feats,
                feat_sizes,
                pix_feat,
                high_res_features,
            )
        if (
            self.cim_enabled or getattr(self, "vcim_enabled", False)
        ) and "_cim" in output_dict:
            self._cim_update_motion(output_dict, sam_outputs)
        if getattr(self, "collect_enabled", False):
            try:
                self._collect_step(
                    frame_idx,
                    is_init_cond_frame,
                    output_dict,
                    sam_outputs,
                    current_vision_feats,
                    feat_sizes,
                )
            except Exception as exc:  # never break inference because of collect
                print(
                    f"[collect] frame {frame_idx} obj {output_dict.get('_obj_id')} "
                    f"failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        if getattr(self, "trace_probe", False):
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
        current_out["_verimem_skip_write"] = bool(
            output_dict.pop("_verimem_skip_write", False)
        )
        return current_out, sam_outputs, high_res_features, pix_feat

    def _trace_probe_step(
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
        pend_masks = []
        pend_meta = []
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
                    pend_masks.append(mask[None, None].float())
                    pend_meta.append(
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
                        }
                    )
        for i in range(0, len(pend_masks), 16):
            mb = torch.cat(pend_masks[i:i + 16], dim=0)
            descs = self._collect_descriptors(vision_feats, feat_sizes, mb)
            for j, meta in enumerate(pend_meta[i:i + 16]):
                meta["desc"] = descs[j].half().cpu().numpy()
                self.trace_probe_records.append(meta)

    def _encode_memory_in_output(
        self,
        current_vision_feats,
        feat_sizes,
        point_inputs,
        run_mem_encoder,
        high_res_masks,
        object_score_logits,
        current_out,
    ):
        if current_out.get("_verimem_skip_write", False):
            current_out["maskmem_features"] = None
            current_out["maskmem_pos_enc"] = None
            return
        return super()._encode_memory_in_output(
            current_vision_feats,
            feat_sizes,
            point_inputs,
            run_mem_encoder,
            high_res_masks,
            object_score_logits,
            current_out,
        )

    # ------------------------------------------------------------------
    # Collect mode: dump compact per-mask descriptors for verifier training.
    # This code path is disabled unless `collect_enabled` is set.
    # ------------------------------------------------------------------
    def collect_reset(self, video_id, ann_dir, stride=2):
        self.collect_enabled = True
        self.collect_video_id = video_id
        self.collect_stride = max(int(stride), 1)
        self.collect_ann_dir = ann_dir
        self.collect_ann_index = {}
        self.collect_gt_cache = {}
        self.collect_samples = []
        self.collect_image_size = int(self.image_size)
        if ann_dir is not None and os.path.isdir(ann_dir):
            for fn in os.listdir(ann_dir):
                stem, ext = os.path.splitext(fn)
                if ext.lower() == ".png" and stem.isdigit():
                    self.collect_ann_index[int(stem)] = os.path.join(ann_dir, fn)

    def _collect_load_gt(self, frame_idx):
        import numpy as np
        from PIL import Image

        fi = int(frame_idx)
        if fi in self.collect_gt_cache:
            return self.collect_gt_cache[fi]
        path = self.collect_ann_index.get(fi)
        if path is None:
            self.collect_gt_cache[fi] = None
            return None
        # keep only a bounded window in memory
        if len(self.collect_gt_cache) > 64:
            self.collect_gt_cache.clear()
        gt = np.array(Image.open(path).convert("P"))
        self.collect_gt_cache[fi] = gt
        return gt

    @staticmethod
    def _collect_l2(x, eps=1e-6):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    def _collect_descriptors(self, vision_feats, feat_sizes, masks):
        """masks: (N,1,S,S) tensor on GPU. Returns (N, 3*(32+64+256))."""
        out = []
        for lvl, (f, size) in enumerate(zip(vision_feats, feat_sizes)):
            h, w = int(size[0]), int(size[1])
            c = int(f.shape[-1])
            fmap = f.reshape(h, w, c).permute(2, 0, 1).float()  # (C,H,W)
            m = F.interpolate(masks.float(), size=(h, w), mode="area") > 0.5
            mf = m.float()
            cnt = mf.sum((-2, -1)).clamp_min(1.0)
            meanv = (fmap.unsqueeze(0) * mf).sum((-2, -1)) / cnt
            r = 2 if lvl == 0 else 1
            dil = F.max_pool2d(mf, kernel_size=2 * r + 1, stride=1, padding=r) > 0.5
            ring = (dil & (~m)).float()
            cnt2 = ring.sum((-2, -1)).clamp_min(1.0)
            ringv = (fmap.unsqueeze(0) * ring).sum((-2, -1)) / cnt2
            bbox_list = []
            for b in range(mf.shape[0]):
                idx = mf[b, 0].nonzero()
                if idx.numel() == 0:
                    bbox_list.append(meanv[b])
                    continue
                y0 = int(idx[:, 0].min())
                x0 = int(idx[:, 1].min())
                y1 = int(idx[:, 0].max()) + 1
                x1 = int(idx[:, 1].max()) + 1
                bbox_list.append(fmap[:, y0:y1, x0:x1].mean((-2, -1)))
            bboxv = torch.stack(bbox_list, dim=0)
            out.extend([self._collect_l2(meanv), self._collect_l2(ringv), self._collect_l2(bboxv)])
        return torch.cat(out, dim=1)

    @staticmethod
    def _collect_geom(mask):
        idx = mask.nonzero()
        s = float(mask.shape[0])
        if idx.numel() == 0:
            return 0.0, [0.0, 0.0, 0.0, 0.0], [0.0, 0.0]
        y0 = float(idx[:, 0].min()) / s
        x0 = float(idx[:, 1].min()) / s
        y1 = float(idx[:, 0].max() + 1) / s
        x1 = float(idx[:, 1].max() + 1) / s
        area = float(mask.float().mean())
        cy = float(idx[:, 0].float().mean()) / s
        cx = float(idx[:, 1].float().mean()) / s
        return area, [x0, y0, x1, y1], [cx, cy]

    def _collect_step(self, frame_idx, is_init_cond_frame, output_dict, sam_outputs,
                      vision_feats, feat_sizes):
        fi = int(frame_idx)
        obj_id = int(output_dict.get("_obj_id", -1))
        if obj_id < 0:
            return
        if fi != 0 and (fi % self.collect_stride) != 0:
            return
        gt = self._collect_load_gt(fi)
        if gt is None:
            return
        S = self.collect_image_size or int(self.image_size)
        tgt = torch.from_numpy((gt == obj_id).astype("uint8")).cuda()[None, None].float()
        tgt = F.interpolate(tgt, size=(S, S), mode="nearest")[0, 0] > 0.5
        if fi == 0:
            kinds = [(4, tgt)]
        else:
            default = sam_outputs[4].float()[0, 0] > 0
            kinds = [(0, default), (1, tgt)]
            other_ids = [int(i) for i in np.unique(gt) if int(i) > 0 and int(i) != obj_id]
            for oid in other_ids[:2]:
                om = torch.from_numpy((gt == oid).astype("uint8")).cuda()[None, None].float()
                om = F.interpolate(om, size=(S, S), mode="nearest")[0, 0] > 0.5
                kinds.append((2, om))
            if int(default.sum()) > 16:
                di = default.nonzero()
                y0 = int(di[:, 0].min()); x0 = int(di[:, 1].min())
                y1 = int(di[:, 0].max()); x1 = int(di[:, 1].max())
                bh = max(y1 - y0 + 1, 4); bw = max(x1 - x0 + 1, 4)
                best = None
                for sy, sx in ((0.0, 0.6), (0.6, 0.0), (0.0, -0.6), (-0.6, 0.0)):
                    dy = int(round(bh * sy)); dx = int(round(bw * sx))
                    cand = torch.roll(default, shifts=(dy, dx), dims=(0, 1))
                    inter = (cand & tgt).sum().item()
                    union = (cand | tgt).sum().item()
                    iou = inter / max(union, 1)
                    if 0.03 <= iou <= 0.45:
                        if best is None or abs(iou - 0.20) < abs(best[0] - 0.20):
                            best = (iou, cand)
                if best is not None:
                    kinds.append((3, best[1]))
        masks = torch.stack([m.float() for _, m in kinds], dim=0).unsqueeze(1)
        desc = self._collect_descriptors(vision_feats, feat_sizes, masks)
        obj_score = float(sam_outputs[6].max())
        iou_head = float(sam_outputs[2].max())
        desc_cpu = desc.half().cpu().numpy()
        for i, (stype, mask) in enumerate(kinds):
            area, bbox, centroid = self._collect_geom(mask)
            inter = (mask & tgt).sum().item()
            union = (mask | tgt).sum().item()
            self.collect_samples.append({
                "frame": fi, "obj": obj_id, "stype": int(stype),
                "iou": float(inter / max(union, 1)),
                "area": float(area), "bbox": bbox, "centroid": centroid,
                "obj_score": obj_score, "iou_head": iou_head,
                "desc": desc_cpu[i],
            })

    def _collect_candidates(self, re, sam_outputs):
        """Capture the 3 re-detection candidates as hard negatives/positives."""
        fi = int(self._cim_frame_idx) if self._cim_frame_idx is not None else -1
        obj_id = (
            int(self._cim_output_dict.get("_obj_id", -1))
            if self._cim_output_dict is not None
            else -1
        )
        if fi <= 0 or obj_id < 0 or self._collect_vision_feats is None:
            return
        if (fi % self.collect_stride) != 0:
            return
        gt = self._collect_load_gt(fi)
        if gt is None:
            return
        S = self.collect_image_size or int(self.image_size)
        tgt = torch.from_numpy((gt == obj_id).astype("uint8")).cuda()[None, None].float()
        tgt = F.interpolate(tgt, size=(S, S), mode="nearest")[0, 0] > 0.5
        cand = re[1].float()[0] > 0  # (3, S, S)
        if cand.numel() == 0:
            return
        desc = self._collect_descriptors(
            self._collect_vision_feats, self._collect_feat_sizes, cand.unsqueeze(1).float()
        )
        desc_cpu = desc.half().cpu().numpy()
        obj_score = float(sam_outputs[6].max())
        iou_head = float(sam_outputs[2].max())
        for i in range(cand.shape[0]):
            mask = cand[i]
            area, bbox, centroid = self._collect_geom(mask)
            inter = (mask & tgt).sum().item()
            union = (mask | tgt).sum().item()
            self.collect_samples.append({
                "frame": fi, "obj": obj_id, "stype": 5,
                "iou": float(inter / max(union, 1)),
                "area": float(area), "bbox": bbox, "centroid": centroid,
                "obj_score": obj_score, "iou_head": iou_head,
                "desc": desc_cpu[i],
            })

    def collect_dump(self, path):
        import numpy as np

        n = len(self.collect_samples)
        if n == 0:
            return 0
        keys = ("frame", "obj", "stype", "iou", "area", "obj_score", "iou_head")
        arrs = {k: np.array([s[k] for s in self.collect_samples]) for k in keys}
        arrs["bbox"] = np.stack([s["bbox"] for s in self.collect_samples]).astype(np.float32)
        arrs["centroid"] = np.stack([s["centroid"] for s in self.collect_samples]).astype(np.float32)
        arrs["desc"] = np.stack([s["desc"] for s in self.collect_samples]).astype(np.float16)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **arrs)
        self.collect_samples = []
        return n

    # ------------------------------------------------------------------
    # V-CIM: identity-verifier gated recovery.
    # ------------------------------------------------------------------
    def _get_iverlib(self):
        if self._iverlib is None:
            import iver.iverlib as iverlib

            self._iverlib = iverlib
        return self._iverlib

    def _vcim_init_state(self, output_dict, mask_inputs):
        il = self._get_iverlib()
        desc = self._collect_descriptors(
            self._collect_vision_feats, self._collect_feat_sizes, mask_inputs.float()
        )
        area, bbox, cen = self._collect_geom(mask_inputs[0, 0] > 0)
        cim = output_dict.get("_cim", {})
        neg = cim.get("neg")
        neg_protos = (
            neg.detach().float().cpu()
            if neg is not None and neg.numel() > 0
            else None
        )
        output_dict["_vcim"] = {
            "anchors": desc.detach().float().cpu(),
            "anchor_areas": [float(area)],
            "anchor_bboxes": [bbox],
            "anchor_cen": cen,
            "anchor_mask": (mask_inputs[0, 0] > 0).float().cpu(),
            "neg_protos": neg_protos,
            "logs": [],
            "trigger_count": 0,
            "last_area": float(area),
            "v_def": 1.0,
        }

    def _vcim_score_batch(self, descs, st, geoms, kind="default"):
        il = self._get_iverlib()
        anchors = st["anchors"].float().cpu().numpy()
        descs_np = descs.float().cpu().numpy()
        neg = st.get("neg_protos")
        neg_np = neg.numpy() if neg is not None and neg.numel() > 0 else None
        xs = []
        for d, g in zip(descs_np, geoms):
            xs.append(
                np.stack(
                    [
                        il.build_input(d, a, g, il.neg_features(d, a, neg_np))
                        for a in anchors
                    ]
                )
            )
        x = torch.as_tensor(
            np.stack(xs).reshape(-1, il.INPUT_DIM),
            dtype=torch.float32,
            device=descs.device,
        )
        with torch.inference_mode():
            logit, _ = self.vcim_net(x)
        p = torch.sigmoid(logit / max(float(self.vcim_temperature), 1e-3))
        p = p.cpu().numpy().reshape(len(xs), len(anchors))
        return p.max(axis=1)

    def _vcim_step(
        self,
        frame_idx,
        mask_inputs,
        point_inputs,
        is_init_cond_frame,
        output_dict,
        sam_outputs,
        vision_feats,
        feat_sizes,
        pix_feat,
        high_res_features,
    ):
        st = output_dict["_vcim"]
        fi = int(frame_idx)
        if is_init_cond_frame or mask_inputs is not None or point_inputs is not None:
            return sam_outputs
        il = self._get_iverlib()
        default_hi = sam_outputs[4].float()
        default_mask = default_hi[0, 0] > 0
        area = float(default_mask.float().mean())
        prev_area = st.get("last_area")
        st["last_area"] = area
        obj_score = float(sam_outputs[6].max())
        iou_head = float(sam_outputs[2].max())
        anchor_area = float(np.mean(st["anchor_areas"])) if st["anchor_areas"] else 0.0
        _, bbox, cen = self._collect_geom(default_mask)
        geom = il.make_geom(area, anchor_area, bbox, cen, obj_score, iou_head)
        desc_def = self._collect_descriptors(vision_feats, feat_sizes, default_hi > 0)
        desc_np = desc_def[0].float().cpu().numpy()
        anchors_np = st["anchors"].float().cpu().numpy()
        pos16 = (
            float((anchors_np[:, 288:544] @ desc_np[288:544]).max())
            if anchors_np.size
            else 0.0
        )
        negp = st.get("neg_protos")
        neg_max = (
            float((negp.numpy() @ desc_np[288:544]).max())
            if negp is not None and negp.numel() > 0
            else 0.0
        )
        v_def = float(self._vcim_score_batch(desc_def, st, [geom], kind="default")[0])
        st["v_def"] = v_def
        if getattr(self, "verimem_write_enabled", False):
            skip_write = bool(
                not is_init_cond_frame
                and mask_inputs is None
                and point_inputs is None
                and area > 1e-8
                and obj_score > float(self.verimem_write_min_obj)
                and v_def < float(self.verimem_write_tau)
            )
            output_dict["_verimem_skip_write"] = skip_write
        is_empty = bool(float(default_mask.sum()) == 0.0)
        if is_empty or obj_score <= 0:
            st["absent_run"] = int(st.get("absent_run", 0)) + 1
        else:
            st["absent_run"] = 0
        absent_trigger = int(st.get("absent_run", 0)) >= int(
            getattr(self, "verimem_absent_n", 3)
        )
        global_search = bool(
            getattr(self, "verimem_global", False) and absent_trigger
        )
        if getattr(self, "verimem_write_absent", False) and absent_trigger and area > 1e-8:
            output_dict["_verimem_skip_write"] = True
        need = v_def < float(self.vcim_tau_lo)
        if is_empty and obj_score > self.cim_redetect_min_obj:
            need = True
        if absent_trigger:
            need = True
        st.setdefault("timeline", []).append(
            (
                fi,
                round(v_def, 4),
                int(need),
                round(area, 6),
                round(obj_score, 3),
                round(iou_head, 3),
                round(pos16, 4),
                round(neg_max, 4),
            )
        )
        if getattr(self, "vcim_stats_only", False):
            return sam_outputs
        if not need:
            return sam_outputs
        stride = (
            int(getattr(self, "verimem_global_stride", 5))
            if global_search
            else int(self.vcim_stride)
        )
        if fi % max(stride, 1) != 0:
            return sam_outputs
        if int(st.get("trigger_count", 0)) >= int(self.vcim_max_trigger):
            return sam_outputs
        st["trigger_count"] = int(st.get("trigger_count", 0)) + 1
        new = self._vcim_recover(
            fi,
            output_dict,
            sam_outputs,
            vision_feats,
            feat_sizes,
            pix_feat,
            high_res_features,
            geom,
            v_def,
            prev_area,
            anchor_area,
            global_search=global_search,
        )
        if new is not None:
            output_dict["_verimem_skip_write"] = False
            return new
        st["logs"].append(
            {"frame": fi, "event": "recover_reject", "v_def": round(v_def, 4),
             "obj_score": round(obj_score, 3),
             "empty": bool(float(default_mask.sum()) == 0)}
        )
        return sam_outputs

    def _vcim_recover(
        self,
        fi,
        output_dict,
        sam_outputs,
        vision_feats,
        feat_sizes,
        pix_feat,
        high_res_features,
        geom_def,
        v_def,
        prev_area,
        anchor_area,
        global_search=False,
    ):
        il = self._get_iverlib()
        st = output_dict["_vcim"]
        stc = output_dict["_cim"]
        raw = self._cim_raw_hw
        if raw is None:
            return None
        B = raw.shape[1]
        H, W = self._cim_raw_shape
        C = raw.shape[-1]
        feats = raw.permute(1, 2, 0).view(B, C, H, W)
        fn = self._cim_l2(feats)
        anchors = st.get("anchors")
        if (
            global_search
            and getattr(self, "verimem_use_anchors", True)
            and anchors is not None
            and anchors.numel() > 0
        ):
            anc16 = anchors.float().to(feats.device)
            if anc16.shape[1] > 544:
                anc16 = anc16[:, 288:544]
            anc16 = self._cim_l2(anc16)
            map_pos = (
                fn.unsqueeze(1)
                * anc16.view(1, anc16.shape[0], C, 1, 1)
            ).sum(2).max(1).values
        else:
            if stc.get("pos") is None:
                return None
            pos = stc["pos"]
            map_pos = (fn * pos[0].view(1, C, 1, 1)).sum(1)
        neg = stc.get("neg")
        if neg is not None and neg.numel() > 0:
            if neg.dim() == 2:
                neg = neg.unsqueeze(0).expand(B, -1, -1)
            map_neg = (fn.unsqueeze(1) * neg.view(B, -1, C, 1, 1)).sum(2).max(1).values
        else:
            map_neg = torch.zeros_like(map_pos)
        cmap = map_pos - self.cim_map_neg_weight * map_neg
        if global_search:
            win = torch.ones_like(cmap, dtype=torch.bool)
        elif stc.get("last_c") is not None:
            pred = stc["last_c"] + stc.get("vel", torch.zeros_like(stc["last_c"]))
            pred[:, 0] = pred[:, 0].clamp(0, W - 1)
            pred[:, 1] = pred[:, 1].clamp(0, H - 1)
            yy = torch.arange(H, device=cmap.device, dtype=torch.float32).view(1, H, 1)
            xx = torch.arange(W, device=cmap.device, dtype=torch.float32).view(1, 1, W)
            win = ((xx - pred[:, 0].view(B, 1, 1)) ** 2 + (yy - pred[:, 1].view(B, 1, 1)) ** 2) <= float(
                self.cim_redetect_radius
            ) ** 2
        else:
            win = torch.ones_like(cmap, dtype=torch.bool)
        flat = cmap.masked_fill(~win, -10.0).flatten(1)
        peak_val, peak_idx = flat.max(1)
        if float(peak_val[0]) <= 0.0:
            return None
        S = int(self.image_size)
        py = (peak_idx // W).float()
        px = (peak_idx % W).float()
        coords = torch.stack(
            [((px + 0.5) * (S / float(W))), ((py + 0.5) * (S / float(H)))], dim=-1
        )
        point_inputs = {
            "point_coords": coords.unsqueeze(1),
            "point_labels": torch.ones(B, 1, device=coords.device, dtype=torch.int32),
        }
        self._cim_in_redetect = True
        try:
            re = self._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=point_inputs,
                mask_inputs=None,
                high_res_features=high_res_features,
                multimask_output=True,
            )
        finally:
            self._cim_in_redetect = False
        cand = re[1].float()[0] > 0  # (3, S, S)
        if int(cand.reshape(cand.shape[0], -1).any(1).sum()) == 0:
            return None
        default_mask = sam_outputs[4].float()[0, 0] > 0
        iou_with_default = []
        for i in range(cand.shape[0]):
            inter_d = (cand[i] & default_mask).sum().item()
            union_d = (cand[i] | default_mask).sum().item()
            iou_with_default.append(float(inter_d / max(union_d, 1)))
        descs = self._collect_descriptors(
            vision_feats, feat_sizes, cand.unsqueeze(1).float()
        )
        obj_score = float(sam_outputs[6].max())
        geoms = []
        cand_areas = []
        for i in range(cand.shape[0]):
            a, bb, cc = self._collect_geom(cand[i])
            cand_areas.append(float(a))
            geoms.append(
                il.make_geom(a, anchor_area, bb, cc, obj_score, float(re[2][0, i]))
            )
        v_cands = self._vcim_score_batch(descs, st, geoms, kind="candidate")
        best = int(np.argmax(v_cands))
        ratio = None
        if prev_area and prev_area > 0:
            ratio = cand_areas[best] / float(prev_area)
        ok_ratio = ratio is None or (
            self.vcim_min_area_ratio <= ratio <= self.vcim_max_area_ratio
        )
        accept = bool(
            ok_ratio
            and iou_with_default[best] < 0.80
            and float(v_cands[best]) >= float(self.vcim_tau_hi)
            and (float(v_cands[best]) - float(v_def)) >= float(self.vcim_delta)
        )
        st["logs"].append(
            {
                "frame": int(fi),
                "event": "recover",
                "v_def": round(float(v_def), 4),
                "v_cand": [round(float(x), 4) for x in v_cands],
                "best": best,
                "ratio": None if ratio is None else round(float(ratio), 3),
                "iou_default": round(float(iou_with_default[best]), 3),
                "accept": accept,
                "peak": round(float(peak_val[0]), 3),
            }
        )
        if not accept:
            return None
        b = 0
        low_res_masks = re[0][b : b + 1, best].unsqueeze(1)
        high_res_masks = re[1][b : b + 1, best].unsqueeze(1)
        new_outputs = (
            re[0],
            re[1],
            re[2],
            low_res_masks,
            high_res_masks,
            re[5],
            re[6],
        )
        # update long-term anchor bank (verified, diverse)
        new_desc = descs[best].detach().float().cpu()
        anchors = st["anchors"]
        if len(st["anchor_areas"]) > 0:
            ilb = self._get_iverlib()
            sim = max(
                ilb.block_cosine(anchors[j].numpy(), new_desc.numpy())
                for j in range(anchors.shape[0])
            )
            diverse = sim < 0.95
        else:
            diverse = True
        if float(v_cands[best]) >= float(self.vcim_anchor_add) and diverse:
            st["anchors"] = torch.cat([anchors, new_desc.view(1, -1)], dim=0)[
                -int(self.vcim_anchor_max) :
            ]
            st["anchor_areas"].append(cand_areas[best])
            st["anchor_areas"] = st["anchor_areas"][-int(self.vcim_anchor_max) :]
        st["last_area"] = cand_areas[best]
        # update CIM prototypes for future candidate generation
        sel_mask = re[0][b : b + 1, best : best + 1].float()
        cand_feat = self._cim_l2(self._cim_pool(feats, sel_mask))
        if float(re[2][b, best]) > float(self.cim_tau_q):
            stc["pos"] = self._cim_l2(0.8 * stc["pos"] + 0.2 * cand_feat)
            if self.cim_use_anchors:
                stc["anchors"] = torch.cat(
                    [stc["anchors"][b : b + 1], cand_feat], dim=1
                )[:, -self.cim_anchor_max :]
        def_mask = sam_outputs[3]
        def_feat = self._cim_l2(self._cim_pool(feats, def_mask))
        if neg is not None and neg.numel() > 0:
            stc["neg"] = self._cim_l2(
                torch.cat([neg.reshape(-1, C), def_feat.reshape(-1, C)], dim=0)[
                    -self.cim_neg_max :
                ]
            )
            st["neg_protos"] = stc["neg"].detach().float().cpu()
        if getattr(self, "verimem_repair", True):
            non_cond = output_dict.get("non_cond_frame_outputs")
            if non_cond:
                r = int(getattr(self, "num_maskmem", 7)) * int(
                    getattr(self, "memory_temporal_stride_for_eval", 1)
                )
                r = max(r, 2)
                for t in range(int(fi) - r, int(fi) + r + 1):
                    non_cond.pop(t, None)
        return new_outputs

    def _cim_update_motion(self, output_dict, sam_outputs):
        st = output_dict["_cim"]
        m = sam_outputs[3].float()
        B = m.shape[0]
        H, W = self._cim_raw_shape
        mm = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False) > 0
        mm = mm.squeeze(1)
        area = mm.sum((-1, -2)).float().clamp_min(1.0)
        ys = torch.arange(H, device=m.device, dtype=torch.float32).view(1, H, 1)
        xs = torch.arange(W, device=m.device, dtype=torch.float32).view(1, 1, W)
        cy = (mm.float() * ys).sum((-1, -2)) / area
        cx = (mm.float() * xs).sum((-1, -2)) / area
        c = torch.stack([cx, cy], dim=-1)
        if st.get("last_c") is not None:
            st["vel"] = c - st["last_c"]
        st["last_c"] = c
        st["last_area"] = area

    def _cim_redetect(self, output_dict, sam_outputs, pix_feat, high_res_features):
        """Prototype-guided re-detection when the default mask looks wrong."""
        st = output_dict["_cim"]
        raw = self._cim_raw_hw
        if raw is None or st.get("pos") is None:
            return sam_outputs
        B = raw.shape[1]
        H, W = self._cim_raw_shape
        C = raw.shape[-1]
        feats = raw.permute(1, 2, 0).view(B, C, H, W)
        fn = self._cim_l2(feats)
        pos = st["pos"]
        map_pos = (fn * pos[0].view(1, C, 1, 1)).sum(1)
        neg = st["neg"]
        if neg is not None and neg.numel() > 0:
            if neg.dim() == 2:
                neg = neg.unsqueeze(0).expand(B, -1, -1)
            map_neg = (fn.unsqueeze(1) * neg.view(B, -1, C, 1, 1)).sum(2).max(1).values
        else:
            map_neg = torch.zeros_like(map_pos)
        cmap = map_pos - self.cim_map_neg_weight * map_neg
        default_hr = sam_outputs[4].float()
        dm = F.interpolate(default_hr, size=(H, W), mode="bilinear", align_corners=False)
        dm = (dm > 0).float()
        dm_flat = dm.flatten(1).bool()
        cmap_flat = cmap.flatten(1)
        score_list = []
        for b in range(B):
            vals = cmap_flat[b][dm_flat[b]]
            if vals.numel() == 0:
                score_list.append(cmap_flat.new_full((1,), -1.0))
            else:
                k = max(int(vals.numel() * 0.2), 1)
                score_list.append(vals.topk(k).values.mean().view(1))
        score_default_map = torch.cat(score_list)
        if st.get("last_c") is not None:
            pred = st["last_c"] + st.get("vel", torch.zeros_like(st["last_c"]))
            pred[:, 0] = pred[:, 0].clamp(0, W - 1)
            pred[:, 1] = pred[:, 1].clamp(0, H - 1)
            yy = torch.arange(H, device=cmap.device, dtype=torch.float32).view(1, H, 1)
            xx = torch.arange(W, device=cmap.device, dtype=torch.float32).view(1, 1, W)
            win = (
                (xx - pred[:, 0].view(B, 1, 1)) ** 2
                + (yy - pred[:, 1].view(B, 1, 1)) ** 2
            ) <= float(self.cim_redetect_radius) ** 2
        else:
            win = torch.ones_like(cmap, dtype=torch.bool)
        cmap_win = cmap.masked_fill(~win, -10.0)
        flat = cmap_win.flatten(1)
        peak_val, peak_idx = flat.max(1)
        if st.get("last_c") is not None:
            py0 = (peak_idx // W).float()
            px0 = (peak_idx % W).float()
            predc = st["last_c"] + st.get("vel", torch.zeros_like(st["last_c"]))
            mot = torch.sqrt((px0 - predc[:, 0]) ** 2 + (py0 - predc[:, 1]) ** 2)
        else:
            mot = torch.zeros(B, device=cmap.device)
        if bool((score_default_map >= self.cim_redetect_tau_low).all()) and bool(
            ((peak_val - score_default_map) < self.cim_redetect_tau_gap).all()
        ):
            return sam_outputs
        if int(st.get("redetect_count", 0)) >= int(self.cim_redetect_max):
            return sam_outputs
        def_mask = sam_outputs[3]
        default_feat = self._cim_l2(self._cim_pool(feats, def_mask))
        d_pos = (default_feat * pos).sum(-1)
        if (
            getattr(self, "cim_use_anchors", False)
            and st.get("anchors") is not None
            and st["anchors"].numel() > 0
        ):
            d_pos = torch.max(
                d_pos,
                (default_feat.unsqueeze(2) * st["anchors"].unsqueeze(1))
                .sum(-1)
                .max(-1)
                .values,
            )
        if neg is not None and neg.numel() > 0:
            d_neg = (
                (default_feat.unsqueeze(2) * neg.unsqueeze(1)).sum(-1).max(-1).values
            )
        else:
            d_neg = torch.zeros_like(d_pos)
        d_score = (
            sam_outputs[2].max(-1).values
            + self.cim_lambda_pos * d_pos
            - self.cim_lambda_neg * d_neg
        )
        py = (peak_idx // W).float()
        px = (peak_idx % W).float()
        coords = torch.stack([(px + 0.5) * 16.0, (py + 0.5) * 16.0], dim=-1)
        point_inputs = {
            "point_coords": coords.unsqueeze(1),
            "point_labels": torch.ones(B, 1, device=coords.device, dtype=torch.int32),
        }
        self._cim_in_redetect = True
        try:
            re = self._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=point_inputs,
                mask_inputs=None,
                high_res_features=high_res_features,
                multimask_output=True,
            )
        finally:
            self._cim_in_redetect = False
        if getattr(self, "cim_multiscale_candidate", False):
            S = int(self.image_size)
            extra_lows, extra_highs, extra_ious = [], [], []
            for lvl in [1, 0]:
                f = self._collect_vision_feats[lvl]
                size = self._collect_feat_sizes[lvl]
                h, w = int(size[0]), int(size[1])
                c = int(f.shape[-1])
                fmap = f.reshape(h, w, B, c).permute(2, 3, 0, 1).float()
                fn = self._cim_l2(fmap)
                p = st["pos_lvls"][lvl].view(1, c, 1, 1)
                cmap = (fn * p).sum(1)
                kk = min(2, h * w)
                topk = torch.topk(cmap.flatten(1), kk, dim=1)
                self._cim_in_redetect = True
                try:
                    for q in range(kk):
                        idx = topk.indices[:, q]
                        py = (idx // w).float()
                        px = (idx % w).float()
                        coords2 = torch.stack(
                            [(px + 0.5) * (S / float(w)), (py + 0.5) * (S / float(h))],
                            dim=-1,
                        )
                        pi2 = {
                            "point_coords": coords2.unsqueeze(1),
                            "point_labels": torch.ones(
                                B, 1, device=coords2.device, dtype=torch.int32
                            ),
                        }
                        r2 = self._forward_sam_heads(
                            backbone_features=pix_feat,
                            point_inputs=pi2,
                            mask_inputs=None,
                            high_res_features=high_res_features,
                            multimask_output=True,
                        )
                        extra_lows.append(r2[0])
                        extra_highs.append(r2[1])
                        extra_ious.append(r2[2])
                finally:
                    self._cim_in_redetect = False
            if extra_lows:
                re = (
                    torch.cat([re[0]] + extra_lows, dim=1),
                    torch.cat([re[1]] + extra_highs, dim=1),
                    torch.cat([re[2]] + extra_ious, dim=1),
                    re[3],
                    re[4],
                    re[5],
                    re[6],
                )
        if getattr(self, "collect_enabled", False) and getattr(self, "collect_candidates", False):
            self._collect_candidates(re, sam_outputs)
        if getattr(self, "collect_enabled", False) and getattr(self, "collect_no_switch", False):
            return sam_outputs
        if getattr(self, "cim_template_candidate", False):
            vst = output_dict.get("_vcim", {})
            am = vst.get("anchor_mask")
            if am is not None:
                S = int(self.image_size)
                am = am.float().to(pix_feat.device)
                _, _, acen = self._collect_geom(am > 0)
                cx = acen[0] * S
                cy = acen[1] * S
                px, py = coords[0].tolist()
                tx = 2.0 * (px - cx) / S
                ty = 2.0 * (py - cy) / S
                theta = torch.tensor(
                    [[[1.0, 0.0, tx], [0.0, 1.0, ty]]],
                    device=am.device,
                    dtype=torch.float32,
                )
                grid = F.affine_grid(theta, (1, 1, S, S), align_corners=False)
                tmpl = (
                    F.grid_sample(
                        am[None, None], grid, align_corners=False, mode="bilinear"
                    )[0, 0]
                    > 0.5
                )
                r2 = self._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs=None,
                    mask_inputs=tmpl[None, None].float(),
                    high_res_features=high_res_features,
                    multimask_output=False,
                )
                re = (
                    torch.cat([re[0], r2[0]], dim=1),
                    torch.cat([re[1], r2[1]], dim=1),
                    torch.cat([re[2], r2[2]], dim=1),
                    re[3],
                    re[4],
                    re[5],
                    re[6],
                )
        if getattr(self, "cim_refine_candidate", False):
            lows, highs = [], []
            for k in range(re[1].shape[1]):
                m = re[1][:, k].float()
                r2 = self._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs=None,
                    mask_inputs=m.unsqueeze(1),
                    high_res_features=high_res_features,
                    multimask_output=False,
                )
                lows.append(r2[0][:, 0])
                highs.append(r2[1][:, 0])
            re = (
                torch.stack(lows, dim=1),
                torch.stack(highs, dim=1),
                re[2],
                re[3],
                re[4],
                re[5],
                re[6],
            )
        re_low = re[0]
        cand = self._cim_l2(self._cim_pool(feats, re_low))
        s_pos = (cand * pos).sum(-1)
        if (
            getattr(self, "cim_use_anchors", False)
            and st.get("anchors") is not None
            and st["anchors"].numel() > 0
        ):
            s_pos = torch.max(
                s_pos,
                (cand.unsqueeze(2) * st["anchors"].unsqueeze(1)).sum(-1).max(-1).values,
            )
        if neg is not None and neg.numel() > 0:
            s_neg = (cand.unsqueeze(2) * neg.unsqueeze(1)).sum(-1).max(-1).values
        else:
            s_neg = torch.zeros_like(s_pos)
        re_scores = re[2] + self.cim_lambda_pos * s_pos - self.cim_lambda_neg * s_neg
        p0 = st.get("p0", pos)
        s_p0_all = (cand * p0).sum(-1)
        valid = torch.ones_like(re_scores, dtype=torch.bool)
        if st.get("last_area") is not None:
            cand_area = (
                F.interpolate(
                    re_low.float(), size=(H, W), mode="bilinear", align_corners=False
                )
                > 0
            ).float().sum((-1, -2))
            ratio = cand_area / st["last_area"].view(B, 1).clamp_min(1.0)
            valid = valid & (ratio >= self.cim_redetect_min_area_ratio) & (
                ratio <= self.cim_redetect_max_area_ratio
            )
        valid = valid & (s_p0_all >= self.cim_redetect_min_p0)
        valid = valid & (mot.view(B, 1) <= self.cim_redetect_max_motion)
        empty_b = dm_flat.sum(-1) == 0
        obj_ok = sam_outputs[6].max(-1).values > self.cim_redetect_min_obj
        gate_b = torch.where(empty_b, obj_ok, score_default_map >= self.cim_redetect_min_md)
        gate_c = (s_neg <= self.cim_redetect_max_neg) | empty_b.view(B, 1)
        valid = valid & gate_b.view(B, 1) & gate_c
        if getattr(self, "cim_raw_candidates", False):
            # Candidate-proposal mode: bypass area/negative/motion gates and let
            # the verifier decide. Keep only the object-presence gate.
            valid = gate_b.view(B, 1)
        re_scores = re_scores.masked_fill(~valid, -1e4)
        best = torch.argmax(re_scores, dim=-1)
        st["redetect_count"] = int(st.get("redetect_count", 0)) + 1
        p0 = st.get("p0", pos)
        d_p0 = (default_feat * p0).sum(-1)
        s_p0 = (cand * p0).sum(-1)
        if st.get("last_c") is not None and peak_idx.numel() > 0:
            py0 = (peak_idx // W).float()
            px0 = (peak_idx % W).float()
            predc = st["last_c"] + st.get("vel", torch.zeros_like(st["last_c"]))
            mot = torch.sqrt((px0 - predc[:, 0]) ** 2 + (py0 - predc[:, 1]) ** 2)
        else:
            mot = torch.zeros(B, device=re_scores.device)
        switch_gain = float(re_scores[0, best[0]] - d_score[0])
        v_def = None
        v_cand = None
        sel_score = None
        veto = False
        would_switch = switch_gain > float(self.cim_switch_margin)
        want_veto = bool(
            getattr(self, "vcim_enabled", False)
            and getattr(self, "vcim_veto", False)
            and would_switch
        )
        raw_switch = bool(getattr(self, "cim_raw_candidates", False))
        want_accept = bool(
            getattr(self, "vcim_enabled", False)
            and float(getattr(self, "vcim_accept_tau", -1.0)) >= 0
            and (would_switch or raw_switch)
        )
        if (
            getattr(self, "cim_selector", False)
            and want_accept
            and "_vcim" in output_dict
        ):
            try:
                il = self._get_iverlib()
                st_v = output_dict["_vcim"]
                anchor_area_v = (
                    float(np.mean(st_v["anchor_areas"]))
                    if st_v["anchor_areas"]
                    else 0.0
                )
                anchor_desc = st_v["anchors"][0].float().cpu().numpy()
                ac = np.asarray(
                    st_v.get("anchor_cen", [0.5, 0.5]), dtype=np.float32
                )
                negp = st_v.get("neg_protos")
                neg_np = (
                    negp.numpy()
                    if negp is not None and negp.numel() > 0
                    else None
                )
                N = int(re[1].shape[1])
                masks_all = re[1][0].float() > 0
                descs_all = self._collect_descriptors(
                    self._collect_vision_feats,
                    self._collect_feat_sizes,
                    masks_all.unsqueeze(1).float(),
                )
                geoms_all = []
                areas_all = []
                bboxes_all = []
                cens_all = []
                for kk in range(N):
                    a, bb, cc = self._collect_geom(masks_all[kk])
                    areas_all.append(a)
                    bboxes_all.append(bb)
                    cens_all.append(cc)
                    geoms_all.append(
                        il.make_geom(
                            a,
                            anchor_area_v,
                            bb,
                            cc,
                            float(sam_outputs[6].max()),
                            float(re[2][0, kk]),
                        )
                    )
                v_all = self._vcim_score_batch(
                    descs_all, st_v, geoms_all, kind="candidate"
                )
                sel_all = []
                for kk in range(N):
                    dn = descs_all[kk].detach().float().cpu().numpy().reshape(-1)
                    p0 = float(il.block_cosine(dn, anchor_desc))
                    neg_max = float(il.neg_features(dn, anchor_desc, neg_np)[0])
                    rr = float(areas_all[kk] / max(anchor_area_v, 1e-8))
                    lr = float(np.log(max(rr, 1e-8)))
                    bw = float(bboxes_all[kk][2] - bboxes_all[kk][0])
                    bh = float(bboxes_all[kk][3] - bboxes_all[kk][1])
                    dist = float(
                        np.sqrt(
                            (cens_all[kk][0] - ac[0]) ** 2
                            + (cens_all[kk][1] - ac[1]) ** 2
                        )
                    )
                    ff = np.array(
                        [
                            float(v_all[kk]),
                            lr,
                            abs(lr),
                            float(np.log10(max(areas_all[kk], 1e-8))),
                            float(sam_outputs[6].max()),
                            float(re[2][0, kk]),
                            p0,
                            neg_max,
                            float(np.log(max(bw, 1e-8))),
                            float(np.log(max(bh, 1e-8))),
                            dist,
                        ],
                        dtype=np.float32,
                    )
                    z = (ff - self.cim_selector_mean) / self.cim_selector_scale
                    sel_all.append(
                        float(
                            1.0
                            / (
                                1.0
                                + np.exp(
                                    -(float(z @ self.cim_selector_coef)
                                      + self.cim_selector_intercept)
                                )
                            )
                        )
                    )
                bi = int(np.argmax(np.asarray(sel_all)))
                best = torch.tensor([bi], device=re_scores.device, dtype=torch.long)
                switch_gain = float(re_scores[0, bi] - d_score[0])
            except Exception as exc:
                print(
                    f"[cim-selector] failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        if (want_veto or want_accept) and "_vcim" in output_dict:
            try:
                il = self._get_iverlib()
                st_v = output_dict["_vcim"]
                anchor_area_v = (
                    float(np.mean(st_v["anchor_areas"])) if st_v["anchor_areas"] else 0.0
                )
                if want_veto:
                    default_hi = sam_outputs[4].float()
                    desc_v = self._collect_descriptors(
                        self._collect_vision_feats,
                        self._collect_feat_sizes,
                        default_hi > 0,
                    )
                    area_v, bbox_v, cen_v = self._collect_geom(default_hi[0, 0] > 0)
                    geom_v = il.make_geom(
                        area_v,
                        anchor_area_v,
                        bbox_v,
                        cen_v,
                        float(sam_outputs[6].max()),
                        float(sam_outputs[2].max()),
                    )
                    v_def = float(
                        self._vcim_score_batch(desc_v, st_v, [geom_v], kind="default")[0]
                    )
                    if v_def >= float(self.vcim_veto_tau):
                        veto = True
                if want_accept:
                    mask_c = re[1][0, best[0]].float() > 0
                    desc_c = self._collect_descriptors(
                        self._collect_vision_feats,
                        self._collect_feat_sizes,
                        mask_c[None, None].float(),
                    )
                    area_c, bbox_c, cen_c = self._collect_geom(mask_c)
                    geom_c = il.make_geom(
                        area_c,
                        anchor_area_v,
                        bbox_c,
                        cen_c,
                        float(sam_outputs[6].max()),
                        float(re[2][0, best[0]]),
                    )
                    v_cand = float(
                        self._vcim_score_batch(
                            desc_c, st_v, [geom_c], kind="candidate"
                        )[0]
                    )
                    if v_cand < float(self.vcim_accept_tau):
                        veto = True
                    if getattr(self, "cim_selector", False):
                        anchor_desc = st_v["anchors"][0].float().cpu().numpy()
                        ac = np.asarray(
                            st_v.get("anchor_cen", [0.5, 0.5]), dtype=np.float32
                        )
                        negp = st_v.get("neg_protos")
                        neg_np = (
                            negp.numpy()
                            if negp is not None and negp.numel() > 0
                            else None
                        )
                        desc_np = (
                            desc_c.detach().float().cpu().numpy().reshape(-1)
                        )
                        p0 = float(il.block_cosine(desc_np, anchor_desc))
                        neg_max = float(
                            il.neg_features(desc_np, anchor_desc, neg_np)[0]
                        )
                        sel_ratio = float(area_c / max(anchor_area_v, 1e-8))
                        lr = float(np.log(max(sel_ratio, 1e-8)))
                        bw = float(bbox_c[2] - bbox_c[0])
                        bh = float(bbox_c[3] - bbox_c[1])
                        dist = float(
                            np.sqrt((cen_c[0] - ac[0]) ** 2 + (cen_c[1] - ac[1]) ** 2)
                        )
                        ff = np.array(
                            [
                                v_cand,
                                lr,
                                abs(lr),
                                float(np.log10(max(area_c, 1e-8))),
                                float(sam_outputs[6].max()),
                                float(re[2][0, best[0]]),
                                p0,
                                neg_max,
                                float(np.log(max(bw, 1e-8))),
                                float(np.log(max(bh, 1e-8))),
                                dist,
                            ],
                            dtype=np.float32,
                        )
                        z = (ff - self.cim_selector_mean) / self.cim_selector_scale
                        sel_score = float(
                            1.0
                            / (
                                1.0
                                + np.exp(
                                    -(float(z @ self.cim_selector_coef)
                                      + self.cim_selector_intercept)
                                )
                            )
                        )
                        veto = sel_score < float(self.cim_selector_tau)
                    if not veto and int(getattr(self, "cim_confirm_w", 0)) > 1:
                        pc = st.get("pending_cand")
                        frame_i = int(self._cim_frame_idx)
                        gap = int(getattr(self, "cim_confirm_gap", 4))
                        if (
                            pc is not None
                            and frame_i - pc["frame"] <= gap
                            and 0.5 <= area_c / max(pc["area"], 1e-8) <= 2.0
                            and float(
                                np.hypot(
                                    cen_c[0] - pc["cen"][0],
                                    cen_c[1] - pc["cen"][1],
                                )
                            )
                            <= 0.2
                        ):
                            pc["count"] = int(pc["count"]) + 1
                            pc["frame"] = frame_i
                            pc["area"] = area_c
                            pc["cen"] = (cen_c[0], cen_c[1])
                            st["pending_cand"] = pc
                            if int(pc["count"]) < int(self.cim_confirm_w):
                                veto = True
                            else:
                                st["pending_cand"] = None
                        else:
                            st["pending_cand"] = {
                                "frame": frame_i,
                                "count": 1,
                                "area": area_c,
                                "cen": (cen_c[0], cen_c[1]),
                            }
                            veto = True
            except Exception as exc:
                print(
                    f"[vcim-veto] frame {self._cim_frame_idx} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        st["logs"].append(
            {
                "frame": int(self._cim_frame_idx if self._cim_frame_idx is not None else -1),
                "event": "redetect",
                "score_default": round(float(d_score[0]), 4),
                "score_redetect": round(float(re_scores[0, best[0]]), 4),
                "switch_gain": round(switch_gain, 4),
                "accept": bool(would_switch),
                "v_def": None if v_def is None else round(v_def, 4),
                "v_cand": None if v_cand is None else round(v_cand, 4),
                "sel_score": None if sel_score is None else round(sel_score, 4),
                "veto": bool(veto),
                "map_default": round(float(score_default_map[0]), 4),
                "map_peak": round(float(peak_val[0]), 4),
                "p0_default": round(float(d_p0[0]), 4),
                "p0_redetect": round(float(s_p0[0, best[0]]), 4),
                "neg_default": round(float(d_neg[0]), 4),
                "neg_redetect": round(float(s_neg[0, best[0]]), 4),
                "motion_dist": round(float(mot[0]), 2),
                "empty_run": int(st.get("empty_run", 0)),
                "area_ratio": round(float(ratio[0, best[0]]), 3) if st.get("last_area") is not None else -1,
                "obj_score": round(float(sam_outputs[6].max()), 3),
            }
        )
        if switch_gain <= float(self.cim_switch_margin) and not raw_switch:
            return sam_outputs
        if veto:
            st_v = output_dict.get("_vcim")
            if st_v is not None:
                st_v.setdefault("logs", []).append(
                    {
                        "frame": int(
                            self._cim_frame_idx
                            if self._cim_frame_idx is not None
                            else -1
                        ),
                        "event": "veto",
                        "v_def": None if v_def is None else round(float(v_def), 4),
                    }
                )
            return sam_outputs
        batch_inds = torch.arange(B, device=re_low.device)
        low_res_masks = re[0][batch_inds, best].unsqueeze(1)
        high_res_masks = re[1][batch_inds, best].unsqueeze(1)
        new_outputs = (
            re[0],
            re[1],
            re[2],
            low_res_masks,
            high_res_masks,
            re[5],
            re[6],
        )
        new_feat = cand[0, best[0] : best[0] + 1]
        d_new = float(s_pos[0, best[0]] - s_neg[0, best[0]])
        if float(re[2][0, best[0]]) > self.cim_tau_q and d_new > 0:
            st["pos"] = self._cim_l2(0.8 * st["pos"] + 0.2 * new_feat.unsqueeze(0))
            if self.cim_use_anchors:
                st["anchors"] = torch.cat(
                    [st["anchors"], new_feat.unsqueeze(1)], dim=1
                )[:, -self.cim_anchor_max :]
            if float(d_neg[0]) > 0.0:
                st["neg"] = self._cim_l2(
                    torch.cat([st["neg"], default_feat.reshape(-1, C)], dim=0)
                    if st["neg"] is not None and st["neg"].numel() > 0
                    else default_feat.reshape(-1, C)
                )[-self.cim_neg_max :]
        if getattr(self, "cim_raw_repair", False):
            non_cond = output_dict.get("non_cond_frame_outputs")
            if non_cond:
                rr = int(getattr(self, "num_maskmem", 7)) * int(
                    getattr(self, "memory_temporal_stride_for_eval", 1)
                )
                rr = max(rr, 2)
                fi = int(
                    self._cim_frame_idx if self._cim_frame_idx is not None else -1
                )
                for t in range(fi - rr, fi + rr + 1):
                    non_cond.pop(t, None)
        return new_outputs


class SAM2VideoPredictorVOS(SAM2VideoPredictor):
    """Optimized for the VOS setting"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._compile_all_components()

    def _compile_all_components(self):
        print("Compiling all components for VOS setting. First time may be very slow.")
        self.memory_encoder.forward = torch.compile(
            self.memory_encoder.forward,
            mode="max-autotune",
            fullgraph=True,
            dynamic=False,
        )

        # self.memory_attention.forward = torch.compile(
        #     self.memory_attention.forward,
        #     mode="max-autotune",
        #     fullgraph=True,
        #     dynamic=True,  # Num. of memories varies
        # )

        self.sam_prompt_encoder.forward = torch.compile(
            self.sam_prompt_encoder.forward,
            mode="max-autotune",
            fullgraph=True,
            dynamic=False,  # Accuracy regression on True
        )

        self.sam_mask_decoder.forward = torch.compile(
            self.sam_mask_decoder.forward,
            mode="max-autotune",
            fullgraph=True,
            dynamic=False,  # Accuracy regression on True
        )

    def forward_image(self, img_batch: torch.Tensor):
        """
        Identical to the corresponding method in the parent (SAM2VideoPredictor), but
        cloning the backbone features and pos encoding to enable compilation.
        """
        backbone_out = self.image_encoder(img_batch)
        if self.use_high_res_features_in_sam:
            # precompute projected level 0 and level 1 features in SAM decoder
            # to avoid running it again on every SAM click
            backbone_out["backbone_fpn"][0] = self.sam_mask_decoder.conv_s0(
                backbone_out["backbone_fpn"][0]
            )
            backbone_out["backbone_fpn"][1] = self.sam_mask_decoder.conv_s1(
                backbone_out["backbone_fpn"][1]
            )
        # Clone to help torch.compile
        for i in range(len(backbone_out["backbone_fpn"])):
            backbone_out["backbone_fpn"][i] = backbone_out["backbone_fpn"][i].clone()
            backbone_out["vision_pos_enc"][i] = backbone_out["vision_pos_enc"][
                i
            ].clone()
        return backbone_out

    def _forward_sam_heads(
        self,
        backbone_features,
        point_inputs=None,
        mask_inputs=None,
        high_res_features=None,
        multimask_output=False,
    ):
        """
        Identical to the corresponding method in the parent (SAM2VideoPredictor), but
        cloning the outputs of prompt_encoder and mask_decoder to enable compilation.
        """
        B = backbone_features.size(0)
        device = backbone_features.device
        assert backbone_features.size(1) == self.sam_prompt_embed_dim
        assert backbone_features.size(2) == self.sam_image_embedding_size
        assert backbone_features.size(3) == self.sam_image_embedding_size

        # a) Handle point prompts
        if point_inputs is not None:
            sam_point_coords = point_inputs["point_coords"]
            sam_point_labels = point_inputs["point_labels"]
            assert sam_point_coords.size(0) == B and sam_point_labels.size(0) == B
        else:
            # If no points are provide, pad with an empty point (with label -1)
            sam_point_coords = torch.zeros(B, 1, 2, device=device)
            sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)

        # b) Handle mask prompts
        if mask_inputs is not None:
            # If mask_inputs is provided, downsize it into low-res mask input if needed
            # and feed it as a dense mask prompt into the SAM mask encoder
            assert len(mask_inputs.shape) == 4 and mask_inputs.shape[:2] == (B, 1)
            if mask_inputs.shape[-2:] != self.sam_prompt_encoder.mask_input_size:
                sam_mask_prompt = F.interpolate(
                    mask_inputs.float(),
                    size=self.sam_prompt_encoder.mask_input_size,
                    align_corners=False,
                    mode="bilinear",
                    antialias=True,  # use antialias for downsampling
                )
            else:
                sam_mask_prompt = mask_inputs
        else:
            # Otherwise, simply feed None (and SAM's prompt encoder will add
            # a learned `no_mask_embed` to indicate no mask input in this case).
            sam_mask_prompt = None

        sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
            points=(sam_point_coords, sam_point_labels),
            boxes=None,
            masks=sam_mask_prompt,
        )
        # Clone image_pe and the outputs of sam_prompt_encoder
        # to enable compilation
        sparse_embeddings = sparse_embeddings.clone()
        dense_embeddings = dense_embeddings.clone()
        image_pe = self.sam_prompt_encoder.get_dense_pe().clone()
        (
            low_res_multimasks,
            ious,
            sam_output_tokens,
            object_score_logits,
        ) = self.sam_mask_decoder(
            image_embeddings=backbone_features,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
            repeat_image=False,  # the image is already batched
            high_res_features=high_res_features,
        )
        # Clone the output of sam_mask_decoder
        # to enable compilation
        low_res_multimasks = low_res_multimasks.clone()
        ious = ious.clone()
        sam_output_tokens = sam_output_tokens.clone()
        object_score_logits = object_score_logits.clone()

        if self.pred_obj_scores:
            is_obj_appearing = object_score_logits > 0

            # Mask used for spatial memories is always a *hard* choice between obj and no obj,
            # consistent with the actual mask prediction
            low_res_multimasks = torch.where(
                is_obj_appearing[:, None, None],
                low_res_multimasks,
                NO_OBJ_SCORE,
            )

        # convert masks from possibly bfloat16 (or float16) to float32
        # (older PyTorch versions before 2.1 don't support `interpolate` on bf16)
        low_res_multimasks = low_res_multimasks.float()
        high_res_multimasks = F.interpolate(
            low_res_multimasks,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        sam_output_token = sam_output_tokens[:, 0]
        if multimask_output:
            # take the best mask prediction (with the highest IoU estimation)
            best_iou_inds = torch.argmax(ious, dim=-1)
            if getattr(self, "cim_enabled", False) and (
                not self.pred_obj_scores or bool((object_score_logits > 0).all())
            ):
                best_iou_inds = self._cim_maybe_select(
                    best_iou_inds, low_res_multimasks, ious
                )
            batch_inds = torch.arange(B, device=device)
            low_res_masks = low_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            high_res_masks = high_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            if sam_output_tokens.size(1) > 1:
                sam_output_token = sam_output_tokens[batch_inds, best_iou_inds]
        else:
            low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks

        # Extract object pointer from the SAM output token (with occlusion handling)
        obj_ptr = self.obj_ptr_proj(sam_output_token)
        if self.pred_obj_scores:
            # Allow *soft* no obj ptr, unlike for masks
            if self.soft_no_obj_ptr:
                lambda_is_obj_appearing = object_score_logits.sigmoid()
            else:
                lambda_is_obj_appearing = is_obj_appearing.float()

            if self.fixed_no_obj_ptr:
                obj_ptr = lambda_is_obj_appearing * obj_ptr
            obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

        return (
            low_res_multimasks,
            high_res_multimasks,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        )

    def _encode_new_memory(
        self,
        current_vision_feats,
        feat_sizes,
        pred_masks_high_res,
        object_score_logits,
        is_mask_from_pts,
    ):
        """
        Identical to the corresponding method in the parent (SAM2VideoPredictor), but
        cloning the memories and their pos enc to enable compilation.
        """
        B = current_vision_feats[-1].size(1)  # batch size on this frame
        C = self.hidden_dim
        H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
        # top-level feature, (HW)BC => BCHW
        pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
        if self.non_overlap_masks_for_mem_enc and not self.training:
            # optionally, apply non-overlapping constraints to the masks (it's applied
            # in the batch dimension and should only be used during eval, where all
            # the objects come from the same video under batch size 1).
            pred_masks_high_res = self._apply_non_overlapping_constraints(
                pred_masks_high_res
            )
        # scale the raw mask logits with a temperature before applying sigmoid
        binarize = self.binarize_mask_from_pts_for_mem_enc and is_mask_from_pts
        if binarize and not self.training:
            mask_for_mem = (pred_masks_high_res > 0).float()
        else:
            # apply sigmoid on the raw mask logits to turn them into range (0, 1)
            mask_for_mem = torch.sigmoid(pred_masks_high_res)
        # apply scale and bias terms to the sigmoid probabilities
        if self.sigmoid_scale_for_mem_enc != 1.0:
            mask_for_mem = mask_for_mem * self.sigmoid_scale_for_mem_enc
        if self.sigmoid_bias_for_mem_enc != 0.0:
            mask_for_mem = mask_for_mem + self.sigmoid_bias_for_mem_enc
        maskmem_out = self.memory_encoder(
            pix_feat, mask_for_mem, skip_mask_sigmoid=True  # sigmoid already applied
        )
        # Clone the feats and pos_enc to enable compilation
        maskmem_features = maskmem_out["vision_features"].clone()
        maskmem_pos_enc = [m.clone() for m in maskmem_out["vision_pos_enc"]]
        # add a no-object embedding to the spatial memory to indicate that the frame
        # is predicted to be occluded (i.e. no object is appearing in the frame)
        if self.no_obj_embed_spatial is not None:
            is_obj_appearing = (object_score_logits > 0).float()
            maskmem_features += (
                1 - is_obj_appearing[..., None, None]
            ) * self.no_obj_embed_spatial[..., None, None].expand(
                *maskmem_features.shape
            )

        return maskmem_features, maskmem_pos_enc


