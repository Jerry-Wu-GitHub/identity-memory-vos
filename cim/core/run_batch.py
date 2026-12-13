import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, argparse, glob, json, time
import numpy as np
import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)
from PIL import Image

_sam2_src = os.environ.get('SAM2_SRC', '')
if _sam2_src:
    sys.path.insert(0, _sam2_src)
from sam2.build_sam import build_sam2_video_predictor


def load_frame_names(vdir):
    fs = [p for p in os.listdir(vdir) if os.path.splitext(p)[1].lower() in ('.jpg', '.jpeg', '.png')]
    fs.sort(key=lambda p: int(os.path.splitext(p)[0]))
    return fs


def run_video(predictor, video, args):
    vdir = os.path.join(args.video_dir, video)
    adir = os.path.join(args.ann_dir, video)
    odir = os.path.join(args.out_dir, video)
    os.makedirs(odir, exist_ok=True)
    frames = load_frame_names(vdir)
    mask0 = np.array(Image.open(os.path.join(adir, '00000.png')))
    ids = [int(i) for i in np.unique(mask0) if i > 0]
    state = predictor.init_state(video_path=vdir, async_loading_frames=False)
    h, w = state['video_height'], state['video_width']
    if args.collect:
        predictor.collect_reset(video, adir, args.collect_stride)
    for oid in ids:
        predictor.add_new_mask(state, frame_idx=0, obj_id=oid, mask=(mask0 == oid))
    if args.comp_dir:
        cpath = os.path.join(args.comp_dir, video + '.json')
        if os.path.exists(cpath):
            comp = json.load(open(cpath))
            for oid, masks in comp.items():
                predictor.set_cim_competitor_masks(state, int(oid), [np.array(m) for m in masks])
    if args.dtype == 'bf16':
        ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    elif args.dtype == 'fp16':
        ctx = torch.autocast(device_type='cuda', dtype=torch.float16)
    else:
        import contextlib
        ctx = contextlib.nullcontext()
    outs = {}
    with torch.inference_mode(), ctx:
        for idx, obj_ids, logits in predictor.propagate_in_video(state):
            if args.save_masks:
                outs[idx] = logits.float()
    if args.collect:
        cpath = os.path.join(args.collect_dir, video + '.npz')
        ncol = predictor.collect_dump(cpath)
        print(f"[collect] {video} samples={ncol}", flush=True)
    n = len(ids)
    for idx, scores in outs.items():
        if scores.shape[0] > 1:
            scores = predictor._apply_non_overlapping_constraints(scores)
        m = np.zeros((h, w), dtype=np.uint8)
        for j in range(scores.shape[0]):
            m[(scores[j, 0] > 0).cpu().numpy()] = ids[j]
        Image.fromarray(m).save(os.path.join(odir, f"{idx:05d}.png"))
    if args.cim:
        logs = {}
        for oid in ids:
            oi = predictor._obj_id_to_idx(state, oid)
            od = state['output_dict_per_obj'][oi]
            logs[str(oid)] = od.get('_cim', {}).get('logs', [])
        os.makedirs(os.path.join(args.out_dir, '_cim_logs'), exist_ok=True)
        json.dump(logs, open(os.path.join(args.out_dir, '_cim_logs', video + '.json'), 'w'), indent=1)
        pres = {}
        for oid in ids:
            oi = predictor._obj_id_to_idx(state, oid)
            od = state['output_dict_per_obj'][oi]
            pres[str(oid)] = od.get('_cim', {}).get('presence', [])
        json.dump(pres, open(os.path.join(args.out_dir, '_cim_logs', video + '_presence.json'), 'w'))
    if args.vcim:
        vlogs = {}
        for oid in ids:
            oi = predictor._obj_id_to_idx(state, oid)
            od = state['output_dict_per_obj'][oi]
            vst = od.get('_vcim', {})
            vlogs[str(oid)] = {
                'logs': vst.get('logs', []),
                'timeline': vst.get('timeline', []),
                'anchor_areas': vst.get('anchor_areas', []),
            }
        os.makedirs(os.path.join(args.out_dir, '_vcim_logs'), exist_ok=True)
        json.dump(vlogs, open(os.path.join(args.out_dir, '_vcim_logs', video + '.json'), 'w'), indent=1)
    del state
    return len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--video_dir', required=True)
    ap.add_argument('--ann_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--video_list', required=True)
    ap.add_argument('--comp_dir', default=None)
    ap.add_argument('--dtype', default='fp16')
    ap.add_argument('--promote', type=float, default=4)
    ap.add_argument('--lq', type=float, default=0.6)
    ap.add_argument('--cim', type=int, default=0)
    ap.add_argument('--readout', type=int, default=0)
    ap.add_argument('--redetect', type=int, default=0)
    ap.add_argument('--anchors', type=int, default=1)
    ap.add_argument('--lambda_pos', type=float, default=0.3)
    ap.add_argument('--lambda_neg', type=float, default=0.5)
    ap.add_argument('--tau_restore', type=float, default=0.15)
    ap.add_argument('--readout_margin', type=float, default=0.05)
    ap.add_argument('--tau_low', type=float, default=0.10)
    ap.add_argument('--tau_gap', type=float, default=0.25)
    ap.add_argument('--switch_margin', type=float, default=0.15)
    ap.add_argument('--redetect_radius', type=float, default=8)
    ap.add_argument('--redetect_stride', type=int, default=2)
    ap.add_argument('--map_neg_weight', type=float, default=0.5)
    ap.add_argument('--neg_topk', type=int, default=8)
    ap.add_argument('--collect', type=int, default=0)
    ap.add_argument('--collect_stride', type=int, default=2)
    ap.add_argument('--collect_dir', default='')
    ap.add_argument('--collect_candidates', type=int, default=1)
    ap.add_argument('--collect_no_switch', type=int, default=1)
    ap.add_argument('--save_masks', type=int, default=1)
    ap.add_argument('--vcim', type=int, default=0)
    ap.add_argument('--vcim_veto', type=int, default=0)
    ap.add_argument('--vcim_veto_tau', type=float, default=0.75)
    ap.add_argument('--vcim_accept_tau', type=float, default=-1.0)
    ap.add_argument('--vcim_stats_only', type=int, default=0)
    ap.add_argument('--vcim_ckpt', default='')
    ap.add_argument('--vcim_tau_lo', type=float, default=-1.0)
    ap.add_argument('--vcim_tau_hi', type=float, default=-1.0)
    ap.add_argument('--vcim_delta', type=float, default=0.15)
    ap.add_argument('--vcim_stride', type=int, default=1)
    ap.add_argument('--vcim_max_trigger', type=int, default=40)
    ap.add_argument('--vcim_anchor_add', type=float, default=0.90)
    ap.add_argument('--vcim_min_area_ratio', type=float, default=0.3)
    ap.add_argument('--vcim_max_area_ratio', type=float, default=3.0)
    ap.add_argument('--write_gate', type=int, default=0)
    ap.add_argument('--write_tau', type=float, default=0.5)
    ap.add_argument('--write_min_obj', type=float, default=-0.6)
    ap.add_argument('--verimem_global', type=int, default=0)
    ap.add_argument('--verimem_absent_n', type=int, default=3)
    ap.add_argument('--verimem_global_stride', type=int, default=5)
    ap.add_argument('--verimem_repair', type=int, default=1)
    ap.add_argument('--verimem_write_absent', type=int, default=0)
    ap.add_argument('--verimem_use_anchors', type=int, default=1)
    ap.add_argument('--cim_raw_candidates', type=int, default=0)
    ap.add_argument('--cim_refine_candidate', type=int, default=0)
    ap.add_argument('--cim_template_candidate', type=int, default=0)
    ap.add_argument('--cim_multiscale_candidate', type=int, default=0)
    ap.add_argument('--cim_selector_json', type=str, default='')
    ap.add_argument('--cim_selector_tau', type=float, default=0.8)
    ap.add_argument('--cim_confirm_w', type=int, default=0)
    ap.add_argument('--cim_confirm_gap', type=int, default=4)
    ap.add_argument('--cim_raw_repair', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.collect and args.collect_dir:
        os.makedirs(args.collect_dir, exist_ok=True)
    videos = json.load(open(args.video_list))
    predictor = build_sam2_video_predictor(
        config_file=args.cfg, ckpt_path=args.ckpt,
        apply_postprocessing=False, vos_optimized=False,
        hydra_overrides_extra=['++model.non_overlap_masks=true'],
        num_prev_frames_to_promote=args.promote, low_quality_threshold=args.lq,
    )
    predictor.cim_enabled = bool(args.cim)
    predictor.cim_readout_enabled = bool(args.readout)
    predictor.cim_redetect_enabled = bool(args.redetect)
    predictor.cim_use_anchors = bool(args.anchors)
    predictor.cim_lambda_pos = args.lambda_pos
    predictor.cim_lambda_neg = args.lambda_neg
    predictor.cim_tau_restore = args.tau_restore
    predictor.cim_readout_margin = args.readout_margin
    predictor.cim_redetect_tau_low = args.tau_low
    predictor.cim_redetect_tau_gap = args.tau_gap
    predictor.cim_switch_margin = args.switch_margin
    predictor.cim_redetect_radius = args.redetect_radius
    predictor.cim_redetect_stride = args.redetect_stride
    predictor.cim_map_neg_weight = args.map_neg_weight
    predictor.cim_neg_topk = args.neg_topk
    predictor.collect_candidates = bool(args.collect) and bool(args.collect_candidates)
    predictor.collect_no_switch = bool(args.collect) and bool(args.collect_no_switch)
    if args.vcim:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from iver.iverlib import load_iver
        net, temp, th = load_iver(args.vcim_ckpt)
        predictor.vcim_enabled = True
        predictor.vcim_net = net
        predictor.vcim_temperature = temp
        predictor.vcim_tau_lo = (
            args.vcim_tau_lo if args.vcim_tau_lo >= 0 else float(th.get('tau_lo_fpr05') or 0.3)
        )
        predictor.vcim_tau_hi = (
            args.vcim_tau_hi if args.vcim_tau_hi >= 0 else float(th.get('tau_hi_tpr80') or 0.8)
        )
        predictor.vcim_delta = args.vcim_delta
        predictor.vcim_stride = args.vcim_stride
        predictor.vcim_max_trigger = args.vcim_max_trigger
        predictor.vcim_anchor_add = args.vcim_anchor_add
        predictor.vcim_min_area_ratio = args.vcim_min_area_ratio
        predictor.vcim_max_area_ratio = args.vcim_max_area_ratio
        predictor.vcim_veto = bool(args.vcim_veto)
        predictor.vcim_veto_tau = args.vcim_veto_tau
        predictor.vcim_accept_tau = args.vcim_accept_tau
        predictor.vcim_stats_only = bool(args.vcim_stats_only)
    predictor.verimem_write_enabled = bool(args.write_gate)
    predictor.verimem_write_tau = args.write_tau
    predictor.verimem_write_min_obj = args.write_min_obj
    predictor.verimem_global = bool(args.verimem_global)
    predictor.verimem_absent_n = args.verimem_absent_n
    predictor.verimem_global_stride = args.verimem_global_stride
    predictor.verimem_repair = bool(args.verimem_repair)
    predictor.verimem_write_absent = bool(args.verimem_write_absent)
    predictor.verimem_use_anchors = bool(args.verimem_use_anchors)
    predictor.cim_raw_candidates = bool(args.cim_raw_candidates)
    predictor.cim_refine_candidate = bool(args.cim_refine_candidate)
    predictor.cim_template_candidate = bool(args.cim_template_candidate)
    predictor.cim_multiscale_candidate = bool(args.cim_multiscale_candidate)
    if args.cim_selector_json:
        import json as _json
        _sel = _json.load(open(args.cim_selector_json))
        predictor.cim_selector = True
        predictor.cim_selector_mean = np.asarray(_sel["scaler_mean"], dtype=np.float32)
        predictor.cim_selector_scale = np.asarray(_sel["scaler_scale"], dtype=np.float32)
        predictor.cim_selector_coef = np.asarray(_sel["coef"], dtype=np.float32)
        predictor.cim_selector_intercept = float(_sel["intercept"])
        predictor.cim_selector_tau = float(args.cim_selector_tau)
    predictor.cim_confirm_w = int(args.cim_confirm_w)
    predictor.cim_confirm_gap = int(args.cim_confirm_gap)
    predictor.cim_raw_repair = bool(args.cim_raw_repair)
    t0 = time.time()
    for i, v in enumerate(videos):
        try:
            t = time.time()
            nf = run_video(predictor, v, args)
            print(f"[{i+1}/{len(videos)}] {v} frames={nf} {time.time()-t:.1f}s", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{i+1}/{len(videos)}] {v} FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == '__main__':
    main()
