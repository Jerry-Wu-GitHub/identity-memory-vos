import os, sys, argparse, glob
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/tmp/sam2_rcms_dev')
from sam2.build_sam import build_sam2_video_predictor

def load_frame_names(vdir):
    fs = [p for p in os.listdir(vdir) if os.path.splitext(p)[1].lower() in ('.jpg','.jpeg','.png')]
    fs.sort(key=lambda p: int(os.path.splitext(p)[0]))
    return fs

def load_first_mask(ann_dir, video):
    p = os.path.join(ann_dir, video, '00000.png')
    m = np.array(Image.open(p))
    return m

def run(video, args):
    vdir = os.path.join(args.video_dir, video)
    adir = os.path.join(args.ann_dir, video)
    odir = os.path.join(args.out_dir, video)
    os.makedirs(odir, exist_ok=True)
    frames = load_frame_names(vdir)
    mask0 = load_first_mask(ann_dir=args.ann_dir, video=video)
    ids = [int(i) for i in np.unique(mask0) if i > 0]
    predictor = build_sam2_video_predictor(
        config_file=args.cfg, ckpt_path=args.ckpt,
        apply_postprocessing=False, vos_optimized=False,
        hydra_overrides_extra=['++model.non_overlap_masks=true'],
        num_prev_frames_to_promote=args.promote, low_quality_threshold=args.lq,
    )
    predictor.cim_enabled = args.cim
    predictor.cim_lambda_pos = args.lambda_pos
    predictor.cim_lambda_neg = args.lambda_neg
    predictor.cim_tau_restore = args.tau_restore
    predictor.cim_delta_amb = args.delta_amb
    predictor.cim_use_anchors = (args.anchors == 1)
    predictor.cim_redetect_enabled = bool(args.redetect)
    predictor.cim_redetect_tau_low = args.tau_low
    predictor.cim_redetect_tau_gap = args.tau_gap
    predictor.cim_switch_margin = args.switch_margin
    predictor.cim_map_neg_weight = args.map_neg_weight
    state = predictor.init_state(video_path=vdir, async_loading_frames=False)
    h, w = state['video_height'], state['video_width']
    for oid in ids:
        predictor.add_new_mask(state, frame_idx=0, obj_id=oid, mask=(mask0 == oid))
    if args.dtype == 'bf16':
        ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    elif args.dtype == 'fp16':
        ctx = torch.autocast(device_type='cuda', dtype=torch.float16)
    else:
        import contextlib
        ctx = contextlib.nullcontext()
    if args.cim and args.comp_dir:
        cpath = os.path.join(args.comp_dir, video + '.json')
        if os.path.exists(cpath):
            import json
            comp = json.load(open(cpath))
            for oid, masks in comp.items():
                predictor.set_cim_competitor_masks(state, int(oid), [np.array(m) for m in masks])
    out = {}
    with torch.inference_mode(), ctx:
        for idx, obj_ids, logits in predictor.propagate_in_video(state):
            out[idx] = (obj_ids, logits)
    # non-overlap then threshold, following official tool
    n = len(ids)
    for idx, (obj_ids, logits) in out.items():
        scores = logits.float()
        if scores.shape[0] > 1:
            scores = predictor._apply_non_overlapping_constraints(scores)
        m = np.zeros((h, w), dtype=np.uint8)
        # object id order matches ids order from add_new_mask (sorted by idx)
        for j in range(scores.shape[0]):
            m[(scores[j, 0] > 0).cpu().numpy()] = ids[j]
        Image.fromarray(m).save(os.path.join(odir, f"{idx:05d}.png"))
    if args.cim:
        logs = {}
        for oid in ids:
            oi = predictor._obj_id_to_idx(state, oid)
            od = state['output_dict_per_obj'][oi]
            logs[str(oid)] = od.get('_cim', {}).get('logs', [])
        import json
        os.makedirs(os.path.join(args.out_dir, '_cim_logs'), exist_ok=True)
        json.dump(logs, open(os.path.join(args.out_dir, '_cim_logs', video + '.json'), 'w'), indent=1)
    return len(frames), h, w

def compare(video, out_dir, ref_dir):
    a = sorted(glob.glob(os.path.join(out_dir, video, '*.png')))
    b = sorted(glob.glob(os.path.join(ref_dir, video, '*.png')))
    ious = []
    for pa, pb in zip(a, b):
        ma = np.array(Image.open(pa)) > 0
        mb = np.array(Image.open(pb)) > 0
        inter = np.logical_and(ma, mb).sum()
        union = np.logical_or(ma, mb).sum()
        ious.append(1.0 if union == 0 else inter / union)
    ious = np.array(ious)
    print(f"[{video}] frames={len(a)}/{len(b)} fgIoU mean={ious.mean():.4f} min={ious.min():.4f} p10={np.percentile(ious,10):.4f} frac>0.98={(ious>0.98).mean():.3f}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--video_dir', default='/tmp/moe_test/JPEGImages')
    ap.add_argument('--ann_dir', default='/tmp/moe_test/Annotations')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ref_dir', default='/tmp/moe_test/ref')
    ap.add_argument('--videos', nargs='+', default=['2smf7uq9', 'c8lutf29'])
    ap.add_argument('--dtype', default='bf16')
    ap.add_argument('--promote', type=float, default=4)
    ap.add_argument('--lq', type=float, default=0.6)
    ap.add_argument('--cim', type=int, default=0)
    ap.add_argument('--comp_dir', default=None)
    ap.add_argument('--lambda_pos', type=float, default=0.3)
    ap.add_argument('--lambda_neg', type=float, default=0.5)
    ap.add_argument('--tau_restore', type=float, default=0.15)
    ap.add_argument('--delta_amb', type=float, default=0.05)
    ap.add_argument('--anchors', type=int, default=1)
    ap.add_argument('--redetect', type=int, default=0)
    ap.add_argument('--tau_low', type=float, default=0.10)
    ap.add_argument('--tau_gap', type=float, default=0.25)
    ap.add_argument('--switch_margin', type=float, default=0.15)
    ap.add_argument('--map_neg_weight', type=float, default=0.5)
    args = ap.parse_args()
    for v in args.videos:
        print('RUN', v, args.cfg, args.dtype)
        run(v, args)
        compare(v, args.out_dir, args.ref_dir)
