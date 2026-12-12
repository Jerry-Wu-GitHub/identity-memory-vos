import json, os, sys, argparse, csv
sys.path.insert(0, '/mnt/workspace/sam2_baseline/scripts')
from concurrent.futures import ProcessPoolExecutor
from eval_video import evaluate_video

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--meta', default='/mnt/workspace/datasets/MOSEv2/meta_train.json')
    ap.add_argument('--videos', required=True, help='json list of video ids')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args()
    meta = json.load(open(args.meta))['videos']
    vids = json.load(open(args.videos))
    tasks = [(v, meta[v], args.ann, args.pred) for v in vids]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(evaluate_video, tasks):
            results.append(r)
    rows = []
    for r in results:
        if not r.get('objects'):
            rows.append({'vid': r['vid'], 'J&F_new': None, 'J': None, 'F_new': None,
                         'reappear_J&F_new': None, 'disappear_J&F_new': None,
                         'empty_pred_rate': None, 'pred_on_invisible_rate': None})
            continue
        objs = r['objects']
        n = len(objs)
        row = {
            'vid': r['vid'],
            'J': sum(o['J'] for o in objs)/n,
            'F_new': sum(o['F_new'] for o in objs)/n,
            'J&F_new': sum(o['J&F_new'] for o in objs)/n,
        }
        for k in ['reappear_J&F_new', 'disappear_J&F_new']:
            vals = [o[k] for o in objs if o[k] is not None]
            row[k] = sum(vals)/len(vals) if vals else None
        ev = sum(o['visible_frames'] for o in objs)
        row['empty_pred_rate'] = sum(o['empty_pred_on_visible'] for o in objs)/max(ev,1)
        inv = sum(o['n_eval_frames'] - o['visible_frames'] for o in objs)
        row['pred_on_invisible_rate'] = sum(o['pred_on_invisible'] for o in objs)/max(inv,1)
        rows.append(row)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    valid = [r for r in rows if r['J&F_new'] is not None]
    def mean(k):
        vals = [r[k] for r in valid if r[k] is not None]
        return sum(vals)/len(vals) if vals else None
    summary = {'n': len(valid), 'J': mean('J'), 'F_new': mean('F_new'),
               'J&F_new': mean('J&F_new'), 'reappear_J&F_new': mean('reappear_J&F_new'),
               'disappear_J&F_new': mean('disappear_J&F_new'),
               'empty_pred_rate': mean('empty_pred_rate'),
               'pred_on_invisible_rate': mean('pred_on_invisible_rate')}
    json.dump(summary, open(args.out.replace('.csv','_summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == '__main__':
    main()
