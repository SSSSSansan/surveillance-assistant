"""Preliminary time-only evaluation of staged Scene A; no DB or video access."""
import argparse
import json
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def match(gold, pred, tolerance, window=False):
    # Rectangular assignment with a dummy column per gold row; maximizing valid
    # match count takes priority over minimizing temporal distance.
    n, m = len(gold), len(pred)
    penalty = (n + 1) * (tolerance + 1)
    cost = np.full((n, m + n), penalty, dtype=float)
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            t = g['t_start']
            distance = (max(p['t_start'] - t, t - p['t_end'], 0)
                        if window else abs(t - p['t_start']))
            cost[i, j] = distance if distance <= tolerance else 2 * penalty
    a, b = linear_sum_assignment(cost)
    pairs = [(gold[i]['event_id'], pred[j]['event_id'], float(cost[i,j]))
             for i,j in zip(a,b) if j < m and cost[i,j] <= tolerance]
    tp = len(pairs); fp = m - tp; fn = n - tp
    return dict(gold=n, predictions=m, TP=tp, FP=fp, FN=fn,
                precision=tp/m if m else None, recall=tp/n if n else None,
                f1=2*tp/(n+m) if n+m else None, pairs=pairs)


def evaluate(folder, tol):
    g, c, v = [load(folder / n) for n in ('gold_events_merged.json', 'events_kbtu_d01_cvonly.json', 'events_kbtu_vlm_d01.json')]
    if len({x['video_id'] for x in (g,c,v)}) != 1:
        raise ValueError('Video IDs differ; do not match across videos')
    gold = g['events']; cv = c['events']; vlm = v['events']
    out = {}
    for kind in ('enter','exit','pick_up','put_down'):
        gs = [e for e in gold if e['event_type']==kind]
        ps = ([e for e in cv if e['event_type']==kind] if kind in ('enter','exit') else
              [e for e in vlm if e.get('vlm_status')=='confirmed' and e.get('vlm_event_type')==kind])
        out[kind] = match(gs,ps,tol,window=kind in ('pick_up','put_down'))
    out['candidate_screening'] = match([e for e in gold if e['event_type'] in ('pick_up','put_down')],
              [e for e in cv if e['event_type']=='pickup_or_put_candidate'],tol,window=True)
    return out

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff',type=Path,default=Path('kbtu_local/handoff'))
    parser.add_argument('--tolerance',type=float,default=3)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance<0: parser.error('tolerance must be finite and nonnegative')
    result=evaluate(args.handoff,args.tolerance)
    for name, row in result.items():
        print(name, {k:round(v,4) if isinstance(v,float) else v for k,v in row.items() if k!='pairs'})
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps({'tolerance_sec':args.tolerance,'evaluation':result},indent=2),encoding='utf-8')
