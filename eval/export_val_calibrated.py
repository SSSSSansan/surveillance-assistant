"""Export ResNet18 validation predictions and audit existing/refitted temperature scaling.
Run as python -m eval.export_val_calibrated from the repository root.
Only MEVA validation pseudo-labels are used to fit T; no checkpoint is changed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ml.data import VOCAB, key_of, load_index, load_pseudo
from ml.metrics import softmax, fit_temperature, evaluate_head
from ml.predict import load_model, run_logits, write_cascade_csv
from cv.check_split import check_leakage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-dir', type=Path, default=Path('data/train_v2'))
    p.add_argument('--model', nargs='+', required=True)
    p.add_argument('--out-dir', type=Path, default=Path('results/stage5_val'))
    p.add_argument('--expect', type=int, default=334)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--device', default=None)
    a = p.parse_args()
    import torch
    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    split = json.loads((a.train_dir / 'split.json').read_text(encoding='utf-8-sig'))
    all_items = load_index(str(a.train_dir / 'train_crops_index.json'))
    problems = check_leakage(split['train'], split['val'], split['test'])
    if problems:
        raise SystemExit('; '.join(problems))
    if set(split['train']) & set(split['val']):
        raise SystemExit('train/val overlap')
    val_videos = set(split['val'])
    items = [c for c in all_items if c['video_id'] in val_videos]
    if len(items) != a.expect or len({key_of(c) for c in items}) != a.expect:
        raise SystemExit(f'Unexpected val count: {len(items)}; expected {a.expect}. Verify original split, do not truncate.')
    if {c['video_id'] for c in items} != val_videos:
        raise SystemExit('Missing validation videos')
    if any(c.get('dataset') not in (None, '', 'meva') or c['video_id'].startswith('D01') for c in items):
        raise SystemExit('Non-MEVA items in validation')
    pseudo = load_pseudo(a.train_dir / 'pseudo_labels.csv')
    logits, stored, fitted, details, model_ids = {}, {}, {}, {}, []
    total_sec = 0.0
    for path in a.model:
        m = load_model(path, device)
        if set(m['cfg']['attrs']) - {'color', 'type'}:
            raise SystemExit('Pass color and type checkpoints only')
        lg, dt = run_logits(m, items, a.batch, device)
        total_sec += dt
        model_ids.append(m['cfg'].get('model_id', str(path)))
        for attr, L in lg.items():
            if attr in logits:
                raise SystemExit('Duplicate head: ' + attr)
            if not np.isfinite(L).all():
                raise SystemExit('Non-finite logits')
            logits[attr] = L
            idx = [i for i, c in enumerate(items) if pseudo.get(key_of(c), {}).get(attr) in VOCAB[attr]]
            if len(idx) < 5:
                raise SystemExit('Insufficient labeled val samples for ' + attr)
            y = np.array([VOCAB[attr].index(pseudo[key_of(items[i])][attr]) for i in idx])
            stored[attr] = float(m['cfg'].get('temperature', {}).get(attr, 1.0))
            if not np.isfinite(stored[attr]) or stored[attr] <= 0:
                raise SystemExit('Invalid stored temperature')
            fitted[attr] = fit_temperature(L[idx], y)
            details[attr] = {'n_labeled': len(idx), 'n_all': len(items), 'variants': {}}
            for name, temp in [('raw', 1.0), ('stored', stored[attr]), ('refitted', fitted[attr])]:
                P = softmax(L[idx], temp)
                row = evaluate_head(L[idx], y, VOCAB[attr], temp)
                row['nll'] = float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())
                row['coverage_05_all'] = float((softmax(L, temp).max(1) >= 0.5).mean())
                details[attr]['variants'][name] = row
    if set(logits) != {'color', 'type'}:
        raise SystemExit('Both color and type are required')
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, temps in [('raw', {}), ('stored', stored), ('refitted', fitted)]:
        write_cascade_csv(a.out_dir / f'cls-improved_val_{name}.csv', items, logits, temps, total_sec * 1000 / len(items), 'meva')
        both = np.logical_and(*[softmax(logits[at], temps.get(at, 1.0)).max(1) >= 0.5 for at in ('color', 'type')])
        print(name, 'both >=0.5:', int(both.sum()), '/', len(items))
    report = {'split': str(a.train_dir / 'split.json'), 'dataset': 'MEVA validation pseudo-labels (not independent calibration test)',
              'n_all': len(items), 'n_videos': len(val_videos), 'device': device, 'batch': a.batch,
              'model_ids': model_ids, 'heads': details}
    (a.out_dir / 'calibration_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for attr, r in details.items():
        print(attr, 'labeled:', r['n_labeled'])
        for name, v in r['variants'].items():
            print(name, 'T=', round(v['temperature'], 4), 'NLL=', round(v['nll'],4), 'ECE=', round(v['ece'],4), 'coverage=', round(v['coverage_05_all'],4))

if __name__ == '__main__':
    main()
