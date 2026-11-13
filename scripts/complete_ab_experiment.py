"""Complete the fixed-budget a/b experiment; checkpoints and raw logs stay gitignored.
Run with the repo's Python. --wait-for-a attaches after an already running label-a job.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def run(args, log):
    print('Running:', ' '.join(map(str, args)), flush=True)
    with open(ROOT / log, 'a') as out:
        subprocess.run([sys.executable, '-u', *args], cwd=ROOT, stdout=out,
                       stderr=subprocess.STDOUT, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wait-for-a', action='store_true')
    ap.add_argument('--device', default='mps')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    os.chdir(ROOT)
    Path('logs').mkdir(exist_ok=True)
    dest = Path('results/ab')
    dest.mkdir(parents=True, exist_ok=True)
    if args.wait_for_a:
        deadline = time.time() + 24 * 3600
        while not Path('runs/K500_a_s0/DONE').exists():
            log = Path('logs/K500_a_s0_train.log').read_text()
            if 'Traceback (most recent call last)' in log:
                raise RuntimeError('Label a failed; inspect its training log before resuming.')
            if time.time() > deadline:
                raise TimeoutError('Label a did not finish in 24 hours.')
            time.sleep(20)
    for label in ('a', 'b'):
        folder = Path(f'runs/K500_{label}_s0')
        if not (folder / 'DONE').exists():
            run(['-m', 'diffusion_policy.train', '--data', 'data/hf/wipe-labels',
                 '--K', '500', '--label', label, '--seed', '0', '--out', str(folder),
                 '--steps', '40000', '--batch', '256', '--device', args.device],
                f'logs/K500_{label}_s0_train.log')
        if (folder / 'DONE').read_text().strip() != '40000':
            raise RuntimeError(f'{folder}: expected all 40000 steps')
        # Copy compact provenance, never model weights, into the reviewable results.
        cfg = json.loads((folder / 'config.json').read_text())
        for key in ('data_root', 'out', 'data'):
            cfg.pop(key, None)
        (dest / f'K500_{label}_s0_config.json').write_text(json.dumps(cfg, indent=2)+'\n')
        (dest / f'K500_{label}_s0_training.csv').write_bytes((folder / 'log.csv').read_bytes())
    manifest = {'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'checkpoint': 40000, 'seed': 0, 'K_n': 500, 'device': args.device,
                'coverage_mode': 'work', 'w_min_J': 0.06, 'dataset_sha256': {}}
    for split in ('train', 'val'):
        p = Path(f'data/hf/wipe-labels/K500/{split}.csv')
        manifest['dataset_sha256'][split] = hashlib.sha256(p.read_bytes()).hexdigest()
    (dest / 'protocol.json').write_text(json.dumps(manifest, indent=2)+'\n')
    summary = []
    for label in ('a', 'b'):
        for split, tables in (('val', 'train'), ('test', 'all')):
            name = f'K500_{label}_s0'
            raw = Path(f'results/raw/{name}_{split}.jsonl')
            run(['-m', 'diffusion_policy.eval', '--run', f'runs/{name}', '--ckpt', '40000',
                 '--name', name, '--split', split, '--tables', tables, '--n', '10',
                 '--workers', str(args.workers), '--device', args.device, '--out', str(raw)],
                f'logs/{name}_{split}_eval.log')
            rows = [json.loads(line) for line in raw.read_text().splitlines() if line]
            expected = 120 if split == 'val' else 170
            keys = {(r['table'], r['index']) for r in rows}
            if len(rows) != expected or len(keys) != expected:
                raise RuntimeError(f'{name} {split}: expected {expected} distinct episodes')
            with open(dest / f'{name}_{split}_episodes.csv', 'w') as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader(); writer.writerows(rows)
            for group, subset in [('all', rows), ('ID', [r for r in rows if not r['ood']]),
                                  ('OOD', [r for r in rows if r['ood']])]:
                if not subset:
                    continue
                n = len(subset)
                summary.append(dict(label=label, split=split, group=group, n=n,
                    successes=sum(bool(r['success']) for r in subset),
                    mean_uncovered=sum(r['uncovered'] for r in subset)/n,
                    mean_fn_wipe=sum(r['mean_fn_wipe'] for r in subset)/n,
                    peak_over_20=sum(r['peak_fn'] > 20 for r in subset)))
    with open(dest / 'summary.csv', 'w') as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(summary)
    (dest / 'COMPLETE').write_text('Both labels: 40000 steps, 120 validation and 170 test episodes.\n')
    print('Experiment complete:', dest, flush=True)

if __name__ == '__main__':
    main()
