"""Record closed-loop traces of trained policies on a fixed scene list (TODO §3.4, §3.5).

Same scenes, checkpoints and sampler noise as the test evaluation, so the metrics of every replayed
episode match results/dp/<run>_test_episodes.csv. Saves one .npz per episode:
  results/raw/traces/<run>/<table>_<index>.npz
    x, f (T+1, 3) and xd (T, 3) at 20 Hz; samples (N, 6) at 100 Hz = (t, u1, u2, gap, f_n, P_fric);
    scene (json), metrics (json)

Usage: python scripts/mechanism_traces.py --runs runs/K500_b_s0 runs/K500_cp_s0 [--tables all] [--n 3]
"""
import argparse
import json
import os

import numpy as np

from diffusion_policy.policy import DiffusionPolicy
from wipe.config import ALL_TABLES, OOD_TABLES, TRAIN_TABLES
from wipe.evaluate import evaluate_policy
from wipe.scene import make_scene


def ckpt_of(run):
    return "40000" if os.path.exists(os.path.join(run, "ema_40000.pt")) else "best"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tables", default="all", help="train | ood | all | comma list")
    ap.add_argument("--n", type=int, default=3, help="test scenes per table (indices 0..n-1)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tables = {"train": TRAIN_TABLES, "ood": OOD_TABLES, "all": ALL_TABLES}.get(args.tables) or \
        [t for t in ALL_TABLES if t.name in args.tables.split(",")]
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        out = f"results/raw/traces/{name}"
        os.makedirs(out, exist_ok=True)
        jobs = []
        for t in tables:
            for i in range(args.n):
                if not os.path.exists(f"{out}/{t.name}_{i:03d}.npz"):
                    sc = make_scene(t.name, args.split, i)
                    jobs.append(dict(scene=sc, K_n=500, seed=sc.seed, table=t.name, index=i))
        print(f"{name}: {len(jobs)} episodes", flush=True)
        if not jobs:
            continue
        pol = DiffusionPolicy(run, ckpt_of(run))

        def save(job, res, out=out):
            np.savez_compressed(f"{out}/{job['table']}_{job['index']:03d}.npz", samples=res["samples"],
                                scene=json.dumps(job["scene"].to_dict()), metrics=json.dumps(res["metrics"]),
                                **res["trace"])

        evaluate_policy(pol, jobs, n_workers=args.workers, n_exec=8, t_max=50.0, on_result=save)


if __name__ == "__main__":
    main()
