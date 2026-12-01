"""Velocity sensitivity of trained policies (TODO §3.5, F1): how much the commanded target moves when the
observed velocity changes.

On states from the validation demonstrations (training tables), the observed velocity xdot is shifted
by +-delta along a table-frame direction e in both history frames, and the first predicted target
moves by dT. With the same sampler noise for +delta and -delta,
    G_e = e . (T(+delta) - T(-delta)) / (2 delta)          [s]
Under F = K (x_d - x) - D xdot, a target that follows the observed velocity with gain G leaves an
effective damping D_e - K_e G_e along e. Reference: the expert's (c') lead is D/K (0.5 s along n,
0.11 s in the plane).

Usage: python scripts/velocity_gain.py --runs runs/K500_a_s0 runs/K500_b_s0 ... [--per-table 120]
Writes results/final/velocity_gain.csv (per run, phase, direction, table) and
results/final/velocity_gain_summary.csv; figure results/final/fig_velocity_gain.png.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diffusion_policy.dataset import OBS_COLS, PHASES, cols, table_rotation
from diffusion_policy.policy import DiffusionPolicy

K = {"t1": 1000.0, "t2": 1000.0, "n": 500.0}
D = {"t1": 110.0, "t2": 110.0, "n": 250.0}
DELTA = 0.01
OUT = "results/final"


def states(per_table, rng):
    df = pd.read_csv("data/hf/wipe-labels/K500/val.csv").sort_values(["episode_id", "step"], kind="stable")
    df["table"] = df.episode_id.str.extract(r"K500_(tilt\d+_ke\w+)_")[0]
    prev = df.groupby("episode_id")[OBS_COLS].shift(1)
    prev = prev.fillna(df[OBS_COLS])                          # first step: history clamped at 0
    df = df.assign(**{f"prev_{c}": prev[c] for c in OBS_COLS})
    pick = []
    for (tab, ph), g in df[df.phase.isin([0, 2])].groupby(["table", "phase"]):
        pick.append(g.sample(min(per_table, len(g)), random_state=int(rng.integers(1 << 30))))
    s = pd.concat(pick)
    O = np.stack([s[[f"prev_{c}" for c in OBS_COLS]].to_numpy(np.float32), s[OBS_COLS].to_numpy(np.float32)], 1)
    return s[["table", "phase", "episode_id", "step"]].reset_index(drop=True), O


def gains(pol, O, meta, batch=512):
    n = O[:, -1, 13:16].astype(np.float64)
    R = table_rotation(n)                                     # columns t1, t2, n
    rows = []
    seeds = np.arange(len(O)) + 7
    for k, e_name in enumerate(("t1", "t2", "n")):
        e = R[:, :, k]
        diff = np.zeros(len(O))
        for s in range(0, len(O), batch):
            sl = slice(s, s + batch)
            T = []
            for sign in (+1, -1):
                Op = O[sl].copy()
                Op[:, :, 3:6] += sign * DELTA * e[sl, None, :].astype(np.float32)
                A = pol.act(Op, Op[:, -1, 0:3], seeds[sl], np.zeros(len(Op), int))
                T.append(A[:, 0, :])
            diff[sl] = ((T[0] - T[1]) * e[sl]).sum(1) / (2 * DELTA)
        d = meta.copy()
        d["dir"], d["G"] = e_name, diff
        rows.append(d)
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=sorted(glob.glob("runs/K500_*_s[0-9]")))
    ap.add_argument("--per-table", type=int, default=120, help="states per (table, phase)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta, O = states(args.per_table, np.random.default_rng(0))
    print(f"{len(O)} states")
    out = f"{OUT}/velocity_gain.csv"
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["run"])
    res = [done]
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        if name in set(done.run):
            continue
        ck = "40000" if os.path.exists(f"{run}/ema_40000.pt") else "best"
        pol = DiffusionPolicy(run, ck)
        g = gains(pol, O, meta)
        g = g.groupby(["phase", "dir", "table"]).G.agg(["mean", "std", "count"]).reset_index()
        g["run"] = name
        res.append(g)
        print(name, g.groupby(["phase", "dir"])["mean"].mean().round(3).to_dict(), flush=True)
    allg = pd.concat(res, ignore_index=True)
    allg.to_csv(out, index=False)

    m = re.compile(r"K500_(\w+?)_s(\d+)")
    allg["label"] = allg.run.map(lambda r: m.match(r).group(1))
    allg["seed"] = allg.run.map(lambda r: int(m.match(r).group(2)))
    summ = allg.groupby(["label", "seed", "phase", "dir"])["mean"].mean().reset_index(name="G")
    summ["K"], summ["D"] = summ.dir.map(K), summ.dir.map(D)
    summ["D_left"] = summ.D - summ.K * summ.G
    summ["phase"] = summ.phase.map(PHASES)
    summ.to_csv(f"{OUT}/velocity_gain_summary.csv", index=False)
    print(summ.pivot_table(index=["label", "seed"], columns=["phase", "dir"], values="G").round(3))

    # figure: effective normal damping left during the sweep, per label (seeds as dots)
    order = [l for l in ("a", "b", "c", "cp", "cpp") if l in set(summ.label)]
    names = {"a": "(a)", "b": "(b)", "c": "(c)", "cp": "(c′)", "cpp": "(c″)"}
    colors = {"a": "#2a78d6", "b": "#eb6834", "c": "#1baf7a", "cp": "#eda100", "cpp": "#e87ba4"}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), facecolor="#fcfcfb", sharey=False)
    for ax, ph in zip(axes, ("approach", "sweep")):
        s = summ[(summ.dir == "n") & (summ.phase == ph)]
        for i, l in enumerate(order):
            v = s[s.label == l].D_left
            ax.bar(i, v.mean(), color=colors[l], width=0.62, edgecolor="#fcfcfb", linewidth=2)
            ax.scatter(np.full(len(v), i), v, s=12, color="#0b0b0b", zorder=3)
            ax.text(i, v.mean() + 6, f"{v.mean():.0f}", ha="center", fontsize=7, color="#52514e")
        ax.axhline(D["n"], color="#52514e", lw=0.9, ls="--")
        ax.text(len(order) - 0.5, D["n"] + 4, "controller D_n", fontsize=7, color="#52514e", ha="right")
        ax.set_xticks(range(len(order)), [names[l] for l in order], fontsize=8)
        ax.set_title(f"{ph} states", fontsize=9)
        ax.set_ylabel("D_n − K_n G_n [N·s/m]", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8, length=0)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_velocity_gain.png", dpi=220)


if __name__ == "__main__":
    main()
