"""F2 (early lift-off) offline check: what does each policy command at the end of a lane?

On the validation demonstrations, take the state at the end of every lane k = 0..5 (sweep phase, ball
within 5 mm of the lane end). The expert then steps one lane spacing along t2 (k < 5) or lifts off
(k = 5). Each policy is queried on the same states (same sampler noise); its executed chunk (8 targets,
0.4 s) is summarized by the displacement of the last executed target from the ball:
  d_n  along the normal  (> 0: away from the table, i.e. lifting off)
  d_t2 along the step direction (> 0: towards the next lane)
"lift" = d_n > 3 mm. Output: results/final/f2_lane_end.csv and fig_f2_lane_end.png.

Usage: python scripts/f2_lane_end_check.py --runs runs/K500_b_s0 runs/K500_cp_s0 ...
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diffusion_policy.dataset import LABEL_COLS, OBS_COLS, cols
from diffusion_policy.policy import DiffusionPolicy

OUT = "results/final"
NAMES = {"a": "(a)", "b": "(b)", "c": "(c)", "cp": "(c′)", "cpp": "(c″)", "expert": "expert (b label)"}
COLORS = {"a": "#2a78d6", "b": "#eb6834", "c": "#1baf7a", "cp": "#eda100", "cpp": "#e87ba4", "expert": "#52514e"}


def lane_end_states():
    df = pd.read_csv("data/hf/wipe-labels/K500/val.csv").sort_values(["episode_id", "step"], kind="stable")
    rows, O, B, X = [], [], [], []
    for eid, g in df.groupby("episode_id", sort=False):
        g = g.reset_index(drop=True)
        x, p0, n = g[cols("x")].to_numpy(), g[cols("p0")].to_numpy()[0], g[cols("n")].to_numpy()[0]
        L = g.L.iloc[0]
        t1 = np.array([1.0, 0, 0]) - n[0] * n
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        u1, u2 = (x - p0) @ t1, (x - p0) @ t2
        s = L / 5
        ph = g.phase.to_numpy()
        sweep = ph == 2
        lift = ph == 3
        for k in range(6):
            end = L if k % 2 == 0 else 0.0
            m = sweep & (np.abs(u2 - k * s) < 0.25 * s) & (np.abs(u1 - end) < 0.005)
            if k == 5 and lift.any():                          # last lane: the step before the lift starts
                m = np.zeros_like(sweep); m[int(np.flatnonzero(lift)[0]) - 1] = True
            if not m.any():
                continue
            i = int(np.flatnonzero(m)[-1])                     # last step at this lane end
            prev = g.loc[max(i - 1, 0), OBS_COLS].to_numpy(np.float32)
            O.append(np.stack([prev, g.loc[i, OBS_COLS].to_numpy(np.float32)]))
            j = min(i + 7, len(g) - 1)
            B.append(g.loc[j, LABEL_COLS["b"]].to_numpy() - x[i])
            X.append((n, t2))
            rows.append(dict(episode_id=eid, lane=k, step=i))
    return pd.DataFrame(rows), np.stack(O), np.stack(B), X


def summarize(meta, D, X, name):
    out = meta.copy()
    out["label"] = name
    out["d_n_mm"] = [1e3 * d @ n for d, (n, t2) in zip(D, X)]
    out["d_t2_mm"] = [1e3 * d @ t2 for d, (n, t2) in zip(D, X)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=sorted(glob.glob("runs/K500_*_s[0-9]")))
    args = ap.parse_args()
    meta, O, B, X = lane_end_states()
    print(f"{len(meta)} lane-end states from {meta.episode_id.nunique()} demos")
    res = [summarize(meta, B, X, "expert")]
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run)).split("_")[1]
        pol = DiffusionPolicy(run, "40000" if os.path.exists(f"{run}/ema_40000.pt") else "best")
        A = pol.act(O, O[:, -1, 0:3], np.arange(len(O)) + 11, np.zeros(len(O), int))
        res.append(summarize(meta, A[:, 7, :] - O[:, -1, 0:3], X, name))
    r = pd.concat(res, ignore_index=True)
    r["lift"] = r.d_n_mm > 3.0
    r.to_csv(f"{OUT}/f2_lane_end.csv", index=False)
    s = r.groupby(["label", "lane"]).agg(lift=("lift", "mean"), d_n=("d_n_mm", "mean"),
                                         d_t2=("d_t2_mm", "mean"), n=("lift", "size")).reset_index()
    print(s.pivot(index="label", columns="lane", values="lift").round(2))
    print(s.pivot(index="label", columns="lane", values="d_t2").round(1))

    order = [l for l in ("expert", "a", "b", "c", "cp", "cpp") if l in set(s.label)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), facecolor="#fcfcfb")
    for ax, (col, lab) in zip(axes, [("lift", "Share commanding lift-off"),
                                      ("d_t2", "Commanded step to next lane [mm]")]):
        for l in order:
            d = s[s.label == l]
            ax.plot(d.lane + 1, d[col], "-o", color=COLORS[l], lw=2, ms=4.5, label=NAMES[l],
                    markeredgecolor="#fcfcfb", markeredgewidth=1)
        ax.set_xlabel("End of lane (of 6)", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_xticks(range(1, 7))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7.5, length=0)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(order), fontsize=7, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(f"{OUT}/fig_f2_lane_end.png", dpi=220)


if __name__ == "__main__":
    main()
