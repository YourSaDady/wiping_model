"""Mechanism metrics from recorded traces (scripts/mechanism_traces.py), TODO §3.4–3.6.

Per episode (results/final/mechanism_episodes.csv):
  target offset   lead = x_d,k - x_k in the region frame (t1 lane, t2 step = up-slope, n), mean while
                  in contact (f_n > 1 N): n_offset_mm (negative = target below the ball), t2_lead_mm
  geometry        u2 range of contact samples / L (u2 < 0: wiping below the region), lanes visited,
                  overshoot_mm = how far the contact point goes past the lane ends (expert demos: 11.5 mm median)
  lift-off (F2)   first loss of contact > 1 s after the first contact: time, u2/L, lanes visited before
  recontacts (F1) contact segments after the first (100 Hz, f_n > 0.5 N, gaps >= 30 ms), landing peak
                  (max f_n within 0.1 s of touchdown), normal landing speed (20 Hz, last step before)
  approach (P4)   first contact time, mean approach speed while 30 mm > height > 5 mm
  steady force (P3) std of f_n while in contact, excluding 0.5 s after touchdown and before lift-off
Aggregates: mechanism_by_ke.csv, mechanism_by_table.csv, figures fig_tilt_lead.png, fig_liftoff.png,
fig_recontact.png.

Usage: python scripts/mechanism_analysis.py [--traces results/raw/traces]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = "results/final"
DT = 0.05
NAMES = {"a": "(a)", "b": "(b)", "c": "(c)", "cp": "(c′)", "cpp": "(c″)"}
COLORS = {"a": "#2a78d6", "b": "#eb6834", "c": "#1baf7a", "cp": "#eda100", "cpp": "#e87ba4"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def segments(mask):
    """Boolean array -> list of (start, end) index pairs of True runs (end exclusive)."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def episode(path):
    z = np.load(path, allow_pickle=True)
    sc = json.loads(str(z["scene"]))
    met = json.loads(str(z["metrics"]))
    x, f, xd, S = z["x"].astype(float), z["f"].astype(float), z["xd"].astype(float), z["samples"].astype(float)
    L = sc["L"]
    p0, t1, t2, n = (np.asarray(sc[k], float) for k in ("p0", "t1", "t2", "n"))
    s_lane = L / 5
    r = dict(table=sc["table"], index=sc["index"], tilt=sc["tilt_deg"], k_e=sc["k_e"], L=L,
             success=met["success"], uncovered=met["uncovered"], peak_fn=met["peak_fn"],
             t2_up=float(t2[2]))                               # > 0: t2 points up the slope
    fn20 = f[:-1] @ n
    inc = fn20 > 1.0
    lead = xd - x[:-1]
    if inc.any():
        r["n_offset_mm"] = 1e3 * float((lead[inc] @ n).mean())
        r["t2_lead_mm"] = 1e3 * float((lead[inc] @ t2).mean())
        r["t1_lead_abs_mm"] = 1e3 * float(np.abs(lead[inc] @ t1).mean())
    t, u1, u2, gap, fn = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    c = fn > 0.5
    # fill contact gaps shorter than 30 ms (3 samples) so chatter is not counted as lift-offs
    segs = segments(c)
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] < 3:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    r["n_contact_segments"] = len(merged)
    r["recontacts"] = max(0, len(merged) - 1)
    if merged:
        r["first_contact_t"] = float(t[merged[0][0]])
        cs = c & (u2 > -0.02) & (u2 < L + 0.02)
        if cs.any():
            r["overshoot_mm"] = 1e3 * float(max(u1[cs].max() - L, -u1[cs].min(), 0.0))   # past the lane ends
            r["u2_min_over_L"] = float(u2[c].min() / L)
            r["u2_max_over_L"] = float(u2[c].max() / L)
            lanes = np.round(u2[cs] / s_lane).astype(int)
            visited = [k for k in range(6) if (lanes == k).sum() > 1 and np.ptp(u1[cs][lanes == k]) > 0.5 * L]
            r["lanes_visited"] = len(visited)
        # first lift-off: a contact gap longer than 1 s
        for (a0, b0), (a1, b1) in zip(merged[:-1], merged[1:]):
            if t[a1] - t[b0 - 1] > 1.0:
                r["liftoff_t"] = float(t[b0 - 1])
                r["liftoff_u2_over_L"] = float(u2[b0 - 1] / L)
                before = c & (t <= t[b0 - 1]) & (u2 > -0.02) & (u2 < L + 0.02)
                lanes = np.round(u2[before] / s_lane).astype(int)
                r["lanes_before_liftoff"] = sum(np.ptp(u1[before][lanes == k]) > 0.5 * L
                                                for k in range(6) if (lanes == k).sum() > 1)
                break
        else:
            if merged:
                b0 = merged[-1][1]
                r["liftoff_t"] = float(t[b0 - 1]) if b0 < len(t) else np.nan
                r["liftoff_u2_over_L"] = float(u2[b0 - 1] / L)
        # landings after the first contact
        peaks, speeds, gaps = [], [], []
        for (a0, b0), (a1, b1) in zip(merged[:-1], merged[1:]):
            w = (t >= t[a1]) & (t <= t[a1] + 0.1)
            peaks.append(float(fn[w].max()))
            gaps.append(float(gap[b0:a1].max()))
            k = int(t[a1] / DT)
            if 1 <= k < len(x):
                speeds.append(float(-(x[k] - x[k - 1]) @ n / DT))
        if peaks:
            r["landing_peak_max"] = max(peaks)
            r["landing_peak_median"] = float(np.median(peaks))
            r["landing_speed_median_mm_s"] = 1e3 * float(np.median(speeds)) if speeds else np.nan
            r["liftoff_height_median_mm"] = 1e3 * float(np.median(gaps))
        # steady force: in contact, away from touchdowns and lift-offs
        steady = np.zeros_like(c)
        for a, b in merged:
            m = (t >= t[a] + 0.5) & (t <= t[b - 1] - 0.5)
            steady |= m
        steady &= c
        if steady.sum() > 50:
            r["fn_steady_mean"] = float(fn[steady].mean())
            r["fn_steady_std"] = float(fn[steady].std())
    # approach speed between 30 mm and 5 mm above the surface (20 Hz)
    h = (x - p0) @ n - 0.02
    k0 = np.flatnonzero(h < 0.005)
    k0 = k0[0] if len(k0) else len(h)
    band = (h[:k0] < 0.03) & (h[:k0] > 0.005)
    if band.sum() >= 2:
        idx = np.flatnonzero(band)
        r["approach_speed_mm_s"] = 1e3 * float((h[idx[0]] - h[idx[-1]]) / ((idx[-1] - idx[0]) * DT + 1e-9))
    return r


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/raw/traces")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for run_dir in sorted(glob.glob(f"{args.traces}/K500_*_s*")):
        m = re.search(r"K500_(\w+?)_s(\d+)", run_dir)
        for p in sorted(glob.glob(f"{run_dir}/*.npz")):
            r = episode(p)
            r["label"], r["seed"] = m.group(1), int(m.group(2))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/mechanism_episodes.csv", index=False)
    labels = [l for l in NAMES if l in set(df.label)]
    print(df.groupby("label").size().to_dict(), "| t2 up-slope on tilted tables:",
          bool((df[df.tilt > 0].t2_up > 0).all()))

    agg = dict(n=("index", "size"), success=("success", "mean"), recontacts=("recontacts", "mean"),
               landing_peak_median=("landing_peak_median", "median"),
               landing_speed_mm_s=("landing_speed_median_mm_s", "median"),
               liftoff_height_mm=("liftoff_height_median_mm", "median"),
               fn_steady_std=("fn_steady_std", "mean"), fn_steady_mean=("fn_steady_mean", "mean"),
               approach_speed_mm_s=("approach_speed_mm_s", "median"),
               first_contact_t=("first_contact_t", "median"))
    byke = df.groupby(["label", "k_e"]).agg(**agg).reset_index()
    byke.to_csv(f"{OUT}/mechanism_by_ke.csv", index=False)
    bytab = df.groupby(["label", "table"]).agg(
        n=("index", "size"), success=("success", "mean"), n_offset_mm=("n_offset_mm", "mean"),
        t2_lead_mm=("t2_lead_mm", "mean"), u2_min=("u2_min_over_L", "mean"), u2_max=("u2_max_over_L", "mean"),
        lanes_visited=("lanes_visited", "mean"), recontacts=("recontacts", "mean"),
        overshoot_mm=("overshoot_mm", "median"),
        landing_peak_median=("landing_peak_median", "median"), peak_fn=("peak_fn", "median"),
        liftoff_u2=("liftoff_u2_over_L", "median"), lanes_before_liftoff=("lanes_before_liftoff", "median"),
    ).reset_index()
    bytab.to_csv(f"{OUT}/mechanism_by_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(byke.round(2).to_string(index=False))
        sel = bytab[bytab.table.str.contains("ke2e4|tilt28")]
        print(sel.round(2).to_string(index=False))

    # P3: steady-force spread vs table stiffness, Spearman per label (training tables)
    p3 = []
    for l in labels:
        d = df[(df.label == l) & df.fn_steady_std.notna()]
        if len(d) > 5:
            rho, p = spearmanr(d.k_e, d.fn_steady_std)
            p3.append(dict(label=l, spearman_rho=rho, p=p, n=len(d)))
    pd.DataFrame(p3).to_csv(f"{OUT}/p3_spearman.csv", index=False)
    print(pd.DataFrame(p3).round(3).to_string(index=False))

    # Fig: target lead along t2 (up-slope) and normal offset on the k_e = 2e4 tables by tilt
    tabs = ["tilt00_ke2e4", "tilt10_ke2e4", "tilt20_ke2e4", "tilt28_ke2e4"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), facecolor=SURF)
    for ax, (col, lab) in zip(axes, [("t2_lead_mm", "Target lead up-slope (t2) [mm]"),
                                      ("n_offset_mm", "Target offset along n [mm]"),
                                      ("u2_min_over_L", "Lowest contact u2 / L")]):
        for l in labels:
            d = df[(df.label == l) & df.table.isin(tabs)].groupby("tilt")[col].mean()
            ax.plot(d.index, d.values, "-o", color=COLORS[l], lw=2, ms=4.5, label=NAMES[l],
                    markeredgecolor=SURF, markeredgewidth=1)
        ax.axvspan(21, 30, color=GRID, alpha=0.5, lw=0)
        ax.set_xlabel("Table tilt [°] (k_e = 2×10⁴)", fontsize=7.5, color=INK)
        ax.set_ylabel(lab, fontsize=7.5, color=INK)
        style(ax)
    for ax in axes:
        ax.text(25.5, ax.get_ylim()[0], "held out", fontsize=6.5, color=INK2, ha="center", va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(labels), fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/fig_tilt_lead.png", dpi=220)
    plt.close(fig)

    # Fig: where the first lift-off happens (u2 / L) for each label, training tables
    fig, ax = plt.subplots(figsize=(3.6, 2.5), facecolor=SURF)
    bins = np.linspace(-0.2, 1.3, 31)
    for l in labels:
        v = df[(df.label == l) & (df.tilt <= 20)].liftoff_u2_over_L.dropna()
        ax.hist(v, bins=bins, histtype="step", lw=2, color=COLORS[l], label=NAMES[l])
    ax.axvline(1.0, color=INK2, lw=0.8, ls="--")
    ax.text(1.02, ax.get_ylim()[1] * 0.92, "last lane", fontsize=7, color=INK2)
    ax.set_xlabel("u2 / L at the first lift-off", fontsize=8, color=INK)
    ax.set_ylabel("Episodes", fontsize=8, color=INK)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_liftoff.png", dpi=220)
    plt.close(fig)

    # Fig: recontacts per episode and median landing peak vs k_e
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), facecolor=SURF)
    for ax, (col, lab) in zip(axes, [("recontacts", "Recontacts per episode"),
                                      ("landing_peak_median", "Median landing peak [N] (100 Hz)")]):
        for l in [l for l in labels if l != "a"]:            # (a) barely presses: its "contacts" are grazes
            d = byke[byke.label == l]
            ax.plot(d.k_e, d[col], "-o", color=COLORS[l], lw=2, ms=4.5, label=NAMES[l],
                    markeredgecolor=SURF, markeredgewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("Table stiffness k_e [N/m]", fontsize=8, color=INK)
        ax.set_ylabel(lab, fontsize=8, color=INK)
        style(ax)
    axes[1].axhline(20, color=INK2, lw=0.8, ls="--")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(h), fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/fig_recontact.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
