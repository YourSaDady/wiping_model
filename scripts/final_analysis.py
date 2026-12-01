"""Final comparison tables and figures (TODO §3.3), pooled over every available training seed.

Inputs (whatever exists; new seeds are picked up automatically):
  results/dp/K500_<label>_s<seed>_test_episodes.csv       learned policies (label a b c cp cpp)
  results/dp/{hybrid,scripted}_K500_full_test_episodes.csv  baselines run to 50 s (--full-time)
  runs/K500_<label>_s<seed>/log.csv                         offline validation error at 40k steps

Outputs in results/final/:
  main_table.{csv,md}       success ID / OOD with Wilson 95 % CI, coverage, force, peaks, first contact
  per_seed.csv              success per training seed
  pairwise.csv              McNemar exact (paired by seed, table, scene) + Fisher, Holm-corrected
  failure_modes.csv         coverage-only / peak-only / both
  per_table.csv             success per table and method
  gap_closure.csv           (x - a) / (b - a) on ID and OOD
  fig_main.png, fig_failures.png, fig_per_table.png, fig_vs_ke.png, fig_offline_vs_closed.png

Usage: python scripts/final_analysis.py
"""
from __future__ import annotations

import glob
import json
import os
import re
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

OUT = "results/final"
F_MAX = 20.0
LABEL_ORDER = ["a", "b", "c", "cp", "cpp"]
METHOD_ORDER = ["scripted", "hybrid"] + LABEL_ORDER
NAMES = {"scripted": "Scripted expert", "hybrid": "Hybrid force/pos.", "a": "(a) x", "b": "(b) x_d",
         "c": "(c) x − K⁻¹f", "cp": "(c′) + K⁻¹Dẋ", "cpp": "(c″) contact-gated"}
# reference palette (dataviz skill, light mode): fixed slot per label, references in neutral ink
COLORS = {"scripted": "#8a8984", "hybrid": "#52514e", "a": "#2a78d6", "b": "#eb6834", "c": "#1baf7a",
          "cp": "#eda100", "cpp": "#e87ba4"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TABLE_ROWS = ["tilt00_ke500", "tilt00_ke2e3", "tilt00_ke2e4", "tilt00_ke1e5",
              "tilt10_ke500", "tilt10_ke2e3", "tilt10_ke2e4", "tilt10_ke1e5",
              "tilt20_ke500", "tilt20_ke2e3", "tilt20_ke2e4", "tilt20_ke1e5",
              "tilt00_ke250", "tilt10_ke3e5", "tilt15_ke5e4", "tilt28_ke2e4", "tilt28_ke500"]


# ------------------------------------------------------------------ loading
def load() -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob("results/dp/K500_*_s*_test_episodes.csv")):
        m = re.search(r"K500_(\w+?)_s(\d+)_test_episodes", path)
        d = pd.read_csv(path)
        d["method"], d["seed"] = m.group(1), int(m.group(2))
        frames.append(d)
    for b in ("hybrid", "scripted"):
        p = f"results/dp/{b}_K500_full_test_episodes.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["method"], d["seed"] = b, 0
            frames.append(d)
        else:
            print(f"missing {p} (run scripts/eval_baselines.py --method {b} --full-time)")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["index"] < 10]                           # the shared 170-scene test set
    df["ood"] = df["ood"].astype(str).str.lower().eq("true")
    df["success"] = df["success"].astype(str).str.lower().eq("true")
    df["cov_ok"] = df["uncovered"] <= 0.1
    df["peak_ok"] = df["peak_fn"] <= F_MAX
    return df


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ tables
def main_table(df):
    rows = []
    for m in [m for m in METHOD_ORDER if m in df.method.unique()]:
        d = df[df.method == m]
        r = dict(method=m, name=NAMES[m], seeds=",".join(map(str, sorted(d.seed.unique()))))
        for part, dd in (("ID", d[~d.ood]), ("OOD", d[d.ood]), ("all", d)):
            k, n = int(dd.success.sum()), len(dd)
            lo, hi = wilson(k, n)
            r.update({f"{part}_k": k, f"{part}_n": n, f"{part}_rate": k / n if n else np.nan,
                      f"{part}_lo": lo, f"{part}_hi": hi})
        r.update(mean_uncovered=d.uncovered.mean(), mean_fn=d.mean_fn_wipe.mean(),
                 peak_over=int((~d.peak_ok).sum()), median_peak=d.peak_fn.median(),
                 first_contact_median=d.first_contact_t.median(),
                 never_contact=int((~d.ever_contact.astype(str).str.lower().eq("true")).sum()))
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/main_table.csv", index=False)
    pct = lambda k, n, lo, hi: (f"{k}/{n} ({100 * k / n:.1f} %, [{100 * lo:.1f}, {100 * hi:.1f}])" if n else "–")
    L = ["| method | seeds | ID success [95 % CI] | OOD success [95 % CI] | mean uncovered | mean f_n [N] | "
         "peak > 20 N | median first contact [s] |", "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r['name']} | {r.seeds} | {pct(r.ID_k, r.ID_n, r.ID_lo, r.ID_hi)} | "
                 f"{pct(r.OOD_k, r.OOD_n, r.OOD_lo, r.OOD_hi)} | {r.mean_uncovered:.3f} | {r.mean_fn:.2f} | "
                 f"{r.peak_over} | {r.first_contact_median:.1f} |")
    open(f"{OUT}/main_table.md", "w").write("\n".join(L) + "\n")
    return t


def per_seed(df):
    d = df[df.method.isin(LABEL_ORDER)]
    t = d.groupby(["method", "seed", "ood"]).success.agg(["sum", "count"]).reset_index()
    t.to_csv(f"{OUT}/per_seed.csv", index=False)
    return t


def pairwise(df):
    """Paired over (seed, table, index): seed s of label X and seed s of label Y see the same scenes
    and the same sampler noise. McNemar exact = binomial test on the discordant pairs."""
    rows = []
    methods = [m for m in METHOD_ORDER if m in df.method.unique()]
    for part, sel in (("ID", ~df.ood), ("OOD", df.ood)):
        d = df[sel]
        for x, y in combinations(methods, 2):
            # baselines have one 'seed'; pair them with every seed of a learned label
            key = ["table", "index"] + (["seed"] if x in LABEL_ORDER and y in LABEL_ORDER else [])
            a = d[d.method == x][key + ["success"]]
            b = d[d.method == y][key + ["success"]]
            j = a.merge(b, on=key, suffixes=("_x", "_y"))
            if j.empty:
                continue
            n10 = int((j.success_x & ~j.success_y).sum())
            n01 = int((~j.success_x & j.success_y).sum())
            p_mc = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            kx, nx = int(d[d.method == x].success.sum()), int((d.method == x).sum())
            ky, ny = int(d[d.method == y].success.sum()), int((d.method == y).sum())
            if not (nx and ny):
                continue
            p_f = fisher_exact([[kx, nx - kx], [ky, ny - ky]])[1]
            rows.append(dict(split=part, x=x, y=y, pairs=len(j), x_only=n10, y_only=n01,
                             p_mcnemar=p_mc, p_fisher=p_f, rate_x=kx / nx, rate_y=ky / ny))
    t = pd.DataFrame(rows)
    for part in ("ID", "OOD"):
        m = t.split == part
        t.loc[m, "p_mcnemar_holm"] = holm(t.loc[m, "p_mcnemar"])
        t.loc[m, "p_fisher_holm"] = holm(t.loc[m, "p_fisher"])
    t.to_csv(f"{OUT}/pairwise.csv", index=False)
    return t


def failure_modes(df):
    rows = []
    for m in [m for m in METHOD_ORDER if m in df.method.unique()]:
        for part, sel in (("ID", ~df.ood), ("OOD", df.ood)):
            d = df[(df.method == m) & sel]
            if d.empty:
                continue
            rows.append(dict(method=m, split=part, n=len(d), success=int(d.success.sum()),
                             coverage_only=int((~d.cov_ok & d.peak_ok).sum()),
                             peak_only=int((d.cov_ok & ~d.peak_ok).sum()),
                             both=int((~d.cov_ok & ~d.peak_ok).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/failure_modes.csv", index=False)
    return t


def per_table(df):
    t = df.groupby(["table", "method"]).success.agg(["sum", "count"]).reset_index()
    t.to_csv(f"{OUT}/per_table.csv", index=False)
    return t


def gap_closure(mt):
    r = mt.set_index("method")
    if not {"a", "b"} <= set(r.index):
        return None
    rows = []
    for m in [m for m in ("c", "cp", "cpp") if m in r.index]:
        rows.append(dict(method=m, **{f"closure_{p}": (r.loc[m, f"{p}_rate"] - r.loc["a", f"{p}_rate"]) /
                                      (r.loc["b", f"{p}_rate"] - r.loc["a", f"{p}_rate"]) for p in ("ID", "OOD")}))
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/gap_closure.csv", index=False)
    return t


# ------------------------------------------------------------------ figures
def style(ax, ygrid=True):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def fig_main(mt):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, facecolor=SURF)
    for ax, part in zip(axes, ("ID", "OOD")):
        x = np.arange(len(mt))
        rate = 100 * mt[f"{part}_rate"].to_numpy()
        lo, hi = 100 * mt[f"{part}_lo"].to_numpy(), 100 * mt[f"{part}_hi"].to_numpy()
        ax.bar(x, rate, width=0.68, color=[COLORS[m] for m in mt.method], edgecolor=SURF, linewidth=2)
        ax.errorbar(x, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
        for xi, h, k, n in zip(x, hi, mt[f"{part}_k"], mt[f"{part}_n"]):
            if not n:
                continue
            ax.text(xi, h + 3, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xticks(x, [NAMES[m] for m in mt.method], rotation=35, ha="right", fontsize=7.5, color=INK)
        ax.set_title(f"{'In-distribution' if part == 'ID' else 'Held-out'} tables", fontsize=9, color=INK)
        ax.set_ylim(0, 118)
        style(ax)
    axes[0].set_ylabel("Test success [%]", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_main.png", dpi=220)
    plt.close(fig)


def fig_failures(fm):
    cats = [("success", "Success", "#1baf7a"), ("coverage_only", "Coverage only", "#2a78d6"),
            ("peak_only", "Peak > 20 N only", "#eb6834"), ("both", "Both", "#4a3aa7")]
    methods = [m for m in METHOD_ORDER if m in fm.method.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, facecolor=SURF)
    for ax, part in zip(axes, ("ID", "OOD")):
        d = fm[fm.split == part].set_index("method").reindex(methods).drop(columns="split").fillna(0)
        d["n"] = d["n"].replace(0, 1)
        left = np.zeros(len(d))
        for c, lab, col in cats:
            v = 100 * d[c].to_numpy() / d.n.to_numpy()
            ax.barh(np.arange(len(d)), v, left=left, color=col, edgecolor=SURF, linewidth=1.5, height=0.66,
                    label=lab)
            left += v
        ax.set_yticks(np.arange(len(d)), [NAMES[m] for m in methods], fontsize=7.5, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of test episodes [%]", fontsize=8, color=INK)
        ax.set_title(f"{'In-distribution' if part == 'ID' else 'Held-out'} tables", fontsize=9, color=INK)
        style(ax, ygrid=False)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/fig_failures.png", dpi=220)
    plt.close(fig)


def fig_per_table(df):
    methods = [m for m in METHOD_ORDER if m in df.method.unique()]
    g = df.groupby(["table", "method"]).success.agg(["sum", "count"])
    M = np.full((len(TABLE_ROWS), len(methods)), np.nan)
    txt = [["" for _ in methods] for _ in TABLE_ROWS]
    for i, t in enumerate(TABLE_ROWS):
        for j, m in enumerate(methods):
            if (t, m) in g.index:
                s, c = g.loc[(t, m)]
                M[i, j] = s / c
                txt[i][j] = f"{int(s)}/{int(c)}"
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f1f6fd", "#9cc0ee", "#2a78d6", "#123f78"])
    fig, ax = plt.subplots(figsize=(5.2, 5.6), facecolor=SURF)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(TABLE_ROWS)):
        for j in range(len(methods)):
            if txt[i][j]:
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if M[i, j] > 0.55 else INK)
    pretty = lambda t: re.sub(r"tilt(\d+)_ke(\w+)", lambda m: f"{int(m.group(1))}°, k_e={m.group(2)}", t)
    ax.set_yticks(range(len(TABLE_ROWS)), [pretty(t) for t in TABLE_ROWS], fontsize=7.5, color=INK)
    ax.set_xticks(range(len(methods)), [NAMES[m] for m in methods], rotation=35, ha="right", fontsize=7.5,
                  color=INK)
    ax.axhline(11.5, color=INK, lw=1.2)
    ax.text(-0.6, 11.5, "held out ", fontsize=7, color=INK2, va="center", ha="right",
            transform=ax.transData)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Test successes per table (pooled seeds)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_per_table.png", dpi=220)
    plt.close(fig)


def fig_vs_ke(df):
    methods = [m for m in METHOD_ORDER if m in df.method.unique()]
    d = df[~df.ood]                                    # training tables: k_e in {500, 2e3, 2e4, 1e5}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), facecolor=SURF)
    specs = [("success", lambda s: 100 * s.mean(), "Success [%]"),
             ("mean_fn_wipe", lambda s: s.mean(), "Mean f_n near surface [N]"),
             ("peak_fn", lambda s: s.median(), "Median peak f_n [N]")]
    for ax, (col, agg, lab) in zip(axes, specs):
        for m in methods:
            s = d[d.method == m].groupby("k_e")[col].apply(agg)
            ax.plot(s.index, s.values, "-o", color=COLORS[m], lw=2, ms=4.5, label=NAMES[m],
                    markeredgecolor=SURF, markeredgewidth=1)
        if col == "peak_fn":
            ax.axhline(F_MAX, color=INK2, lw=0.8, ls="--")
            ax.text(520, F_MAX + 0.8, "f_max", fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel("Table stiffness k_e [N/m]", fontsize=8, color=INK)
        ax.set_ylabel(lab, fontsize=8, color=INK)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(methods), fontsize=7, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.5)
    fig.savefig(f"{OUT}/fig_vs_ke.png", dpi=220)
    plt.close(fig)


def fig_offline_vs_closed(mt):
    rows = []
    for path in glob.glob("runs/K500_*_s*/log.csv"):
        m = re.search(r"K500_(\w+?)_s(\d+)", path)
        if m.group(1) not in LABEL_ORDER:
            continue
        log = pd.read_csv(path).drop_duplicates("step", keep="last")
        last = log[log.step == log.step.max()].iloc[0]
        rows.append(dict(method=m.group(1), seed=int(m.group(2)), exec_err=last.val_exec_err_mm))
    if not rows:
        return
    off = pd.DataFrame(rows).groupby("method").exec_err.mean()
    r = mt.set_index("method")
    fig, ax = plt.subplots(figsize=(3.5, 2.6), facecolor=SURF)
    for m in off.index:
        if m in r.index:
            ax.scatter(off[m], 100 * r.loc[m, "all_rate"], s=60, color=COLORS[m], edgecolor=SURF, lw=1.5, zorder=3)
            ax.annotate(NAMES[m], (off[m], 100 * r.loc[m, "all_rate"]), xytext=(6, 3),
                        textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("Offline executed-chunk error [mm]", fontsize=8, color=INK)
    ax.set_ylabel("Closed-loop test success [%]", fontsize=8, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_offline_vs_closed.png", dpi=220)
    plt.close(fig)
    off.to_csv(f"{OUT}/offline_error.csv")


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    print(df.groupby(["method", "seed"]).size().unstack(fill_value=0))
    mt = main_table(df)
    per_seed(df)
    pw = pairwise(df)
    fm = failure_modes(df)
    per_table(df)
    gc = gap_closure(mt)
    fig_main(mt); fig_failures(fm); fig_per_table(df); fig_vs_ke(df); fig_offline_vs_closed(mt)
    print(open(f"{OUT}/main_table.md").read())
    print(fm.to_string(index=False))
    print(pw[pw.x.isin(LABEL_ORDER) | pw.y.isin(LABEL_ORDER)][
        ["split", "x", "y", "x_only", "y_only", "p_mcnemar_holm", "p_fisher_holm"]].to_string(index=False))
    if gc is not None:
        print(gc.to_string(index=False))


if __name__ == "__main__":
    main()
