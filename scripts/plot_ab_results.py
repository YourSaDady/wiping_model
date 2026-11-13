"""Plot the completed a/b test comparison from tracked per-episode CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    frames = {label: pd.read_csv(ROOT / f'results/dp/K500_{label}_s0_test_episodes.csv')
              for label in ('a', 'b')}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    colors = ['#3978ac', '#db8232']
    for i, (label, df) in enumerate(frames.items()):
        vals = [df[~df.ood], df[df.ood]]
        pos = np.arange(2) + (i - .5) * .34
        axes[0].bar(pos, [100*d.success.mean() for d in vals], width=.32,
                    color=colors[i], label=f'Label {label}')
        for x, d in zip(pos, vals):
            axes[0].text(x, 100*d.success.mean()+2, f'{d.success.sum()}/{len(d)}',
                         ha='center', fontsize=9)
        axes[1].bar(pos, [d.uncovered.mean() for d in vals], width=.32, color=colors[i])
        axes[2].bar(pos, [d.mean_fn_wipe.mean() for d in vals], width=.32, color=colors[i])
    for ax in axes:
        ax.set_xticks([0, 1], ['ID (120 scenes)', 'OOD (50 scenes)'])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set(ylabel='Success rate [%]', ylim=(0, 115), title='Closed-loop task success')
    axes[0].legend(frameon=False)
    axes[1].set(ylabel='Mean uncovered fraction', ylim=(0, 1.08), title='Remaining coverage')
    axes[2].set(ylabel='Mean near-surface normal force [N]', ylim=(0, 11), title='Contact force')
    axes[2].axhline(10, color='gray', ls='--', lw=1)
    fig.suptitle('a / b: K_n = 500 N/m, seed 0, checkpoint 40k, work-based coverage')
    fig.savefig(ROOT / 'results/figures/dp_ab_test_summary.png', dpi=180)
    plt.close(fig)

if __name__ == '__main__':
    main()
