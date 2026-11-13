"""Plot tracked policy and hybrid test success; labels c/cp are historical runs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    names=['a','b','c',"c'",'hybrid']
    paths=[f'K500_{x}_s0_test_episodes.csv' for x in ['a','b','c','cp']]+['hybrid_K500_test_episodes.csv']
    dfs=[pd.read_csv(ROOT/'results/dp'/p) for p in paths]
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    x=np.arange(len(names))
    for j,ood in enumerate([False,True]):
        groups=[d[d.ood==ood] for d in dfs]
        rates=[100*d.success.mean() for d in groups]
        bars=ax.bar(x+(j-.5)*.36,rates,width=.34,label='OOD (50)' if ood else 'ID (120)')
        for b,d in zip(bars,groups):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,f'{int(d.success.sum())}/{len(d)}',ha='center',fontsize=8)
    ax.set(xticks=x,xticklabels=names,ylabel='Test success [%]',ylim=(0,114),
           title='Policy labels and hybrid baseline: K_n=500 N/m')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(ROOT/'results/figures/dp_hybrid_test_comparison.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    main()
