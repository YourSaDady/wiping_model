"""Replay representative b test cases with checkpoint 40000; save traces and plots."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from diffusion_policy.policy import DiffusionPolicy
from wipe.config import TASK
from wipe.coverage import Coverage
from wipe.evaluate import evaluate_policy
from wipe.scene import make_scene

ROOT = Path(__file__).resolve().parents[1]
CASES = [('tilt20_ke2e4', 0), ('tilt28_ke2e4', 0), ('tilt15_ke5e4', 3), ('tilt10_ke3e5', 6)]

def main():
    trace_dir=ROOT/'results/raw/b_failure_traces'
    trace_dir.mkdir(parents=True,exist_ok=True)
    policy=DiffusionPolicy(str(ROOT/'runs/K500_b_s0'),'40000',device='mps')
    source=pd.read_csv(ROOT/'results/dp/K500_b_s0_test_episodes.csv')
    summaries=[]
    def save(job,out):
        scene=job['scene']; s=np.asarray(out['samples']); m=out['metrics']
        name=f'{scene.table}_test{scene.index}'
        np.savez_compressed(trace_dir/f'{name}.npz',samples=s,scene=json.dumps(scene.to_dict()),
                            **out['trace'])
        ref=source[(source.table==scene.table)&(source['index']==scene.index)].iloc[0]
        for k in ('uncovered','peak_fn','mean_fn_wipe'):
            if not np.isclose(m[k],ref[k],rtol=1e-4,atol=1e-5):
                raise RuntimeError(f'{name}: replay mismatch for {k}: {m[k]} vs {ref[k]}')
        coverage=Coverage(scene.L)
        progress=[]
        for i,row in enumerate(s):
            coverage.add(row[1],row[2],row[4],power=row[5],dt=row[0]-s[i-1,0] if i else 0)
            progress.append(coverage.uncovered)
        fig,axs=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
        axs[0].plot(s[:,1],s[:,2],color='gray',lw=.7,alpha=.6)
        touch=s[:,4]>1
        axs[0].scatter(s[touch,1],s[touch,2],c=s[touch,0],s=1,cmap='viridis')
        axs[0].plot([0,scene.L,scene.L,0,0],[0,0,scene.L,scene.L,0],color='black')
        axs[0].set(xlabel='Table u [m]',ylabel='Table v [m]',title='Tool path (contact colored by time)',aspect='equal')
        axs[1].plot(s[:,0],s[:,4],label='100 Hz force',lw=.8)
        axs[1].axhline(20,color='red',ls='--',label='20 N limit')
        axs[1].axhline(10,color='gray',ls=':')
        axs[1].set(xlabel='Time [s]',ylabel='Normal force [N]',title=f'1 kHz peak: {m["peak_fn"]:.2f} N')
        axs[1].legend(fontsize=8)
        axs[2].plot(s[:,0],progress,color='#3978ac')
        axs[2].axhline(.1,color='red',ls='--')
        axs[2].set(xlabel='Time [s]',ylabel='Uncovered fraction',ylim=(-.03,1.03),title='Work-based coverage')
        fig.suptitle(f'Label b | {scene.table}, test scene {scene.index} | success={m["success"]}')
        fig.savefig(ROOT/f'results/figures/dp_b_{name}.png',dpi=160)
        plt.close(fig)
        row=dict(table=scene.table,index=scene.index,**m)
        # Observable path extents after first contact, relative to the square side.
        if touch.any():
            active=s[touch]
            row.update(contact_u_span_over_L=float(np.ptp(active[:,1])/scene.L),
                       contact_v_span_over_L=float(np.ptp(active[:,2])/scene.L),
                       force_over_20_sample_count=int((s[:,4]>20).sum()))
        summaries.append(row)
        print(name,m,flush=True)
    jobs=[dict(scene=make_scene(t,'test',i),K_n=500,seed=make_scene(t,'test',i).seed,
               table=t,index=i) for t,i in CASES]
    evaluate_policy(policy,jobs,n_workers=4,n_exec=8,t_max=50,on_result=save)
    pd.DataFrame(summaries).to_csv(ROOT/'results/dp/K500_b_s0_failure_cases.csv',index=False)

if __name__=='__main__':
    main()
