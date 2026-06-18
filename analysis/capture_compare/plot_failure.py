import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import _load, COLORS

FIG = os.path.join(OUT,'figures')

def plot_failure(fail_methods=('sac',), ref=('rl_dr','prior'), seed=7000, conds=('clean','noise')):
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2*len(conds),4), sharey=True)
    if len(conds)==1: axes=[axes]
    for ax, cond in zip(axes, conds):
        for m in list(fail_methods)+list(ref):
            d=_load(m,cond,seed)
            if d is None: continue
            y=d['dist'].mean(1)*100
            ax.plot(np.arange(len(y)), y, color=COLORS.get(m), label=m, lw=1.8,
                    ls=('--' if m in fail_methods else '-'))
        ax.axhline(5, color='k', ls=':', lw=1, label='5cm capture window')
        ax.set_title(cond); ax.set_xlabel('timestep'); ax.set_ylim(0,None)
    axes[0].set_ylabel('mean tip->point dist (cm)'); axes[-1].legend(fontsize=8)
    fig.suptitle('Off-policy SAC (fair-shot, same task) fails to converge; on-policy PPO succeeds')
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'failure_offpolicy.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] failure_offpolicy')

if __name__ == '__main__':
    plot_failure()
