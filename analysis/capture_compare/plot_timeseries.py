import os, sys, glob, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT

DATA = os.path.join(OUT, 'data', 'timeseries'); FIG = os.path.join(OUT, 'figures')
METHOD_ORDER = ['prior','ff','ff_lpf','rl_clean','rl_dr','sac','bc']
COLORS = {'prior':'#7f7f7f','ff':'#1f77b4','ff_lpf':'#17becf','rl_clean':'#2ca02c',
          'rl_dr':'#d62728','sac':'#9467bd','bc':'#8c564b'}

def _load(method, cond, seed):
    f = os.path.join(DATA, f'{method}__{cond}__seed{seed}.npz')
    return np.load(f) if os.path.exists(f) else None

# spec: (name, fn(d)->1D series, ylabel, ylim_bottom0)
SPECS = [
    ('dist',      lambda d: d['dist'].mean(1)*100,        'mean tip->point dist (cm)', True),
    ('base_att',  lambda d: d['base_att_deg'],            'base attitude err (deg)',  True),
    ('vmis',      lambda d: d['vmis'].mean(1)*100,        'rel. contact speed (cm/s)',True),
    ('base_drift',lambda d: d['base_drift_m']*1000,       'base drift (mm)',          True),
    ('base_omega',lambda d: np.linalg.norm(d['base_omega'],axis=1), 'base |omega| (rad/s)', True),
    ('energy_cum',lambda d: np.cumsum((d['action']**2).sum(1)), 'cumulative effort (sum a^2)', True),
]

def plot_all(seed=7000, conds=('clean','noise')):
    os.makedirs(FIG, exist_ok=True)
    methods = [m for m in METHOD_ORDER if _load(m, 'clean', seed) is not None]
    for name, fn, ylabel, b0 in SPECS:
        fig, axes = plt.subplots(1, len(conds), figsize=(5.2*len(conds), 4), sharey=True)
        if len(conds) == 1: axes = [axes]
        for ax, cond in zip(axes, conds):
            for m in methods:
                d = _load(m, cond, seed)
                if d is None: continue
                y = fn(d); ax.plot(np.arange(len(y)), y, color=COLORS.get(m), label=m, lw=1.6)
                cs = int(d['cap_step'])
                if cs >= 0: ax.scatter([cs], [y[cs]], color=COLORS.get(m), s=28, zorder=5)
            ax.set_title(f'{cond}'); ax.set_xlabel('timestep')
            if b0: ax.set_ylim(0, None)
        axes[0].set_ylabel(ylabel); axes[-1].legend(fontsize=8)
        for ext in ('png','pdf','svg'):
            fig.savefig(os.path.join(FIG, f'ts_{name}.{ext}'), bbox_inches='tight')
        plt.close(fig); print('[fig] ts_'+name)

if __name__ == '__main__':
    plot_all()
