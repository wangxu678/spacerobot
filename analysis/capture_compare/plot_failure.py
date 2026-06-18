import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import _load, COLORS
from style_report import apply_style, color, label, COND_LABELS, save_pub

FIG = os.path.join(OUT,'figures')

def plot_failure(fail_methods=('sac',), ref=('rl_dr','prior'), seed=7000, conds=('clean','noise')):
    apply_style()
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2*len(conds),4), sharey=True)
    if len(conds)==1: axes=[axes]
    for ai, (ax, cond) in enumerate(zip(axes, conds)):
        for m in list(fail_methods)+list(ref):
            d=_load(m,cond,seed)
            if d is None: continue
            y=d['dist'].mean(1)*100
            ax.plot(np.arange(len(y)), y, color=color(m), label=label(m), lw=1.8,
                    ls=('--' if m in fail_methods else '-'))
        ax.axhline(5, color='#444', ls=':', lw=1,
                   label=('5 cm 捕获窗口' if ai == len(axes)-1 else None))
        ax.set_title(COND_LABELS.get(cond, cond)); ax.set_xlabel('时间步'); ax.set_ylim(0,None)
    axes[0].set_ylabel('臂尖→捕获点平均距离 (cm)'); axes[-1].legend(fontsize=8)
    fig.suptitle('off-policy SAC（同任务公平重训）无法收敛；on-policy PPO 成功')
    save_pub(fig, os.path.join(FIG,'failure_offpolicy'))
    plt.close(fig); print('[fig] failure_offpolicy')

if __name__ == '__main__':
    plot_failure()
