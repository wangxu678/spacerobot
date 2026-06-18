import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
# 统一样式 + 中文标签 + 矢量导出（并为下游脚本回退别名 COLORS=PALETTE / METHOD_ORDER）
from style_report import (apply_style, PALETTE as COLORS, METHOD_ORDER,
                          METHOD_LABELS, COND_LABELS, color, label, save_pub)

DATA = os.path.join(OUT, 'data', 'timeseries'); FIG = os.path.join(OUT, 'figures')

def _load(method, cond, seed):
    f = os.path.join(DATA, f'{method}__{cond}__seed{seed}.npz')
    return np.load(f) if os.path.exists(f) else None

# spec: (name, fn(d)->1D series, ylabel(中文), ylim_bottom0, thresh 或 None, thresh_label)
SPECS = [
    ('dist',      lambda d: d['dist'].mean(1)*100,        '臂尖→捕获点平均距离 (cm)', True,  5,   '5 cm 捕获窗口'),
    ('base_att',  lambda d: d['base_att_deg'],            '基座姿态误差 (°)',         True,  None, None),
    ('vmis',      lambda d: d['vmis'].mean(1)*100,        '相对接触速度 (cm/s)',      True,  5,   '5 cm/s 窗口'),
    ('base_drift',lambda d: d['base_drift_m']*1000,       '基座漂移 (mm)',            True,  None, None),
    ('base_omega',lambda d: np.linalg.norm(d['base_omega'],axis=1), '基座角速度模 |ω| (rad/s)', True, None, None),
    ('energy_cum',lambda d: np.cumsum((d['action']**2).sum(1)), '累计控制能耗 (Σa²)', True, None, None),
]

def plot_all(seed=7000, conds=('clean','noise')):
    apply_style()
    os.makedirs(FIG, exist_ok=True)
    methods = [m for m in METHOD_ORDER if _load(m, 'clean', seed) is not None]
    for name, fn, ylabel, b0, thresh, thr_lbl in SPECS:
        fig, axes = plt.subplots(1, len(conds), figsize=(5.2*len(conds), 4), sharey=True)
        if len(conds) == 1: axes = [axes]
        for ai, (ax, cond) in enumerate(zip(axes, conds)):
            for m in methods:
                d = _load(m, cond, seed)
                if d is None: continue
                y = fn(d); ax.plot(np.arange(len(y)), y, color=color(m), label=label(m), lw=1.6)
                cs = int(d['cap_step'])
                if cs >= 0: ax.scatter([cs], [y[cs]], color=color(m), s=28, zorder=5)
            if thresh is not None:
                # 阈值线画在每个子图；图例条目只在含图例的最后一个子图标注一次，避免重复
                ax.axhline(thresh, color='#444', ls=':', lw=1,
                           label=(thr_lbl if ai == len(axes)-1 else None))
            ax.set_title(COND_LABELS.get(cond, cond)); ax.set_xlabel('时间步')
            if b0: ax.set_ylim(0, None)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=8, ncol=1)
        save_pub(fig, os.path.join(FIG, f'ts_{name}'))
        plt.close(fig); print('[fig] ts_'+name)

if __name__ == '__main__':
    plot_all()
