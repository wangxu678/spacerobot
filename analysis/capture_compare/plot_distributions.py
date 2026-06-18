import os, sys, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS
from style_report import apply_style, color, label, COND_LABELS, save_pub

FIG = os.path.join(OUT,'figures')
# (column, 中文标题, captured-only?)
SPECS = [('contact_speed','捕获时接触速度 (m/s)', True),
         ('base_att_peak','基座姿态峰值 (°)', False),
         ('base_att_rms','基座姿态 RMS (°)', False),
         ('base_drift_peak','基座漂移峰值 (mm)', False),
         ('time_to_capture','捕获用时 (步)', True),
         ('energy','控制能耗 (Σa²)', False),
         ('final_dist','最终臂尖距离 (cm)', False),
         ('jerk_rms','动作 jerk RMS', False)]

def _boxplot(ax, data, ticklabels):
    """兼容新旧 matplotlib：labels= 已弃用改用 tick_labels=。"""
    try:
        return ax.boxplot(data, tick_labels=ticklabels, patch_artist=True)
    except TypeError:
        return ax.boxplot(data, labels=ticklabels, patch_artist=True)

def plot_all():
    apply_style()
    df = pd.read_csv(os.path.join(OUT,'data','aggregate.csv'))
    methods = [m for m in METHOD_ORDER if m in set(df['method'])]
    os.makedirs(FIG, exist_ok=True)
    for col, title, succ_only in SPECS:
        fig, axes = plt.subplots(1, 2, figsize=(11,4), sharey=True)
        for ax, cond in zip(axes, ['clean','noise']):
            data = []
            for m in methods:
                sub = df[(df.method==m)&(df.cond==cond)]
                if succ_only: sub = sub[sub.captured==1]
                data.append(sub[col].dropna().values)
            bp = _boxplot(ax, data, [label(m) for m in methods])
            for patch, m in zip(bp['boxes'], methods): patch.set_facecolor(color(m))
            ax.set_title(f'{title} — ' + COND_LABELS.get(cond, cond))
            ax.tick_params(axis='x', rotation=30)
            for lab in ax.get_xticklabels(): lab.set_ha('right')
        save_pub(fig, os.path.join(FIG, f'box_{col}'))
        plt.close(fig); print('[fig] box_'+col)

if __name__ == '__main__':
    plot_all()
