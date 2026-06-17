import os, sys, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS

FIG = os.path.join(OUT,'figures')
# (column, title, captured-only?)
SPECS = [('contact_speed','contact speed at capture (m/s)', True),
         ('base_att_peak','base attitude peak (deg)', False),
         ('base_att_rms','base attitude RMS (deg)', False),
         ('base_drift_peak','base drift peak (mm)', False),
         ('time_to_capture','time-to-capture (steps)', True),
         ('energy','control effort (sum a^2)', False),
         ('final_dist','final tip dist (cm)', False),
         ('jerk_rms','action jerk RMS', False)]

def plot_all():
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
            bp = ax.boxplot(data, labels=methods, patch_artist=True)
            for patch, m in zip(bp['boxes'], methods): patch.set_facecolor(COLORS.get(m,'#ccc'))
            ax.set_title(f'{title} — {cond}'); ax.tick_params(axis='x', rotation=30)
        for ext in ('png','pdf','svg'):
            fig.savefig(os.path.join(FIG, f'box_{col}.{ext}'), bbox_inches='tight')
        plt.close(fig); print('[fig] box_'+col)

if __name__ == '__main__':
    plot_all()
