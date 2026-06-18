import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import _load, METHOD_ORDER, COLORS
from style_report import apply_style, color, label, COND_LABELS, save_pub

FIG = os.path.join(OUT, 'figures')

def plot_3d(seed=7000, conds=('clean','noise')):
    apply_style()
    os.makedirs(FIG, exist_ok=True)
    methods = [m for m in METHOD_ORDER if _load(m,'clean',seed) is not None]
    for cond in conds:
        fig = plt.figure(figsize=(7,6)); ax = fig.add_subplot(111, projection='3d')
        for m in methods:
            d = _load(m, cond, seed)
            if d is None: continue
            ee = d['ee0_pos']
            ax.plot(ee[:,0], ee[:,1], ee[:,2], color=color(m), label=label(m), lw=1.5)
            ax.scatter(ee[0,0],ee[0,1],ee[0,2], color=color(m), marker='o', s=20)
        site = _load(methods[0], cond, seed)['site0_pos']
        ax.plot(site[:,0],site[:,1],site[:,2], 'k--', lw=1, alpha=0.6, label='捕获点')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
        ax.set_title('臂0 末端三维轨迹（' + COND_LABELS.get(cond, cond) + '）'); ax.legend(fontsize=8)
        save_pub(fig, os.path.join(FIG, f'traj3d_{cond}'))
        plt.close(fig); print('[fig] traj3d_'+cond)

if __name__ == '__main__':
    plot_3d()
