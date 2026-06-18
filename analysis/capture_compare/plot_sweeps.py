import os, sys, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT, COND_NOISE
from plot_timeseries import COLORS, METHOD_ORDER
from style_report import apply_style, color, label, save_pub

FIG = os.path.join(OUT,'figures')

# 两条折线图的统一规格：(数值列, y 轴中文标签, 文件名, 标题)
_PLOTS = [('cr', '捕获率',         'sweep_spin_capture', '噪声工况下 捕获率 vs 自旋速率'),
          ('att','基座姿态峰值 (°)','sweep_spin_baseatt',  '噪声工况下 基座姿态峰值 vs 自旋速率')]

def _draw(g):
    """从分组聚合表画两条折线图（中文期刊样式）。"""
    apply_style()
    os.makedirs(FIG, exist_ok=True)
    for col, ylbl, fn, title in _PLOTS:
        fig, ax = plt.subplots(figsize=(6.5,4))
        for m in [x for x in METHOD_ORDER if x in set(g['method'])]:
            s = g[g.method==m].sort_values('spin')
            ax.plot(s['spin'], s[col], '-o', color=color(m), label=label(m))
        ax.set_xlabel('目标自旋速率 (°/s)'); ax.set_ylabel(ylbl)
        ax.legend(fontsize=8); ax.set_title(title)
        save_pub(fig, os.path.join(FIG, fn))
        plt.close(fig); print('[fig]', fn)

def _group(df):
    return df.groupby(['method','spin']).agg(cr=('captured','mean'),
                                             att=('base_att_peak','mean')).reset_index()

def plot_from_csv(csv_path=os.path.join(OUT,'data','sweep_spin.csv')):
    """仅重新样式化：读取已存在的 sweep CSV，不重跑 MuJoCo 回合。"""
    df = pd.read_csv(csv_path)
    _draw(_group(df))

def sweep(methods, values, seeds, cond=COND_NOISE):
    # 重跑回合（慢）：仅在无已存 CSV 时使用
    from log_episode import run_episode
    from metrics import episode_metrics
    rows=[]
    for v in values:
        spin_dir = os.path.join(OUT, 'data', 'sweep_npz', f'spin_{v}')
        for m in methods:
            for sd in seeds:
                rec = run_episode(m, (cond[0], cond[1]), sd, omega_deg=v, out_dir=spin_dir)
                d = np.load(rec['npz_path']); mr = episode_metrics(d); mr['spin']=v; rows.append(mr)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--spins',type=float,nargs='+',default=[6,8,10,11.5])
    ap.add_argument('--methods',nargs='+',default=['prior','ff','ff_lpf','rl_clean','rl_dr'])
    ap.add_argument('--seeds',type=int,nargs='+',default=[7000,7001,7002])
    a=ap.parse_args()
    df=sweep(a.methods,a.spins,a.seeds)
    _draw(_group(df))
    df.to_csv(os.path.join(OUT,'data','sweep_spin.csv'), index=False)
    print('[csv] sweep_spin.csv')

if __name__ == '__main__':
    csv_path = os.path.join(OUT,'data','sweep_spin.csv')
    if os.path.exists(csv_path):
        plot_from_csv(csv_path)   # 仅重新样式化（快，读已存 CSV）
    else:
        main()                    # 无数据时才重跑回合
