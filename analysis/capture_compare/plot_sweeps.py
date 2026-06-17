import os, sys, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT, COND_NOISE
from log_episode import run_episode
from metrics import episode_metrics
from plot_timeseries import COLORS, METHOD_ORDER

FIG = os.path.join(OUT,'figures')

def sweep(methods, values, seeds, cond=COND_NOISE):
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
    os.makedirs(FIG,exist_ok=True)
    g=df.groupby(['method','spin']).agg(cr=('captured','mean'),att=('base_att_peak','mean')).reset_index()
    for col,lbl,fn in [('cr','capture rate','sweep_spin_capture'),('att','base att peak (deg)','sweep_spin_baseatt')]:
        fig,ax=plt.subplots(figsize=(6.5,4))
        for m in [x for x in METHOD_ORDER if x in set(g['method'])]:
            s=g[g.method==m].sort_values('spin'); ax.plot(s['spin'],s[col],'-o',color=COLORS.get(m),label=m)
        ax.set_xlabel('target spin (deg/s)'); ax.set_ylabel(lbl); ax.legend(fontsize=8); ax.set_title(lbl+' vs spin')
        for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'{fn}.{ext}'),bbox_inches='tight')
        plt.close(fig); print('[fig]',fn)
    df.to_csv(os.path.join(OUT,'data','sweep_spin.csv'), index=False)
    print('[csv] sweep_spin.csv')

if __name__ == '__main__':
    main()
