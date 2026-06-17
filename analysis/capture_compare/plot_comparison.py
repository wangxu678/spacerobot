import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS

FIG = os.path.join(OUT,'figures')
def _agg(df):
    g = df.groupby(['method','cond'])
    out = g.agg(capture_rate=('captured','mean'),
                contact=('contact_speed','mean'),
                att=('base_att_peak','mean'),
                energy=('energy','mean'),
                ttc=('time_to_capture', lambda s: np.mean(s[s>=0]) if (s>=0).any() else np.nan)).reset_index()
    return out

def _norm_good(s, invert):
    s = s.astype(float); lo, hi = np.nanmin(s), np.nanmax(s)
    if hi-lo < 1e-9: return np.ones_like(s)*0.5
    n = (s-lo)/(hi-lo)
    return 1-n if invert else n

def plot_all():
    df = pd.read_csv(os.path.join(OUT,'data','aggregate.csv'))
    a = _agg(df); os.makedirs(FIG, exist_ok=True)
    a['s_cap']=_norm_good(a['capture_rate'],False); a['s_soft']=_norm_good(a['contact'],True)
    a['s_base']=_norm_good(a['att'],True); a['s_energy']=_norm_good(a['energy'],True)
    a['s_fast']=_norm_good(a['ttc'],True)
    axes_lbl=['capture','soft-contact','low base dist.','low energy','fast']
    score_cols=['s_cap','s_soft','s_base','s_energy','s_fast']
    methods=[m for m in METHOD_ORDER if m in set(a['method'])]
    # --- radar (noise condition) ---
    sub=a[a.cond=='noise']; ang=np.linspace(0,2*np.pi,len(axes_lbl),endpoint=False)
    ang=np.r_[ang,ang[:1]]
    fig=plt.figure(figsize=(7,7)); ax=fig.add_subplot(111,polar=True)
    for m in methods:
        r=sub[sub.method==m][score_cols].values
        if not len(r): continue
        r=np.r_[r[0],r[0][:1]]; ax.plot(ang,r,color=COLORS.get(m),label=m); ax.fill(ang,r,color=COLORS.get(m),alpha=0.1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(axes_lbl); ax.set_title('multi-metric radar (noise)'); ax.legend(bbox_to_anchor=(1.2,1.0),fontsize=8)
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'radar_noise.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] radar_noise')
    # --- clean->noise degradation bar (capture rate) ---
    piv=a.pivot(index='method',columns='cond',values='capture_rate').reindex(methods)
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(methods)); w=0.35
    ax.bar(x-w/2,piv['clean'],w,label='clean',color='#9ecae1')
    ax.bar(x+w/2,piv['noise'],w,label='noise',color='#fc9272')
    ax.set_xticks(x); ax.set_xticklabels(methods,rotation=30); ax.set_ylabel('capture rate')
    ax.set_title('clean->noise degradation (the crossover)'); ax.legend()
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'degradation_bar.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] degradation_bar')
    # --- scoreboard CSV (noise condition mean score) ---
    sub2=sub.copy(); sub2['overall']=sub2[score_cols].mean(1)
    sub2[['method','overall']+score_cols].sort_values('overall',ascending=False)\
        .to_csv(os.path.join(OUT,'data','scoreboard_noise.csv'),index=False)
    print('[csv] scoreboard_noise.csv')

if __name__ == '__main__':
    plot_all()
