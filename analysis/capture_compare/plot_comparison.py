import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS
from style_report import apply_style, color, label, COND_LABELS, save_pub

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
    apply_style()
    df = pd.read_csv(os.path.join(OUT,'data','aggregate.csv'))
    a = _agg(df); os.makedirs(FIG, exist_ok=True)
    a['s_cap']=_norm_good(a['capture_rate'],False); a['s_soft']=_norm_good(a['contact'],True)
    a['s_base']=_norm_good(a['att'],True); a['s_energy']=_norm_good(a['energy'],True)
    a['s_fast']=_norm_good(a['ttc'],True)
    axes_lbl=['捕获率','软接触','低基座扰动','低能耗','快收敛']
    score_cols=['s_cap','s_soft','s_base','s_energy','s_fast']
    methods=[m for m in METHOD_ORDER if m in set(a['method'])]
    # --- 雷达图（噪声工况） ---
    sub=a[a.cond=='noise']; ang=np.linspace(0,2*np.pi,len(axes_lbl),endpoint=False)
    ang=np.r_[ang,ang[:1]]
    fig=plt.figure(figsize=(7,7)); ax=fig.add_subplot(111,polar=True)
    for m in methods:
        r=sub[sub.method==m][score_cols].values
        if not len(r): continue
        r=np.r_[r[0],r[0][:1]]; ax.plot(ang,r,color=color(m),label=label(m)); ax.fill(ang,r,color=color(m),alpha=0.1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(axes_lbl)
    ax.set_title('多指标雷达图（' + COND_LABELS['noise'] + '）'); ax.legend(bbox_to_anchor=(1.2,1.0),fontsize=8)
    save_pub(fig, os.path.join(FIG,'radar_noise'))
    plt.close(fig); print('[fig] radar_noise')
    # --- clean->noise 退化条形图（捕获率） ---
    piv=a.pivot(index='method',columns='cond',values='capture_rate').reindex(methods)
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(methods)); w=0.35
    b1=ax.bar(x-w/2,piv['clean'],w,label='完美 ω',color='#9ecae1')
    b2=ax.bar(x+w/2,piv['noise'],w,label='噪声 ω',color='#fc9272')
    ax.set_xticks(x); ax.set_xticklabels([label(m) for m in methods],rotation=30)
    for lab in ax.get_xticklabels(): lab.set_ha('right')
    ax.set_ylabel('捕获率')
    ax.set_title('clean→noise 退化（鲁棒性交叉）'); ax.legend()
    ax.bar_label(b1, fmt='%.2f', fontsize=7); ax.bar_label(b2, fmt='%.2f', fontsize=7)
    save_pub(fig, os.path.join(FIG,'degradation_bar'))
    plt.close(fig); print('[fig] degradation_bar')
    # --- scoreboard CSV（噪声工况平均分；数据不变） ---
    sub2=sub.copy(); sub2['overall']=sub2[score_cols].mean(1)
    sub2[['method','overall']+score_cols].sort_values('overall',ascending=False)\
        .to_csv(os.path.join(OUT,'data','scoreboard_noise.csv'),index=False)
    print('[csv] scoreboard_noise.csv')

if __name__ == '__main__':
    plot_all()
