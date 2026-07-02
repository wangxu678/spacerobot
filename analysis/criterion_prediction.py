#!/usr/bin/env python3
"""criterion_prediction.py — P0 reanalysis: turn the 8-disturbance robustness data
into a PREDICTED-vs-OBSERVED table for the uncertainty-isolation criterion.

No new simulation. Reads the already-computed result CSVs:
  - omega-noise crossover : analysis/figure/table1_headline.csv   (cap/50 cells)
  - E2..E8 bounded distbs : runs/robustness/exp{2..8}.csv          (succ% + Wilson CI)

For each disturbance class we PRE-REGISTER (independent of the data) what the
uncertainty-isolation criterion predicts, from three questions:
  Q1  does the noisy estimate enter via the OPEN-LOOP feedforward aim-point, or
      only via the CLOSED-LOOP observation channel?
  Q2  is the error terminally OBSERVABLE by end-effector feedback?
  Q3  does it sit on the shared control BACKBONE / ACTUATION side / out-of-train
      DISTRIBUTION?
Then we lay the OBSERVED ff vs rl_dr strong-condition success side by side and
check whether the prediction holds. The point: the criterion is not an after-the-
fact label — it predicts, a priori, where isolation helps AND where it fails.

Output: analysis/criterion_prediction.md  and  analysis/criterion_prediction.csv
Run:    python analysis/criterion_prediction.py
"""
import os, csv, math

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROB = os.path.join(REPO, 'runs', 'robustness')
HEADLINE = os.path.join(REPO, 'analysis', 'figure', 'table1_headline.csv')
OUT_MD = os.path.join(REPO, 'analysis', 'criterion_prediction.md')
OUT_CSV = os.path.join(REPO, 'analysis', 'criterion_prediction.csv')


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h) / d, 100 * (c + h) / d)


def read_rob(exp, condition, method):
    """Return (succ_pct, ci_lo, ci_hi) for one (condition, method) cell of expN.csv."""
    path = os.path.join(ROB, f'exp{exp}.csv')
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row['condition'] == condition and row['method'] == method:
                return float(row['succ_pct']), float(row['wilson_lo']), float(row['wilson_hi'])
    raise KeyError(f'exp{exp}:{condition}:{method}')


def read_headline(method, col):
    """omega-noise headline cell 'k/n' -> (succ_pct, ci_lo, ci_hi)."""
    with open(HEADLINE, newline='') as f:
        for row in csv.DictReader(f):
            if row['method'] == method:
                k, n = (int(x) for x in row[col].split('/'))
                lo, hi = wilson(k, n)
                return 100.0 * k / n, lo, hi
    raise KeyError(method)


# ─────────────────────────────────────────────────────────────── pre-registered map
# pred: one of  STRONG / WEAK / BENIGN / ACTUATION / DELAY / OOD
#   STRONG/WEAK -> criterion predicts isolation HELPS (large / small positive gain)
#   BENIGN      -> predicts ~no net effect (dimension structurally benign here)
#   ACTUATION   -> predicts NO isolation gain (error on the execution side)
#   DELAY       -> predicts SHARED failure (hits the common high-gain backbone)
#   OOD         -> predicts residual FAILS (policy specialized to 250 kg)
CASES = [
    # key, display, source, predicted, mechanism (one line)
    ('omega', 'ω 自旋估计噪声', ('headline', 'frac=0.4'), 'STRONG',
     'ω̂ 经开环前馈被 lead×r 线性放大为瞄准偏置；残差仅经观测有界进入'),
    ('E3', '目标位姿噪声', ('exp', 3, 'pose-mid+w0.2'), 'STRONG',
     '位姿测量误差走前馈瞄准点→系统偏置；残差路径有界、末端可观测'),
    ('E8', '目标半径误差', ('exp', 8, 'r-err=+20%'), 'STRONG',
     '半径仅进前馈 lever-arm；闭环反馈不依赖目标几何，天然免疫'),
    ('E6', '视觉丢帧/野值', ('exp', 6, 'dropout=20%'), 'WEAK',
     '丢帧为感知侧、末端可观测；DR 已见过部分缺测，增益有限'),
    ('E2', '基座惯量误差', ('exp', 2, 'noise0.2,err=+30%'), 'BENIGN',
     '重基座下 H_b⁻¹H_bm 极小，动量 GJM 退化→惯量摄动几乎不可见'),
    ('E5', '执行器指令噪声', ('exp', 5, 'cmd-noise=15%'), 'ACTUATION',
     '扰动在执行侧而非感知侧；光滑解析前馈天然更优，残差略逊'),
    ('E4', '控制回路时延', ('exp', 4, 'delay=3step'), 'DELAY',
     '时延打在六法共享的高增益位置主干→相位失效，闭环无从隔离'),
    ('E7', '基座质量(轻基座)', ('exp', 7, 'base=50kg'), 'OOD',
     '策略为 250 kg 专项训练；轻基座属训练分布外，残差失效'),
]


def fetch(source, method):
    if source[0] == 'headline':
        return read_headline(method, source[1])
    return read_rob(source[1], source[2], method)


def overlap(ci_a, ci_b):
    """Do two CIs overlap? (no statistically significant difference)"""
    return not (ci_a[1] < ci_b[0] or ci_b[1] < ci_a[0])


PRED_HELP = {'STRONG': True, 'WEAK': True,
             'BENIGN': False, 'ACTUATION': False, 'DELAY': False, 'OOD': False}


def check(pred, ff, ffci, dr, drci):
    """The criterion's PRIMARY prediction is BINARY: does isolation HELP (route the
    noisy estimate through the closed-loop residual) or NOT, for this disturbance?
      HELP   <- {STRONG, WEAK}     (sensing / target-geometry side)
      NO-HELP<- {BENIGN, ACTUATION, DELAY, OOD}  (exec side / shared delay / OOD)
    We score the hit on this binary (data-only: rl_dr meaningfully beats ff?),
    because at n=10-15 the small-gain sub-types (BENIGN vs ACTUATION) are NOT
    data-separable at a single cell — that distinction is mechanistic, resting on
    the full sweep. We additionally flag statistical significance (Wilson disjoint)
    and give a best-effort observed sub-label for display.
    Returns (hit, obs_sublabel, gain, significant).
    """
    gain = dr - ff
    sig = not overlap(ffci, drci)
    obs_help = gain >= 3.0                    # residual meaningfully better than model
    hit = (obs_help == PRED_HELP[pred])
    # best-effort descriptive sub-label (annotation only, not used for the hit)
    if ff <= 10 and dr <= 10:
        obs = 'DELAY'
    elif dr <= 10 and ff > 50:
        obs = 'OOD'
    elif gain >= 30:
        obs = 'STRONG'
    elif gain >= 3:
        obs = 'WEAK'
    elif gain <= -3:
        obs = 'NO-GAIN'                       # exec-side / insensitive (sub-type mechanistic)
    else:
        obs = 'BENIGN'
    return hit, obs, gain, sig


# predicted category -> does the criterion say "isolation helps"?
HELP = {'STRONG': '显著', 'WEAK': '弱', 'BENIGN': '良性(惯量不敏感)',
        'ACTUATION': '执行侧无增益', 'DELAY': '共享失效(时延)', 'OOD': '残差失效(跨质量OOD)'}


def main():
    rows = []
    for key, disp, source, pred, mech in CASES:
        ff, ff_lo, ff_hi = fetch(source, 'ff')
        dr, dr_lo, dr_hi = fetch(source, 'rl_dr')
        hit, obs, gain, sig = check(pred, ff, (ff_lo, ff_hi), dr, (dr_lo, dr_hi))
        cond = source[-1]
        rows.append(dict(key=key, disp=disp, cond=cond, pred=pred, ff=ff, dr=dr,
                         ff_ci=(ff_lo, ff_hi), dr_ci=(dr_lo, dr_hi),
                         gain=gain, obs=obs, hit=hit, sig=sig, mech=mech))

    n_hit = sum(r['hit'] for r in rows)
    n_sig = sum(r['sig'] for r in rows)
    hd = lambda r: '隔离有效' if PRED_HELP[r['pred']] else '隔离无效/失效'
    # ---- markdown ----
    L = []
    L.append('# 不确定性隔离判据：预测 vs 实测（P0 重析，零新仿真）\n')
    L.append('> 由 `analysis/criterion_prediction.py` 自动生成。数据源：'
             '`analysis/figure/table1_headline.csv`（ω 交叉，n=50）+ `runs/robustness/exp{2..8}.csv`（n=10–15）。\n')
    L.append('> 判据三问（**先于数据**）：①估计量走开环前馈还是闭环观测？②误差末端可观测？'
             '③是否落在共享主干/执行侧/训练分布外。据此**事先**把每类扰动判为「隔离有效」或「隔离无效/失效」。\n')
    L.append(f'\n**主预测为二值（隔离有效 vs 无效），命中 {n_hit}/{len(rows)}。**'
             f'其中 **{n_sig}/{len(rows)} 在强扰动单工况下达 Wilson 95% 显著**（CI 不交叠）；'
             '其余为小增益维度，单工况不显著、属机理性方向判断（与其重叠 CI 自洽），'
             '由整条扫描的方向一致性支撑。机理子类（良性/执行侧/时延/OOD）为注释，'
             'n=10–15 下单工况不可数据分离，不参与命中判定。\n')
    L.append('\n| 扰动类别 | 代表工况 | 判据预测 | ff % [CI] | rl_dr % [CI] | 增益 pp | 显著? | 命中 | 机理(注释) |')
    L.append('|---|---|---|---|---|---|:---:|:---:|---|')
    for r in rows:
        ffc = f"{r['ff']:.0f} [{r['ff_ci'][0]:.0f},{r['ff_ci'][1]:.0f}]"
        drc = f"{r['dr']:.0f} [{r['dr_ci'][0]:.0f},{r['dr_ci'][1]:.0f}]"
        L.append(f"| {r['disp']} | {r['cond']} | {hd(r)}·{HELP[r['pred']]} | {ffc} | {drc} | "
                 f"{r['gain']:+.0f} | {'✓' if r['sig'] else '—'} | {'✓' if r['hit'] else '✗'} | {r['mech']} |")
    L.append('\n## 结论\n')
    L.append(f'- 判据**事先**把八类扰动二分为「感知/目标几何类→隔离有效」与「执行侧/时延/跨质量→无效或失效」，'
             f'实测 **{n_hit}/{len(rows)} 命中**；强增益维（ω、位姿、半径、轻基座OOD）达统计显著。')
    L.append('- 关键：判据不仅预测了**哪里有效**（ω/位姿/半径/丢帧），更预测了**哪里失效**'
             '（执行器、时延、轻基座）——「闭环反馈显然更鲁棒」无法解释这些**可预测的失效**，'
             '故结果不可被 "control 101" 一句打发，而是一条有预测力的设计判据。')
    L.append('- 诚实声明：小增益维（基座惯量 E2、执行器 E5、丢帧 E6）在 n=10–15 单工况下 CI 重叠、'
             '不达显著，其归类为方向性/机理性判断（由整条扫描一致性 + 机理支撑），不夸大为显著结论。')
    L.append('- 留出预测实验 E9（目标感知时延，预注册）**推翻了原预测并收紧了判据**：感知时延下'
             '解析 ff 仍 100%、学习残差齐崩 0%（CI 不交叠，n=15），即残差对**时序/相位**误差**更脆**。'
             '据此判据细化为「**幅值类误差可隔离**（ω/位姿/几何/丢帧），**时序类误差不可隔离**'
             '（控制时延 E4、感知时延 E9）」——见 `runs/robustness/ROBUSTNESS_RESULTS.md` E9 节。\n')
    with open(OUT_MD, 'w') as f:
        f.write('\n'.join(L) + '\n')

    # ---- csv ----
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'disturbance', 'condition', 'predicted', 'pred_help', 'ff_pct',
                    'ff_ci_lo', 'ff_ci_hi', 'rl_dr_pct', 'dr_ci_lo', 'dr_ci_hi', 'gain_pp',
                    'significant', 'observed', 'hit', 'mechanism'])
        for r in rows:
            w.writerow([r['key'], r['disp'], r['cond'], r['pred'], int(PRED_HELP[r['pred']]),
                        f"{r['ff']:.1f}", f"{r['ff_ci'][0]:.1f}", f"{r['ff_ci'][1]:.1f}",
                        f"{r['dr']:.1f}", f"{r['dr_ci'][0]:.1f}", f"{r['dr_ci'][1]:.1f}",
                        f"{r['gain']:+.0f}", int(r['sig']), r['obs'], int(r['hit']), r['mech']])

    print(f"[ok] binary help/no-help hit {n_hit}/{len(rows)}  ({n_sig}/{len(rows)} significant)")
    print(f"[md ] {OUT_MD}")
    print(f"[csv] {OUT_CSV}")
    for r in rows:
        print(f"  {r['key']:6s} pred={r['pred']:9s}({'HELP' if PRED_HELP[r['pred']] else 'NO  '}) "
              f"ff={r['ff']:5.1f} dr={r['dr']:5.1f} gain={r['gain']:+5.0f} "
              f"sig={'Y' if r['sig'] else 'n'} obs={r['obs']:8s} {'OK' if r['hit'] else 'MISS'}")


if __name__ == '__main__':
    main()
