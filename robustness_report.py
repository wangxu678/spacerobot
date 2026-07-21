#!/usr/bin/env python3
"""robustness_report.py — render runs/robustness/*.csv into markdown three-line tables.

Reads the aggregate CSVs written by robustness_suite.py and emits, per experiment, a
method x condition success-rate table (cell = succ% [Wilson lo,hi]) plus an auxiliary
metric table (peak base attitude, convergence step, steady-state error). Also builds the
cross-experiment "robustness gain" summary table from the high-noise columns.

Usage:  python3 robustness_report.py            # all experiments found
        python3 robustness_report.py --exp 2 3  # subset
"""
import os, csv, argparse
from collections import OrderedDict, defaultdict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'robustness')
METHOD_ORDER = ['prior', 'ff', 'ff_lpf', 'rl_clean', 'rl_dr', 'ff_rl', 'bc']
TITLES = {
    1: 'E1 三层架构逐层贡献度消融',
    2: 'E2 基座惯量参数摄动（控制器 GJM 失配，物理保真）',
    3: 'E3 目标位姿测量噪声',
    4: 'E4 控制回路时延',
    5: 'E5 关节执行器不确定性',
    6: 'E6 视觉野值与丢帧',
    7: 'E7 基座质量全区间扫参 @frac0.2（机理佐证，非泛化主张）',
    8: 'E8 目标半径/几何参数前馈失配',
}


def load(exp):
    path = os.path.join(OUT, f'exp{exp}.csv')
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    conds = list(OrderedDict((r['condition'], None) for r in rows))
    methods = [m for m in METHOD_ORDER if any(r['method'] == m for r in rows)]
    cell = {(r['method'], r['condition']): r for r in rows}
    return methods, conds, cell


def md_table(methods, conds, cell, field, fmt):
    head = '| 方法 | ' + ' | '.join(conds) + ' |'
    sep = '|' + '---|' * (len(conds) + 1)
    lines = [head, sep]
    for m in methods:
        cells = []
        for c in conds:
            r = cell.get((m, c))
            cells.append(fmt(r) if r else '—')
        lines.append(f'| **{m}** | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def succ_fmt(r):
    return f"{float(r['succ_pct']):.0f}% [{float(r['wilson_lo']):.0f},{float(r['wilson_hi']):.0f}]"


def att_fmt(r):
    return f"{float(r['base_att_peak_deg']):.2f}"


def report(exp):
    data = load(exp)
    if data is None:
        return None
    methods, conds, cell = data
    n = cell[(methods[0], conds[0])]['n']
    out = [f"\n## {TITLES.get(exp, f'E{exp}')}  (n={n}/工况)\n"]
    out.append("**捕获成功率（Wilson 95% CI）**\n")
    out.append(md_table(methods, conds, cell, 'succ_pct', succ_fmt))
    out.append("\n**峰值基座姿态扰动 (°)**\n")
    out.append(md_table(methods, conds, cell, 'base_att_peak_deg', att_fmt))
    if exp == 7:
        out.append("\n> 注：本实验仅用于机理解释与规律佐证，本文核心结论均基于 250kg 固定基座条件，"
                   "不构成跨基座质量的泛化性主张。")
    return '\n'.join(out)


def gain_summary(exps):
    """Cross-experiment gain table: ff vs rl_dr success at the strongest perturbation cell."""
    spec = {
        2: ('noise0.2,err=+30%', 'noise0.2,err=-30%'),
        3: ('pose-hi+w0.2',),
        4: ('delay=3step',),
    }
    label = {2: '基座惯量误差(±30%@ω0.2)', 3: '目标位姿噪声(5cm/2°+ω0.2)', 4: '控制时延(3步)'}
    rows = []
    for e in (2, 3, 4):
        data = load(e)
        if not data:
            continue
        _, conds, cell = data
        for cond in spec[e]:
            ff = cell.get(('ff', cond)); rl = cell.get(('rl_dr', cond))
            if ff and rl:
                rows.append((label[e], cond, float(ff['succ_pct']), float(rl['succ_pct'])))
                break
    if not rows:
        return ''
    out = ["\n## 多类扰动鲁棒增益汇总表（强扰动工况：模型法 ff vs 本文 rl_dr）\n"]
    out.append("| 扰动类型 | ff 成功率 | rl_dr 成功率 | 相对增益 | 核心机理 |")
    out.append("|---|---|---|---|---|")
    mech = {2: '模型失配补偿', 3: '传感误差抑制', 4: '相位自适应补偿'}
    for i, (lab, cond, ff, rl) in enumerate(rows):
        gain = f"+{rl - ff:.0f}pp" if rl >= ff else f"{rl - ff:.0f}pp"
        e = [2, 3, 4][i]
        out.append(f"| {lab} | {ff:.0f}% | {rl:.0f}% | {gain} | {mech[e]} |")
    out.append("\n> ω 估计噪声行见现有交叉结论（eval_omega_noise）：ff 高噪坍塌、rl_dr ~98%。")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=int, nargs='+', default=list(range(1, 9)))
    args = ap.parse_args()
    print("# 鲁棒性实验套件结果（自动生成自 runs/robustness/*.csv）")
    for e in args.exp:
        r = report(e)
        if r:
            print(r)
    print(gain_summary(args.exp))


if __name__ == '__main__':
    main()
