import os, sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import COND_CLEAN, COND_NOISE, OUT
from log_episode import run_episode
from metrics import episode_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+',
                    default=['prior','ff','ff_lpf','rl_clean','rl_dr','bc','sac'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[7000])  # multi-seed: 7000..7009
    ap.add_argument('--repr-seed', type=int, default=7000)           # representative seed for time-series
    args = ap.parse_args()
    conds = [COND_CLEAN, COND_NOISE]
    rows = []
    for method in args.methods:
        for cond in conds:
            for seed in args.seeds:
                rec = run_episode(method, cond, seed)
                d = np.load(rec['npz_path'])
                rows.append(episode_metrics(d))
                print(f'[{method}/{cond[0]}/seed{seed}] cap_step={rec["cap_step"]} T={rec["T"]}',
                      flush=True)
    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'data', 'aggregate.csv'), index=False)
    print('[done] wrote data/aggregate.csv with', len(rows), 'rows')

if __name__ == '__main__':
    main()
