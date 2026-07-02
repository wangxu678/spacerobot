#!/usr/bin/env python3
"""
Cheap feasibility test (NO training): can the GJM prior bring ALL 4 arms to their
goals simultaneously, vs the current setup where top arms (2,3) are locked?

Reports per-arm final distance (d0..d3) and per-arm reach success (d<0.10),
plus base attitude/drift, for two conditions on identical goals:
  (a) locked   : arms 2,3 frozen (current setup, raw[12:24]=0)
  (b) 4-arm    : all 4 arms driven by GJM prior toward their goals
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [_WT, os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), os.path.join(_WT, 'utils')]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gym
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
import ppo_quad as P

POS_ACT_LIMIT, ORI_ACT_LIMIT = 2.0942, 3.14


def prior_action(prior, sim, goals, lock_top, prior_scale_factor=1.0):
    raw = prior.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    if lock_top:
        raw[12:24] = 0.0
    out = np.zeros(24)
    thresh = np.sqrt(POS_ACT_LIMIT ** 2 + ORI_ACT_LIMIT ** 2)
    n_arms = 2 if lock_top else 4
    for arm in range(n_arms):
        pp = raw[arm * 6:arm * 6 + 3]; op = raw[arm * 6 + 3:arm * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (thresh / n) * prior_scale_factor if n > thresh else prior_scale_factor
        out[arm * 6:arm * 6 + 3] = pp * s
        out[arm * 6 + 3:arm * 6 + 6] = op * s
    return out


def run(env, prior, lock_top, seed, max_ep_len, prior_scale_factor):
    np.random.seed(seed); env.seed(seed)
    env.reset()
    o = env._get_obs()['observation']
    last = {}
    for _ in range(max_ep_len):
        g = P.extract_goals(o)
        a = prior_action(prior, env.sim, g, lock_top, prior_scale_factor)
        a = np.clip(a, env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        rd = info.get('reward_dict', {})
        if rd:
            last = rd
        if done:
            break
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=8)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--max-ep-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=3000)
    ap.add_argument('--prior-scale-factor', type=float, default=1.0)
    args = ap.parse_args()

    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3)
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped

    for lock_top, tag in ((True, 'locked(2-arm)'), (False, '4-arm-active')):
        D = {k: [] for k in ['d0', 'd1', 'd2', 'd3']}
        drift = []
        for ep in range(args.episodes):
            last = run(env, prior, lock_top, args.seed + ep, args.max_ep_len, args.prior_scale_factor)
            for k in D:
                D[k].append(float(last.get(k, 999.0)))
            drift.append(float(last.get('base_drift_metric', last.get('base_drift', np.nan))))
        print(f"\n=== {tag} | gain={args.gain} | {args.episodes} eps ===")
        for k in ['d0', 'd1', 'd2', 'd3']:
            arr = np.array(D[k])
            sr = float(np.mean(arr < 0.10))
            valid = arr[arr < 900]
            md = float(np.mean(valid)) if len(valid) else float('nan')
            print(f"  {k}: reach<10cm SR={sr:.2f}  mean_d={md:.3f}  (raw mean incl. 999: {np.mean(arr):.1f})")
        print(f"  base_drift mean = {np.nanmean(drift):.4f}")
    env.close()


if __name__ == '__main__':
    main()
