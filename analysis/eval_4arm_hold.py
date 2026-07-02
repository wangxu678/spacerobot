#!/usr/bin/env python3
"""
Headline result: 4-arm 6-DoF docking-AND-HOLD success rate (GJM prior).

Success criterion (TRUE 4-arm, full 6-DoF):
  every step, all four arms must satisfy  d_i < POS_THRESH (0.10 m)  AND  e_i < ORI_THRESH (0.20 rad),
  held for >= HOLD_WINDOW (5) consecutive steps.
Reports per-seed hold success, hold steps, and per-arm terminal d/e.
Compares 2-arm-locked vs 4-arm-active so the multi-arm claim is honest.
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

POS, ORI = 2.0942, 3.14
POS_THRESH, ORI_THRESH, HOLD_WINDOW = 0.10, 0.20, 5


def prior_action(prior, sim, goals, lock_top):
    raw = prior.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    if lock_top:
        raw[12:24] = 0.0
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    n_arms = 2 if lock_top else 4
    for a in range(n_arms):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def run_episode(env, prior, lock_top, seed, max_ep_len):
    np.random.seed(seed); env.seed(seed); env.reset()
    o = env._get_obs()['observation']
    consec = 0; max_consec = 0; last = {}
    for _ in range(max_ep_len):
        g = P.extract_goals(o)
        a = np.clip(prior_action(prior, env.sim, g, lock_top), env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        rd = info.get('reward_dict', {})
        if rd:
            last = rd
        d = [float(last.get(f'd{i}', 999)) for i in range(4)]
        try:
            e = [float(env._compute_orientation_error(i)) for i in range(4)]
        except Exception:
            e = [9.9] * 4
        all_ok = all(d[i] < POS_THRESH for i in range(4)) and all(e[i] < ORI_THRESH for i in range(4))
        consec = consec + 1 if all_ok else 0
        max_consec = max(max_consec, consec)
        if done:
            break
    hold_ok = max_consec >= HOLD_WINDOW
    e_final = [float(env._compute_orientation_error(i)) for i in range(4)]
    d_final = [float(last.get(f'd{i}', 999)) for i in range(4)]
    return hold_ok, max_consec, d_final, e_final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=12)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--max-ep-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=3000)
    ap.add_argument('--gjm-mode', choices=['projection', 'momentum'], default='momentum')
    args = ap.parse_args()

    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3, gjm_mode=args.gjm_mode)
    print(f"[eval] gjm_mode = {args.gjm_mode}")
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped

    for lock_top, tag in ((False, '4-arm-active'), (True, '2-arm(top locked)')):
        holds = 0; hold_steps = []
        for ep in range(args.episodes):
            ok, mc, d, e = run_episode(env, prior, lock_top, args.seed + ep, args.max_ep_len)
            holds += int(ok); hold_steps.append(mc)
        print(f"\n=== {tag} | gain={args.gain} | {args.episodes} eps | "
              f"criterion: ALL 4 arms d<{POS_THRESH} & e<{ORI_THRESH}, hold>={HOLD_WINDOW} ===")
        print(f"  4-arm docking-HOLD success rate = {holds}/{args.episodes} = {holds/args.episodes:.2f}")
        print(f"  max consecutive all-OK steps: mean={np.mean(hold_steps):.1f} min={min(hold_steps)} max={max(hold_steps)}")
    env.close()


if __name__ == '__main__':
    main()
