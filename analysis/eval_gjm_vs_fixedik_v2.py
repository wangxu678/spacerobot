#!/usr/bin/env python3
"""
Result 2 (re-run with TRUE GJM): GJM necessity vs Fixed-IK, gain phase transition.

Same task / success criterion as the headline result1 (eval_4arm_hold):
  every step all four arms need d_i < 0.10 m AND e_i < 0.20 rad, held >= 5 steps.
  full 6-DoF prior via compute_prior_action_per_agent.

Compares three priors over a gain sweep:
  - momentum   : TRUE free-floating GJM (J_g = J_m - J_b H_b^-1 H_bm)
  - projection : legacy J_t (I - J_b^+ J_b) kinematic null-space projection
  - fixed-ik   : plain Jacobian J_t (ignores base coupling)
Reports per-(prior,gain): hold success rate, terminal d_mean, e_mean, and
the per-arm GJM/Jacobian position condition number.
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


class FixedIKPrior(QuadArmGJMPrior):
    """Plain Jacobian IK that ignores free-floating base coupling."""
    def compute_gjm(self, sim, tip_body, base_body="chasersat"):
        return self._get_jacobian(sim, tip_body)  # NO base handling


def make_prior(kind, gain):
    if kind == 'momentum':
        return QuadArmGJMPrior(gain=gain, damping=1e-3, gjm_mode='momentum')
    if kind == 'projection':
        return QuadArmGJMPrior(gain=gain, damping=1e-3, gjm_mode='projection')
    if kind == 'fixed-ik':
        return FixedIKPrior(gain=gain, damping=1e-3, gjm_mode='projection')
    raise ValueError(kind)


def prior_action(prior, sim, goals):
    raw = prior.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in range(4):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def run_episode(env, prior, seed, max_ep_len):
    np.random.seed(seed); env.seed(seed); env.reset()
    o = env._get_obs()['observation']
    consec = 0; max_consec = 0; last = {}
    for _ in range(max_ep_len):
        g = P.extract_goals(o)
        a = np.clip(prior_action(prior, env.sim, g), env.action_space.low, env.action_space.high)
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
    e_final = [float(env._compute_orientation_error(i)) for i in range(4)]
    d_final = [float(last.get(f'd{i}', 999)) for i in range(4)]
    return max_consec >= HOLD_WINDOW, float(np.mean(d_final)), float(np.mean(e_final))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=6)
    ap.add_argument('--max-ep-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=3000)
    ap.add_argument('--gains', type=float, nargs='+', default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument('--kinds', nargs='+', default=['momentum', 'projection', 'fixed-ik'])
    args = ap.parse_args()

    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped
    env.reset()

    # condition numbers at reset config (position GJM/Jacobian)
    print("== per-arm position condition number @reset ==")
    for kind in args.kinds:
        pr = make_prior(kind, 2.0)
        try:
            conds = [pr.compute_gjm_condition(env.sim, i) for i in range(4)]
            print(f"  {kind:11s}: {[round(c, 2) for c in conds]}")
        except Exception as ex:
            print(f"  {kind:11s}: n/a ({ex})")

    print("\n== docking-HOLD success rate (ALL 4 arms d<0.10 & e<0.20, hold>=5) ==")
    print(f"{'prior':<12}{'gain':<7}{'success':<12}{'d_mean':<10}{'e_mean':<10}")
    print("-" * 51)
    for kind in args.kinds:
        for gain in args.gains:
            pr = make_prior(kind, gain)
            holds = 0; dd = []; ee = []
            for ep in range(args.episodes):
                ok, dm, em = run_episode(env, pr, args.seed + ep, args.max_ep_len)
                holds += int(ok); dd.append(dm); ee.append(em)
            print(f"{kind:<12}{gain:<7.1f}{holds}/{args.episodes:<10}"
                  f"{np.mean(dd):<10.4f}{np.mean(ee):<10.4f}")
    env.close()


if __name__ == '__main__':
    main()
