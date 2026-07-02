#!/usr/bin/env python3
"""
Does the (mass-blind) GJM prior degrade under model uncertainty?
Plant (MuJoCo) uses perturbed body mass+inertia; the prior is mass-blind (pure
geometric Jacobian) so it cannot compensate -> genuine controller/plant mismatch
(the standard 'why RL' condition, cf. Zhang TAES mass/inertia randomization).

Sweeps uncertainty level; reports 4-arm 6-DoF docking-HOLD success rate vs level.
If SR drops below 100%, the residual has real headroom there.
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


def prior_action(prior, sim, goals):
    raw = prior.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in range(4):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def run_episode(env, prior, seed, level, nominal_mass, nominal_inertia, max_ep_len):
    np.random.seed(seed); env.seed(seed); env.reset()
    # ---- perturb PLANT params (mass + diagonal inertia), per-body uniform in +-level ----
    if level > 0:
        rng = np.random.default_rng(seed + 777)
        fm = 1.0 + rng.uniform(-level, level, size=nominal_mass.shape)
        fi = 1.0 + rng.uniform(-level, level, size=(nominal_inertia.shape[0],))
        env.sim.model.body_mass[:] = nominal_mass * fm
        env.sim.model.body_inertia[:] = nominal_inertia * fi[:, None]
        env.sim.forward()
    o = env._get_obs()['observation']
    consec = 0; max_consec = 0; last = {}
    for _ in range(max_ep_len):
        g = P.extract_goals(o)
        a = np.clip(prior_action(prior, env.sim, g), env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        if info.get('reward_dict'):
            last = info['reward_dict']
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
    return max_consec >= HOLD_WINDOW, [float(last.get(f'd{i}', 999)) for i in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=8)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--levels', nargs='+', type=float, default=[0.0, 0.10, 0.20, 0.30, 0.40])
    ap.add_argument('--max-ep-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=3000)
    args = ap.parse_args()

    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3)
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped
    nominal_mass = env.sim.model.body_mass.copy()
    nominal_inertia = env.sim.model.body_inertia.copy()

    print(f"4-arm 6-DoF docking-HOLD success vs model uncertainty (mass+inertia +-X%), "
          f"{args.episodes} eps, gain={args.gain}")
    print(f"{'uncertainty':>12} | {'holdSR':>7} | {'mean d (4 arms)':>16}")
    for lv in args.levels:
        holds = 0; dsum = []
        for ep in range(args.episodes):
            ok, d = run_episode(env, prior, args.seed + ep, lv,
                                nominal_mass, nominal_inertia, args.max_ep_len)
            holds += int(ok); dsum.append(np.mean([x for x in d if x < 900]) if any(x < 900 for x in d) else 9.9)
        # restore nominal between levels
        env.sim.model.body_mass[:] = nominal_mass
        env.sim.model.body_inertia[:] = nominal_inertia
        print(f"{lv*100:>10.0f}% | {holds/args.episodes:>7.2f} | {np.mean(dsum):>16.3f}")
    env.close()


if __name__ == '__main__':
    main()
