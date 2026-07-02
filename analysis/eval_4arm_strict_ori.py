#!/usr/bin/env python3
"""
CHEAP DECISIVE TEST: does the GJM prior achieve a STRICT docking orientation?

The env's `_compute_orientation_error` is a tip->goal POINTING metric that
degenerates to 0 at the goal, so the e<0.20 docking gate is auto-satisfied at
contact (inflates the "6-DoF" claim). Here we re-evaluate the prior with a
PHYSICALLY CORRECT criterion: the tool axis must be PERPENDICULAR to the target
satellite surface at the grapple point ("perpendicular insertion into the dock").

strict_ori_err_i = 1 - |dot(tool_axis_i, face_normal_i)|
  face_normal = outward box-face normal of the targetsat face the grapple point
                sits on (axis of largest |offset| from target center).
  |dot|=1  -> tool perpendicular to surface (perfect insertion) -> err 0
  angle    = arccos(|dot|)  (deg)

4-arm STRICT success = all 4 arms: d<0.10  AND  insertion angle < ANG_THRESH,
held >= 5 consecutive steps. Reports success at several thresholds so we see the
true picture. Prior-only, no training.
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
POS_THRESH, HOLD_WINDOW = 0.10, 5
ANG_THRESHS_DEG = [15.0, 30.0, 45.0]  # report strict-insertion success at each


def prior_action(prior, sim, goals):
    raw = prior.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in range(4):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def face_normal(goal, center):
    """Outward box-face normal: unit along the axis of largest |offset|."""
    off = np.asarray(goal) - np.asarray(center)
    k = int(np.argmax(np.abs(off)))
    n = np.zeros(3); n[k] = np.sign(off[k]) if off[k] != 0 else 1.0
    return n


def insertion_angle_deg(env, arm_i, goal_i, center):
    wrist_mat = env.sim.data.get_body_xmat(env.WRIST_BODIES[arm_i]).reshape(3, 3)
    tool_axis = wrist_mat[:, env.TOOL_AXIS_INDICES[arm_i]]
    nrm = face_normal(goal_i, center)
    dot = abs(float(np.clip(np.dot(tool_axis, nrm), -1.0, 1.0)))
    return np.degrees(np.arccos(dot))


def run_episode(env, prior, seed, max_ep_len):
    np.random.seed(seed); env.seed(seed); env.reset()
    o = env._get_obs()['observation']
    center = env.sim.data.get_body_xpos('targetsat').copy()
    consec = {th: 0 for th in ANG_THRESHS_DEG}
    maxc = {th: 0 for th in ANG_THRESHS_DEG}
    last_d = [9]*4; last_ang = [99]*4
    for _ in range(max_ep_len):
        g = P.extract_goals(o)
        a = np.clip(prior_action(prior, env.sim, g), env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        rd = info.get('reward_dict', {})
        d = [float(rd.get(f'd{i}', 999)) for i in range(4)] if rd else last_d
        ang = [insertion_angle_deg(env, i, g[i], center) for i in range(4)]
        last_d, last_ang = d, ang
        pos_ok = all(d[i] < POS_THRESH for i in range(4))
        for th in ANG_THRESHS_DEG:
            ok = pos_ok and all(ang[i] < th for i in range(4))
            consec[th] = consec[th] + 1 if ok else 0
            maxc[th] = max(maxc[th], consec[th])
        if done:
            break
    holds = {th: (maxc[th] >= HOLD_WINDOW) for th in ANG_THRESHS_DEG}
    return holds, last_d, last_ang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=12)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--max-ep-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=3000)
    args = ap.parse_args()

    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3)
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped

    hold_counts = {th: 0 for th in ANG_THRESHS_DEG}
    all_angles = []
    for ep in range(args.episodes):
        holds, d, ang = run_episode(env, prior, args.seed + ep, args.max_ep_len)
        for th in ANG_THRESHS_DEG:
            hold_counts[th] += int(holds[th])
        all_angles.append(ang)
    A = np.array(all_angles)  # (eps, 4)
    print(f"\n=== PRIOR under STRICT perpendicular-insertion orientation | {args.episodes} eps | gain={args.gain} ===")
    print(f"per-arm insertion angle at hold (deg): mean per arm = {np.round(A.mean(axis=0),1)}")
    print(f"  overall mean insertion angle = {A.mean():.1f} deg  (0 = perfectly perpendicular)")
    print(f"4-arm STRICT docking-HOLD success (all4 d<0.10 AND insertion< thresh, hold>=5):")
    for th in ANG_THRESHS_DEG:
        print(f"   insertion < {th:>4.0f} deg :  {hold_counts[th]}/{args.episodes} = {hold_counts[th]/args.episodes:.2f}")
    print(f"\n(compare: the env's degenerate pointing-gate reported 100%/12)")
    env.close()


if __name__ == '__main__':
    main()
