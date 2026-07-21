#!/usr/bin/env python3
"""Inspect Stage-1 reward component magnitudes for SpaceRobotQuadArm."""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "spacerobot-venv", "lib", "python3.11", "site-packages"))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "RL_algorithms", "Torch", "MARL_SAC"))

import gym
import numpy as np

import SpaceRobotEnv  # noqa: F401
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


def make_env():
    try:
        return gym.make("SpaceRobotQuadArm-v0", disable_env_checker=True)
    except TypeError:
        return gym.make("SpaceRobotQuadArm-v0")


def parse_step(result):
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    obs, reward, done, info = result
    return obs, reward, bool(done), info


def summarize(label, rows):
    keys = ["dense", "d0", "d1", "d_mean", "e0", "e1", "signed_e0", "signed_e1", "success_pos_10cm", "success_pos_5cm", "success_ori_0.05", "success_docking_relaxed", "success_strict", "r_dist", "r_align", "r_vel", "r_smooth", "r_energy", "r_collision", "r_base", "r_stability"]
    print(f"\n[{label}]")
    for key in keys:
        vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        if vals:
            print(f"  {key:12s} mean={np.mean(vals):9.3f} min={np.min(vals):9.3f} max={np.max(vals):9.3f}")


def main():
    for mode in ["random", "prior"]:
        env = make_env()
        raw = env.unwrapped
        env.reset()
        prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)
        rows = []
        for _ in range(50):
            if mode == "random":
                action = env.action_space.sample()
                action[12:24] = 0.0
            else:
                goals = np.array([raw.goal, raw.goal1, raw.goal2, raw.goal3])
                action = prior.compute_prior_action_per_agent(raw.sim, goals)
                action[12:24] = 0.0
            _, _, done, info = parse_step(env.step(action))
            rdict = info.get("reward_dict", {})
            if rdict:
                rows.append(dict(rdict))
            if done:
                break
        summarize(mode, rows)
        env.close()


if __name__ == "__main__":
    main()
