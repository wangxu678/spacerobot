#!/usr/bin/env python3
"""Stage-1 lightweight GJM prior sanity check.

Uses the same gym.make import path as sac_quad.py to avoid direct environment
class import incompatibilities with old Gym robotics modules.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "spacerobot-venv", "lib", "python3.11", "site-packages"))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "RL_algorithms", "Torch", "MARL_SAC"))

import gym
import numpy as np

import SpaceRobotEnv  # noqa: F401  Registers environments.
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


def make_env(env_id="SpaceRobotQuadArm-v0"):
    try:
        return gym.make(env_id, disable_env_checker=True)
    except TypeError as exc:
        if "disable_env_checker" not in str(exc):
            raise
        return gym.make(env_id)


def unwrap(env):
    return env.unwrapped if hasattr(env, "unwrapped") else env


def get_obs_array(obs):
    return obs["observation"] if isinstance(obs, dict) else obs


def parse_step(result):
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, bool(done), info
    raise ValueError(f"Unexpected step result length: {len(result)}")


def main():
    env = make_env()
    raw_env = unwrap(env)
    obs = env.reset()
    prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)

    def metrics():
        obs_dict = raw_env._get_obs()
        achieved = np.concatenate([
            obs_dict["achieved_goal"], obs_dict["achieved_goal1"],
            obs_dict["achieved_goal2"], obs_dict["achieved_goal3"],
        ])
        goals = np.concatenate([raw_env.goal, raw_env.goal1, raw_env.goal2, raw_env.goal3])
        d0 = np.linalg.norm(achieved[0:3] - goals[0:3])
        d1 = np.linalg.norm(achieved[3:6] - goals[3:6])
        e0 = raw_env._compute_orientation_error(0)
        e1 = raw_env._compute_orientation_error(1)
        base = np.linalg.norm(raw_env.sim.data.get_body_xpos("chasersat") - raw_env.initial_base_pos)
        return d0, d1, e0, e1, base

    d0_i, d1_i, e0_i, e1_i, base_i = metrics()
    print("[prior_sanity] initial "
          f"d0={d0_i:.4f} d1={d1_i:.4f} e0={e0_i:.4f} e1={e1_i:.4f} base={base_i:.4f}")

    steps = int(os.environ.get("PRIOR_SANITY_STEPS", "50"))
    for step in range(steps):
        goals = np.array([raw_env.goal, raw_env.goal1, raw_env.goal2, raw_env.goal3])
        action = prior.compute_prior_action_per_agent(raw_env.sim, goals)
        action[12:24] = 0.0
        obs, reward, done, info = parse_step(env.step(action))
        if done:
            break
        if (step + 1) % 10 == 0:
            d0, d1, e0, e1, base = metrics()
            print("[prior_sanity] step "
                  f"{step + 1:03d} d0={d0:.4f} d1={d1:.4f} e0={e0:.4f} e1={e1:.4f} base={base:.4f}")

    d0_f, d1_f, e0_f, e1_f, base_f = metrics()
    print("[prior_sanity] final   "
          f"d0={d0_f:.4f} d1={d1_f:.4f} e0={e0_f:.4f} e1={e1_f:.4f} base={base_f:.4f}")
    print("[prior_sanity] delta   "
          f"d0={d0_f - d0_i:+.4f} d1={d1_f - d1_i:+.4f} "
          f"e0={e0_f - e0_i:+.4f} e1={e1_f - e1_i:+.4f} base={base_f - base_i:+.4f}")
    env.close()


if __name__ == "__main__":
    main()
