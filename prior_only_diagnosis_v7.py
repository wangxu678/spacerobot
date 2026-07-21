#!/usr/bin/env python3
"""Prior-only diagnostics for Stage-1 Reward v7.

This script checks whether the hand-coded GJM prior can move the two active
side arms into the docking basin before MARL is asked to learn residuals.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT.parent / "spacerobot-venv" / "lib" / "python3.11" / "site-packages"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))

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


def parse_step(result):
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, bool(done), info
    raise ValueError(f"Unexpected step result length: {len(result)}")


def metrics(raw_env, last_info=None, last_action=None):
    obs = raw_env._get_obs()
    achieved = np.concatenate([
        obs["achieved_goal"], obs["achieved_goal1"],
        obs["achieved_goal2"], obs["achieved_goal3"],
    ])
    desired = np.concatenate([raw_env.goal, raw_env.goal1, raw_env.goal2, raw_env.goal3])
    d0 = float(np.linalg.norm(achieved[0:3] - desired[0:3]))
    d1 = float(np.linalg.norm(achieved[3:6] - desired[3:6]))
    e0 = float(raw_env._compute_orientation_error(0, desired_goal_i=raw_env.goal))
    e1 = float(raw_env._compute_orientation_error(1, desired_goal_i=raw_env.goal1))
    signed_e0 = float(raw_env._compute_orientation_error(0, desired_goal_i=raw_env.goal, signed=True))
    signed_e1 = float(raw_env._compute_orientation_error(1, desired_goal_i=raw_env.goal1, signed=True))
    base_drift = float(np.linalg.norm(raw_env.sim.data.get_body_xpos("chasersat") - raw_env.initial_base_pos))
    reward_dict = (last_info or {}).get("reward_dict", {})
    action_norm = float(np.linalg.norm(last_action)) if last_action is not None else 0.0
    return {
        "d0": d0,
        "d1": d1,
        "d_mean": 0.5 * (d0 + d1),
        "e0": e0,
        "e1": e1,
        "signed_e0": signed_e0,
        "signed_e1": signed_e1,
        "base_drift": base_drift,
        "action_norm": action_norm,
        "dense": float(reward_dict.get("dense", np.nan)),
        "success_pos_10cm": float(reward_dict.get("success_pos_10cm", (d0 < 0.10) and (d1 < 0.10))),
        "success_pos_5cm": float(reward_dict.get("success_pos_5cm", (d0 < 0.05) and (d1 < 0.05))),
        "success_ori_0.05": float(reward_dict.get("success_ori_0.05", (e0 < 0.05) and (e1 < 0.05))),
        "success_docking_relaxed": float(reward_dict.get(
            "success_docking_relaxed", (d0 < 0.10) and (d1 < 0.10) and (e0 < 0.20) and (e1 < 0.20))),
        "success_strict": float(reward_dict.get(
            "success_strict", (d0 < 0.05) and (d1 < 0.05) and (e0 < 0.005) and (e1 < 0.005))),
        "entered_pos_10cm": float(reward_dict.get("entered_pos_10cm", 0.0)),
        "entered_docking_relaxed": float(reward_dict.get("entered_docking_relaxed", 0.0)),
        "hold_pos_10cm_steps": float(reward_dict.get("hold_pos_10cm_steps", 0.0)),
        "hold_docking_relaxed_steps": float(reward_dict.get("hold_docking_relaxed_steps", 0.0)),
        "max_hold_pos_10cm_steps": float(reward_dict.get("max_hold_pos_10cm_steps", 0.0)),
        "max_hold_docking_relaxed_steps": float(reward_dict.get("max_hold_docking_relaxed_steps", 0.0)),
        "success_hold_pos_10cm": float(reward_dict.get("success_hold_pos_10cm", 0.0)),
        "success_hold_docking_relaxed": float(reward_dict.get("success_hold_docking_relaxed", 0.0)),
    }


def run_case(gain, steps, log_every, damping, out_dir, prior_mode, close_radius, hold_radius, min_gain_scale, max_arm_action_norm, velocity_damping, seed=None):
    env = make_env()
    raw_env = env.unwrapped
    if seed is not None:
        try:
            env.seed(seed)
        except (AttributeError, TypeError):
            pass
        try:
            env.action_space.seed(seed)
        except (AttributeError, TypeError):
            pass
        np.random.seed(seed)
    env.reset()
    prior = QuadArmGJMPrior(
        gain=gain,
        damping=damping,
        orientation_mode=prior_mode,
        close_radius=close_radius,
        hold_radius=hold_radius,
        min_gain_scale=min_gain_scale,
        max_arm_action_norm=max_arm_action_norm,
        velocity_damping=velocity_damping,
    )

    rows = []
    last_info = {}
    last_action = None
    initial = metrics(raw_env, last_info, last_action)
    initial.update({"step": 0, "gain": gain})
    rows.append(initial)

    print(f"\n[gain={gain:.2f}] initial "
          f"d0={initial['d0']:.4f} d1={initial['d1']:.4f} "
          f"e0={initial['e0']:.4f} e1={initial['e1']:.4f} "
          f"signed=({initial['signed_e0']:.4f},{initial['signed_e1']:.4f})")

    best_row = initial.copy()

    for step in range(1, steps + 1):
        goals = np.array([raw_env.goal, raw_env.goal1, raw_env.goal2, raw_env.goal3])
        action = prior.compute_prior_action_per_agent(raw_env.sim, goals, orientation_mode=prior_mode)
        action[12:24] = 0.0
        _, _, done, info = parse_step(env.step(action))
        last_info = info
        last_action = action
        current = metrics(raw_env, last_info, last_action)
        current.update({"step": step, "gain": gain})
        if current["d_mean"] < best_row["d_mean"]:
            best_row = current.copy()
        if step % log_every == 0 or step == steps or done:
            row = current
            rows.append(row)
            print(f"[gain={gain:.2f}] step {step:04d} "
                  f"d0={row['d0']:.4f} d1={row['d1']:.4f} "
                  f"e0={row['e0']:.4f} e1={row['e1']:.4f} "
                  f"signed=({row['signed_e0']:.4f},{row['signed_e1']:.4f}) "
                  f"base={row['base_drift']:.4f} action={row['action_norm']:.4f} "
                  f"succ10={int(row['success_pos_10cm'])} "
                  f"entered_pos={int(row['entered_pos_10cm'])} "
                  f"hold_pos={int(row['hold_pos_10cm_steps'])} "
                  f"hold_dock={int(row['hold_docking_relaxed_steps'])}")
        if done:
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_tag = f"_seed{seed}" if seed is not None else ""
    csv_path = out_dir / f"prior_only_{prior_mode}_gain{gain:.2f}_steps{steps}{seed_tag}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    final = rows[-1]
    print(f"[gain={gain:.2f}] final summary: "
          f"d_mean={final['d_mean']:.4f}, e_mean={(final['e0'] + final['e1']) / 2:.4f}, "
          f"signed_mean={(final['signed_e0'] + final['signed_e1']) / 2:.4f}, "
          f"success_pos_10cm={bool(final['success_pos_10cm'])}, "
          f"entered_pos_10cm={int(final['entered_pos_10cm'])}, "
          f"max_hold_pos_10cm_steps={int(final['max_hold_pos_10cm_steps'])}, "
          f"entered_docking_relaxed={int(final['entered_docking_relaxed'])}, "
          f"max_hold_docking_relaxed_steps={int(final['max_hold_docking_relaxed_steps'])}, csv={csv_path}")
    print(f"[gain={gain:.2f}] best approach: "
          f"step={int(best_row['step'])}, d0={best_row['d0']:.4f}, d1={best_row['d1']:.4f}, "
          f"d_mean={best_row['d_mean']:.4f}, e0={best_row['e0']:.4f}, e1={best_row['e1']:.4f}, "
          f"base={best_row['base_drift']:.4f}, succ10={int(best_row['success_pos_10cm'])}, "
          f"max_hold_pos={int(best_row['max_hold_pos_10cm_steps'])}, "
          f"success_hold_docking={int(best_row['success_hold_docking_relaxed'])}")
    env.close()
    return {"final": final, "best": best_row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gains", nargs="+", type=float, default=[0.3, 0.6, 1.0])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--prior-mode", choices=["goal", "target_center"], default="goal")
    parser.add_argument("--close-radius", type=float, default=0.15)
    parser.add_argument("--hold-radius", type=float, default=0.08)
    parser.add_argument("--min-gain-scale", type=float, default=1.0)
    parser.add_argument("--max-arm-action-norm", type=float, default=0.0)
    parser.add_argument("--velocity-damping", type=float, default=0.5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/stage1_v7_prior_only_diag"))
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for env / numpy. Default None keeps env's own randomness.")
    args = parser.parse_args()

    finals = []
    for gain in args.gains:
        finals.append(run_case(
            gain,
            args.steps,
            args.log_every,
            args.damping,
            args.out_dir,
            args.prior_mode,
            args.close_radius,
            args.hold_radius,
            args.min_gain_scale,
            args.max_arm_action_norm,
            args.velocity_damping,
            seed=args.seed,
        ))

    print("\n=== prior-only comparison ===")
    for item in finals:
        row = item["final"]
        best = item["best"]
        print(f"gain={row['gain']:.2f} final_step={int(row['step'])} "
              f"final_d0={row['d0']:.4f} final_d1={row['d1']:.4f} "
              f"final_e0={row['e0']:.4f} final_e1={row['e1']:.4f} "
              f"final_base={row['base_drift']:.4f} final_succ10={int(row['success_pos_10cm'])} "
              f"entered_pos={int(row['entered_pos_10cm'])} "
              f"max_hold_pos={int(row['max_hold_pos_10cm_steps'])} "
              f"entered_docking={int(row['entered_docking_relaxed'])} "
              f"max_hold_docking={int(row['max_hold_docking_relaxed_steps'])} "
              f"success_hold_docking={int(row['success_hold_docking_relaxed'])} | "
              f"best_step={int(best['step'])} best_d0={best['d0']:.4f} best_d1={best['d1']:.4f} "
              f"best_d_mean={best['d_mean']:.4f} best_succ10={int(best['success_pos_10cm'])}")


if __name__ == "__main__":
    main()
