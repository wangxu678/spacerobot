#!/usr/bin/env python3
"""Evaluate a GJM-prior residual policy against the frozen Hybrid-GJM baseline."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT.parent / "spacerobot-venv" / "lib" / "python3.11" / "site-packages"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))
sys.path.insert(0, str(PROJECT_ROOT / "utils"))

import gym
import numpy as np
import torch

import SpaceRobotEnv  # noqa: F401
from controllers import Stage1HybridConfig, Stage1HybridGJMController
from perturbation_benchmark import collect_metrics, parse_step_result
from residual_policy import combine_prior_residual, load_residual_policy, residual_action


def make_env():
    try:
        return gym.make("SpaceRobotQuadArm-v0", disable_env_checker=True).unwrapped
    except TypeError:
        return gym.make("SpaceRobotQuadArm-v0").unwrapped


def seed_env(env, seed: int) -> None:
    np.random.seed(seed)
    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass


def run_episode(env, action_fn, max_ep_len: int, reset_fn=None) -> Dict[str, float]:
    obs_dict = env.reset()
    obs = obs_dict["observation"]
    if reset_fn is not None:
        reset_fn()
    info = {}
    first_success = False
    first_success_lost = False
    post_success_hold_steps = 0
    success_hold_detection_steps = 0
    residual_norms: List[float] = []
    prior_norms: List[float] = []
    action_norms: List[float] = []

    for ep_len in range(1, max_ep_len + 1):
        action, extra = action_fn(env, obs)
        residual_norms.append(float(extra.get("residual_norm", 0.0)))
        prior_norms.append(float(extra.get("prior_norm", np.linalg.norm(action))))
        action_norms.append(float(np.linalg.norm(action)))
        next_obs, _, raw_done, info = parse_step_result(env.step(action))
        obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
        rdict = info.get("reward_dict", {})
        success_hold = bool(rdict.get("success_hold_docking_relaxed", 0.0))
        if success_hold:
            first_success = True
            success_hold_detection_steps += 1
            post_success_hold_steps += 1
        elif first_success:
            first_success_lost = True
            break
        if raw_done and not first_success:
            break
    else:
        ep_len = max_ep_len

    metrics = collect_metrics(env, info, ep_len, post_success_hold_steps, success_hold_detection_steps, first_success_lost)
    metrics.update({
        "residual_norm_mean": float(np.mean(residual_norms)) if residual_norms else 0.0,
        "prior_norm_mean": float(np.mean(prior_norms)) if prior_norms else 0.0,
        "action_norm_mean": float(np.mean(action_norms)) if action_norms else 0.0,
    })
    return metrics


def evaluate_residual_policy(args) -> List[Dict[str, float]]:
    device = torch.device(args.device)
    policy, _ = load_residual_policy(args.checkpoint, device=device)
    env = make_env()
    seed_env(env, args.seed)
    rows = []
    for episode in range(args.episodes):
        baseline = Stage1HybridGJMController(Stage1HybridConfig())
        baseline_row = run_episode(
            env,
            lambda current_env, obs: (baseline.act(current_env, obs), {"residual_norm": 0.0, "prior_norm": np.linalg.norm(baseline.last_action) if baseline.last_action is not None else 0.0}),
            args.max_ep_len,
            reset_fn=baseline.reset,
        )
        baseline_row.update({"method": "hybrid-gjm", "episode": episode})
        rows.append(baseline_row)

        controller = Stage1HybridGJMController(Stage1HybridConfig())

        def residual_fn(current_env, obs):
            gjm_action = controller.act(current_env, obs)
            residual = residual_action(policy, obs, device=device)
            action = combine_prior_residual(gjm_action, residual, args.residual_scale, current_env.action_space.low, current_env.action_space.high)
            return action, {"residual_norm": np.linalg.norm(residual), "prior_norm": np.linalg.norm(gjm_action)}

        residual_row = run_episode(env, residual_fn, args.max_ep_len, reset_fn=controller.reset)
        residual_row.update({"method": "residual-policy", "episode": episode})
        rows.append(residual_row)
    env.close()
    return rows


def write_rows(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "episode"] + [key for key in rows[0].keys() if key not in ("method", "episode")]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-ep-len", type=int, default=200)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/residual_policy_eval.csv"))
    args = parser.parse_args()

    rows = evaluate_residual_policy(args)
    write_rows(args.output, rows)
    print(f"saved={args.output} rows={len(rows)}")
    for row in rows:
        print(
            f"method={row['method']} episode={row['episode']} "
            f"max_hold={row['hold_docking_steps']:.1f} e=({row['e0']:.3f},{row['e1']:.3f}) "
            f"residual_norm={row['residual_norm_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
