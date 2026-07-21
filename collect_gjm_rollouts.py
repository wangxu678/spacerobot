#!/usr/bin/env python3
"""Collect Hybrid-GJM prior rollouts for residual policy warm starts."""
from __future__ import annotations

import argparse
import json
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

import SpaceRobotEnv  # noqa: F401
from controllers import Stage1HybridConfig, Stage1HybridGJMController
from perturbation_benchmark import parse_step_result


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


def json_reward_dict(info: dict) -> str:
    rdict = info.get("reward_dict", {})
    serializable = {}
    for key, value in rdict.items():
        try:
            serializable[key] = float(value)
        except Exception:
            serializable[key] = str(value)
    return json.dumps(serializable, sort_keys=True)


def lost_reason_from_reward(rdict: dict) -> str:
    if not rdict:
        return ""
    if float(rdict.get("d0", 999.0)) >= 0.10 or float(rdict.get("d1", 999.0)) >= 0.10:
        return "position"
    if float(rdict.get("e0", 999.0)) >= 0.20 or float(rdict.get("e1", 999.0)) >= 0.20:
        return "orientation"
    return "hold_counter"


def collect_gjm_rollouts(seed: int, episodes: int, steps: int, continue_after_success: bool = False, stop_on_first_loss: bool = True) -> Dict[str, np.ndarray]:
    env = make_env()
    seed_env(env, seed)
    controller = Stage1HybridGJMController(Stage1HybridConfig())

    observations: List[np.ndarray] = []
    prior_actions: List[np.ndarray] = []
    phases: List[str] = []
    rewards: List[float] = []
    dones: List[float] = []
    episode_ids: List[int] = []
    step_ids: List[int] = []
    reward_dicts: List[str] = []
    max_hold_docking: List[float] = []
    lost_reasons: List[str] = []

    for episode in range(episodes):
        obs_dict = env.reset()
        obs = obs_dict["observation"]
        controller.reset()
        first_success_seen = False
        first_success_lost = False
        for step in range(steps):
            action = controller.act(env, obs)
            next_obs, reward, done, info = parse_step_result(env.step(action))
            rdict = info.get("reward_dict", {})
            success_hold = bool(rdict.get("success_hold_docking_relaxed", 0.0))
            if success_hold:
                first_success_seen = True
            reason = ""
            if first_success_seen and not success_hold:
                first_success_lost = True
                reason = lost_reason_from_reward(rdict)

            observations.append(np.asarray(obs, dtype=np.float32).copy())
            prior_actions.append(np.asarray(action, dtype=np.float32).copy())
            phases.append(str(controller.last_phase))
            rewards.append(float(reward))
            dones.append(float(done or (first_success_lost and stop_on_first_loss)))
            episode_ids.append(episode)
            step_ids.append(step)
            reward_dicts.append(json_reward_dict(info))
            max_hold_docking.append(float(rdict.get("max_hold_docking_relaxed_steps", 0.0)))
            lost_reasons.append(reason)

            obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
            if done and not (continue_after_success and first_success_seen):
                break
            if first_success_lost and stop_on_first_loss:
                break

    env.close()
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "prior_actions": np.asarray(prior_actions, dtype=np.float32),
        "phases": np.asarray(phases),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
        "episode_ids": np.asarray(episode_ids, dtype=np.int32),
        "step_ids": np.asarray(step_ids, dtype=np.int32),
        "reward_dicts": np.asarray(reward_dicts),
        "max_hold_docking": np.asarray(max_hold_docking, dtype=np.float32),
        "lost_reasons": np.asarray(lost_reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("runs/gjm_rollouts_seed42.npz"))
    parser.add_argument("--continue-after-success", action="store_true")
    parser.add_argument("--stop-on-first-loss", action="store_true", default=True)
    parser.add_argument("--keep-going-after-loss", dest="stop_on_first_loss", action="store_false")
    args = parser.parse_args()

    data = collect_gjm_rollouts(
        args.seed,
        args.episodes,
        args.steps,
        continue_after_success=args.continue_after_success,
        stop_on_first_loss=args.stop_on_first_loss,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(
        f"saved={args.output} samples={len(data['observations'])} "
        f"episodes={args.episodes} max_hold_docking={float(np.max(data['max_hold_docking'])) if len(data['max_hold_docking']) else 0.0:.1f}"
    )


if __name__ == "__main__":
    main()
