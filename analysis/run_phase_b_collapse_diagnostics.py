#!/usr/bin/env python3
"""Run seed-123 collapse diagnostics with residual/prior alignment metrics."""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))

import gym
import numpy as np
import torch

import SpaceRobotEnv  # registers SpaceRobotQuadArm-v0
import perturbation_benchmark as bench
from core_quad import DualAgentActorCriticQuad
from quad_arm_gjm_prior import QuadArmGJMPrior

DEFAULT_OUTPUT = ROOT / "runs" / "phase_b_collapse_diagnostics.csv"
RUN_TEMPLATES = {
    "wMax0.04": "stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed{seed}",
    "wMax0.035": "stage1_prior_wInit0.02_wMax0.035_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed{seed}",
}
DIAGNOSTIC_CONDITIONS = [
    ("wMax0.04", 123, 25),
    ("wMax0.04", 123, 39),
    ("wMax0.035", 123, 25),
    ("wMax0.035", 123, 39),
    ("wMax0.04", 42, 39),
]
FIELDS = [
    "authority_cap",
    "seed",
    "checkpoint_epoch",
    "checkpoint_path",
    "episode_id",
    "step",
    "prior_norm",
    "rl_norm",
    "rl_prior_norm_ratio",
    "cosine_alignment",
    "blend_action_norm",
    "clipped_action_fraction",
    "d0",
    "d1",
    "e0",
    "e1",
    "entered_docking",
    "success_hold_docking",
    "first_success_lost",
]


@dataclass(frozen=True)
class DiagnosticCondition:
    authority_cap: str
    seed: int
    checkpoint_epoch: int

    @property
    def checkpoint_path(self) -> Path:
        return ROOT / "runs" / RUN_TEMPLATES[self.authority_cap].format(seed=self.seed) / f"model_epoch{self.checkpoint_epoch}.pt"


def load_actor(path: Path) -> DualAgentActorCriticQuad:
    ckpt = torch.load(path, map_location="cpu")
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28,
        act_dim_per_agent=3,
        hidden_sizes=[256, 256],
        activation=torch.nn.ReLU,
    )
    ac.load_state_dict(ckpt["ac_state_dict"])
    ac.eval()
    return ac


def compute_actions(env, ac, prior, obs, rl_weight: float, prior_scale_factor: float):
    obs_list = bench.split_obs(obs)
    rl_actions = []
    with torch.no_grad():
        for agent_idx in range(8):
            if agent_idx >= 4:
                rl_actions.append(np.zeros(3))
                continue
            obs_i = torch.as_tensor(obs_list[agent_idx], dtype=torch.float32).unsqueeze(0)
            action = ac.actors[agent_idx](obs_i, deterministic=True, with_logprob=False)[0]
            rl_actions.append(action.detach().cpu().numpy().flatten())
    rl_action = np.concatenate(rl_actions)
    goals = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
    prior_action = bench.normalized_prior_action(env, prior, goals, prior_scale_factor=prior_scale_factor)
    blend_action = rl_weight * rl_action + (1.0 - rl_weight) * prior_action
    clipped = np.clip(blend_action, env.action_space.low, env.action_space.high)
    return rl_action, prior_action, blend_action, clipped


def diagnostic_row(condition: DiagnosticCondition, episode_id: int, step: int, env, info, rl_action, prior_action, blend_action, clipped, first_success_lost: bool) -> Dict[str, object]:
    prior_norm = float(np.linalg.norm(prior_action))
    rl_norm = float(np.linalg.norm(rl_action))
    cosine_alignment = float(np.dot(rl_action, prior_action) / ((rl_norm + 1e-9) * (prior_norm + 1e-9)))
    rdict = info.get("reward_dict", {})
    try:
        e0 = env.unwrapped._compute_orientation_error(0)
        e1 = env.unwrapped._compute_orientation_error(1)
    except Exception:
        e0 = 999.0
        e1 = 999.0
    return {
        "authority_cap": condition.authority_cap,
        "seed": condition.seed,
        "checkpoint_epoch": condition.checkpoint_epoch,
        "checkpoint_path": str(condition.checkpoint_path),
        "episode_id": episode_id,
        "step": step,
        "prior_norm": prior_norm,
        "rl_norm": rl_norm,
        "rl_prior_norm_ratio": rl_norm / (prior_norm + 1e-9),
        "cosine_alignment": cosine_alignment,
        "blend_action_norm": float(np.linalg.norm(blend_action)),
        "clipped_action_fraction": float(np.mean(np.abs(blend_action - clipped) > 1e-9)),
        "d0": float(rdict.get("d0", 999)),
        "d1": float(rdict.get("d1", 999)),
        "e0": float(e0),
        "e1": float(e1),
        "entered_docking": float(rdict.get("entered_docking_relaxed", 0.0)),
        "success_hold_docking": float(rdict.get("success_hold_docking_relaxed", 0.0)),
        "first_success_lost": float(first_success_lost),
    }


def run_condition(env, prior, condition: DiagnosticCondition, args: argparse.Namespace) -> List[Dict[str, object]]:
    ac = load_actor(condition.checkpoint_path)
    rows: List[Dict[str, object]] = []
    for episode_id in range(args.episodes):
        obs_dict = env.reset()
        obs = obs_dict["observation"]
        first_success = False
        first_success_lost = False
        info: Dict[str, object] = {}
        for step in range(args.max_ep_len):
            rl_action, prior_action, blend_action, clipped = compute_actions(env, ac, prior, obs, args.rl_weight, args.prior_scale_factor)
            next_obs, reward, raw_done, info = bench.parse_step_result(env.step(clipped))
            obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
            success_hold = bool(info.get("reward_dict", {}).get("success_hold_docking_relaxed", 0.0))
            if first_success and not success_hold:
                first_success_lost = True
            rows.append(diagnostic_row(condition, episode_id, step, env, info, rl_action, prior_action, blend_action, clipped, first_success_lost))
            if success_hold:
                first_success = True
            elif first_success_lost or (raw_done and not first_success):
                break
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-ep-len", type=int, default=300)
    parser.add_argument("--prior-gain", type=float, default=2.0)
    parser.add_argument("--rl-weight", type=float, default=0.04)
    parser.add_argument("--prior-scale-factor", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conditions = [DiagnosticCondition(*parts) for parts in DIAGNOSTIC_CONDITIONS]
    for condition in conditions:
        if not condition.checkpoint_path.exists():
            raise FileNotFoundError(condition.checkpoint_path)
    if args.dry_run:
        for condition in conditions:
            print(condition)
        return

    env = gym.make("SpaceRobotQuadArm-v0", ori_weight_scale=1.0, event_reward_scale=1.0).unwrapped
    prior = QuadArmGJMPrior(gain=args.prior_gain, damping=1e-3)
    all_rows: List[Dict[str, object]] = []
    try:
        for condition in conditions:
            rows = run_condition(env, prior, condition, args)
            all_rows.extend(rows)
            print(f"[PhaseBCollapse] recorded {condition}")
    finally:
        env.close()
    write_csv(args.output, all_rows)
    print(f"[PhaseBCollapse] wrote {args.output}")


if __name__ == "__main__":
    main()
