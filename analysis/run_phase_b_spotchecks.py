#!/usr/bin/env python3
"""Run targeted Phase B per-episode spot-check conditions.

This driver records episode-level rows for a small set of evidence-critical
conditions rather than expanding the full perturbation matrix.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))

import gym
import torch

import SpaceRobotEnv  # registers SpaceRobotQuadArm-v0
import perturbation_benchmark as bench
from core_quad import DualAgentActorCriticQuad
from quad_arm_gjm_prior import QuadArmGJMPrior

DEFAULT_EPISODES_OUTPUT = ROOT / "runs" / "phase_b_spotcheck_episodes.csv"
DEFAULT_SUMMARY_OUTPUT = ROOT / "runs" / "phase_b_spotcheck_summary.csv"
BRAMP_RUN_TEMPLATE = (
    "stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_"
    "g2.0_ws10_reg0.001_seed{seed}"
)

KEY_CONDITIONS = [
    ("bramp", 123, "25", "joint_noise_5deg"),
    ("bramp", 123, "39", "joint_noise_5deg"),
    ("prior-only", 123, "analytic", "base_omega_0.03"),
    ("prior-only", 123, "analytic", "target_offset_0.02"),
    ("bramp", 123, "25", "target_offset_0.02"),
    ("bramp", 123, "39", "target_offset_0.02"),
]

EPISODE_FIELDS = [
    "method",
    "seed",
    "checkpoint_epoch",
    "checkpoint_path",
    "perturbation",
    "episode_id",
    "episodes",
    "max_ep_len",
    "prior_gain",
    "rl_weight",
    "prior_scale_factor",
    "residual_action",
    "success",
    "entered_pos",
    "entered_docking",
    "success_hold_pos",
    "success_hold_docking",
    "hold_pos_steps",
    "hold_docking_steps",
    "d0",
    "d1",
    "e0",
    "e1",
    "ep_len",
    "post_success_hold_steps",
    "post_success_hold",
    "success_hold_detection_steps",
    "first_success_lost",
]

SUMMARY_FIELDS = [
    "method",
    "seed",
    "checkpoint_epoch",
    "checkpoint_path",
    "perturbation",
    "episodes",
    "max_ep_len",
    "prior_gain",
    "rl_weight",
    "prior_scale_factor",
    "residual_action",
    "success_rate",
    "entered_docking_rate",
    "success_hold_docking_rate",
    "post_success_hold_rate",
    "first_success_lost_rate",
    "success_hold_detection_steps_mean",
    "post_success_hold_steps_mean",
    "d1_mean",
    "e1_mean",
    "ep_len_mean",
]


@dataclass(frozen=True)
class Condition:
    method: str
    seed: int
    checkpoint_epoch: str
    perturbation: str

    @property
    def checkpoint_path(self) -> str:
        if self.method != "bramp":
            return ""
        return str(ROOT / "runs" / BRAMP_RUN_TEMPLATE.format(seed=self.seed) / f"model_epoch{self.checkpoint_epoch}.pt")

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return (self.method, str(self.seed), self.checkpoint_epoch, self.perturbation)


def parse_conditions(value: str | None) -> List[Condition]:
    if not value:
        return [Condition(*parts) for parts in KEY_CONDITIONS]
    conditions = []
    for item in value.split(","):
        method, seed, epoch, perturbation = item.split(":")
        conditions.append(Condition(method, int(seed), epoch, perturbation))
    return conditions


def load_actor(checkpoint_path: str) -> DualAgentActorCriticQuad:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28,
        act_dim_per_agent=3,
        hidden_sizes=[256, 256],
        activation=torch.nn.ReLU,
    )
    ac.load_state_dict(ckpt["ac_state_dict"])
    ac.eval()
    return ac


def action_fn_for(condition: Condition, env, prior, ac, args) -> Callable:
    if condition.method == "prior-only":
        def act_fn(current_env, obs):
            goals = bench.np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
            return bench.normalized_prior_action(current_env, prior, goals, prior_scale_factor=args.prior_scale_factor)
        return act_fn

    def act_fn(current_env, obs):
        return bench.policy_action(
            current_env,
            ac,
            prior,
            obs,
            deterministic=True,
            rl_weight=args.rl_weight,
            prior_scale_factor=args.prior_scale_factor,
            residual_action=args.residual_action,
        )
    return act_fn


def run_episode_rows(env, action_fn, condition: Condition, args) -> List[Dict[str, object]]:
    pert_fn = bench.PERTURBATIONS[condition.perturbation]
    raw_rows = bench.run_rollout_rows(
        env,
        action_fn,
        num_episodes=args.episodes,
        max_ep_len=args.max_ep_len,
        pert_fn=pert_fn,
        pert_seed=condition.seed,
        post_success_steps=args.post_success_steps,
    )
    rows = []
    for episode_id, row in enumerate(raw_rows):
        rows.append({
            "method": condition.method,
            "seed": condition.seed,
            "checkpoint_epoch": condition.checkpoint_epoch,
            "checkpoint_path": condition.checkpoint_path,
            "perturbation": condition.perturbation,
            "episode_id": episode_id,
            "episodes": args.episodes,
            "max_ep_len": args.max_ep_len,
            "prior_gain": args.prior_gain,
            "rl_weight": args.rl_weight,
            "prior_scale_factor": args.prior_scale_factor,
            "residual_action": int(args.residual_action),
            "success": row["success"],
            "entered_pos": row["entered_pos"],
            "entered_docking": row["entered_docking"],
            "success_hold_pos": row["success_hold_pos"],
            "success_hold_docking": row["success_hold_docking"],
            "hold_pos_steps": row["hold_pos_steps"],
            "hold_docking_steps": row["hold_docking_steps"],
            "d0": row["d0"],
            "d1": row["d1"],
            "e0": row["e0"],
            "e1": row["e1"],
            "ep_len": row["ep_len"],
            "post_success_hold_steps": row["post_success_hold_steps"],
            "post_success_hold": float(row["post_success_hold_steps"] >= args.post_success_steps),
            "success_hold_detection_steps": row["success_hold_detection_steps"],
            "first_success_lost": row["first_success_lost"],
        })
    return rows


def summarize_condition(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    first = rows[0]
    mean = lambda key: sum(float(row[key]) for row in rows) / len(rows)
    return {
        "method": first["method"],
        "seed": first["seed"],
        "checkpoint_epoch": first["checkpoint_epoch"],
        "checkpoint_path": first["checkpoint_path"],
        "perturbation": first["perturbation"],
        "episodes": first["episodes"],
        "max_ep_len": first["max_ep_len"],
        "prior_gain": first["prior_gain"],
        "rl_weight": first["rl_weight"],
        "prior_scale_factor": first["prior_scale_factor"],
        "residual_action": first["residual_action"],
        "success_rate": mean("success"),
        "entered_docking_rate": mean("entered_docking"),
        "success_hold_docking_rate": mean("success_hold_docking"),
        "post_success_hold_rate": mean("post_success_hold"),
        "first_success_lost_rate": mean("first_success_lost"),
        "success_hold_detection_steps_mean": mean("success_hold_detection_steps"),
        "post_success_hold_steps_mean": mean("post_success_hold_steps"),
        "d1_mean": mean("d1"),
        "e1_mean": mean("e1"),
        "ep_len_mean": mean("ep_len"),
    }


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", default=None, help="Comma-separated method:seed:epoch:perturbation entries")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-ep-len", type=int, default=300)
    parser.add_argument("--post-success-steps", type=int, default=100)
    parser.add_argument("--prior-gain", type=float, default=2.0)
    parser.add_argument("--rl-weight", type=float, default=0.04)
    parser.add_argument("--prior-scale-factor", type=float, default=1.0)
    parser.add_argument("--residual-action", action="store_true")
    parser.add_argument("--episodes-output", type=Path, default=DEFAULT_EPISODES_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conditions = parse_conditions(args.conditions)
    for condition in conditions:
        if condition.method == "bramp" and not Path(condition.checkpoint_path).exists():
            raise FileNotFoundError(condition.checkpoint_path)
    if args.dry_run:
        for condition in conditions:
            print(condition)
        return

    env = gym.make("SpaceRobotQuadArm-v0", ori_weight_scale=1.0, event_reward_scale=1.0).unwrapped
    prior = QuadArmGJMPrior(gain=args.prior_gain, damping=1e-3)
    all_episode_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    try:
        for condition in conditions:
            ac = load_actor(condition.checkpoint_path) if condition.method == "bramp" else None
            rows = run_episode_rows(env, action_fn_for(condition, env, prior, ac, args), condition, args)
            all_episode_rows.extend(rows)
            summary_rows.append(summarize_condition(rows))
            print(f"[PhaseBSpotcheck] recorded {condition.key}")
    finally:
        env.close()

    write_csv(args.episodes_output, all_episode_rows, EPISODE_FIELDS)
    write_csv(args.summary_output, summary_rows, SUMMARY_FIELDS)
    print(f"[PhaseBSpotcheck] wrote {args.episodes_output}")
    print(f"[PhaseBSpotcheck] wrote {args.summary_output}")


if __name__ == "__main__":
    main()
