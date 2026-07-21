#!/usr/bin/env python3
"""Minimal on-policy residual fine-tuning on top of a frozen Hybrid-GJM prior."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT.parent / "spacerobot-venv" / "lib" / "python3.11" / "site-packages"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))
sys.path.insert(0, str(PROJECT_ROOT / "utils"))

import gym
import numpy as np
import torch
import torch.nn.functional as F

import SpaceRobotEnv  # noqa: F401
from controllers import Stage1HybridConfig, Stage1HybridGJMController
from perturbation_benchmark import parse_step_result
from residual_policy import ACTIVE_ACTION_DIM, ResidualPolicy, combine_prior_residual, load_residual_policy, residual_action, save_residual_policy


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


def shaped_reward(info: dict, action: np.ndarray) -> float:
    rdict = info.get("reward_dict", {})
    max_d = max(float(rdict.get("d0", 1.0)), float(rdict.get("d1", 1.0)))
    max_e = max(float(rdict.get("e0", 1.0)), float(rdict.get("e1", 1.0)))
    hold = float(rdict.get("hold_docking_relaxed_steps", 0.0))
    safe = float(rdict.get("success_docking_relaxed", 0.0))
    margin = max(0.0, 0.20 - max_e) + max(0.0, 0.10 - max_d)
    return 0.02 * hold + 2.0 * safe + margin - 0.001 * float(np.sum(action ** 2))


def returns_to_go(rewards: List[float], gamma: float) -> torch.Tensor:
    returns = []
    running = 0.0
    for reward in reversed(rewards):
        running = float(reward) + gamma * running
        returns.append(running)
    returns.reverse()
    out = torch.as_tensor(returns, dtype=torch.float32)
    if out.numel() > 1:
        out = (out - out.mean()) / (out.std(unbiased=False) + 1e-6)
    return out


def evaluate_policy_max_hold(policy: ResidualPolicy, args, episodes: int, seed: int) -> float:
    policy.eval()
    env = make_env()
    seed_env(env, seed)
    device = torch.device(args.device)
    max_holds = []
    with torch.no_grad():
        for _ in range(episodes):
            obs_dict = env.reset()
            obs = obs_dict["observation"]
            controller = Stage1HybridGJMController(Stage1HybridConfig())
            controller.reset()
            first_success = False
            max_hold = 0.0
            for _step in range(args.max_ep_len):
                gjm_action = controller.act(env, obs)
                residual = residual_action(policy, obs, device=device)
                action = combine_prior_residual(
                    gjm_action,
                    residual,
                    args.residual_scale,
                    env.action_space.low,
                    env.action_space.high,
                )
                next_obs, _, done, info = parse_step_result(env.step(action))
                rdict = info.get("reward_dict", {})
                max_hold = max(max_hold, float(rdict.get("max_hold_docking_relaxed_steps", 0.0)))
                success_hold = bool(rdict.get("success_hold_docking_relaxed", 0.0))
                if success_hold:
                    first_success = True
                elif first_success:
                    break
                obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
                if done and not first_success:
                    break
            max_holds.append(max_hold)
    env.close()
    policy.train()
    return float(np.mean(max_holds)) if max_holds else 0.0


def safe_update_gate(candidate_score: float, best_safe_score: float, baseline_max_hold: float, safe_margin: float) -> bool:
    threshold = max(float(best_safe_score), float(baseline_max_hold) - float(safe_margin))
    return float(candidate_score) >= threshold


def onpolicy_residual_train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if args.bc_checkpoint:
        policy, _ = load_residual_policy(args.bc_checkpoint, device=device)
    else:
        policy = ResidualPolicy(obs_dim=args.obs_dim, action_dim=ACTIVE_ACTION_DIM).to(device)
    policy.train()
    log_std = torch.nn.Parameter(torch.full((ACTIVE_ACTION_DIM,), args.initial_log_std, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=args.lr)
    env = make_env()
    seed_env(env, args.seed)

    episode_returns = []
    safe_update_accepted = []
    best_safe_score = float(args.baseline_max_hold)
    if args.safe_update_gate:
        best_safe_score = max(
            best_safe_score,
            evaluate_policy_max_hold(policy, args, args.eval_episodes, args.seed + 1000),
        )
    for episode in range(args.episodes):
        obs_dict = env.reset()
        obs = obs_dict["observation"]
        controller = Stage1HybridGJMController(Stage1HybridConfig())
        controller.reset()
        log_probs = []
        entropies = []
        rewards = []
        rollback_state_dict = copy.deepcopy(policy.state_dict())
        rollback_log_std = log_std.detach().clone()
        first_success = False
        first_success_lost = False
        max_hold = 0.0

        for _ in range(args.max_ep_len):
            gjm_action = controller.act(env, obs)
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mean = policy(obs_t).squeeze(0)
            std = torch.exp(torch.clamp(log_std, -5.0, 1.0))
            dist = torch.distributions.Normal(mean, std)
            raw_residual = dist.rsample()
            residual = torch.tanh(raw_residual)
            log_prob = dist.log_prob(raw_residual).sum()
            action = combine_prior_residual(
                gjm_action,
                residual.detach().cpu().numpy(),
                args.residual_scale,
                env.action_space.low,
                env.action_space.high,
            )
            next_obs, _, done, info = parse_step_result(env.step(action))
            rdict = info.get("reward_dict", {})
            rewards.append(shaped_reward(info, action))
            log_probs.append(log_prob)
            entropies.append(dist.entropy().sum())
            max_hold = max(max_hold, float(rdict.get("max_hold_docking_relaxed_steps", 0.0)))
            success_hold = bool(rdict.get("success_hold_docking_relaxed", 0.0))
            if success_hold:
                first_success = True
            elif first_success:
                first_success_lost = True
            obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
            if done or first_success_lost:
                break

        rtg = returns_to_go(rewards, args.gamma).to(device)
        log_prob_t = torch.stack(log_probs) if log_probs else torch.zeros(1, device=device)
        entropy_t = torch.stack(entropies) if entropies else torch.zeros(1, device=device)
        loss = -(log_prob_t * rtg[: log_prob_t.numel()]).mean() - args.entropy_coef * entropy_t.mean()
        loss = loss + args.log_std_l2 * torch.mean(log_std ** 2)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + [log_std], args.grad_clip)
        optimizer.step()
        accepted = True
        eval_score = max_hold
        if args.safe_update_gate:
            eval_score = evaluate_policy_max_hold(policy, args, args.eval_episodes, args.seed + 2000 + episode)
            accepted = safe_update_gate(eval_score, best_safe_score, args.baseline_max_hold, args.safe_margin)
            if accepted:
                best_safe_score = max(best_safe_score, eval_score)
            else:
                policy.load_state_dict(rollback_state_dict)
                with torch.no_grad():
                    log_std.copy_(rollback_log_std)
        safe_update_accepted.append(bool(accepted))
        episode_return = float(np.sum(rewards))
        episode_returns.append(episode_return)
        print(
            f"episode={episode} return={episode_return:.3f} max_hold={max_hold:.1f} "
            f"eval_max_hold={eval_score:.1f} safe_update_accepted={int(accepted)} "
            f"best_safe_score={best_safe_score:.1f} loss={float(loss.detach().cpu()):.6f}"
        )

    env.close()
    save_residual_policy(
        args.checkpoint,
        policy,
        log_std=log_std.detach().cpu(),
        residual_scale=args.residual_scale,
        onpolicy_returns=episode_returns,
        safe_update_accepted=safe_update_accepted,
        best_safe_score=best_safe_score,
        baseline_max_hold=args.baseline_max_hold,
    )
    return {
        "episodes": args.episodes,
        "mean_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "safe_acceptance_rate": float(np.mean(safe_update_accepted)) if safe_update_accepted else 1.0,
        "best_safe_score": best_safe_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/residual_onpolicy.pt"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-ep-len", type=int, default=200)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=1e-3)
    parser.add_argument("--log-std-l2", type=float, default=1e-4)
    parser.add_argument("--initial-log-std", type=float, default=-2.0)
    parser.add_argument("--safe-update-gate", action="store_true", default=True)
    parser.add_argument("--disable-safe-update-gate", dest="safe_update_gate", action="store_false")
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--baseline-max-hold", type=float, default=75.0)
    parser.add_argument("--safe-margin", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--obs-dim", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    stats = onpolicy_residual_train(args)
    print(
        f"saved={args.checkpoint} episodes={stats['episodes']} mean_return={stats['mean_return']:.3f} "
        f"safe_acceptance_rate={stats['safe_acceptance_rate']:.3f} best_safe_score={stats['best_safe_score']:.1f}"
    )


if __name__ == "__main__":
    main()
