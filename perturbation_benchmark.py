#!/usr/bin/env python3
"""Perturbation benchmark for prior-only, checkpoint, and hybrid GJM controllers."""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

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
from utils.quad_arm_gjm_prior import QuadArmGJMPrior

try:
    from core_quad import DualAgentActorCriticQuad, ORI_ACT_LIMIT, POS_ACT_LIMIT
except ImportError:
    DualAgentActorCriticQuad = None
    POS_ACT_LIMIT = 2.0942
    ORI_ACT_LIMIT = 3.14


def parse_step_result(result):
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, bool(done), info
    raise ValueError(f"Unexpected env.step result length: {len(result)}")


def configure_base_constrained_env(
    env,
    success_mode="docking_hold",
    base_attitude_threshold=0.20,
    base_omega_threshold=0.03,
    base_drift_threshold=0.50,
    base_reward_scale=1.0,
):
    target = env.unwrapped if hasattr(env, "unwrapped") else env
    target.success_mode = success_mode
    target.base_attitude_threshold = base_attitude_threshold
    target.base_omega_threshold = base_omega_threshold
    target.base_drift_threshold = base_drift_threshold
    target.base_reward_scale = base_reward_scale
    return target


def make_env(
    success_mode="docking_hold",
    base_attitude_threshold=0.20,
    base_omega_threshold=0.03,
    base_drift_threshold=0.50,
    base_reward_scale=1.0,
):
    try:
        env = gym.make(
            'SpaceRobotQuadArm-v0',
            ori_weight_scale=1.0,
            event_reward_scale=1.0,
            success_mode=success_mode,
            base_attitude_threshold=base_attitude_threshold,
            base_omega_threshold=base_omega_threshold,
            base_drift_threshold=base_drift_threshold,
            base_reward_scale=base_reward_scale,
            disable_env_checker=True,
        ).unwrapped
    except TypeError:
        env = gym.make(
            'SpaceRobotQuadArm-v0',
            ori_weight_scale=1.0,
            event_reward_scale=1.0,
            success_mode=success_mode,
            base_attitude_threshold=base_attitude_threshold,
            base_omega_threshold=base_omega_threshold,
            base_drift_threshold=base_drift_threshold,
            base_reward_scale=base_reward_scale,
        ).unwrapped
    return configure_base_constrained_env(
        env,
        success_mode=success_mode,
        base_attitude_threshold=base_attitude_threshold,
        base_omega_threshold=base_omega_threshold,
        base_drift_threshold=base_drift_threshold,
        base_reward_scale=base_reward_scale,
    )


def normalized_prior_action(env, prior, goals, prior_scale_factor=1.0):
    raw_prior = prior.compute_prior_action_per_agent(env.sim, goals, grasp_state=None)
    raw_prior[12:24] = 0.0
    prior_normalized = np.zeros(24, dtype=np.float64)
    combined_threshold = np.sqrt(POS_ACT_LIMIT ** 2 + ORI_ACT_LIMIT ** 2)
    for arm in range(4):
        pos_prior = raw_prior[arm * 6:arm * 6 + 3]
        ori_prior = raw_prior[arm * 6 + 3:arm * 6 + 6]
        combined = np.concatenate([pos_prior, ori_prior])
        combined_norm = np.linalg.norm(combined) + 1e-6
        if combined_norm > combined_threshold:
            scale = (combined_threshold / combined_norm) * prior_scale_factor
        else:
            scale = prior_scale_factor
        prior_normalized[arm * 6:arm * 6 + 3] = pos_prior * scale
        prior_normalized[arm * 6 + 3:arm * 6 + 6] = ori_prior * scale
    prior_normalized[12:24] = 0.0
    return np.clip(prior_normalized, env.action_space.low, env.action_space.high)


@dataclass
class TerminalHoldShaperConfig:
    enabled: bool = False
    activation_distance: float = 0.10
    position_scale: float = 1.0
    orientation_scale: float = 1.0
    guard_threshold: float = 0.15
    guard_orientation_scale: float = 1.0
    smoothing: float = 0.25
    require_entered_docking: bool = True


class TerminalHoldActionShaper:
    def __init__(self, config: Optional[TerminalHoldShaperConfig] = None):
        self.config = config or TerminalHoldShaperConfig()
        self.last_action: Optional[np.ndarray] = None
        self.active_steps = 0
        self.total_steps = 0

    def reset(self) -> None:
        self.last_action = None
        self.active_steps = 0
        self.total_steps = 0

    def shape(self, env, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        self.total_steps += 1
        action = np.asarray(action, dtype=np.float64).copy()
        if not self.config.enabled:
            self.last_action = action.copy()
            return action

        d0 = float(np.linalg.norm(obs[85:88] - obs[61:64]))
        d1 = float(np.linalg.norm(obs[88:91] - obs[64:67]))
        near_target = max(d0, d1) <= self.config.activation_distance
        entered_docking = bool(getattr(env.unwrapped, "_entered_docking_relaxed", False))
        active = near_target and (entered_docking or not self.config.require_entered_docking)
        if not active:
            self.last_action = action.copy()
            return action

        shaped = action.copy()
        for arm in range(2):
            shaped[arm * 6:arm * 6 + 3] *= self.config.position_scale
            try:
                e = float(env.unwrapped._compute_orientation_error(arm, desired_goal_i=obs[85 + 3 * arm:88 + 3 * arm]))
            except Exception:
                e = 999.0
            ori_scale = self.config.orientation_scale
            if e >= self.config.guard_threshold:
                ori_scale = max(ori_scale, self.config.guard_orientation_scale)
            shaped[arm * 6 + 3:arm * 6 + 6] *= ori_scale
        shaped[12:24] = 0.0

        if self.last_action is not None and self.config.smoothing > 0:
            beta = float(np.clip(self.config.smoothing, 0.0, 0.95))
            shaped = (1.0 - beta) * shaped + beta * self.last_action
            shaped[12:24] = 0.0
        shaped = np.clip(shaped, env.action_space.low, env.action_space.high)
        self.last_action = shaped.copy()
        self.active_steps += 1
        return shaped

    def episode_metrics(self) -> Dict[str, float]:
        active_rate = float(self.active_steps / max(1, self.total_steps))
        return {
            'terminal_hold_active_steps': float(self.active_steps),
            'terminal_hold_active_rate': active_rate,
        }


def split_reach_obs(obs: np.ndarray) -> List[np.ndarray]:
    base_qpos = obs[0:7]
    arm_qpos_offsets = [(7, 13), (13, 19), (19, 25), (25, 31)]
    arm_qvel_offsets = [(37, 43), (43, 49), (49, 55), (55, 61)]
    tip_pos_offsets = [(61, 64), (64, 67), (67, 70), (70, 73)]
    tip_vel_offsets = [(73, 76), (76, 79), (79, 82), (82, 85)]
    goal_offsets = [(85, 88), (88, 91), (91, 94), (94, 97)]

    obs_list = []
    for arm in range(4):
        arm_obs = np.concatenate([
            base_qpos,
            obs[arm_qpos_offsets[arm][0]:arm_qpos_offsets[arm][1]],
            obs[arm_qvel_offsets[arm][0]:arm_qvel_offsets[arm][1]],
            obs[tip_pos_offsets[arm][0]:tip_pos_offsets[arm][1]],
            obs[tip_vel_offsets[arm][0]:tip_vel_offsets[arm][1]],
            obs[goal_offsets[arm][0]:goal_offsets[arm][1]],
        ])
        obs_list.append(arm_obs)
        obs_list.append(arm_obs)
    return obs_list


def load_checkpoint_actor(checkpoint_path: str, device: str = "cpu", hidden_sizes=(256, 256)):
    if DualAgentActorCriticQuad is None:
        raise ImportError("core_quad.DualAgentActorCriticQuad is required for checkpoint evaluation")
    checkpoint_path = str(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device)
    critic_extra_dim = int(ckpt.get("critic_extra_dim", ckpt.get("dynamics_feature_dim", 0)))
    residual_act_scale = float(ckpt.get("residual_act_scale", 1.0))
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28,
        act_dim_per_agent=3,
        hidden_sizes=list(hidden_sizes),
        activation=torch.nn.ReLU,
        residual_act_scale=residual_act_scale,
        critic_extra_dim=critic_extra_dim,
    ).to(device)
    state_dict = ckpt["ac_state_dict"]
    try:
        ac.load_state_dict(state_dict)
    except RuntimeError as exc:
        if "critic" not in str(exc):
            raise
        actor_state = {key: value for key, value in state_dict.items() if key.startswith("actors.")}
        missing, unexpected = ac.load_state_dict(actor_state, strict=False)
        unexpected = [key for key in unexpected if key.startswith("actors.")]
        missing_actors = [key for key in missing if key.startswith("actors.")]
        if unexpected or missing_actors:
            raise RuntimeError(
                f"Actor-only checkpoint load failed: missing={missing_actors}, unexpected={unexpected}"
            ) from exc
    ac.eval()
    return ac


def policy_action(
    env,
    ac,
    prior,
    obs: np.ndarray,
    deterministic: bool = True,
    rl_weight: float = 0.04,
    prior_scale_factor: float = 1.0,
    residual_action: bool = False,
) -> np.ndarray:
    device = next(ac.parameters()).device
    obs_list = split_reach_obs(obs)
    rl_actions = []
    with torch.no_grad():
        for agent_idx in range(8):
            if agent_idx >= 4:
                rl_actions.append(np.zeros(3, dtype=np.float64))
                continue
            obs_i = torch.as_tensor(obs_list[agent_idx], dtype=torch.float32, device=device).unsqueeze(0)
            action_i = ac.actors[agent_idx](obs_i, deterministic=deterministic, with_logprob=False)[0]
            rl_actions.append(action_i.detach().cpu().numpy().flatten())
    rl_action = np.concatenate(rl_actions)
    goals = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
    prior_action = normalized_prior_action(env, prior, goals, prior_scale_factor=prior_scale_factor)
    if residual_action:
        action = prior_action + float(rl_weight) * rl_action
    else:
        action = float(rl_weight) * rl_action + (1.0 - float(rl_weight)) * prior_action
    action[12:24] = 0.0
    return np.clip(action, env.action_space.low, env.action_space.high)


def perturb_joint_noise(env, seed, degrees):
    rng = np.random.default_rng(seed)
    qpos = env.sim.data.qpos.copy()
    qpos[7:19] += rng.normal(0.0, np.deg2rad(degrees), size=12)
    env.sim.data.qpos[:] = qpos
    env.sim.forward()


def perturb_target_offset(env, seed, offset):
    rng = np.random.default_rng(seed)
    delta = rng.normal(0.0, offset, size=3)
    env.goal = env.goal + delta
    env.goal1 = env.goal1 + delta
    env.goal2 = env.goal2 + delta
    env.goal3 = env.goal3 + delta
    env.sim.forward()


def perturb_base_omega(env, seed, omega_norm):
    rng = np.random.default_rng(seed)
    qvel = env.sim.data.qvel.copy()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction) + 1e-12
    qvel[3:6] += omega_norm * direction
    env.sim.data.qvel[:] = qvel
    env.sim.forward()


def perturb_base_velocity(env, seed, velocity_norm):
    rng = np.random.default_rng(seed)
    qvel = env.sim.data.qvel.copy()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction) + 1e-12
    qvel[0:3] += velocity_norm * direction
    env.sim.data.qvel[:] = qvel
    env.sim.forward()


def no_perturb(env, seed):
    return None


PERTURBATIONS: Dict[str, Callable] = {
    'joint_noise_0deg': no_perturb,
    'joint_noise_2deg': lambda env, seed: perturb_joint_noise(env, seed, 2.0),
    'joint_noise_5deg': lambda env, seed: perturb_joint_noise(env, seed, 5.0),
    'joint_noise_10deg': lambda env, seed: perturb_joint_noise(env, seed, 10.0),
    'target_offset_0.02': lambda env, seed: perturb_target_offset(env, seed, 0.02),
    'target_offset_0.05': lambda env, seed: perturb_target_offset(env, seed, 0.05),
    'base_omega_0.00': no_perturb,
    'base_omega_0.01': lambda env, seed: perturb_base_omega(env, seed, 0.01),
    'base_omega_0.03': lambda env, seed: perturb_base_omega(env, seed, 0.03),
    'base_omega_0.05': lambda env, seed: perturb_base_omega(env, seed, 0.05),
    'base_v_0.01': lambda env, seed: perturb_base_velocity(env, seed, 0.01),
    'base_v_0.03': lambda env, seed: perturb_base_velocity(env, seed, 0.03),
}


def base_motion_metrics(env, info):
    qvel = np.asarray(env.sim.data.qvel, dtype=np.float64)
    base_linear_velocity_norm = float(np.linalg.norm(qvel[0:3])) if qvel.shape[0] >= 3 else 0.0
    base_angular_velocity_norm = float(np.linalg.norm(qvel[3:6])) if qvel.shape[0] >= 6 else 0.0
    base_drift = float(info.get('base_drift', np.nan)) if isinstance(info, dict) else np.nan
    return base_drift, base_linear_velocity_norm, base_angular_velocity_norm


def collect_metrics(
    env,
    info,
    ep_len,
    post_success_hold_steps,
    success_hold_detection_steps,
    first_success_lost,
    post_success_steps=100,
    trace_metrics=None,
):
    rdict = info.get('reward_dict', {})
    try:
        e0 = env._compute_orientation_error(0)
        e1 = env._compute_orientation_error(1)
    except Exception:
        e0 = rdict.get('e0', 999.0)
        e1 = rdict.get('e1', 999.0)
    base_drift, base_velocity_norm, base_omega_norm = base_motion_metrics(env, info)
    post_success_required_steps = max(1.0, float(post_success_steps))
    post_success_hold_fraction = min(1.0, float(post_success_hold_steps) / post_success_required_steps)
    trace_metrics = trace_metrics or {}
    return {
        'success': float(info.get('is_success', False)),
        'entered_pos': float(rdict.get('entered_pos_10cm', 0.0)),
        'entered_docking': float(rdict.get('entered_docking_relaxed', 0.0)),
        'success_hold_pos': float(rdict.get('success_hold_pos_10cm', 0.0)),
        'success_hold_docking': float(rdict.get('success_hold_docking_relaxed', 0.0)),
        'hold_pos_steps': float(rdict.get('max_hold_pos_10cm_steps', 0.0)),
        'hold_docking_steps': float(rdict.get('max_hold_docking_relaxed_steps', 0.0)),
        'd0': float(rdict.get('d0', 999.0)),
        'd1': float(rdict.get('d1', 999.0)),
        'e0': float(e0),
        'e1': float(e1),
        'base_drift': base_drift,
        'base_velocity_norm': base_velocity_norm,
        'base_omega_norm': base_omega_norm,
        'base_attitude_error': float(rdict.get("base_attitude_error", np.nan)),
        'base_constraint_success': float(rdict.get("success_base_constraint", 0.0)),
        'base_constrained_reach': float(rdict.get("success_base_constrained_reach", 0.0)),
        'ep_len': float(ep_len),
        'post_success_hold_steps': float(post_success_hold_steps),
        'post_success_required_steps': post_success_required_steps,
        'post_success_hold_fraction': post_success_hold_fraction,
        'success_hold_detection_steps': float(success_hold_detection_steps),
        'first_success_lost': float(first_success_lost),
        'first_docking_step': float(trace_metrics.get('first_docking_step', 0.0)),
        'first_docking_lost_step': float(trace_metrics.get('first_docking_lost_step', 0.0)),
        'first_docking_lost': float(trace_metrics.get('first_docking_lost', 0.0)),
        'docking_loss_position': float(trace_metrics.get('docking_loss_position', 0.0)),
        'docking_loss_orientation': float(trace_metrics.get('docking_loss_orientation', 0.0)),
        'docking_loss_other': float(trace_metrics.get('docking_loss_other', 0.0)),
        'terminal_hold_active_steps': float(trace_metrics.get('terminal_hold_active_steps', 0.0)),
        'terminal_hold_active_rate': float(trace_metrics.get('terminal_hold_active_rate', 0.0)),
    }


def _safe_mean(rows, key):
    values = [r[key] for r in rows if np.isfinite(r[key])]
    return float(np.mean(values)) if values else float('nan')


def summarize(rows):
    return {
        'success_rate': np.mean([r['success'] for r in rows]),
        'success_std': np.std([r['success'] for r in rows]),
        'entered_pos_rate': np.mean([r['entered_pos'] for r in rows]),
        'entered_docking_rate': np.mean([r['entered_docking'] for r in rows]),
        'success_hold_pos_rate': np.mean([r['success_hold_pos'] for r in rows]),
        'success_hold_docking_rate': np.mean([r['success_hold_docking'] for r in rows]),
        'hold_pos_steps_mean': np.mean([r['hold_pos_steps'] for r in rows]),
        'hold_docking_steps_mean': np.mean([r['hold_docking_steps'] for r in rows]),
        'd0_mean': np.mean([r['d0'] for r in rows]),
        'd1_mean': np.mean([r['d1'] for r in rows]),
        'e0_mean': np.mean([r['e0'] for r in rows]),
        'e1_mean': np.mean([r['e1'] for r in rows]),
        'base_drift_mean': _safe_mean(rows, 'base_drift'),
        'base_velocity_norm_mean': np.mean([r['base_velocity_norm'] for r in rows]),
        'base_omega_norm_mean': np.mean([r['base_omega_norm'] for r in rows]),
        'base_attitude_error_mean': _safe_mean(rows, "base_attitude_error"),
        'base_constraint_success_rate': np.mean([r["base_constraint_success"] for r in rows]),
        'base_constrained_reach_rate': np.mean([r["base_constrained_reach"] for r in rows]),
        'ep_len_mean': np.mean([r['ep_len'] for r in rows]),
        'post_success_hold_steps_mean': np.mean([r['post_success_hold_steps'] for r in rows]),
        'post_success_required_steps': _safe_mean(rows, 'post_success_required_steps'),
        'post_success_hold_rate': np.mean([r['post_success_hold_fraction'] >= 1.0 for r in rows]),
        'post_success_hold_fraction_mean': np.mean([r['post_success_hold_fraction'] for r in rows]),
        'success_hold_detection_steps_mean': np.mean([r['success_hold_detection_steps'] for r in rows]),
        'first_success_lost_rate': np.mean([r['first_success_lost'] for r in rows]),
        'first_docking_step_mean': _safe_mean(rows, 'first_docking_step'),
        'first_docking_lost_step_mean': _safe_mean(rows, 'first_docking_lost_step'),
        'first_docking_lost_rate': np.mean([r['first_docking_lost'] for r in rows]),
        'docking_loss_position_rate': np.mean([r['docking_loss_position'] for r in rows]),
        'docking_loss_orientation_rate': np.mean([r['docking_loss_orientation'] for r in rows]),
        'docking_loss_other_rate': np.mean([r['docking_loss_other'] for r in rows]),
        'terminal_hold_active_steps_mean': np.mean([r['terminal_hold_active_steps'] for r in rows]),
        'terminal_hold_active_rate': np.mean([r['terminal_hold_active_rate'] for r in rows]),
    }


def run_rollout_rows(env, action_fn, num_episodes=30, max_ep_len=200, pert_fn=None, pert_seed=0,
                     post_success_steps=100, episode_reset_fn=None, action_shaper: Optional[TerminalHoldActionShaper] = None):
    rows = []
    for ep_idx in range(num_episodes):
        obs_dict = env.reset()
        obs = obs_dict['observation']
        if pert_fn is not None:
            pert_fn(env, pert_seed + ep_idx)
            obs = env.unwrapped._get_obs()['observation']
        if episode_reset_fn is not None:
            episode_reset_fn()
        if action_shaper is not None:
            action_shaper.reset()

        ep_len = 0
        info = {}
        first_success = False
        first_success_lost = False
        first_docking_seen = False
        first_docking_lost = False
        first_docking_step = 0
        first_docking_lost_step = 0
        docking_loss_position = 0.0
        docking_loss_orientation = 0.0
        docking_loss_other = 0.0
        post_success_hold_steps = 0
        success_hold_detection_steps = 0
        while ep_len < max_ep_len:
            action = action_fn(env, obs)
            if action_shaper is not None:
                action = action_shaper.shape(env, obs, action)
            next_obs, reward, raw_done, info = parse_step_result(env.step(action))
            obs = next_obs['observation'] if isinstance(next_obs, dict) else next_obs
            ep_len += 1
            rdict = info.get('reward_dict', {})
            entered_docking_now = bool(rdict.get('success_docking_relaxed', 0.0))
            if entered_docking_now and not first_docking_seen:
                first_docking_seen = True
                first_docking_step = ep_len
            if first_docking_seen and not entered_docking_now and not first_docking_lost:
                first_docking_lost = True
                first_docking_lost_step = ep_len
                d0 = float(rdict.get('d0', 999.0))
                d1 = float(rdict.get('d1', 999.0))
                e0 = float(rdict.get('e0', 999.0))
                e1 = float(rdict.get('e1', 999.0))
                if d0 >= 0.10 or d1 >= 0.10:
                    docking_loss_position = 1.0
                elif e0 >= 0.20 or e1 >= 0.20:
                    docking_loss_orientation = 1.0
                else:
                    docking_loss_other = 1.0
            success_hold = bool(rdict.get('success_hold_docking_relaxed', 0.0))
            if success_hold:
                first_success = True
                success_hold_detection_steps += 1
                post_success_hold_steps += 1
                if post_success_hold_steps >= post_success_steps:
                    break
            elif first_success:
                first_success_lost = True
                break
            elif raw_done and not first_success:
                break
        trace_metrics = {
            'first_docking_step': first_docking_step,
            'first_docking_lost_step': first_docking_lost_step,
            'first_docking_lost': float(first_docking_lost),
            'docking_loss_position': docking_loss_position,
            'docking_loss_orientation': docking_loss_orientation,
            'docking_loss_other': docking_loss_other,
        }
        if action_shaper is not None:
            trace_metrics.update(action_shaper.episode_metrics())
        rows.append(collect_metrics(
            env,
            info,
            ep_len,
            post_success_hold_steps,
            success_hold_detection_steps,
            first_success_lost,
            post_success_steps=post_success_steps,
            trace_metrics=trace_metrics,
        ))
    return rows


def run_rollout(env, action_fn, num_episodes=30, max_ep_len=200, pert_fn=None, pert_seed=0,
                post_success_steps=100, episode_reset_fn=None, action_shaper: Optional[TerminalHoldActionShaper] = None):
    rows = run_rollout_rows(
        env,
        action_fn,
        num_episodes,
        max_ep_len,
        pert_fn,
        pert_seed,
        post_success_steps,
        episode_reset_fn=episode_reset_fn,
        action_shaper=action_shaper,
    )
    return summarize(rows)


def evaluate_prior_only(env, prior, num_episodes=30, max_ep_len=200, pert_fn=None, pert_seed=0, prior_scale_factor=1.0,
                        post_success_steps=100, action_shaper: Optional[TerminalHoldActionShaper] = None):
    def act_fn(current_env, obs):
        goals = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
        return normalized_prior_action(current_env, prior, goals, prior_scale_factor=prior_scale_factor)

    return run_rollout(
        env,
        act_fn,
        num_episodes,
        max_ep_len,
        pert_fn,
        pert_seed,
        post_success_steps=post_success_steps,
        action_shaper=action_shaper,
    )


def evaluate_checkpoint_policy(
    env,
    ac,
    prior,
    num_episodes=30,
    max_ep_len=200,
    pert_fn=None,
    pert_seed=0,
    rl_weight=0.04,
    prior_scale_factor=1.0,
    residual_action=False,
    post_success_steps=100,
    action_shaper: Optional[TerminalHoldActionShaper] = None,
):
    def act_fn(current_env, obs):
        return policy_action(
            current_env,
            ac,
            prior,
            obs,
            deterministic=True,
            rl_weight=rl_weight,
            prior_scale_factor=prior_scale_factor,
            residual_action=residual_action,
        )

    return run_rollout(
        env,
        act_fn,
        num_episodes,
        max_ep_len,
        pert_fn,
        pert_seed,
        post_success_steps=post_success_steps,
        action_shaper=action_shaper,
    )


def evaluate_hybrid_controller(env, controller, num_episodes=30, max_ep_len=200, pert_fn=None, pert_seed=0,
                               post_success_steps=100, action_shaper: Optional[TerminalHoldActionShaper] = None):
    def act_fn(current_env, obs):
        return controller.act(current_env, obs)

    return run_rollout(
        env,
        act_fn,
        num_episodes,
        max_ep_len,
        pert_fn,
        pert_seed,
        post_success_steps=post_success_steps,
        episode_reset_fn=controller.reset,
        action_shaper=action_shaper,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior-only', action='store_true', default=True)
    parser.add_argument('--no-prior-only', dest='prior_only', action='store_false')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--rl-weight', type=float, default=0.04)
    parser.add_argument('--residual-action', action='store_true')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--hybrid-controller', action='store_true')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--max-ep-len', type=int, default=200)
    parser.add_argument('--output', type=str, default='perturbation_benchmark_results.csv')
    parser.add_argument('--prior-gain', type=float, default=2.0)
    parser.add_argument('--prior-scale-factor', type=float, default=1.0)
    parser.add_argument('--hybrid-base-velocity-limit', type=float, default=0.20)
    parser.add_argument('--hybrid-max-action-norm', type=float, default=3.8)
    parser.add_argument('--hybrid-hold-action-scale', type=float, default=1.0)
    parser.add_argument('--hybrid-terminal-ori-scale', type=float, default=0.45)
    parser.add_argument('--hybrid-terminal-guard-threshold', type=float, default=0.17)
    parser.add_argument('--hybrid-terminal-guard-ori-scale', type=float, default=0.90)
    parser.add_argument('--hybrid-terminal-boost-threshold', type=float, default=0.16)
    parser.add_argument('--hybrid-terminal-boost-ori-scale', type=float, default=1.30)
    parser.add_argument('--hybrid-enable-terminal-tube-servo', action='store_true')
    parser.add_argument('--hybrid-terminal-tube-trend-threshold', type=float, default=0.135)
    parser.add_argument('--hybrid-terminal-tube-boundary-threshold', type=float, default=0.17)
    parser.add_argument('--hybrid-terminal-tube-position-scale', type=float, default=0.60)
    parser.add_argument('--hybrid-terminal-tube-boundary-ori-scale', type=float, default=1.80)
    parser.add_argument('--hybrid-terminal-tube-trend-ori-scale', type=float, default=1.35)
    parser.add_argument('--hybrid-terminal-tube-max-action-norm', type=float, default=3.2)
    parser.add_argument('--hybrid-disable-terminal-safety-shield', action='store_true')
    parser.add_argument('--hybrid-terminal-safety-activation-threshold', type=float, default=0.155)
    parser.add_argument('--hybrid-terminal-safety-trend-activation-threshold', type=float, default=0.12)
    parser.add_argument('--hybrid-terminal-safety-refinement-rounds', type=int, default=2)
    parser.add_argument('--hybrid-enable-terminal-safety-rescue', action='store_true')
    parser.add_argument('--hybrid-freeze-after-success', action='store_true')
    parser.add_argument('--hybrid-freeze-action-scale', type=float, default=0.0)
    parser.add_argument('--hybrid-recovery-action-scale', type=float, default=0.65)
    parser.add_argument('--perturbations', type=str, default=None)
    parser.add_argument('--perturb-seed', type=int, default=42)
    parser.add_argument('--post-success-steps', type=int, default=100)
    parser.add_argument("--success-mode", choices=["docking_hold", "base_constrained_reach"], default="docking_hold")
    parser.add_argument("--base-attitude-threshold", type=float, default=0.20)
    parser.add_argument("--base-omega-threshold", type=float, default=0.03)
    parser.add_argument("--base-drift-threshold", type=float, default=0.50)
    parser.add_argument("--base-reward-scale", type=float, default=1.0)
    parser.add_argument('--terminal-hold-shaper', action='store_true')
    parser.add_argument('--terminal-hold-activation-distance', type=float, default=0.10)
    parser.add_argument('--terminal-hold-position-scale', type=float, default=1.0)
    parser.add_argument('--terminal-hold-orientation-scale', type=float, default=1.0)
    parser.add_argument('--terminal-hold-guard-threshold', type=float, default=0.15)
    parser.add_argument('--terminal-hold-guard-orientation-scale', type=float, default=1.0)
    parser.add_argument('--terminal-hold-smoothing', type=float, default=0.25)
    parser.add_argument('--terminal-hold-require-entered-docking', action='store_true', default=True)
    parser.add_argument('--terminal-hold-no-require-entered-docking', dest='terminal_hold_require_entered_docking', action='store_false')
    args = parser.parse_args()

    print("[PerturbationBench] Creating environment...")
    env = make_env(
        success_mode=args.success_mode,
        base_attitude_threshold=args.base_attitude_threshold,
        base_omega_threshold=args.base_omega_threshold,
        base_drift_threshold=args.base_drift_threshold,
        base_reward_scale=args.base_reward_scale,
    )
    prior = QuadArmGJMPrior(gain=args.prior_gain, damping=1e-3)
    shaper_config = TerminalHoldShaperConfig(
        enabled=args.terminal_hold_shaper,
        activation_distance=args.terminal_hold_activation_distance,
        position_scale=args.terminal_hold_position_scale,
        orientation_scale=args.terminal_hold_orientation_scale,
        guard_threshold=args.terminal_hold_guard_threshold,
        guard_orientation_scale=args.terminal_hold_guard_orientation_scale,
        smoothing=args.terminal_hold_smoothing,
        require_entered_docking=args.terminal_hold_require_entered_docking,
    )
    print(f"[PerturbationBench] Prior gain={args.prior_gain}")
    print(
        "[PerturbationBench] Success mode="
        f"{args.success_mode} base_attitude_threshold={args.base_attitude_threshold} "
        f"base_omega_threshold={args.base_omega_threshold} base_drift_threshold={args.base_drift_threshold}"
    )
    if args.terminal_hold_shaper:
        print(
            "[PerturbationBench] Terminal hold action shaper enabled "
            f"activation_distance={args.terminal_hold_activation_distance} "
            f"position_scale={args.terminal_hold_position_scale} "
            f"orientation_scale={args.terminal_hold_orientation_scale} "
            f"guard_orientation_scale={args.terminal_hold_guard_orientation_scale} "
            f"require_entered_docking={args.terminal_hold_require_entered_docking}"
        )

    checkpoint_actor = None
    if args.checkpoint is not None:
        checkpoint_actor = load_checkpoint_actor(args.checkpoint, device=args.device)
        print(f"[PerturbationBench] Loaded checkpoint actor: {args.checkpoint}")

    hybrid_controller: Optional[Stage1HybridGJMController] = None
    if args.hybrid_controller:
        hybrid_config = Stage1HybridConfig(
            prior_gain=args.prior_gain,
            prior_damping=1e-3,
            prior_scale_factor=args.prior_scale_factor,
            base_velocity_limit=args.hybrid_base_velocity_limit,
            max_action_norm=args.hybrid_max_action_norm,
            hold_action_scale=args.hybrid_hold_action_scale,
            terminal_ori_scale=args.hybrid_terminal_ori_scale,
            terminal_guard_threshold=args.hybrid_terminal_guard_threshold,
            terminal_guard_ori_scale=args.hybrid_terminal_guard_ori_scale,
            terminal_boost_threshold=args.hybrid_terminal_boost_threshold,
            terminal_boost_ori_scale=args.hybrid_terminal_boost_ori_scale,
            terminal_tube_servo_enabled=args.hybrid_enable_terminal_tube_servo,
            terminal_tube_trend_threshold=args.hybrid_terminal_tube_trend_threshold,
            terminal_tube_boundary_threshold=args.hybrid_terminal_tube_boundary_threshold,
            terminal_tube_position_scale=args.hybrid_terminal_tube_position_scale,
            terminal_tube_boundary_ori_scale=args.hybrid_terminal_tube_boundary_ori_scale,
            terminal_tube_trend_ori_scale=args.hybrid_terminal_tube_trend_ori_scale,
            terminal_tube_max_action_norm=args.hybrid_terminal_tube_max_action_norm,
            terminal_safety_shield_enabled=not args.hybrid_disable_terminal_safety_shield,
            terminal_safety_activation_threshold=args.hybrid_terminal_safety_activation_threshold,
            terminal_safety_trend_activation_threshold=args.hybrid_terminal_safety_trend_activation_threshold,
            terminal_safety_refinement_rounds=args.hybrid_terminal_safety_refinement_rounds,
            terminal_safety_rescue_enabled=args.hybrid_enable_terminal_safety_rescue,
            freeze_after_success=args.hybrid_freeze_after_success,
            freeze_action_scale=args.hybrid_freeze_action_scale,
            recovery_action_scale=args.hybrid_recovery_action_scale,
        )
        hybrid_controller = Stage1HybridGJMController(hybrid_config)
        print("[PerturbationBench] Hybrid GJM safety controller enabled")

    selected_perturbations = PERTURBATIONS
    if args.perturbations:
        selected_names = [name.strip() for name in args.perturbations.split(',') if name.strip()]
        unknown = [name for name in selected_names if name not in PERTURBATIONS]
        if unknown:
            raise ValueError(f"Unknown perturbations: {unknown}")
        selected_perturbations = {name: PERTURBATIONS[name] for name in selected_names}

    results = []
    for pert_name, pert_fn in selected_perturbations.items():
        print(f"[PerturbationBench] Evaluating: {pert_name}")
        if args.prior_only:
            po = evaluate_prior_only(
                env,
                prior,
                args.episodes,
                args.max_ep_len,
                pert_fn=pert_fn,
                pert_seed=args.perturb_seed,
                prior_scale_factor=args.prior_scale_factor,
                post_success_steps=args.post_success_steps,
                action_shaper=TerminalHoldActionShaper(shaper_config),
            )
            po['method'] = 'prior-only+hold' if args.terminal_hold_shaper else 'prior-only'
            po['perturbation'] = pert_name
            po['success_mode'] = args.success_mode
            po['base_attitude_threshold'] = args.base_attitude_threshold
            po['base_omega_threshold'] = args.base_omega_threshold
            po['base_drift_threshold'] = args.base_drift_threshold
            results.append(po)
            print(f"  prior-only: sr={po['success_rate']:.1%} hold_docking={po['success_hold_docking_rate']:.1%} "
                  f"base_reach={po['base_constrained_reach_rate']:.1%} "
                  f"base_att={po['base_attitude_error_mean']:.3f} "
                  f"e1={po['e1_mean']:.3f} post_hold={po['post_success_hold_rate']:.1%}")
        if checkpoint_actor is not None:
            ckpt_row = evaluate_checkpoint_policy(
                env,
                checkpoint_actor,
                prior,
                args.episodes,
                args.max_ep_len,
                pert_fn=pert_fn,
                pert_seed=args.perturb_seed,
                rl_weight=args.rl_weight,
                prior_scale_factor=args.prior_scale_factor,
                residual_action=args.residual_action,
                post_success_steps=args.post_success_steps,
                action_shaper=TerminalHoldActionShaper(shaper_config),
            )
            ckpt_row['method'] = 'bramp+hold' if args.terminal_hold_shaper else 'bramp'
            ckpt_row['perturbation'] = pert_name
            ckpt_row['success_mode'] = args.success_mode
            ckpt_row['base_attitude_threshold'] = args.base_attitude_threshold
            ckpt_row['base_omega_threshold'] = args.base_omega_threshold
            ckpt_row['base_drift_threshold'] = args.base_drift_threshold
            results.append(ckpt_row)
            print(f"  bramp: sr={ckpt_row['success_rate']:.1%} hold_docking={ckpt_row['success_hold_docking_rate']:.1%} "
                  f"base_reach={ckpt_row['base_constrained_reach_rate']:.1%} "
                  f"base_att={ckpt_row['base_attitude_error_mean']:.3f} "
                  f"e1={ckpt_row['e1_mean']:.3f} post_hold={ckpt_row['post_success_hold_rate']:.1%}")
        if hybrid_controller is not None:
            hy = evaluate_hybrid_controller(env, hybrid_controller, args.episodes, args.max_ep_len,
                                            pert_fn=pert_fn, pert_seed=args.perturb_seed,
                                            post_success_steps=args.post_success_steps,
                                            action_shaper=TerminalHoldActionShaper(shaper_config))
            hy['method'] = 'hybrid-gjm+hold' if args.terminal_hold_shaper else 'hybrid-gjm'
            hy['perturbation'] = pert_name
            hy['success_mode'] = args.success_mode
            hy['base_attitude_threshold'] = args.base_attitude_threshold
            hy['base_omega_threshold'] = args.base_omega_threshold
            hy['base_drift_threshold'] = args.base_drift_threshold
            results.append(hy)
            print(f"  hybrid-gjm: sr={hy['success_rate']:.1%} hold_docking={hy['success_hold_docking_rate']:.1%} "
                  f"base_reach={hy['base_constrained_reach_rate']:.1%} "
                  f"base_att={hy['base_attitude_error_mean']:.3f} "
                  f"e1={hy['e1_mean']:.3f} post_hold={hy['post_success_hold_rate']:.1%}")

    if results:
        fieldnames = ['method', 'perturbation'] + [k for k in results[0].keys() if k not in ('method', 'perturbation')]
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[PerturbationBench] Results saved to {out_path}")
    env.close()


if __name__ == '__main__':
    main()
