#!/usr/bin/env python3
"""
独立评估脚本：加载 checkpoint 并记录详细物理指标
"""
import os
import sys

# 设置 MuJoCo 环境变量
os.environ['LD_LIBRARY_PATH'] = '/root/.mujoco/mujoco210/bin:' + os.environ.get('LD_LIBRARY_PATH', '')

import numpy as np
import torch
import gym
import csv
from pathlib import Path

# 添加路径
sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')

from core_quad import DualAgentActorCriticQuad
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


def load_checkpoint(checkpoint_path, env, use_prior=False):
    """加载 checkpoint"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 创建 actor-critic
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    ac = DualAgentActorCriticQuad(
        observation_space=env.observation_space,
        action_space=env.action_space,
        hidden_sizes=[256, 256],
        num_agents=8,
        act_dim_per_agent=3
    )

    # 加载权重
    ac.load_state_dict(checkpoint['ac_state_dict'])
    ac.eval()

    # 如果使用 prior，创建 prior
    prior = None
    if use_prior:
        prior = QuadArmGJMPrior(env.unwrapped.sim)

    return ac, prior


def evaluate_episode(env, ac, prior=None, rl_weight=0.3, deterministic=True, seed=None):
    """评估单个 episode，返回详细物理指标"""
    if seed is not None:
        env.seed(seed)

    obs = env.reset()
    done = False
    ep_len = 0
    max_steps = 200

    # 记录轨迹
    d_history = []  # 位置误差历史
    e_history = []  # 朝向误差历史
    base_angvel_history = []
    collision_count = 0

    while not done and ep_len < max_steps:
        # 获取 RL action
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            if deterministic:
                _, _, action_rl = ac.act(obs_tensor, deterministic=True)
            else:
                action_rl, _, _ = ac.act(obs_tensor, deterministic=False)
            action_rl = action_rl.cpu().numpy().flatten()

        # 如果有 prior，混合
        if prior is not None:
            action_prior = prior.compute_action(obs)
            action = rl_weight * action_rl + (1 - rl_weight) * action_prior
        else:
            action = action_rl

        obs, reward, done, info = env.step(action)
        ep_len += 1

        # 记录物理指标
        if isinstance(reward, dict):
            d_history.append([reward.get('d0', 0), reward.get('d1', 0)])
            # 朝向误差需要从环境获取
            e0 = env.unwrapped._compute_orientation_error(0)
            e1 = env.unwrapped._compute_orientation_error(1)
            e_history.append([e0, e1])

            # 碰撞
            if reward.get('r_collision', 0) < -0.01:
                collision_count += 1

        # 基座角速度
        body_id = env.unwrapped.sim.model.body_name2id("chasersat")
        base_angvel = env.unwrapped.sim.data.body_xvelr[body_id].copy()
        base_angvel_history.append(np.linalg.norm(base_angvel))

    # 终末指标
    d_final = d_history[-1] if d_history else [999, 999]
    e_final = e_history[-1] if e_history else [999, 999]

    # 基座扰动
    base_drift = info.get('base_drift', 999)
    base_angvel_max = max(base_angvel_history) if base_angvel_history else 0

    # 成功判断（多个阈值）
    success_005 = (d_final[0] < 0.05 and d_final[1] < 0.05 and
                   e_final[0] < 0.1 and e_final[1] < 0.1)
    success_010 = (d_final[0] < 0.10 and d_final[1] < 0.10)
    success_015 = (d_final[0] < 0.15 and d_final[1] < 0.15)
    success_020 = (d_final[0] < 0.20 and d_final[1] < 0.20)

    return {
        'd0_final': d_final[0],
        'd1_final': d_final[1],
        'e0_final': e_final[0],
        'e1_final': e_final[1],
        'base_drift_final': base_drift,
        'base_angvel_max': base_angvel_max,
        'collision_count': collision_count,
        'ep_len': ep_len,
        'success_005': success_005,
        'success_010': success_010,
        'success_015': success_015,
        'success_020': success_020,
    }


def evaluate_checkpoint(name, checkpoint_path, env, n_episodes=100, use_prior=False, rl_weight=0.3):
    """评估一个 checkpoint"""
    print(f"\n{'='*70}")
    print(f"评估 {name}")
    print(f"{'='*70}")

    # 加载 checkpoint
    result = load_checkpoint(checkpoint_path, env, use_prior)
    if result is None:
        print(f"Failed to load checkpoint: {checkpoint_path}")
        return None

    ac, prior = result

    # 运行评估
    results = []
    for i in range(n_episodes):
        if (i + 1) % 20 == 0:
            print(f"  Episode {i+1}/{n_episodes}")

        metrics = evaluate_episode(env, ac, prior, rl_weight, deterministic=True, seed=1000+i)
        results.append(metrics)

    # 汇总统计
    keys = ['d0_final', 'd1_final', 'e0_final', 'e1_final',
            'base_drift_final', 'base_angvel_max', 'collision_count', 'ep_len']

    summary = {}
    for key in keys:
        values = [r[key] for r in results]
        summary[f'{key}_mean'] = np.mean(values)
        summary[f'{key}_std'] = np.std(values)
        summary[f'{key}_min'] = np.min(values)
        summary[f'{key}_max'] = np.max(values)

    # 成功率
    for threshold in ['005', '010', '015', '020']:
        success_key = f'success_{threshold}'
        success_rate = np.mean([r[success_key] for r in results])
        summary[f'success_rate_{threshold}'] = success_rate

    return summary, results


def main():
    print("=" * 70)
    print("物理指标评估脚本")
    print("=" * 70)

    # 注册环境
    import SpaceRobotEnv

    # 创建环境
    env = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)

    # 定义要评估的 checkpoint
    checkpoints = {
        'M0 (纯Prior)': {
            'path': '/workspace/backup/spacerobot/runs/reach_M0_prior_only/model_epoch90.pt',
            'use_prior': True,
            'rl_weight': 0.0,
        },
        'M1_v2 (纯RL, entropy=-3)': {
            'path': '/workspace/backup/spacerobot/runs/reach_M1_v2_entropy3/model_epoch90.pt',
            'use_prior': False,
            'rl_weight': 0.3,
        },
        'M2_v2 (RL+Prior 固定15%)': {
            'path': '/workspace/backup/spacerobot/runs/reach_M2_v2_fixed/model_epoch90.pt',
            'use_prior': True,
            'rl_weight': 0.15,
        },
    }

    # 评估所有 checkpoint
    all_summaries = {}
    all_results = {}

    for name, config in checkpoints.items():
        summary, results = evaluate_checkpoint(
            name, config['path'], env,
            n_episodes=100,
            use_prior=config['use_prior'],
            rl_weight=config['rl_weight']
        )
        if summary is not None:
            all_summaries[name] = summary
            all_results[name] = results

    # 打印汇总表
    print("\n" + "=" * 70)
    print("汇总表")
    print("=" * 70)

    print(f"\n{'Method':<30} {'d̄_final (m)':<15} {'ē_final (rad)':<15} {'base_drift (rad)':<18}")
    print("-" * 80)
    for name, summary in all_summaries.items():
        d_mean = (summary['d0_final_mean'] + summary['d1_final_mean']) / 2
        d_std = np.sqrt(summary['d0_final_std']**2 + summary['d1_final_std']**2) / 2
        e_mean = (summary['e0_final_mean'] + summary['e1_final_mean']) / 2
        e_std = np.sqrt(summary['e0_final_std']**2 + summary['e1_final_std']**2) / 2
        base_mean = summary['base_drift_final_mean']
        base_std = summary['base_drift_final_std']

        print(f"{name:<30} {d_mean:.4f}±{d_std:.4f}    {e_mean:.4f}±{e_std:.4f}    {base_mean:.4f}±{base_std:.4f}")

    print(f"\n{'Method':<30} {'@0.05':<10} {'@0.10':<10} {'@0.15':<10} {'@0.20':<10}")
    print("-" * 70)
    for name, summary in all_summaries.items():
        sr_005 = summary['success_rate_005'] * 100
        sr_010 = summary['success_rate_010'] * 100
        sr_015 = summary['success_rate_015'] * 100
        sr_020 = summary['success_rate_020'] * 100
        print(f"{name:<30} {sr_005:>6.1f}%   {sr_010:>6.1f}%   {sr_015:>6.1f}%   {sr_020:>6.1f}%")

    # 保存详细结果到 CSV
    output_dir = Path('/workspace/backup/spacerobot/evaluation_results')
    output_dir.mkdir(exist_ok=True)

    for name, results in all_results.items():
        csv_path = output_dir / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\n详细结果已保存: {csv_path}")

    print("\n" + "=" * 70)
    print("评估完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
