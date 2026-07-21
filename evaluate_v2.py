#!/usr/bin/env python3
"""
独立评估脚本 v2：环境变量在最顶部设置
"""

# ===== 必须在所有 import 之前设置环境变量 =====
import os
os.environ['MUJOCO_GL'] = 'disable'
os.environ['LD_LIBRARY_PATH'] = '/root/.mujoco/mujoco210/bin:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'

import sys
import numpy as np
import torch
import csv
from pathlib import Path

# 添加路径
sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')

print("正在导入环境...")
try:
    import gym
    import SpaceRobotEnv
    print("✓ 环境导入成功")
except Exception as e:
    print(f"✗ 环境导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

from core_quad import DualAgentActorCriticQuad
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


def load_checkpoint(checkpoint_path, env, use_prior=False):
    """加载 checkpoint"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    ac = DualAgentActorCriticQuad(
        observation_space=env.observation_space,
        action_space=env.action_space,
        hidden_sizes=[256, 256],
        num_agents=8,
        act_dim_per_agent=3
    )

    ac.load_state_dict(checkpoint['ac_state_dict'])
    ac.eval()

    prior = None
    if use_prior:
        prior = QuadArmGJMPrior(env.unwrapped.sim)

    return ac, prior


def evaluate_episode(env, ac, prior=None, rl_weight=0.3, seed=None):
    """评估单个 episode"""
    if seed is not None:
        env.seed(seed)

    obs = env.reset()
    done = False
    ep_len = 0
    max_steps = 200

    d_history = []
    e_history = []
    base_drift_history = []

    while not done and ep_len < max_steps:
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            _, _, action_rl = ac.act(obs_tensor, deterministic=True)
            action_rl = action_rl.cpu().numpy().flatten()

        if prior is not None:
            action_prior = prior.compute_action(obs)
            action = rl_weight * action_rl + (1 - rl_weight) * action_prior
        else:
            action = action_rl

        obs, reward, done, info = env.step(action)
        ep_len += 1

        # 记录物理指标
        if isinstance(reward, dict):
            d_history.append([reward.get('d0', 999), reward.get('d1', 999)])

        # 朝向误差
        try:
            e0 = env.unwrapped._compute_orientation_error(0)
            e1 = env.unwrapped._compute_orientation_error(1)
            e_history.append([e0, e1])
        except:
            e_history.append([999, 999])

        # 基座扰动
        base_drift = info.get('base_drift', 999)
        base_drift_history.append(base_drift)

    # 终末指标
    d_final = d_history[-1] if d_history else [999, 999]
    e_final = e_history[-1] if e_history else [999, 999]
    base_drift_final = base_drift_history[-1] if base_drift_history else 999

    return {
        'd0': d_final[0],
        'd1': d_final[1],
        'e0': e_final[0],
        'e1': e_final[1],
        'base_drift': base_drift_final,
        'ep_len': ep_len,
    }


def main():
    print("=" * 70)
    print("物理指标评估脚本 v2")
    print("=" * 70)

    # 创建环境
    print("\n创建环境...")
    try:
        env = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
        print("✓ 环境创建成功")
    except Exception as e:
        print(f"✗ 环境创建失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 定义 checkpoint
    checkpoints = {
        'M0': {
            'path': '/workspace/backup/spacerobot/runs/reach_M0_prior_only/model_epoch90.pt',
            'use_prior': True,
            'rl_weight': 0.0,
        },
        'M1_v2': {
            'path': '/workspace/backup/spacerobot/runs/reach_M1_v2_entropy3/model_epoch90.pt',
            'use_prior': False,
            'rl_weight': 0.3,
        },
        'M2_v2': {
            'path': '/workspace/backup/spacerobot/runs/reach_M2_v2_fixed/model_epoch90.pt',
            'use_prior': True,
            'rl_weight': 0.15,
        },
    }

    # 评估
    results = {}
    for name, config in checkpoints.items():
        print(f"\n{'='*70}")
        print(f"评估 {name}")
        print(f"{'='*70}")

        result = load_checkpoint(config['path'], env, config['use_prior'])
        if result is None:
            continue

        ac, prior = result

        metrics_list = []
        for i in range(20):  # 20 episodes
            if (i + 1) % 5 == 0:
                print(f"  Episode {i+1}/20")
            metrics = evaluate_episode(env, ac, prior, config['rl_weight'], seed=1000+i)
            metrics_list.append(metrics)

        # 汇总
        d0_vals = [m['d0'] for m in metrics_list if m['d0'] < 999]
        d1_vals = [m['d1'] for m in metrics_list if m['d1'] < 999]
        e0_vals = [m['e0'] for m in metrics_list if m['e0'] < 999]
        e1_vals = [m['e1'] for m in metrics_list if m['e1'] < 999]
        base_vals = [m['base_drift'] for m in metrics_list if m['base_drift'] < 999]

        results[name] = {
            'd0_mean': np.mean(d0_vals) if d0_vals else 999,
            'd1_mean': np.mean(d1_vals) if d1_vals else 999,
            'e0_mean': np.mean(e0_vals) if e0_vals else 999,
            'e1_mean': np.mean(e1_vals) if e1_vals else 999,
            'base_mean': np.mean(base_vals) if base_vals else 999,
        }

        print(f"\n  d0: {results[name]['d0_mean']:.4f}m")
        print(f"  d1: {results[name]['d1_mean']:.4f}m")
        print(f"  e0: {results[name]['e0_mean']:.4f}rad")
        print(f"  e1: {results[name]['e1_mean']:.4f}rad")
        print(f"  base_drift: {results[name]['base_mean']:.4f}rad")

    # 汇总表
    print("\n" + "=" * 70)
    print("汇总表")
    print("=" * 70)
    print(f"\n{'Method':<15} {'d̄ (m)':<12} {'ē (rad)':<12} {'base (rad)':<12}")
    print("-" * 70)
    for name, r in results.items():
        d_avg = (r['d0_mean'] + r['d1_mean']) / 2
        e_avg = (r['e0_mean'] + r['e1_mean']) / 2
        print(f"{name:<15} {d_avg:.4f}      {e_avg:.4f}      {r['base_mean']:.4f}")

    print("=" * 70)


if __name__ == '__main__':
    main()
