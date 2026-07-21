#!/usr/bin/env python3
"""
诊断脚本：复现训练时完整的 get_action 逻辑，对比 deterministic=True/False 和 prior on/off

用法（从 spacerobot 目录）：
  export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
  export PYTHONPATH=/workspace/backup/spacerobot:/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC
  /workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python diagnose_e1.py \
      --checkpoint runs/m2_w0.10_seed42/model_epoch75.pt --episodes 3
"""
import os
os.environ['LD_LIBRARY_PATH'] = '/root/.mujoco/mujoco210/bin:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['MUJOCO_GL'] = 'disable'

import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')
sys.path.insert(0, '/workspace/backup/spacerobot/SpaceRobotEnv')

import gym
import SpaceRobotEnv  # 注册环境
from core_quad import DualAgentActorCriticQuad, POS_ACT_LIMIT, ORI_ACT_LIMIT
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


# ─── 从 sac_quad.py 复制的辅助函数 ───

def split_obs(obs, task_mode="reach"):
    """将 97D 观测拆分为 8 × 28D"""
    base_qpos = obs[0:7]
    base_qvel = obs[31:37]
    arm_qpos_offsets = [(7, 13), (13, 19), (19, 25), (25, 31)]
    arm_qvel_offsets = [(37, 43), (43, 49), (49, 55), (55, 61)]
    tip_pos_offsets = [(61, 64), (64, 67), (67, 70), (70, 73)]
    tip_vel_offsets = [(73, 76), (76, 79), (79, 82), (82, 85)]
    goal_offsets = [(85, 88), (88, 91), (91, 94), (94, 97)]

    obs_list = []
    for i in range(4):
        arm_obs = np.concatenate([
            base_qpos,
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],
            obs[goal_offsets[i][0]:goal_offsets[i][1]],
        ])
        obs_list.append(arm_obs)
        obs_list.append(arm_obs)
    return obs_list


def extract_goals(obs, task_mode="reach"):
    return np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])


# ─── 归一化 prior（和 sac_quad.py 完全一致）───

def normalize_prior(prior_action, env):
    """prior_action: 24D prior，按 sac_quad.py 的方式归一化"""
    prior_normalized = np.zeros(24)
    prior_scale_factor = 0.3
    for arm in range(4):
        pos_prior = prior_action[arm * 6:arm * 6 + 3]
        ori_prior = prior_action[arm * 6 + 3:arm * 6 + 6]
        combined = np.concatenate([pos_prior, ori_prior])
        combined_norm = np.linalg.norm(combined) + 1e-6
        combined_threshold = np.sqrt(POS_ACT_LIMIT**2 + ORI_ACT_LIMIT**2)
        if combined_norm > combined_threshold:
            scale = (combined_threshold / combined_norm) * prior_scale_factor
        else:
            scale = prior_scale_factor
        prior_normalized[arm * 6:arm * 6 + 3] = pos_prior * scale
        prior_normalized[arm * 6 + 3:arm * 6 + 6] = ori_prior * scale
    return prior_normalized


# ─── 完整的 get_action（复现 sac_quad.py 训练逻辑）───

def make_get_action(ac, env, prior, rl_weight, use_prior):
    """
    返回 (get_action_fn, precompute_fn)
    - precompute_fn(goals): 预计算 prior，goals 是 4×3 array
    - get_action_fn(obs, deterministic): 使用预计算的 prior 生成动作
    """
    num_agents = 8
    cached_prior_normalized = None

    def precompute(goals):
        nonlocal cached_prior_normalized
        if use_prior and prior is not None:
            raw = prior.compute_prior_action_per_agent(env.unwrapped.sim, goals)
            raw[12:24] = 0.0  # Stage 1: 顶臂 prior 置零
            cached_prior_normalized = normalize_prior(raw, env)
        else:
            cached_prior_normalized = None

    def get_action(obs, deterministic=False):
        obs_list = split_obs(obs)

        # RL 策略：agent 0-3 活跃，4-7 输出零
        rl_actions = []
        for i in range(num_agents):
            if i >= 4:
                rl_actions.append(np.zeros(3))
                continue
            obs_i = obs_list[i]
            obs_i_t = torch.as_tensor(obs_i, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a_i = ac.actors[i](obs_i_t, deterministic, False)[0].cpu().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)

        if cached_prior_normalized is not None:
            action = rl_weight * rl_action + (1 - rl_weight) * cached_prior_normalized
        else:
            action = rl_action

        return np.clip(action, env.action_space.low, env.action_space.high)

    return get_action, precompute


# ─── 环境误差 ───

def get_errors(env, obs):
    e0 = float(env.unwrapped._compute_orientation_error(0))
    e1 = float(env.unwrapped._compute_orientation_error(1))
    return e0, e1


# ─── 跑一个 episode ───

def run_episode(env, get_action, precompute, deterministic, seed):
    env.seed(seed)
    obs_dict = env.reset()
    obs = obs_dict['observation'] if isinstance(obs_dict, dict) else obs_dict

    goals = extract_goals(obs)
    precompute(goals)

    done = False
    step = 0
    e0_hist, e1_hist = [], []
    max_steps = 200

    while not done and step < max_steps:
        action = get_action(obs, deterministic=deterministic)
        o, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        obs = o['observation'] if isinstance(o, dict) else o
        e0, e1 = get_errors(env, obs)
        e0_hist.append(e0)
        e1_hist.append(e1)
        step += 1

    return {
        'e0_final': e0_hist[-1], 'e1_final': e1_hist[-1],
        'e0_min': min(e0_hist), 'e1_min': min(e1_hist),
        'e0_hist': e0_hist, 'e1_hist': e1_hist,
        'ep_len': step,
    }


# ─── 主程序 ───

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='runs/m2_w0.10_seed42/model_epoch75.pt')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--rl-weight', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print("[Diag] 创建环境...")
    env = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)

    print(f"[Diag] 加载 checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28,
        hidden_sizes=(256, 256),
        activation=torch.nn.ReLU,
        num_agents=8,
        act_dim_per_agent=3,
    )
    ac.load_state_dict(checkpoint['ac_state_dict'])
    ac.eval()

    # Prior 初始化：gain=0.3（不需要传 sim！）
    prior = QuadArmGJMPrior(gain=0.3, damping=1e-4)
    print("[Diag] Prior 初始化成功")

    # 创建两个 get_action 函数
    get_act_on, precomp_on = make_get_action(ac, env, prior, rl_weight=args.rl_weight, use_prior=True)
    get_act_off, precomp_off = make_get_action(ac, env, prior, rl_weight=1.0, use_prior=False)

    # ── 实验 B: prior ON, deterministic=True vs False ──
    print("\n" + "=" * 65)
    print(f"实验 B：prior ON (rl_weight={args.rl_weight})")
    print("=" * 65)

    results_b_true, results_b_false = [], []
    for ep in range(args.episodes):
        env.seed(args.seed + ep)
        res = run_episode(env, get_act_on, precomp_on, deterministic=True, seed=args.seed + ep)
        results_b_true.append(res)
        print(f"  det=True  ep{ep}: e1_final={res['e1_final']:.4f}  e1_min={res['e1_min']:.4f}")

    for ep in range(args.episodes):
        env.seed(args.seed + ep)
        res = run_episode(env, get_act_on, precomp_on, deterministic=False, seed=args.seed + ep)
        results_b_false.append(res)
        print(f"  det=False ep{ep}: e1_final={res['e1_final']:.4f}  e1_min={res['e1_min']:.4f}")

    # ── 实验 A: prior OFF, deterministic=True vs False ──
    print("\n" + "=" * 65)
    print("实验 A：prior OFF (纯 actor)")
    print("=" * 65)

    results_a_true, results_a_false = [], []
    for ep in range(args.episodes):
        env.seed(args.seed + ep)
        res = run_episode(env, get_act_off, precomp_off, deterministic=True, seed=args.seed + ep)
        results_a_true.append(res)
        print(f"  det=True  ep{ep}: e1_final={res['e1_final']:.4f}  e1_min={res['e1_min']:.4f}")

    for ep in range(args.episodes):
        env.seed(args.seed + ep)
        res = run_episode(env, get_act_off, precomp_off, deterministic=False, seed=args.seed + ep)
        results_a_false.append(res)
        print(f"  det=False ep{ep}: e1_final={res['e1_final']:.4f}  e1_min={res['e1_min']:.4f}")

    # ── 汇总 ──
    print("\n" + "=" * 65)
    print("诊断汇总")
    print("=" * 65)

    def avg(lst, key):
        return np.mean([r[key] for r in lst])

    hdr = f"{'条件':<30} {'e1_final':>10} {'e1_min':>10} {'e0_final':>10}"
    print(hdr)
    print("-" * 65)
    rows = [
        ("B: prior ON, det=True", results_b_true),
        ("B: prior ON, det=False", results_b_false),
        ("A: prior OFF, det=True", results_a_true),
        ("A: prior OFF, det=False", results_a_false),
    ]
    for label, res in rows:
        print(f"{label:<30} {avg(res,'e1_final'):10.4f} {avg(res,'e1_min'):10.4f} {avg(res,'e0_final'):10.4f}")

    # ── 判读 ──
    b_true, b_false = avg(results_b_true, 'e1_final'), avg(results_b_false, 'e1_final')
    a_true = avg(results_a_true, 'e1_final')

    print("\n--- 判读结论 ---")
    ratio = b_false / (b_true + 1e-9)
    if ratio < 0.8:
        print(f"[B] False({b_false:.3f}) << True({b_true:.3f}): actor mu 不稳定，随机性平滑了峰值")
        print(f"    → 根因: critic Q 值估计有偏；双 alpha 可能不够，需查 critic")
    elif ratio > 1.2:
        print(f"[B] False({b_false:.3f}) >> True({b_true:.3f}): 训练时探索破坏低误差状态")
        print(f"    → 根因: orientation agent 熵过高；双 alpha 方向正确")
    else:
        print(f"[B] True({b_true:.3f}) ≈ False({b_false:.3f}): mu 本身未收敛到好解")
        print(f"    → 根因: 训练不稳定；双 alpha + critic 都需检查")

    ratio_a = a_true / (b_true + 1e-9)
    if ratio_a < 0.7:
        print(f"\n[A] prior OFF({a_true:.3f}) << prior ON({b_true:.3f}): prior 污染 critic Q 值")
        print(f"    → 根因: prior mixing 的 off-policy 偏差；需改 critic 输入或 residual 结构")
    elif ratio_a > 1.3:
        print(f"\n[A] prior OFF({a_true:.3f}) >> prior ON({b_true:.3f}): prior 对齐有效，actor 能力不足")
        print(f"    → 根因: actor 单独能力不够；双 alpha 方向正确")
    else:
        print(f"\n[A] prior OFF({a_true:.3f}) ≈ prior ON({b_true:.3f}): prior 对误差影响不大")
        print(f"    → 根因: 问题在 critic/alpha 结构，不在 prior")


if __name__ == '__main__':
    main()