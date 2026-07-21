#!/usr/bin/env python3
"""
统计版诊断：100 episodes × 4 种条件，输出均值/方差 + e1(t) 轨迹

用法（从 spacerobot 目录）：
  export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
  export PYTHONPATH=/workspace/backup/spacerobot:/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC:/workspace/backup/spacerobot/SpaceRobotEnv
  /workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python diagnose_e1_stats.py \
      --checkpoint runs/m2_w0.10_seed42/model_epoch75.pt --episodes 100 --seed 42

输出：
  - 4组 e1_final/e1_min 的均值/方差
  - e1<0.15 的 epoch 占比
  - 每组 3 个典型 episode 的完整 e1(t) 曲线（CSV）
"""
import os
os.environ['LD_LIBRARY_PATH'] = '/root/.mujoco/mujoco210/bin:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['MUJOCO_GL'] = 'disable'

import sys
import csv
import numpy as np
import torch

sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')
sys.path.insert(0, '/workspace/backup/spacerobot/SpaceRobotEnv')
import SpaceRobotEnv
import gym
from core_quad import DualAgentActorCriticQuad, POS_ACT_LIMIT, ORI_ACT_LIMIT
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


# ─── 辅助函数 ───

def split_obs(obs):
    base_qpos = obs[0:7]
    base_qvel = obs[31:37]
    arm_qpos_offsets = [(7,13),(13,19),(19,25),(25,31)]
    arm_qvel_offsets = [(37,43),(43,49),(49,55),(55,61)]
    tip_pos_offsets = [(61,64),(64,67),(67,70),(70,73)]
    tip_vel_offsets = [(73,76),(76,79),(79,82),(82,85)]
    goal_offsets = [(85,88),(88,91),(91,94),(94,97)]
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


def extract_goals(obs):
    return np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])


def normalize_prior(raw, env):
    prior_normalized = np.zeros(24)
    prior_scale_factor = 0.3
    for arm in range(4):
        pos_prior = raw[arm*6:arm*6+3]
        ori_prior = raw[arm*6+3:arm*6+6]
        combined = np.concatenate([pos_prior, ori_prior])
        combined_norm = np.linalg.norm(combined) + 1e-6
        combined_threshold = np.sqrt(POS_ACT_LIMIT**2 + ORI_ACT_LIMIT**2)
        scale = (combined_threshold / combined_norm * prior_scale_factor
                 if combined_norm > combined_threshold else prior_scale_factor)
        prior_normalized[arm*6:arm*6+3] = pos_prior * scale
        prior_normalized[arm*6+3:arm*6+6] = ori_prior * scale
    return prior_normalized


def make_get_action(ac, env, prior, rl_weight, use_prior):
    num_agents = 8
    cached_prior = None

    def precompute(goals):
        nonlocal cached_prior
        if use_prior and prior is not None:
            raw = prior.compute_prior_action_per_agent(env.unwrapped.sim, goals)
            raw[12:24] = 0.0
            cached_prior = normalize_prior(raw, env)
        else:
            cached_prior = None

    def get_action(obs, deterministic=False):
        obs_list = split_obs(obs)
        rl_actions = []
        for i in range(num_agents):
            if i >= 4:
                rl_actions.append(np.zeros(3))
                continue
            obs_i_t = torch.as_tensor(obs_list[i], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a_i = ac.actors[i](obs_i_t, deterministic, False)[0].cpu().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)
        if cached_prior is not None:
            return np.clip(rl_weight * rl_action + (1 - rl_weight) * cached_prior,
                          env.action_space.low, env.action_space.high)
        return np.clip(rl_action, env.action_space.low, env.action_space.high)

    return get_action, precompute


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
        e0 = float(env.unwrapped._compute_orientation_error(0))
        e1 = float(env.unwrapped._compute_orientation_error(1))
        e0_hist.append(e1)
        e1_hist.append(e1)
        step += 1

    return {
        'e0_final': e0_hist[-1], 'e1_final': e1_hist[-1],
        'e0_min': min(e0_hist), 'e1_min': min(e1_hist),
        'e0_hist': e0_hist, 'e1_hist': e1_hist,
        'ep_len': step,
        # 低误差持续步数（e1 < 0.15 的步数）
        'e1_stable_steps': sum(1 for v in e1_hist if v < 0.15),
        'e1_stable_frac': sum(1 for v in e1_hist if v < 0.15) / max(step, 1),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='runs/m2_w0.10_seed42/model_epoch75.pt')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--rl-weight', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-dir', type=str, default='runs/diag_stats')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[Diag] 创建环境...")
    env = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)

    print(f"[Diag] 加载 checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28, hidden_sizes=(256, 256),
        activation=torch.nn.ReLU, num_agents=8, act_dim_per_agent=3,
    )
    ac.load_state_dict(checkpoint['ac_state_dict'])
    ac.eval()

    prior = QuadArmGJMPrior(gain=0.3)

    # 4 种配置
    configs = [
        ("B1_ON_detT",  True,  True,  args.rl_weight),
        ("B2_ON_detF",  False, True,  args.rl_weight),
        ("A1_OFF_detT", True,  False, 1.0),
        ("A2_OFF_detF", False, False, 1.0),
    ]

    all_results = {}
    all_trajectories = {}  # name -> list of e1_hist

    for name, deterministic, use_prior, rl_w in configs:
        print(f"\n--- {name} ({args.episodes} episodes) ---")
        get_act, precomp = make_get_action(ac, env, prior, rl_w, use_prior)
        results = []
        for ep in range(args.episodes):
            res = run_episode(env, get_act, precomp, deterministic, seed=args.seed + ep)
            results.append(res)
            if ep < 3:
                print(f"  ep{ep}: e1_final={res['e1_final']:.4f}  e1_min={res['e1_min']:.4f}  "
                      f"e1_stable={res['e1_stable_steps']}/{res['ep_len']}")
        all_results[name] = results

        e1_finals = np.array([r['e1_final'] for r in results])
        e1_mins = np.array([r['e1_min'] for r in results])
        stable_fracs = np.array([r['e1_stable_frac'] for r in results])

        print(f"\n  === {name} 统计 ===")
        print(f"  e1_final:  mean={np.mean(e1_finals):.4f}  std={np.std(e1_finals):.4f}  "
              f"median={np.median(e1_finals):.4f}  min={np.min(e1_finals):.4f}  max={np.max(e1_finals):.4f}")
        print(f"  e1_min:    mean={np.mean(e1_mins):.4f}  std={np.std(e1_mins):.4f}")
        print(f"  e1<0.15占比: {np.mean(e1_finals < 0.15)*100:.1f}%  "
              f"e1<0.10占比: {np.mean(e1_finals < 0.10)*100:.1f}%")
        print(f"  平均稳定步数: {np.mean([r['e1_stable_steps'] for r in results]):.1f}/200 "
              f"(稳定时间占比: {np.mean(stable_fracs)*100:.1f}%)")

        # 保存 e1(t) 轨迹 CSV（前 3 个 episodes）
        csv_path = f"{args.out_dir}/{name}_trajectories.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['episode', 'step', 'e1'])
            for ep_idx, r in enumerate(results[:3]):
                for step_idx, e1_val in enumerate(r['e1_hist']):
                    writer.writerow([ep_idx, step_idx, e1_val])
        all_trajectories[name] = [r['e1_hist'] for r in results[:3]]

    # ── 汇总对比表 ──
    print("\n" + "=" * 70)
    print("汇总对比（均值 ± 标准差）")
    print("=" * 70)
    print(f"{'配置':<20} {'e1_final均值':>12} {'e1_final标准差':>14} {'e1<0.15占比':>10} {'平均稳定步数':>12}")
    print("-" * 70)
    for name, _, _, _ in configs:
        results = all_results[name]
        e1_f = np.array([r['e1_final'] for r in results])
        e1_s = np.array([r['e1_stable_steps'] for r in results])
        frac15 = np.mean(e1_f < 0.15) * 100
        print(f"{name:<20} {np.mean(e1_f):12.4f} {np.std(e1_f):14.4f} "
              f"{frac15:9.1f}% {np.mean(e1_s):12.1f}")

    # ── 判读 ──
    bT  = all_results["B1_ON_detT"]
    bF  = all_results["B2_ON_detF"]
    aT  = all_results["A1_OFF_detT"]
    aF  = all_results["A2_OFF_detF"]

    e1_f_bT = np.mean([r['e1_final'] for r in bT])
    e1_f_bF = np.mean([r['e1_final'] for r in bF])
    e1_f_aT = np.mean([r['e1_final'] for r in aT])

    print("\n--- 判读结论 ---")
    ratio = e1_f_bF / (e1_f_bT + 1e-9)
    if ratio < 0.7:
        print(f"[核心] prior ON: det=False({e1_f_bF:.3f}) << det=True({e1_f_bT:.3f}), 随机显著优于均值")
        print(f"        → μ 在低误差区不是最优动作；采样分布里有更好的动作")
        print(f"        → 优先级: dual-alpha(让μ变好) > success buffer > TD3")
    elif ratio > 1.3:
        print(f"[探索破坏] prior ON: det=False({e1_f_bF:.3f}) >> det=True({e1_f_bT:.3f})")
        print(f"        → 随机探索破坏对齐；双 alpha 方向正确")
    else:
        print(f"[均值稳定] prior ON: det=True({e1_f_bT:.3f}) ≈ det=False({e1_f_bF:.3f})")

    ratio_prior = e1_f_aT / (e1_f_bT + 1e-9)
    if ratio_prior < 0.7:
        print(f"[prior影响] prior OFF({e1_f_aT:.3f}) << prior ON({e1_f_bT:.3f}): prior 混合污染 critic")
    elif ratio_prior > 1.3:
        print(f"[prior有效] prior OFF({e1_f_aT:.3f}) >> prior ON({e1_f_bT:.3f}): prior 引导有效")
    else:
        print(f"[prior中性] prior OFF({e1_f_aT:.3f}) ≈ prior ON({e1_f_bT:.3f}): prior 影响不大")

    frac_bT = np.mean(np.array([r['e1_final'] for r in bT]) < 0.15) * 100
    frac_bF = np.mean(np.array([r['e1_final'] for r in bF]) < 0.15) * 100
    print(f"\n[目标达成] e1_final<0.15 占比:")
    print(f"  prior ON,  det=True:  {frac_bT:.1f}%  (你们论文需要的是这个)")
    print(f"  prior ON,  det=False: {frac_bF:.1f}%  (展示能力上限)")

    print(f"\n输出文件: {args.out_dir}/B1_ON_detT_trajectories.csv 等")
    print(f"          → 可用 python plot_diag.py 绘图")


if __name__ == '__main__':
    main()