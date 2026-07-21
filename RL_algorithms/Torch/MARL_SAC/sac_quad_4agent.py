"""
Multi-Agent SAC with Prior Policy Guidance for Quad-Arm Space Robot
四臂多智能体SAC + 先验引导策略

核心流程：
  1. 分散执行：4个独立Actor各自输出6D动作
  2. Prior混合：u = rl_weight·u_π + (1-rl_weight)·u_prior
  3. 集中训练：Critic使用全局观测+联合动作
  4. RL权重增长：rl_weight从0.3增长至0.95（prior从70%引导降至5%）
  5. 可选任务分配层（DifferentiableAssignment）

用法：
  python sac_quad.py --env SpaceRobotQuadArm-v0 --epochs 200
  python sac_quad.py --no-prior --assignment-method greedy
"""

import sys
import os
import time
import numpy as np
import torch
from copy import deepcopy
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter

# 路径设置
import __main__
_MAIN_FILE = os.path.abspath(getattr(__main__, '__file__', 'sac_quad.py'))
_LOCAL_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_MAIN_FILE)))))
_SAC_ENV_DIR = os.path.join(_LOCAL_ROOT, 'RL_algorithms', 'Torch', 'SAC', 'SAC_ENV')
sys.path.insert(0, _LOCAL_ROOT)
sys.path.insert(0, os.path.join(_LOCAL_ROOT, 'RL_algorithms', 'Torch', 'MARL_SAC'))
sys.path.insert(0, os.path.join(_LOCAL_ROOT, 'RL_algorithms', 'Torch', 'MARL_SAC'))
sys.path.insert(0, _SAC_ENV_DIR)

sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')

from core_quad import DualAgentActorCriticQuad, POS_ACT_LIMIT, ORI_ACT_LIMIT, LOG_STD_MIN, LOG_STD_MAX, count_vars
from memory import ReplayBuffer
from utils.quad_arm_gjm_prior import (
    QuadArmGJMPrior,
    STAGE1_DYNAMICS_FEATURE_DIM,
    STAGE1_DYNAMICS_FEATURE_NAMES,
    compute_stage1_dynamics_features,
)
from utils.task_assignment import ScoreCalculator, DifferentiableAssignment, greedy_assignment, random_assignment
from utils.training_logger import TrainingLogger, VideoRenderer


def parse_step_result(step_result):
    """Normalize Gym 0.21 and Gym 0.26 step APIs to obs, reward, done, info."""
    if len(step_result) == 5:
        obs, reward, terminated, truncated, info = step_result
        return obs, reward, bool(terminated or truncated), info
    if len(step_result) == 4:
        obs, reward, done, info = step_result
        return obs, reward, bool(done), info
    raise ValueError(f"Unexpected env.step result length: {len(step_result)}")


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


# ---- Observation splitting ----

# capture_repair 额外信息起始索引（119D obs 中）
_CAPTURE_REPAIR_EXTRA_START = 97  # qpos(38)+qvel(36)+tip(12)+vel(12)+goals(12)=110 + target_pos(3)+quat(4)+grasp(2)=119


def split_obs(obs, task_mode="reach"):
    """
    Fix 1 + Fix 5: 4-Agent架构观测拆分（仅侧臂arm0/arm1，含base_drift）

    每臂局部观测（31D with base_drift）:
      [0:7]   base_qpos
      [7:13]  arm_i_qpos
      [13:19] arm_i_qvel
      [19:22] tip_i_pos
      [22:25] tip_i_vel
      [25:28] base_drift_vec (Fix 5)
      [28:31] goal_i

    返回：4个31D观测 (arm0_pos, arm0_ori, arm1_pos, arm1_ori)
    每个臂的观测复制两次：position agent 和 orientation agent 共享相同观测
    """
    obs_dim = obs.shape[0]
    has_base_drift = obs_dim >= 100  # Fix 5: obs with 3D base_drift appended

    if task_mode == "capture_repair":
        base_qpos = obs[0:7]
        # Only arm0 and arm1 (side arms) for 4-agent
        arm_qpos_offsets = [(7, 13), (13, 19)]
        arm_qvel_offsets = [(38, 44), (44, 50)] if not has_base_drift else [(38, 44), (44, 50)]
        tip_pos_offsets = [(74, 77), (77, 80)] if not has_base_drift else [(74, 77), (77, 80)]
        tip_vel_offsets = [(86, 89), (89, 92)] if not has_base_drift else [(86, 89), (89, 92)]
        # capture_repair mode with base_drift not fully supported; fall through to reach mode
        base_drift_vec = np.zeros(3)
        goal_offsets = [(87, 90), (90, 93)] if has_base_drift else [(87, 90), (90, 93)]
    else:
        base_qpos = obs[0:7]
        # Fix 1: only arm0, arm1 (side arms). arm2, arm3 (top arms) excluded.
        arm_qpos_offsets = [(7, 13), (13, 19)]
        arm_qvel_offsets = [(31, 37), (37, 43)]
        tip_pos_offsets = [(55, 58), (58, 61)]
        tip_vel_offsets = [(67, 70), (70, 73)]
        if has_base_drift:
            # 100D obs: ... tip_vel[73:85] base_drift[85:88] goals[88:100]
            base_drift_vec = obs[85:88]
            goal_offsets = [(88, 91), (91, 94)]
        else:
            # 97D obs (backward compat)
            base_drift_vec = np.zeros(3)
            goal_offsets = [(85, 88), (88, 91)]

    obs_list = []
    for i in range(2):  # Fix 1: only 2 side arms
        parts = [
            base_qpos,                                             # 7D
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],   # 6D
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],   # 6D
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],      # 3D
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],      # 3D
            base_drift_vec,                                        # 3D (Fix 5)
            obs[goal_offsets[i][0]:goal_offsets[i][1]],            # 3D
        ]  # 7+6+6+3+3+3+3 = 31D
        # 复制两次：position agent 和 orientation agent 共享同一臂的观测
        obs_list.append(np.concatenate(parts))
        obs_list.append(np.concatenate(parts))

    return obs_list  # 4 × 31D


def extract_tip_positions(obs, task_mode="reach"):
    """从观测中提取4个末端位置 (4, 3)"""
    if task_mode == "capture_repair":
        return np.array([
            obs[74:77], obs[77:80], obs[80:83], obs[83:86],
        ])
    else:
        return np.array([
            obs[61:64], obs[64:67], obs[67:70], obs[70:73],
        ])


def extract_goals(obs, task_mode="reach"):
    """从观测中提取4个目标位置 (4, 3)"""
    if task_mode == "capture_repair":
        return np.array([
            obs[98:101], obs[101:104], obs[104:107], obs[107:110],
        ])
    else:
        return np.array([
            obs[85:88], obs[88:91], obs[91:94], obs[94:97],
        ])


# ---- Main training loop ----

def marl_sac_quad(
    env_fn,
    arm_obs_dim=31,  # +3D base_drift (Fix 5)
    raw_obs_dim=100,  # 97 + 3D base_drift (Fix 5)
    hidden_sizes=(256, 256),
    seed=0,
    steps_per_epoch=4000,
    epochs=5000,
    replay_size=int(1e6),
    gamma=0.99,
    polyak=0.995,
    pi_lr=1e-3,
    q_lr=5e-4,
    batch_size=256,
    start_steps=5000,
    update_after=2000,
    update_every=10,
    num_test_episodes=30,
    video_every=0,
    max_ep_len=200,
    prior_scale_factor=1.0,
    prior_gain=1.0,
    target_entropy=-2.0,         # position agents
    ori_target_entropy=-0.5,     # orientation agents
    rl_weight_init=0.3,
    rl_weight_max=0.90,
    rl_weight_growth=0.999995,
    rl_weight_additive=False,   # True = linear ramp (growth = per-step increment); False = multiplicative
    use_prior=True,
    prior_warmstart_epochs=0,  # Phase 1 epoch 数：纯 prior + 不更新 RL；默认 0 保持旧行为
    bc_warmstart=False,      # Phase 1 BC: supervised pre-training of actor to mimic prior
    bc_lr=1e-3,              # BC learning rate
    bc_updates_per_step=1,   # BC updates per env step during Phase 1
    prior_reg_lambda=0.0,    # basin 内 residual L2 正则系数 (0=off)
    cql_alpha=0.0,           # CQL conservative Q-learning weight (0=off, try 0.1-1.0)
    residual_action=False,   # True = residual parameterization (prior + w*delta)
    residual_act_scale=1.0,  # Actor act_limit scale (<1 = low-authority residual)
    assignment_method="none",
    task_mode="reach",
    save_freq=50,
    test_freq=5,
    log_dir="runs/marl_sac_quad",
    resume_from=None,
    n_envs=1,           # 并行环境数，1=串行（默认），>1=多进程并行
    eval_only=False,         # eval-only mode: load checkpoint, run tests, no training
    eval_perturbation="",    # perturbation to apply during eval (e.g. joint_noise_5deg)
    dynamics_feature_mode="none",
    success_mode="docking_hold",
    base_attitude_threshold=0.20,
    base_omega_threshold=0.03,
    base_drift_threshold=0.50,
    base_reward_scale=1.0,
):
    """
    四臂双智能体SAC训练主循环（8-Agent架构：每臂2个Agent：position + orientation）

    架构：8个独立Actor（position: agents 0,2,4,6 / orientation: agents 1,3,5,7）
          + 1个共享Critic（224D全局观测 + 24D动作）

    Prior注入：compute_prior_action_per_agent() 输出24D按agent顺序排列，
               prior按POS_ACT_LIMIT(2.0942)和ORI_ACT_LIMIT(3.14)分别归一化

    Args:
        assignment_method: 任务分配方式
            "none"   — 固定分配 arm[i]→goal[i]（默认，最简单）
            "greedy" — 基于距离的贪心分配（每步重新分配）
            "random" — 随机分配（每步随机）
            "learned"— 可学习的Sinkhorn分配（需配合ScoreCalculator）
        task_mode: 任务模式
            "reach"           — 基础到达任务（97D obs）
            "capture_repair"  — 捕获维修任务（119D obs）
    """

    # ---- 初始化 ----
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 自动检测obs维度 (Fix 5: +3D base_drift)
    if task_mode == "capture_repair":
        raw_obs_dim = 122  # 119 + 3
    else:
        raw_obs_dim = 100  # 97 + 3

    env = configure_base_constrained_env(
        env_fn(),
        success_mode=success_mode,
        base_attitude_threshold=base_attitude_threshold,
        base_omega_threshold=base_omega_threshold,
        base_drift_threshold=base_drift_threshold,
        base_reward_scale=base_reward_scale,
    )
    test_env = configure_base_constrained_env(
        env_fn(),
        success_mode=success_mode,
        base_attitude_threshold=base_attitude_threshold,
        base_omega_threshold=base_omega_threshold,
        base_drift_threshold=base_drift_threshold,
        base_reward_scale=base_reward_scale,
    )

    writer = SummaryWriter(log_dir)
    # 初始化训练数据记录器
    logger = TrainingLogger(log_dir=log_dir)
    print(f"[MARL-SAC-Quad] Training logger initialized: {log_dir}")
    num_agents = 4  # RL agents: position+orientation per arm
    num_arms = 4    # physical arms (used by assignment layer)
    act_dim_per_agent = 3
    dynamics_feature_dim = STAGE1_DYNAMICS_FEATURE_DIM if dynamics_feature_mode == "critic" else 0
    if dynamics_feature_mode not in ("none", "critic"):
        raise ValueError(f"Unsupported dynamics_feature_mode: {dynamics_feature_mode}")
    if dynamics_feature_mode == "critic" and n_envs > 1:
        raise ValueError("dynamics_feature_mode='critic' currently supports only serial collection (n_envs=1)")
    dynamics_feature_names = list(STAGE1_DYNAMICS_FEATURE_NAMES) if dynamics_feature_dim > 0 else []
    global_obs_dim = arm_obs_dim * num_agents  # 31*4=124

    print(f"[MARL-SAC-Quad] Log dir: {log_dir}")
    print(f"[MARL-SAC-Quad] Task mode: {task_mode}, Assignment: {assignment_method}")
    print(
        "[MARL-SAC-Quad] Success mode: "
        f"{success_mode}, base_attitude_threshold={base_attitude_threshold}, "
        f"base_omega_threshold={base_omega_threshold}, base_drift_threshold={base_drift_threshold}, "
        f"base_reward_scale={base_reward_scale}"
    )
    if dynamics_feature_names:
        print(f"[MARL-SAC-Quad] Dynamics features ({dynamics_feature_mode}): {', '.join(dynamics_feature_names)}")

    # GPU 自动检测
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MARL-SAC-Quad] Device: {device}")

    # 创建双智能体网络（8 actors: position+orientation per arm）
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=arm_obs_dim,
        num_agents=num_agents,
        act_dim_per_agent=act_dim_per_agent,
        hidden_sizes=hidden_sizes,
        residual_act_scale=residual_act_scale,
        critic_extra_dim=dynamics_feature_dim,
    ).to(device)
    ac_target = deepcopy(ac).to(device)
    for p in ac_target.parameters():
        p.requires_grad = False

    # 优化器（所有actor共享一个optimizer，critic独立学习率）
    pi_params = []
    for actor in ac.actors:
        pi_params += list(actor.parameters())
    q_params = list(ac.critic.parameters())
    pi_optimizer = Adam(pi_params, lr=pi_lr)
    q_optimizer = Adam(q_params, lr=q_lr)

    # BC optimizer for Phase 1 warm-start (separate from SAC pi_optimizer)
    bc_optimizer = Adam(pi_params, lr=bc_lr)

    # 经验回放
    total_act_dim = act_dim_per_agent * num_agents  # 3*4=12
    replay_buffer = ReplayBuffer(
        obs_dim=raw_obs_dim,
        act_dim=total_act_dim,
        size=replay_size,
        dynamics_feature_dim=dynamics_feature_dim,
    )

    # Prior策略
    # gain 与 prior_only_diagnosis_v7.py 对齐：默认 1.0（文档结论：gain=1.0 才能稳定进入 10cm basin）
    prior = QuadArmGJMPrior(gain=prior_gain, damping=1e-3)

    # RL权重（初始30% RL + 70% prior，逐步增长到95% RL + 5% prior）
    rl_weight = rl_weight_init

    # Learned assignment 网络（可选）
    score_calculator = None
    diff_assignment = None
    assignment_optimizer = None
    if assignment_method == "learned":
        score_calculator = ScoreCalculator(hidden_dim=64)
        diff_assignment = DifferentiableAssignment(num_arms=num_arms, temperature=0.1, num_iters=20)
        assignment_optimizer = torch.optim.Adam(score_calculator.parameters(), lr=pi_lr * 0.5)
        print("[MARL-SAC-Quad] Learned assignment: ScoreCalculator + DifferentiableAssignment initialized")

    # SAC温度参数（自动调节）— 双 alpha：pos 组和 ori 组各自独立
    # Position agents: indices 0, 2, 4, 6 (need higher entropy for exploration)
    # Orientation agents: indices 1, 3, 5, 7 (need lower entropy to maintain alignment)
    log_alpha_pos = torch.zeros(1, requires_grad=True, device=device)
    log_alpha_ori = torch.zeros(1, requires_grad=True, device=device)
    alpha_optimizer_pos = Adam([log_alpha_pos], lr=pi_lr)
    alpha_optimizer_ori = Adam([log_alpha_ori], lr=pi_lr)

    # 网络参数统计
    actor_counts = [count_vars(actor) for actor in ac.actors]
    critic_count = count_vars(ac.critic)
    print(f"[MARL-SAC-Quad] Actors: {[c for c in actor_counts]}, Critic: {critic_count}")

    # 加载checkpoint（续训）
    start_epoch = 0
    if resume_from is not None:
        if os.path.exists(resume_from):
            print(f"[MARL-SAC-Quad] Loading checkpoint from {resume_from}")
            checkpoint = torch.load(resume_from)
            ac.load_state_dict(checkpoint['ac_state_dict'])
            ac_target.load_state_dict(checkpoint['ac_target_state_dict'])
            pi_optimizer.load_state_dict(checkpoint['pi_optimizer'])
            q_optimizer.load_state_dict(checkpoint['q_optimizer'])
            rl_weight = checkpoint.get('rl_weight', checkpoint.get('prior_weight', rl_weight_init))
            start_epoch = checkpoint.get('epoch', 0)
            if 'log_alpha_pos' in checkpoint:
                # 新格式：dual-alpha 已存在
                log_alpha_pos.data = checkpoint['log_alpha_pos']
                log_alpha_ori.data = checkpoint['log_alpha_ori']
                if 'alpha_optimizer_pos' in checkpoint:
                    alpha_optimizer_pos.load_state_dict(checkpoint['alpha_optimizer_pos'])
                    alpha_optimizer_ori.load_state_dict(checkpoint['alpha_optimizer_ori'])
                print(f"[MARL-SAC-Quad] Loaded dual-alpha from checkpoint")
            elif 'log_alpha' in checkpoint:
                # 旧格式：单 alpha → 用旧值初始化 pos/ori（warm-start）
                old_alpha = checkpoint['log_alpha']
                log_alpha_pos.data = old_alpha.clone()
                log_alpha_ori.data = old_alpha.clone()
                # optimizer 不加载（旧格式 optimizer state shape 可能不同），重新初始化
                alpha_optimizer_pos = Adam([log_alpha_pos], lr=pi_lr)
                alpha_optimizer_ori = Adam([log_alpha_ori], lr=pi_lr)
                print(f"[MARL-SAC-Quad] Dual-alpha warm-started from old log_alpha={old_alpha.item():.4f}")
            print(f"[MARL-SAC-Quad] Resumed from epoch {start_epoch}, rl_weight={rl_weight:.4f}")
        else:
            print(f"[MARL-SAC-Quad] WARNING: Checkpoint {resume_from} not found, starting from scratch")
            start_epoch = 0

    # ---- 默认固定分配 ----
    default_assignment = np.eye(num_arms)

    # ---- 训练函数 ----

    def _batch_split_obs(obs_batch):
        """将(obs_batch_size, raw_obs_dim)拆分为4个(obs_batch_size, 31)"""
        # split_obs 内部用 numpy，需要先转 CPU
        if isinstance(obs_batch, torch.Tensor):
            obs_np = obs_batch.detach().cpu().numpy()
        else:
            obs_np = obs_batch
        batch_list = [[] for _ in range(num_agents)]
        for i in range(obs_np.shape[0]):
            obs_list_i = split_obs(obs_np[i], task_mode)
            for j in range(num_agents):
                batch_list[j].append(obs_list_i[j])
        return [torch.as_tensor(np.array(batch_list[j]), dtype=torch.float32).to(device)
                for j in range(num_agents)]

    def _append_dynamics_features(global_obs, dynamics_feature):
        if dynamics_feature_dim == 0:
            return global_obs
        if dynamics_feature is None:
            dynamics_feature = torch.zeros(global_obs.shape[0], dynamics_feature_dim, dtype=global_obs.dtype)
        if isinstance(dynamics_feature, np.ndarray):
            dynamics_feature = torch.as_tensor(dynamics_feature, dtype=torch.float32)
        dynamics_feature = dynamics_feature.to(device=device, dtype=global_obs.dtype)
        return torch.cat([global_obs, dynamics_feature], dim=1)

    def _policy_distribution_stats(obs_t_list):
        pos_log_stds, ori_log_stds = [], []
        for j in range(num_agents):
            if j >= 4:
                continue
            net_out = ac.actors[j].net(obs_t_list[j])
            log_std = ac.actors[j].log_std_layer(net_out)
            log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
            if j % 2 == 0:
                pos_log_stds.append(log_std)
            else:
                ori_log_stds.append(log_std)

        def summarize(log_std_list):
            if not log_std_list:
                return 0.0, 0.0
            log_std_cat = torch.cat(log_std_list, dim=-1)
            return (
                log_std_cat.mean().detach().cpu().item(),
                torch.exp(log_std_cat).mean().detach().cpu().item(),
            )

        log_std_pos_mean, std_pos_mean = summarize(pos_log_stds)
        log_std_ori_mean, std_ori_mean = summarize(ori_log_stds)
        return {
            'log_std_pos_mean': log_std_pos_mean,
            'std_pos_mean': std_pos_mean,
            'log_std_ori_mean': log_std_ori_mean,
            'std_ori_mean': std_ori_mean,
        }

    def compute_loss_q(data):
        obs, action, reward, next_obs, done = (
            data['obs'].to(device), data['act'].to(device), data['rew'].to(device),
            data['obs2'].to(device), data['done'].to(device)
        )

        obs_t_list = _batch_split_obs(obs)
        next_obs_t_list = _batch_split_obs(next_obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)
        next_global_obs_t = torch.cat(next_obs_t_list, dim=1)
        global_obs_with_features = _append_dynamics_features(global_obs_t, data.get('dynamics_feature'))
        next_global_obs_with_features = _append_dynamics_features(next_global_obs_t, data.get('dynamics_feature2'))

        alpha_pos = log_alpha_pos.exp().detach()
        alpha_ori = log_alpha_ori.exp().detach()

        with torch.no_grad():
            next_actions = []
            next_entropy_terms = []
            for j in range(num_agents):
                if j >= 4:
                    next_actions.append(torch.zeros(next_obs_t_list[j].shape[0], 3, device=device))
                    continue
                a_j, logp_j = ac_target.actors[j](next_obs_t_list[j])
                alpha_j = alpha_ori if j % 2 == 1 else alpha_pos
                next_actions.append(a_j)
                next_entropy_terms.append(alpha_j * logp_j)
            next_action = torch.cat(next_actions, dim=1)
            entropy_term = sum(next_entropy_terms)

            q1_next, q2_next = ac_target.critic(next_global_obs_with_features, next_action)
            q_next = torch.min(q1_next, q2_next)
            # Clip Q-values to prevent explosion
            q_next = torch.clamp(q_next, -100.0, 100.0)
            backup = reward + gamma * (1 - done) * (q_next - entropy_term)
            backup = torch.clamp(backup, -100.0, 100.0)

        q1_pred, q2_pred = ac.critic(global_obs_with_features, action)
        loss_q = ((q1_pred - backup) ** 2).mean() + ((q2_pred - backup) ** 2).mean()

        # CQL penalty: conservative Q-learning for narrow feasible region
        if cql_alpha > 0:
            num_random = 10
            act_dim = action.shape[-1]
            a_random = torch.rand(batch_size * num_random, act_dim, device=device) * 2 - 1
            # Scale to per-agent action limits
            for j in range(num_agents):
                lim = POS_ACT_LIMIT if j % 2 == 0 else ORI_ACT_LIMIT
                a_random[:, j * 3:(j + 1) * 3] *= lim
            obs_rep = global_obs_with_features.repeat(num_random, 1)
            q1_rand, q2_rand = ac.critic(obs_rep, a_random)
            cql_penalty = (q1_rand.mean() + q2_rand.mean()) / 2 - (q1_pred.mean() + q2_pred.mean()) / 2
            loss_q = loss_q + cql_alpha * cql_penalty
            q_info = dict(Q1Vals=q1_pred.detach().cpu().numpy(), Q2Vals=q2_pred.detach().cpu().numpy(),
                          CQLPenalty=cql_penalty.detach().cpu().item())
        else:
            q_info = dict(Q1Vals=q1_pred.detach().cpu().numpy(), Q2Vals=q2_pred.detach().cpu().numpy())

        return loss_q, q_info

    def compute_loss_pi(data):
        obs = data['obs']
        obs_t_list = _batch_split_obs(obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)
        global_obs_with_features = _append_dynamics_features(global_obs_t, data.get('dynamics_feature'))

        actions = []
        logps = []
        # Stage 1: 只更新 agent 0-3（侧臂），agent 4-7 输出零动作
        for j in range(num_agents):
            if j >= 4:
                actions.append(torch.zeros(obs_t_list[j].shape[0], 3, device=device))
                continue
            a_j, logp_j = ac.actors[j](obs_t_list[j])
            actions.append(a_j)
            logps.append(logp_j)
        action = torch.cat(actions, dim=1)
        logp = sum(logps)

        # 双 alpha：每个 active agent 用自己组的 alpha；inactive top arms 不参与 Stage 1 policy/alpha
        alpha_pos = log_alpha_pos.exp().item()
        alpha_ori = log_alpha_ori.exp().item()
        alpha_per_agent = []
        for j in range(num_agents):
            if j >= 4:
                alpha_per_agent.append(0.0)
            elif j % 2 == 1:
                alpha_per_agent.append(alpha_ori)
            else:
                alpha_per_agent.append(alpha_pos)

        q1_pi, q2_pi = ac.critic(global_obs_with_features, action)
        q_pi = torch.min(q1_pi, q2_pi)

        # Per-agent policy loss
        loss_pi = 0.0
        for j in range(num_agents):
            if j >= 4:
                continue
            alpha_j = alpha_per_agent[j]
            loss_pi += (alpha_j * logps[j] - q_pi).mean()
        loss_pi = loss_pi / max(1, sum(1 for j in range(num_agents) if j < 4))

        pi_info = dict(LogPi=logp.detach().cpu().numpy())

        # Step C: anchor regularization — pull μ toward prior_action in basin
        if prior_reg_lambda > 0:
            prior_act = data.get('prior_action', None)
            if prior_act is not None:
                if isinstance(prior_act, np.ndarray):
                    prior_act = torch.as_tensor(prior_act, dtype=torch.float32)
                prior_act = prior_act.to(device)  # [B, 24]

                # Continuous basin weight from distance
                d_worst = data.get('basin_distance', torch.ones(1) * 999)
                if isinstance(d_worst, np.ndarray):
                    d_worst = torch.as_tensor(d_worst, dtype=torch.float32)
                d_worst = d_worst.to(device).view(-1, 1)
                r_in, r_out = 0.10, 0.20
                basin_w = torch.clamp((r_out - d_worst) / (r_out - r_in), 0.0, 1.0)

                reg_loss_pos = torch.zeros((), device=device)
                reg_loss_ori = torch.zeros((), device=device)
                mu_pos_delta = []
                mu_ori_delta = []
                n_pos = 0
                n_ori = 0
                for j in range(num_agents):
                    if j >= 4:
                        continue
                    # Squashed μ for this agent
                    _, _, mu_j = ac.actors[j](
                        obs_t_list[j], deterministic=True, with_logprob=False, return_mu=True
                    )
                    # Prior action slice for this agent (3D)
                    prior_j = prior_act[:, j*3:(j+1)*3]
                    # Anchor loss: ||μ - prior||² weighted by basin proximity
                    agent_reg = (basin_w * ((mu_j - prior_j) ** 2).sum(dim=-1, keepdim=True)).mean()
                    agent_delta = (mu_j - prior_j).norm(dim=-1).mean()
                    if j % 2 == 1:  # orientation
                        reg_loss_ori = reg_loss_ori + agent_reg
                        mu_ori_delta.append(agent_delta)
                        n_ori += 1
                    else:  # position — lighter weight
                        reg_loss_pos = reg_loss_pos + agent_reg
                        mu_pos_delta.append(agent_delta)
                        n_pos += 1

                if n_pos > 0:
                    reg_loss_pos = reg_loss_pos / n_pos
                if n_ori > 0:
                    reg_loss_ori = reg_loss_ori / n_ori
                reg_loss = 0.1 * reg_loss_pos + reg_loss_ori
                scaled_reg_loss = prior_reg_lambda * reg_loss
                loss_pi = loss_pi + scaled_reg_loss

                pi_info.update({
                    'RegBasinWMean': basin_w.mean().detach().cpu().item(),
                    'RegBasinWNonzeroFrac': (basin_w > 0).float().mean().detach().cpu().item(),
                    'RegMuDeltaPos': torch.stack(mu_pos_delta).mean().detach().cpu().item() if mu_pos_delta else 0.0,
                    'RegMuDeltaOri': torch.stack(mu_ori_delta).mean().detach().cpu().item() if mu_ori_delta else 0.0,
                    'RegLossPos': reg_loss_pos.detach().cpu().item(),
                    'RegLossOri': reg_loss_ori.detach().cpu().item(),
                    'RegLossScaled': scaled_reg_loss.detach().cpu().item(),
                })

        return loss_pi, pi_info

    def update(data, step):
        # Q网络更新
        q_optimizer.zero_grad()
        loss_q, q_info = compute_loss_q(data)
        # Skip update if loss is already exploding
        if loss_q.item() > 1e8:
            if step % 1000 == 0:
                print(f"  [WARN] Skipping update: Loss_Q={loss_q.item():.2e} (exploding)")
            return
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 10.0)
        q_optimizer.step()
        writer.add_scalar("Loss_Q", loss_q.item(), step)

        for p in q_params:
            p.requires_grad = False

        # 策略网络更新
        pi_optimizer.zero_grad()
        loss_pi, pi_info = compute_loss_pi(data)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(ac.actors.parameters(), 10.0)
        pi_optimizer.step()

        for p in q_params:
            p.requires_grad = True
        writer.add_scalar("Loss_Pi", loss_pi.item(), step)
        for key, value in pi_info.items():
            if key == 'LogPi':
                continue
            writer.add_scalar(f"Reg/{key}", value, step)

        # Learned assignment 更新
        if assignment_method == "learned" and score_calculator is not None:
            obs_batch = data['obs']
            tips_list = []
            goals_list = []
            for k in range(obs_batch.shape[0]):
                tips_k = extract_tip_positions(obs_batch[k], task_mode)
                goals_k = extract_goals(obs_batch[k], task_mode)
                tips_list.append(tips_k)
                goals_list.append(goals_k)
            tips_t = torch.as_tensor(np.array(tips_list), dtype=torch.float32).to(device)  # (B, 4, 3)
            goals_t = torch.as_tensor(np.array(goals_list), dtype=torch.float32).to(device)  # (B, 4, 3)

            scores = score_calculator(tips_t, goals_t)  # (B, 4, 4)
            soft_assign = diff_assignment(scores)  # (B, 4, 4)

            # 分配损失：最小化 软分配加权距离
            distances = torch.cdist(tips_t, goals_t)  # (B, 4, 4)
            assignment_loss = (soft_assign * distances).sum(dim=(1, 2)).mean()

            assignment_optimizer.zero_grad()
            assignment_loss.backward()
            assignment_optimizer.step()
            writer.add_scalar("Loss_Assignment", assignment_loss.item(), step)

        # Alpha自动调节 — 双 alpha
        obs_batch = data['obs']
        obs_t_list = _batch_split_obs(obs_batch)
        logps_pos, logps_ori = [], []
        for j in range(num_agents):
            if j >= 4:
                continue
            _, logp_j = ac.actors[j](obs_t_list[j])
            if j % 2 == 0:  # active position agents: 0, 2
                logps_pos.append(logp_j)
            else:           # active orientation agents: 1, 3
                logps_ori.append(logp_j)

        # pos 组 alpha loss
        logp_pos_total = sum(logps_pos)
        alpha_loss_pos = -(log_alpha_pos * (logp_pos_total.mean().detach() + target_entropy)).mean()
        alpha_optimizer_pos.zero_grad()
        alpha_loss_pos.backward()
        alpha_optimizer_pos.step()
        with torch.no_grad():
            log_alpha_pos.clamp_(-5.0, 5.0)

        # ori 组 alpha loss
        logp_ori_total = sum(logps_ori)
        alpha_loss_ori = -(log_alpha_ori * (logp_ori_total.mean().detach() + ori_target_entropy)).mean()
        alpha_optimizer_ori.zero_grad()
        alpha_loss_ori.backward()
        alpha_optimizer_ori.step()
        with torch.no_grad():
            log_alpha_ori.clamp_(-5.0, 5.0)

        writer.add_scalar("Alpha/pos", log_alpha_pos.exp().item(), step)
        writer.add_scalar("Alpha/ori", log_alpha_ori.exp().item(), step)

        policy_stats = _policy_distribution_stats(obs_t_list)
        writer.add_scalar("Policy/log_std_pos_mean", policy_stats['log_std_pos_mean'], step)
        writer.add_scalar("Policy/log_std_ori_mean", policy_stats['log_std_ori_mean'], step)
        writer.add_scalar("Policy/std_pos_mean", policy_stats['std_pos_mean'], step)
        writer.add_scalar("Policy/std_ori_mean", policy_stats['std_ori_mean'], step)

        # 目标网络软更新
        with torch.no_grad():
            for p, p_targ in zip(ac.parameters(), ac_target.parameters()):
                p_targ.data.mul_(polyak)
                p_targ.data.add_((1 - polyak) * p.data)

    def get_assignment(obs, batch_obs=None):
        """根据assignment_method获取当前步的分配矩阵 (4, 4)"""
        if assignment_method == "greedy":
            tips = extract_tip_positions(obs, task_mode)
            goals = extract_goals(obs, task_mode)
            return greedy_assignment(tips, goals)
        elif assignment_method == "random":
            return random_assignment(num_arms)
        elif assignment_method == "learned" and score_calculator is not None:
            # learned: 用分数网络计算 → Sinkhorn软分配 → 硬分配（推理用）
            tips = extract_tip_positions(obs, task_mode)
            goals = extract_goals(obs, task_mode)
            tips_t = torch.as_tensor(tips, dtype=torch.float32).unsqueeze(0).to(device)  # (1, 4, 3)
            goals_t = torch.as_tensor(goals, dtype=torch.float32).unsqueeze(0).to(device)  # (1, 4, 3)
            with torch.no_grad():
                scores = score_calculator(tips_t, goals_t)  # (1, 4, 4)
                hard_ass = diff_assignment.get_hard_assignment(scores)  # (1, 4, 4)
            return hard_ass.squeeze(0).cpu().numpy()
        else:
            return default_assignment

    def get_action(obs, deterministic=False, sim=None, rl_weight_override=None):
        """获取24D动作：8个agent各自输出3D，RL策略 + Prior混合（按agent归一化）

        Args:
            sim: 用于 prior 计算的 MjSim。默认 None 表示用训练 env.sim；
                 测试时必须传入 test_env.sim，否则 prior 会读到训练 env 的状态。
            rl_weight_override: 覆盖闭包内 rl_weight。用于 Phase 1 prior warm-start
                 强制 rl_weight=0.0 而不影响外部 rl_weight 状态。
        """
        if sim is None:
            sim = env.sim
        effective_rl_weight = rl_weight if rl_weight_override is None else rl_weight_override
        obs_list = split_obs(obs, task_mode)  # 8 × 28D

        # 如果有任务分配，根据分配重排目标
        assignment = get_assignment(obs)
        goals = extract_goals(obs, task_mode)
        assigned_goals = assignment @ goals  # (4, 3)

        # RL策略：8个独立Actor，Stage 1 只用 agent 0-3（侧臂），agent 4-7 输出零
        rl_actions = []
        for i in range(num_agents):  # 4 agents: pos0, ori0, pos1, ori1
            obs_i = obs_list[i].copy()
            # 如果有分配，替换目标部分 [goal_offset:goal_offset+3]
            if assignment_method != "none":
                arm_idx = i // 2
                obs_i[-3:] = assigned_goals[arm_idx]  # goal is last 3D
            obs_i_t = torch.as_tensor(obs_i, dtype=torch.float32).unsqueeze(0).to(device)
            a_i = ac.actors[i](obs_i_t, deterministic, False)[0].detach().cpu().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)  # 12D = 4 × 3D

        if use_prior:
            # 获取grasp_state（仅capture_repair模式有效）
            grasp_state = None
            if task_mode == "capture_repair" and len(obs) >= 119:
                grasp_state = [bool(obs[117]), bool(obs[118])]

            # Fix 1: 4-agent prior format [pos0, ori0, pos1, ori1] = 12D
            prior_action = prior.compute_prior_4agent(
                sim, assigned_goals, grasp_state=grasp_state
            )  # 12D = 4 × 3D

            # 按臂归一化prior（保持6D IK解的比例）
            prior_normalized = np.zeros(total_act_dim)  # 12D for 4-agent
            for arm in range(2):  # only side arms (arm0, arm1)
                pos_prior = prior_action[arm * 6:arm * 6 + 3]   # 3D
                ori_prior = prior_action[arm * 6 + 3:arm * 6 + 6]  # 3D
                combined = np.concatenate([pos_prior, ori_prior])  # 6D
                combined_norm = np.linalg.norm(combined) + 1e-6
                pos_limit = POS_ACT_LIMIT
                ori_limit = ORI_ACT_LIMIT
                combined_threshold = np.sqrt(pos_limit**2 + ori_limit**2)  # ≈3.65
                if combined_norm > combined_threshold:
                    scale = (combined_threshold / combined_norm) * prior_scale_factor
                else:
                    scale = prior_scale_factor
                prior_normalized[arm * 6:arm * 6 + 3] = pos_prior * scale
                prior_normalized[arm * 6 + 3:arm * 6 + 6] = ori_prior * scale

            if residual_action:
                action = prior_normalized + effective_rl_weight * rl_action
            else:
                action = effective_rl_weight * rl_action + (1 - effective_rl_weight) * prior_normalized
        else:
            action = rl_action
            prior_normalized = None

        return np.clip(action, env.action_space.low, env.action_space.high), prior_normalized

    def test_agent(step, epoch, deterministic=True, rl_weight_override=None):
        """
        Run test episodes. Returns dict with:
          avg_ret, success_rate, avg_e1, avg_e0, hold_rate (step% with e1 < 0.01)
        """
        successes = []
        total_rewards = []
        grasp_counts = []
        grasp_timings = []

        # 收集物理指标
        physical_metrics = []
        cond_metrics = []  # GJM condition numbers for arm0/arm1
        all_e1_per_step = []  # for hold_rate computation

        do_video = (video_every > 0 and epoch % video_every == 0)
        vid_renderer = VideoRenderer(log_dir) if do_video else None

        for ep_idx in range(num_test_episodes):
            obs_dict = test_env.reset()
            obs = obs_dict['observation']
            d = False
            ep_ret = 0
            ep_len = 0
            e1_steps = 0  # count steps where e1 < threshold
            e1_threshold = 0.01  # rad

            # 准备轨迹记录
            traj_rec = logger.traj_rec
            traj_rec.start_episode()

            # 视频录制（每 video_every 个 epoch 渲染一次）
            if do_video:
                vid_renderer.start_episode()

            grasp_found_at = None

            while not (d or (ep_len == max_ep_len)):
                a, _ = get_action(obs, deterministic=deterministic, sim=test_env.sim,
                                rl_weight_override=rl_weight_override)
                step_result = test_env.step(a)
                o, r, d, info = parse_step_result(step_result)
                obs = o['observation'] if isinstance(o, dict) else o

                # Track e1 per step for hold_rate
                try:
                    e1_this_step = test_env.unwrapped._compute_orientation_error(1)
                    if e1_this_step < e1_threshold:
                        e1_steps += 1
                    all_e1_per_step.append(e1_this_step)
                except:
                    pass
                r_val = r if isinstance(r, (int, float)) else float(r.get('dense', r.get('sparse', 0.0)))
                ep_ret += r_val
                ep_len += 1

                # 提取观测分量
                if task_mode == "capture_repair":
                    tip_pos = np.array([obs[74:77], obs[77:80], obs[80:83], obs[83:86]])
                    goal_pos = np.array([obs[98:101], obs[101:104], obs[104:107], obs[107:110]])
                    grasp_state = [bool(obs[117]), bool(obs[118])]
                else:
                    tip_pos = np.array([obs[61:64], obs[64:67], obs[67:70], obs[70:73]])
                    goal_pos = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
                    grasp_state = [False] * 4

                # 记录轨迹
                traj_rec.record_step(obs, a, r_val, tip_pos, goal_pos, grasp_state)

                # grasp timing
                if task_mode == "capture_repair" and grasp_found_at is None:
                    gs = test_env.grasp_state
                    for gi, g in enumerate(gs):
                        if g and gi < 2:
                            grasp_found_at = float(ep_len)
                            break

                # 视频录制
                if do_video:
                    rgb_or_tuple = test_env.render(mode='rgb_array', width=640, height=480)
                    if rgb_or_tuple is not None:
                        # SpaceRobotQuadArm.render() returns (rgb_array, depth) tuple
                        rgb = rgb_or_tuple[0] if isinstance(rgb_or_tuple, tuple) else rgb_or_tuple
                        vid_renderer.add_frame(rgb)

            success = info.get('is_success', False)
            successes.append(success)
            total_rewards.append(ep_ret)
            gc = sum(test_env.grasp_state) if hasattr(test_env, 'grasp_state') else 0
            grasp_counts.append(gc)
            grasp_timings.append(grasp_found_at if grasp_found_at else -1.0)

            rdict = info.get('reward_dict', {})
            d0_final = rdict.get('d0', 999)
            d1_final = rdict.get('d1', 999)
            d2_final = rdict.get('d2', 999)
            d3_final = rdict.get('d3', 999)
            signed_e0_final = rdict.get('signed_e0', 999)
            signed_e1_final = rdict.get('signed_e1', 999)
            success_pos_10cm = rdict.get('success_pos_10cm', 0.0)
            success_pos_5cm = rdict.get('success_pos_5cm', 0.0)
            success_ori_0_05 = rdict.get('success_ori_0.05', 0.0)
            success_docking_relaxed = rdict.get('success_docking_relaxed', 0.0)
            success_strict = rdict.get('success_strict', 0.0)
            entered_pos_10cm = rdict.get('entered_pos_10cm', 0.0)
            entered_docking_relaxed = rdict.get('entered_docking_relaxed', 0.0)
            hold_pos_10cm_steps = rdict.get('hold_pos_10cm_steps', 0.0)
            hold_docking_relaxed_steps = rdict.get('hold_docking_relaxed_steps', 0.0)
            max_hold_pos_10cm_steps = rdict.get('max_hold_pos_10cm_steps', 0.0)
            max_hold_docking_relaxed_steps = rdict.get('max_hold_docking_relaxed_steps', 0.0)
            success_hold_pos_10cm = rdict.get('success_hold_pos_10cm', 0.0)
            success_hold_docking_relaxed = rdict.get('success_hold_docking_relaxed', 0.0)

            # 基座扰动
            base_drift_final = info.get('base_drift', 999)
            base_attitude_error = rdict.get('base_attitude_error', 999.0)
            base_omega_norm = rdict.get('base_omega_norm', 999.0)
            base_drift_metric = rdict.get('base_drift_metric', base_drift_final)
            success_base_constraint = rdict.get('success_base_constraint', 0.0)
            success_base_constrained_reach = rdict.get('success_base_constrained_reach', 0.0)

            # 朝向误差（从环境获取）
            try:
                e0_final = test_env.unwrapped._compute_orientation_error(0)
                e1_final = test_env.unwrapped._compute_orientation_error(1)
                e2_final = test_env.unwrapped._compute_orientation_error(2) if hasattr(test_env.unwrapped, '_compute_orientation_error') else 999
                e3_final = test_env.unwrapped._compute_orientation_error(3) if hasattr(test_env.unwrapped, '_compute_orientation_error') else 999
            except:
                e0_final = e1_final = e2_final = e3_final = 999

            # GJM condition numbers (diagnostic for e1 asymmetry)
            try:
                unwrapped = test_env.unwrapped
                if hasattr(prior, 'compute_gjm'):
                    J_G0 = prior.compute_gjm(test_env.sim, "tip_frame")
                    J_G1 = prior.compute_gjm(test_env.sim, "tip_frame1")
                    cond0 = np.linalg.cond(J_G0)
                    cond1 = np.linalg.cond(J_G1)
                else:
                    cond0 = cond1 = 999.0
            except:
                cond0 = cond1 = 999.0
            cond_metrics.append({'cond0': cond0, 'cond1': cond1})

            # 收集物理指标
            physical_metrics.append({
                'd0': d0_final,
                'd1': d1_final,
                'd2': d2_final,
                'd3': d3_final,
                'e0': e0_final,
                'e1': e1_final,
                'e2': e2_final,
                'e3': e3_final,
                'base_drift': base_drift_final,
                'base_attitude_error': base_attitude_error,
                'base_omega_norm': base_omega_norm,
                'base_drift_metric': base_drift_metric,
                'success_base_constraint': success_base_constraint,
                'success_base_constrained_reach': success_base_constrained_reach,
                'signed_e0': signed_e0_final,
                'signed_e1': signed_e1_final,
                'success_pos_10cm': success_pos_10cm,
                'success_pos_5cm': success_pos_5cm,
                'success_ori_0.05': success_ori_0_05,
                'success_docking_relaxed': success_docking_relaxed,
                'success_strict': success_strict,
                'entered_pos_10cm': entered_pos_10cm,
                'entered_docking_relaxed': entered_docking_relaxed,
                'hold_pos_10cm_steps': hold_pos_10cm_steps,
                'hold_docking_relaxed_steps': hold_docking_relaxed_steps,
                'max_hold_pos_10cm_steps': max_hold_pos_10cm_steps,
                'max_hold_docking_relaxed_steps': max_hold_docking_relaxed_steps,
                'success_hold_pos_10cm': success_hold_pos_10cm,
                'success_hold_docking_relaxed': success_hold_docking_relaxed,
                'ep_len': ep_len,
            })

            # hold_rate: fraction of steps where e1 < threshold
            total_steps_in_ep = ep_len
            hold_rate_ep = e1_steps / total_steps_in_ep if total_steps_in_ep > 0 else 0.0

            # 保存轨迹
            traj_rec.save_episode(epoch, ep_idx)

            # 保存视频
            if do_video:
                vid_renderer.save_episode(epoch, ep_idx)

        det_tag = "det" if deterministic else "stoch"
        avg_ret = np.mean(total_rewards)
        success_rate = np.mean(successes)
        writer.add_scalar("Test/AvgReward", avg_ret, step)
        writer.add_scalar("Test/SuccessRate", success_rate, step)
        writer.add_scalar("RLWeight", rl_weight, step)

        # 记录物理指标到 TensorBoard
        if physical_metrics:
            avg_d0 = np.mean([m['d0'] for m in physical_metrics if m['d0'] < 999])
            avg_d1 = np.mean([m['d1'] for m in physical_metrics if m['d1'] < 999])
            avg_e0 = np.mean([m['e0'] for m in physical_metrics if m['e0'] < 999])
            avg_e1 = np.mean([m['e1'] for m in physical_metrics if m['e1'] < 999])
            avg_base_drift = np.mean([m['base_drift'] for m in physical_metrics if m['base_drift'] < 999])
            avg_base_attitude_error = np.mean([m['base_attitude_error'] for m in physical_metrics if m['base_attitude_error'] < 999])
            avg_base_omega_norm = np.mean([m['base_omega_norm'] for m in physical_metrics if m['base_omega_norm'] < 999])
            avg_base_drift_metric = np.mean([m['base_drift_metric'] for m in physical_metrics if m['base_drift_metric'] < 999])
            base_constraint_rate = np.mean([m['success_base_constraint'] for m in physical_metrics])
            base_constrained_reach_rate = np.mean([m['success_base_constrained_reach'] for m in physical_metrics])
            entered_pos_rate = np.mean([m['entered_pos_10cm'] for m in physical_metrics])
            entered_docking_rate = np.mean([m['entered_docking_relaxed'] for m in physical_metrics])
            hold_pos_rate = np.mean([m['success_hold_pos_10cm'] for m in physical_metrics])
            hold_docking_rate = np.mean([m['success_hold_docking_relaxed'] for m in physical_metrics])
            avg_max_hold_pos = np.mean([m['max_hold_pos_10cm_steps'] for m in physical_metrics])
            avg_max_hold_docking = np.mean([m['max_hold_docking_relaxed_steps'] for m in physical_metrics])

            writer.add_scalar("PhysicalMetrics/d0_avg", avg_d0, step)
            writer.add_scalar("PhysicalMetrics/d1_avg", avg_d1, step)
            writer.add_scalar("PhysicalMetrics/e0_avg", avg_e0, step)
            writer.add_scalar("PhysicalMetrics/e1_avg", avg_e1, step)
            writer.add_scalar("PhysicalMetrics/base_drift_avg", avg_base_drift, step)
            writer.add_scalar(f"BaseConstrained/base_attitude_error_{det_tag}", avg_base_attitude_error, step)
            writer.add_scalar(f"BaseConstrained/base_omega_norm_{det_tag}", avg_base_omega_norm, step)
            writer.add_scalar(f"BaseConstrained/base_drift_metric_{det_tag}", avg_base_drift_metric, step)
            writer.add_scalar(f"BaseConstrained/base_constraint_rate_{det_tag}", base_constraint_rate, step)
            writer.add_scalar(f"BaseConstrained/base_reach_rate_{det_tag}", base_constrained_reach_rate, step)
            writer.add_scalar(f"DockingEvent/entered_pos_rate_{det_tag}", entered_pos_rate, step)
            writer.add_scalar(f"DockingEvent/entered_docking_rate_{det_tag}", entered_docking_rate, step)
            writer.add_scalar(f"DockingEvent/hold_pos_rate_{det_tag}", hold_pos_rate, step)
            writer.add_scalar(f"DockingEvent/hold_docking_rate_{det_tag}", hold_docking_rate, step)
            writer.add_scalar(f"DockingEvent/max_hold_pos_steps_{det_tag}", avg_max_hold_pos, step)
            writer.add_scalar(f"DockingEvent/max_hold_docking_steps_{det_tag}", avg_max_hold_docking, step)

            # GJM condition numbers (diagnostic for e1 asymmetry)
            valid_cond = [c for c in cond_metrics if c['cond0'] < 999]
            if valid_cond:
                avg_cond0 = np.mean([c['cond0'] for c in valid_cond])
                avg_cond1 = np.mean([c['cond1'] for c in valid_cond])
                writer.add_scalar("GJM/cond_arm0", avg_cond0, step)
                writer.add_scalar("GJM/cond_arm1", avg_cond1, step)
                writer.add_scalar("GJM/cond_ratio", avg_cond1 / avg_cond0 if avg_cond0 > 1e-9 else 0.0, step)

        # hold_rate: fraction of all test steps where e1 < threshold
        hold_rate = np.mean([1.0 if e1 < e1_threshold else 0.0 for e1 in all_e1_per_step]) if all_e1_per_step else 0.0
        writer.add_scalar(f"Test/hold_rate_{det_tag}", hold_rate, step)
        writer.add_scalar(f"Test/e1_per_step_mean_{det_tag}", np.mean(all_e1_per_step) if all_e1_per_step else 999, step)

        # CSV日志（包含物理指标）
        for i, (success, reward, gc, gt, pm) in enumerate(zip(successes, total_rewards, grasp_counts, grasp_timings, physical_metrics)):
            eval_label = "det" if deterministic else "stoch"
            logger.ep_csv.log({
                'epoch': epoch,
                'episode': f'{eval_label}_test_{i}',
                'reward': reward,
                'success': success,
                'grasp_count': gc,
                'ep_len': pm['ep_len'],
                'grasp_timing': gt,
                'd0': pm['d0'],
                'd1': pm['d1'],
                'd2': pm['d2'],
                'd3': pm['d3'],
                'e0': pm['e0'],
                'e1': pm['e1'],
                'e2': pm['e2'],
                'e3': pm['e3'],
                'base_drift': pm['base_drift'],
                'base_attitude_error': pm['base_attitude_error'],
                'base_omega_norm': pm['base_omega_norm'],
                'base_drift_metric': pm['base_drift_metric'],
                'success_base_constraint': pm['success_base_constraint'],
                'success_base_constrained_reach': pm['success_base_constrained_reach'],
                'signed_e0': pm['signed_e0'],
                'signed_e1': pm['signed_e1'],
                'success_pos_10cm': pm['success_pos_10cm'],
                'success_pos_5cm': pm['success_pos_5cm'],
                'success_ori_0.05': pm['success_ori_0.05'],
                'success_docking_relaxed': pm['success_docking_relaxed'],
                'success_strict': pm['success_strict'],
                'entered_pos_10cm': pm['entered_pos_10cm'],
                'entered_docking_relaxed': pm['entered_docking_relaxed'],
                'hold_pos_10cm_steps': pm['hold_pos_10cm_steps'],
                'hold_docking_relaxed_steps': pm['hold_docking_relaxed_steps'],
                'max_hold_pos_10cm_steps': pm['max_hold_pos_10cm_steps'],
                'max_hold_docking_relaxed_steps': pm['max_hold_docking_relaxed_steps'],
                'success_hold_pos_10cm': pm['success_hold_pos_10cm'],
                'success_hold_docking_relaxed': pm['success_hold_docking_relaxed'],
                'cond0': cond_metrics[i]['cond0'] if i < len(cond_metrics) else 999,
                'cond1': cond_metrics[i]['cond1'] if i < len(cond_metrics) else 999,
            })

        return {
            'avg_ret': avg_ret,
            'success_rate': success_rate,
            'avg_e1': avg_e1 if physical_metrics else 999,
            'avg_e0': avg_e0 if physical_metrics else 999,
            'hold_rate': hold_rate,
            'entered_pos_rate': entered_pos_rate if physical_metrics else 0.0,
            'hold_pos_rate': hold_pos_rate if physical_metrics else 0.0,
            'hold_docking_rate': hold_docking_rate if physical_metrics else 0.0,
            'avg_max_hold_pos': avg_max_hold_pos if physical_metrics else 0.0,
            'avg_max_hold_docking': avg_max_hold_docking if physical_metrics else 0.0,
            'avg_d1': avg_d1 if physical_metrics else 999,
            'avg_base_drift': avg_base_drift if physical_metrics else 999,
            'avg_base_attitude_error': avg_base_attitude_error if physical_metrics else 999,
            'avg_base_omega_norm': avg_base_omega_norm if physical_metrics else 999,
            'avg_base_drift_metric': avg_base_drift_metric if physical_metrics else 999,
            'base_constraint_rate': base_constraint_rate if physical_metrics else 0.0,
            'base_constrained_reach_rate': base_constrained_reach_rate if physical_metrics else 0.0,
        }

    # ---- eval-only 模式: 加载 checkpoint，直接跑测试，不训练 ----
    if eval_only:
        print(f"[MARL-SAC-Quad] EVAL-ONLY mode: loading from {resume_from}")
        # eval-only 下不用并行 collector，直接用串行 test_env
        # Apply perturbation if requested (for robustness eval)
        if eval_perturbation:
            # Modify test_env.reset() to add perturbation
            _orig_reset = test_env.reset
            def _perturbed_reset():
                obs_dict = _orig_reset()
                if eval_perturbation.startswith('joint_noise_'):
                    std = float(eval_perturbation.split('_')[-1].replace('deg',''))
                    np.random.seed(42)
                    noise = np.deg2rad(std)
                    sim = test_env.unwrapped.sim if hasattr(test_env, 'unwrapped') else test_env.sim
                    for start in [7, 13, 19, 25]:
                        for j in range(6):
                            sim.data.qpos[start + j] += np.random.normal(0, noise)
                    sim.forward()
                elif eval_perturbation.startswith('target_offset_'):
                    off = float(eval_perturbation.split('_')[-1])
                    np.random.seed(42)
                    for attr in ['goal', 'goal1']:
                        delta = np.random.uniform(-off, off, 3)
                        unw = test_env.unwrapped if hasattr(test_env, 'unwrapped') else test_env
                        setattr(unw, attr, getattr(unw, attr) + delta)
                elif eval_perturbation.startswith('base_omega_'):
                    omega = float(eval_perturbation.split('_')[-1])
                    np.random.seed(42)
                    sim = test_env.unwrapped.sim if hasattr(test_env, 'unwrapped') else test_env.sim
                    sim.data.qvel[3:6] = np.random.uniform(-omega, omega, 3)
                    sim.forward()
                return obs_dict
            test_env.reset = _perturbed_reset
            print(f"[MARL-SAC-Quad] Applied perturbation: {eval_perturbation}")
        result_det = test_agent(0, epoch=start_epoch, deterministic=True)
        result_stoch = test_agent(0, epoch=start_epoch, deterministic=False)
        print(f"\n[EVAL-ONLY] det: ret={result_det['avg_ret']:.2f} sr={result_det['success_rate']:.1%} "
              f"e0={result_det['avg_e0']:.3f} e1={result_det['avg_e1']:.3f} "
              f"hold={result_det['hold_rate']:.1%} entered_pos={result_det['entered_pos_rate']:.1%} "
              f"hold_pos={result_det['hold_pos_rate']:.1%} hold_docking={result_det['hold_docking_rate']:.1%} "
              f"base_reach={result_det['base_constrained_reach_rate']:.1%} "
              f"base_att={result_det['avg_base_attitude_error']:.3f} "
              f"base_omega={result_det['avg_base_omega_norm']:.3f} "
              f"base_drift={result_det['avg_base_drift_metric']:.3f}")
        print(f"[EVAL-ONLY] stoch: sr={result_stoch['success_rate']:.1%} "
              f"e0={result_stoch['avg_e0']:.3f} e1={result_stoch['avg_e1']:.3f} "
              f"hold={result_stoch['hold_rate']:.1%} entered_pos={result_stoch['entered_pos_rate']:.1%} "
              f"hold_docking={result_stoch['hold_docking_rate']:.1%} "
              f"base_reach={result_stoch['base_constrained_reach_rate']:.1%} "
              f"base_att={result_stoch['avg_base_attitude_error']:.3f} "
              f"base_omega={result_stoch['avg_base_omega_norm']:.3f} "
              f"base_drift={result_stoch['avg_base_drift_metric']:.3f} "
              f"gap_e1={result_det['avg_e1']-result_stoch['avg_e1']:.3f}")
        writer.close()
        logger.ep_csv.close()
        env.close()
        return

    # ---- 主训练循环 ----
    total_steps = steps_per_epoch * epochs
    start_time = time.time()

    # 并行环境 or 串行环境
    parallel_collector = None
    if n_envs > 1:
        from parallel_env import ParallelEnvCollector
        parallel_collector = ParallelEnvCollector(env_fn, n_workers=n_envs)
        parallel_collector.start(ac.state_dict())
        print(f"[MARL-SAC-Quad] Parallel mode: {n_envs} workers with policy copies")

    obs_dict = env.reset()
    obs = obs_dict['observation']
    ep_ret, ep_len = 0, 0
    n_episodes = 0
    score_history = []
    t_global = [0]  # mutable for closure (used in serial mode tracking)

    print(f"[MARL-SAC-Quad] Training: {epochs} epochs, {steps_per_epoch} steps/epoch, total {total_steps} steps")
    print(f"[MARL-SAC-Quad] Task mode: {task_mode}, obs_dim: {raw_obs_dim}, max_ep_len: {max_ep_len}")
    print(f"[MARL-SAC-Quad] Prior: {'ON' if use_prior else 'OFF'} (rl_w={rl_weight:.3f} → {rl_weight_max})")
    if use_prior and prior_warmstart_epochs > 0:
        print(f"[MARL-SAC-Quad] Prior warm-start: Phase 1 = first {prior_warmstart_epochs} epoch(s) "
              f"(RL_WEIGHT=0.0, RL updates frozen); Phase 2 starts at epoch {prior_warmstart_epochs}")
    print(f"[MARL-SAC-Quad] LR: pi={pi_lr}, q={q_lr}, batch={batch_size}, gamma={gamma}, polyak={polyak}")
    print(f"[MARL-SAC-Quad] Parallel envs: {n_envs}")
    if start_epoch > 0:
        print(f"[MARL-SAC-Quad] Resuming from epoch {start_epoch}")

    start_step = start_epoch * steps_per_epoch
    ep_reward_components = {}  # per-component reward accumulator
    ep_event_metrics = {
        'entered_pos_10cm': 0,
        'entered_docking_relaxed': 0,
        'success_hold_pos_10cm': 0,
        'success_hold_docking_relaxed': 0,
        'max_hold_pos_10cm_steps': 0,
        'max_hold_docking_relaxed_steps': 0,
    }

    prior_warmstart_announced = False
    for t in range(start_step, total_steps):
        t_global[0] = t
        # 更新 env 的 epoch 信息（用于 base disturbance warm-up）
        current_epoch = t // steps_per_epoch
        env._current_epoch = current_epoch
        # Prior warm-start Phase 判定：Phase 1 强制 RL_WEIGHT=0.0 且冻结 RL update
        in_prior_warmstart = use_prior and (current_epoch < prior_warmstart_epochs)
        if (not in_prior_warmstart) and use_prior and (prior_warmstart_epochs > 0) and (not prior_warmstart_announced):
            print(f"[MARL-SAC-Quad] → Switching to Phase 2 (Residual RL) at epoch {current_epoch}, t={t}")
            prior_warmstart_announced = True

        if parallel_collector is not None:
            # ---- 并行模式: 从 worker 收集数据 ----
            if t == start_step:
                transitions, ep_infos = parallel_collector.collect(max_transitions=steps_per_epoch)
            elif t % steps_per_epoch == 0:
                transitions, ep_infos = parallel_collector.collect(max_transitions=steps_per_epoch)
            else:
                transitions, ep_infos = [], []

            for obs_a, act_a, rew_a, next_obs_a, done_a in transitions:
                replay_buffer.store(obs_a, act_a, rew_a, next_obs_a, done_a)

            for ep_ret_val, ep_len_val in ep_infos:
                score_history.append(ep_ret_val)
                n_episodes += 1
                if n_episodes % 10 == 0:
                    avg_score = np.mean(score_history[-100:])
                    print(f"  Episode {n_episodes}: ret={ep_ret_val:.1f}, avg={avg_score:.1f}, "
                          f"rl_w={rl_weight:.3f}({'ON' if use_prior else 'OFF'}), alpha_pos={log_alpha_pos.exp().item():.4f}, alpha_ori={log_alpha_ori.exp().item():.4f}")
                writer.add_scalar("Train/EpRet", ep_ret_val, n_episodes)

        else:
            # ---- 串行模式: 原始逻辑 ----
            # Phase 1 prior warm-start：强制 rl_weight_override=0.0
            rl_weight_override = 0.0 if in_prior_warmstart else None
            if t > start_steps:
                action, prior_a = get_action(obs, rl_weight_override=rl_weight_override)
            elif use_prior:
                action, prior_a = get_action(obs, rl_weight_override=rl_weight_override)
            else:
                action = env.action_space.sample()
                prior_a = None
            dynamics_feature_current = compute_stage1_dynamics_features(env.sim, prior_a) if dynamics_feature_dim > 0 else None

            try:
                step_result = env.step(action)
                step_obs, reward, done, info = parse_step_result(step_result)
                if isinstance(step_obs, dict):
                    next_obs = step_obs['observation']
                else:
                    next_obs = step_obs
            except Exception as e:
                done = True
                reward = 0.0
                next_obs = obs
                obs_dict = {'observation': obs}
                info = {}
                if t % 500 == 0:
                    print(f"  [WARN] env.step failed at t={t}: {e}")
            # 累积 per-component reward 用于日志（从 info 中的 reward_dict）
            rdict = info.get('reward_dict', {})
            for key in ['r_dist', 'r_align', 'r_vel', 'r_smooth', 'r_energy', 'r_collision', 'r_base', 'r_stability', 'r_event']:
                if key in rdict:
                    ep_reward_components[key] = ep_reward_components.get(key, 0.0) + rdict[key]
            for key in ['entered_pos_10cm', 'entered_docking_relaxed', 'success_hold_pos_10cm', 'success_hold_docking_relaxed']:
                ep_event_metrics[key] = max(ep_event_metrics[key], int(bool(rdict.get(key, 0))))
            for key in ['max_hold_pos_10cm_steps', 'max_hold_docking_relaxed_steps']:
                ep_event_metrics[key] = max(ep_event_metrics[key], int(rdict.get(key, 0)))
            if isinstance(reward, dict):
                reward = reward.get('dense', reward.get('sparse', 0.0))
            if not np.isfinite(reward):
                reward = 0.0
                done = True
            reward = np.clip(reward, -50.0, 50.0)
            ep_ret += reward
            ep_len += 1
            done = True if ep_len == max_ep_len else done

            rdict = info.get('reward_dict', {})
            d_worst = max(rdict.get('d0', 999), rdict.get('d1', 999))
            if dynamics_feature_dim > 0:
                _, prior_a2 = get_action(next_obs, rl_weight_override=rl_weight_override)
                dynamics_feature_next = compute_stage1_dynamics_features(env.sim, prior_a2)
            else:
                dynamics_feature_next = None
            replay_buffer.store(
                obs,
                action,
                reward,
                next_obs,
                done,
                basin_distance=d_worst,
                prior_action=(prior_a if prior_a is not None else np.zeros(total_act_dim, dtype=np.float32)),
                dynamics_feature=dynamics_feature_current,
                dynamics_feature2=dynamics_feature_next,
            )
            obs = next_obs

            if done or (ep_len == max_ep_len):
                score_history.append(ep_ret)
                avg_score = np.mean(score_history[-100:])
                domain_params = {}
                if hasattr(env, 'get_domain_params'):
                    domain_params = env.get_domain_params()
                logger.domain_params.log(domain_params)
                writer.add_scalar("Train/EpRet", ep_ret, n_episodes)
                writer.add_scalar("Train/AvgRet", avg_score, n_episodes)
                # Per-component reward logging
                for key, val in ep_reward_components.items():
                    if ep_len > 0:
                        writer.add_scalar(f"Reward/{key}", val / ep_len, n_episodes)
                # Base drift metric
                if 'base_drift' in info:
                    writer.add_scalar("Metric/BaseDrift", info['base_drift'], n_episodes)
                writer.add_scalar("TrainDockingEvent/entered_pos_10cm", ep_event_metrics['entered_pos_10cm'], n_episodes)
                writer.add_scalar("TrainDockingEvent/entered_docking_relaxed", ep_event_metrics['entered_docking_relaxed'], n_episodes)
                writer.add_scalar("TrainDockingEvent/success_hold_pos_10cm", ep_event_metrics['success_hold_pos_10cm'], n_episodes)
                writer.add_scalar("TrainDockingEvent/success_hold_docking_relaxed", ep_event_metrics['success_hold_docking_relaxed'], n_episodes)
                writer.add_scalar("TrainDockingEvent/max_hold_pos_10cm_steps", ep_event_metrics['max_hold_pos_10cm_steps'], n_episodes)
                writer.add_scalar("TrainDockingEvent/max_hold_docking_relaxed_steps", ep_event_metrics['max_hold_docking_relaxed_steps'], n_episodes)
                n_episodes += 1
                if n_episodes % 10 == 0:
                    print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
                          f"rl_w={rl_weight:.3f}({'ON' if use_prior else 'OFF'}), "
                          f"train_entered_pos={ep_event_metrics['entered_pos_10cm']}, "
                          f"train_hold_docking={ep_event_metrics['success_hold_docking_relaxed']}, "
                          f"alpha_pos={log_alpha_pos.exp().item():.4f}, alpha_ori={log_alpha_ori.exp().item():.4f}")
                obs_dict = env.reset()
                obs = obs_dict['observation']
                ep_ret, ep_len = 0, 0
                ep_reward_components = {}
                ep_event_metrics = {
                    'entered_pos_10cm': 0,
                    'entered_docking_relaxed': 0,
                    'success_hold_pos_10cm': 0,
                    'success_hold_docking_relaxed': 0,
                    'max_hold_pos_10cm_steps': 0,
                    'max_hold_docking_relaxed_steps': 0,
                }

        # 训练更新
        if in_prior_warmstart and bc_warmstart and replay_buffer.size >= batch_size:
            # Phase 1 BC warm-start: supervised pre-training of actor to mimic prior
            for _ in range(bc_updates_per_step):
                batch = replay_buffer.sample_batch(batch_size)
                prior_act = batch.get('prior_action')
                if prior_act is not None:
                    if isinstance(prior_act, np.ndarray):
                        prior_act = torch.as_tensor(prior_act, dtype=torch.float32)
                    prior_act = prior_act.to(device)
                    obs_bc = batch['obs']
                    obs_bc_list = _batch_split_obs(obs_bc)
                    bc_loss = torch.zeros((), device=device)
                    n_active = 0
                    for j in range(num_agents):
                        if j >= 4:
                            continue
                        _, _, mu_j = ac.actors[j](
                            obs_bc_list[j], deterministic=True,
                            with_logprob=False, return_mu=True)
                        prior_j = prior_act[:, j*3:(j+1)*3]
                        bc_loss += ((mu_j - prior_j) ** 2).sum(dim=-1).mean()
                        n_active += 1
                    if n_active > 0:
                        bc_loss = bc_loss / n_active
                        bc_optimizer.zero_grad()
                        bc_loss.backward()
                        torch.nn.utils.clip_grad_norm_(ac.actors.parameters(), 10.0)
                        bc_optimizer.step()
                        if t % 200 == 0:
                            writer.add_scalar("BC/Loss", bc_loss.item(), t)
        elif not in_prior_warmstart and t >= update_after and t % update_every == 0:
            for _ in range(update_every):
                batch = replay_buffer.sample_batch(batch_size)
                update(batch, t)

        # RL权重增长（prior引导逐步减弱，RL逐步接管）；Phase 1 期间不增长
        if use_prior and not in_prior_warmstart:
            if rl_weight_additive:
                rl_weight = min(rl_weight + rl_weight_growth, rl_weight_max)
            else:
                rl_weight = min(rl_weight * rl_weight_growth, rl_weight_max)

        # Epoch结束
        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch
            elapsed = time.time() - start_time
            phase_label = "prior_warmstart" if in_prior_warmstart else "residual_rl"
            effective_epoch_rl_weight = 0.0 if in_prior_warmstart else rl_weight
            writer.add_scalar("Schedule/rl_weight", effective_epoch_rl_weight, t)
            writer.add_scalar("Schedule/phase", 0 if in_prior_warmstart else 1, t)
            if epoch % test_freq == 0:
                # Phase 1 prior warm-start 期间评估也必须用 rl_weight=0.0，
                # 否则评估时混入 10% RL 噪声会让结果看起来像 prior 完全没用
                eval_rl_weight_override = 0.0 if in_prior_warmstart else None
                # Run deterministic eval
                result_det = test_agent(t, epoch, deterministic=True,
                                        rl_weight_override=eval_rl_weight_override)
                # Run stochastic eval
                result_stoch = test_agent(t, epoch, deterministic=False,
                                          rl_weight_override=eval_rl_weight_override)
                # Log key comparison metrics
                det_tag = "det" if True else "stoch"
                writer.add_scalar("Test/e1_det", result_det['avg_e1'], t)
                writer.add_scalar("Test/e1_stoch", result_stoch['avg_e1'], t)
                writer.add_scalar("Test/det_gap", result_det['avg_e1'] - result_stoch['avg_e1'], t)
                writer.add_scalar("Test/sr_det", result_det['success_rate'], t)
                writer.add_scalar("Test/sr_stoch", result_stoch['success_rate'], t)
                print(f"\n[Epoch {epoch}/{epochs}] "
                      f"test_ret_det={result_det['avg_ret']:.2f} sr_det={result_det['success_rate']:.1%} "
                      f"e1_det={result_det['avg_e1']:.3f} hold={result_det['hold_rate']:.1%} "
                      f"entered_pos={result_det['entered_pos_rate']:.1%} "
                      f"hold_pos={result_det['hold_pos_rate']:.1%} "
                      f"hold_docking={result_det['hold_docking_rate']:.1%} "
                      f"base_reach={result_det['base_constrained_reach_rate']:.1%} "
                      f"base_att={result_det['avg_base_attitude_error']:.3f} "
                      f"base_omega={result_det['avg_base_omega_norm']:.3f} "
                      f"base_drift={result_det['avg_base_drift_metric']:.3f} | "
                      f"sr_stoch={result_stoch['success_rate']:.1%} e1_stoch={result_stoch['avg_e1']:.3f} "
                      f"hold={result_stoch['hold_rate']:.1%} entered_pos={result_stoch['entered_pos_rate']:.1%} "
                      f"hold_docking={result_stoch['hold_docking_rate']:.1%} | "
                      f"gap={result_det['avg_e1']-result_stoch['avg_e1']:.3f}, "
                      f"phase={phase_label}, rl_w={effective_epoch_rl_weight:.4f} "
                      f"(raw={rl_weight:.4f}), time={elapsed:.0f}s")
            else:
                print(f"\n[Epoch {epoch}/{epochs}] (skip eval) "
                      f"phase={phase_label}, rl_w={effective_epoch_rl_weight:.4f} "
                      f"(raw={rl_weight:.4f}, {'ON' if use_prior else 'OFF'}), time={elapsed:.0f}s")

            if epoch % save_freq == 0:
                save_path = os.path.join(log_dir, f"model_epoch{epoch}.pt")
                torch.save({
                    'epoch': epoch,
                    'ac_state_dict': ac.state_dict(),
                    'ac_target_state_dict': ac_target.state_dict(),
                    'pi_optimizer': pi_optimizer.state_dict(),
                    'q_optimizer': q_optimizer.state_dict(),
                    'log_alpha_pos': log_alpha_pos.data,
                    'log_alpha_ori': log_alpha_ori.data,
                    'alpha_optimizer_pos': alpha_optimizer_pos.state_dict(),
                    'alpha_optimizer_ori': alpha_optimizer_ori.state_dict(),
                    'rl_weight': rl_weight,
                    'replay_buffer_size': replay_buffer.size,
                    'dynamics_feature_mode': dynamics_feature_mode,
                    'success_mode': success_mode,
                    'base_attitude_threshold': base_attitude_threshold,
                    'base_omega_threshold': base_omega_threshold,
                    'base_drift_threshold': base_drift_threshold,
                    'base_reward_scale': base_reward_scale,
                    'dynamics_feature_dim': dynamics_feature_dim,
                    'dynamics_feature_names': dynamics_feature_names,
                    'critic_extra_dim': dynamics_feature_dim,
                    'residual_act_scale': residual_act_scale,
                }, save_path)
                print(f"  Saved checkpoint: {save_path}")

            logger.traj_rec.save_all(epoch)
            logger.ep_csv.log({
                'epoch': epoch,
                'episode': 'epoch_summary',
                'phase': phase_label,
                'rl_weight': effective_epoch_rl_weight,
                'raw_rl_weight': rl_weight,
                'reward': '',
                'success': '',
                'grasp_count': '',
                'ep_len': '',
                'grasp_timing': '',
            })

            # 同步权重到并行 workers
            if parallel_collector is not None:
                parallel_collector.sync_weights(ac.state_dict())

    if parallel_collector is not None:
        parallel_collector.stop()

    # Final checkpoint: always save last epoch
    final_save_path = os.path.join(log_dir, f"model_epoch{epochs-1}.pt")
    torch.save({
        'epoch': epochs - 1,
        'ac_state_dict': ac.state_dict(),
        'ac_target_state_dict': ac_target.state_dict(),
        'pi_optimizer': pi_optimizer.state_dict(),
        'q_optimizer': q_optimizer.state_dict(),
        'log_alpha_pos': log_alpha_pos.data,
        'log_alpha_ori': log_alpha_ori.data,
        'alpha_optimizer_pos': alpha_optimizer_pos.state_dict(),
        'alpha_optimizer_ori': alpha_optimizer_ori.state_dict(),
        'rl_weight': rl_weight,
        'replay_buffer_size': replay_buffer.size,
        'dynamics_feature_mode': dynamics_feature_mode,
        'success_mode': success_mode,
        'base_attitude_threshold': base_attitude_threshold,
        'base_omega_threshold': base_omega_threshold,
        'base_drift_threshold': base_drift_threshold,
        'base_reward_scale': base_reward_scale,
        'dynamics_feature_dim': dynamics_feature_dim,
        'dynamics_feature_names': dynamics_feature_names,
        'critic_extra_dim': dynamics_feature_dim,
        'residual_act_scale': residual_act_scale,
    }, final_save_path)
    print(f"  Saved final checkpoint: {final_save_path}")

    print(f"\n[MARL-SAC-Quad] Training complete! Total time: {time.time() - start_time:.0f}s")
    writer.close()
    logger.ep_csv.close()
    env.close()
    test_env.close()


if __name__ == "__main__":
    import argparse
    import gym
    import SpaceRobotEnv

    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='SpaceRobotQuadArm-v0')
    parser.add_argument('--task-mode', type=str, default='reach',
                        choices=['reach', 'capture_repair'],
                        help='Task mode: reach (97D obs) or capture_repair (119D obs)')
    parser.add_argument('--n-envs', type=int, default=1,
                        help='Number of parallel environments (1=serial, >1=parallel)')
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=5000)
    parser.add_argument('--steps-per-epoch', type=int, default=4000)
    parser.add_argument('--replay-size', type=int, default=int(1e6),
                        help='Replay buffer capacity; lower this for short dynamics-aware smoke runs')
    parser.add_argument('--start-steps', type=int, default=5000,
                        help='Number of initial exploration/prior-guided steps before using the learned policy gate')
    parser.add_argument('--update-after', type=int, default=2000,
                        help='Start SAC updates after this many environment steps')
    parser.add_argument('--update-every', type=int, default=10,
                        help='Run SAC update batches every N environment steps')
    parser.add_argument('--hid', type=int, default=256)
    parser.add_argument('--l', type=int, default=2)
    parser.add_argument('--pi-lr', type=float, default=1e-3, help='Actor learning rate')
    parser.add_argument('--q-lr', type=float, default=5e-4, help='Critic learning rate')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-ep-len', type=int, default=200)
    parser.add_argument('--target-entropy', type=float, default=-2.0,
                        help='Target entropy for position agents (default -2.0)')
    parser.add_argument('--ori-target-entropy', type=float, default=-0.5,
                        help='Target entropy for orientation agents (default -0.5)')
    parser.add_argument('--prior', action='store_true', default=True)
    parser.add_argument('--no-prior', dest='prior', action='store_false')
    parser.add_argument('--rl-weight-init', type=float, default=0.3,
                        help='Initial RL weight (0.0 for pure prior baseline)')
    parser.add_argument('--rl-weight-max', type=float, default=0.95,
                        help='Maximum RL weight (0.0 to keep pure prior)')
    parser.add_argument('--rl-weight-growth', type=float, default=0.99999,
                        help='RL weight growth: multiplicative factor (<1 decay, >1 ramp-up); or additive per-step increment if --rl-weight-additive')
    parser.add_argument('--rl-weight-additive', action='store_true',
                        help='Use linear/additive RL weight schedule: rl_w += growth per step')
    parser.add_argument('--assignment', type=str, default='none',
                        choices=['none', 'greedy', 'random', 'learned'],
                        help='Task assignment method')
    parser.add_argument('--log-dir', type=str, default='runs/marl_sac_quad')
    parser.add_argument('--save-freq', type=int, default=50,
                        help='Save checkpoint every N epochs (default 50)')
    parser.add_argument('--test-freq', type=int, default=5,
                        help='Evaluate every N epochs (default 5)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint, e.g., runs/M1_baseline/model_epoch50.pt')
    parser.add_argument('--ori-weight-scale', type=float, default=1.0,
                        help='Multiply orientation penalty weight by this factor (diagnostic)')
    parser.add_argument('--event-reward-scale', type=float, default=1.0,
                        help='Scale event/hold reward bonuses; use 0.0 for event-reward ablation')
    parser.add_argument('--ori-reward-mode', type=str, default='log_quad', choices=['log_quad', 'quad'],
                        help='Orientation reward form: legacy log_quad or A1 pure quadratic diagnostic')
    parser.add_argument('--ori-quad-weight', type=float, default=0.05,
                        help='Quadratic orientation penalty weight used when --ori-reward-mode quad')
    parser.add_argument('--prior-scale-factor', type=float, default=1.0,
                        help='Additional scale applied to GJM prior actions before RL/prior mixing; 1.0 matches prior-only diagnosis')
    parser.add_argument('--prior-gain', type=float, default=1.0,
                        help='GJM prior gain (joint-velocity step size). Matches prior-only diagnosis default; 0.6 was the legacy hardcoded value')
    parser.add_argument('--prior-warmstart-epochs', type=int, default=0,
                        help='Phase 1 prior warm-start length in epochs. During Phase 1, RL_WEIGHT is forced to 0 and RL/critic/alpha updates are frozen, so replay buffer is filled with pure-prior transitions before residual RL learning begins. Default 0 disables the feature.')
    parser.add_argument('--bc-warmstart', action='store_true',
                        help='Enable BC warm-start: Phase 1 trains actor via supervised learning to mimic prior actions')
    parser.add_argument('--bc-lr', type=float, default=1e-3,
                        help='BC warm-start learning rate')
    parser.add_argument('--bc-updates-per-step', type=int, default=1,
                        help='BC updates per env step during Phase 1')
    parser.add_argument('--prior-reg-lambda', type=float, default=0.0,
                        help='Basin residual L2 regularization: penalize ||a_rl||^2 when in docking basin. 0=off. Try 1e-4, 3e-4, 1e-3.')
    parser.add_argument('--cql-alpha', type=float, default=0.0,
                        help='CQL conservative Q-learning weight. Pushes down Q for random actions, up for data actions. Try 0.1-5.0.')
    parser.add_argument('--residual-action', action='store_true',
                        help='Use residual parameterization: action = prior + w*delta (structurally prevents anti-prior)')
    parser.add_argument('--residual-act-scale', type=float, default=1.0,
                        help='Scale actor act_limit (<1 = architecturally bounded low-authority residual, e.g. 0.1)')
    parser.add_argument('--curriculum', action='store_true',
                        help='Enable 3-stage curriculum training (fixed_base → base_constrained → docking_hold)')
    parser.add_argument('--stage1-epochs', type=int, default=200,
                        help='Stage 1 (fixed_base_reach) epochs in curriculum mode')
    parser.add_argument('--stage2-epochs', type=int, default=500,
                        help='Stage 2 (base_constrained_reach) epochs in curriculum mode')
    parser.add_argument('--stage3-epochs', type=int, default=1000,
                        help='Stage 3 (docking_hold) epochs in curriculum mode')
    parser.add_argument('--eval-only', action='store_true',
                        help='Load checkpoint, run evaluation only, no training updates')
    parser.add_argument('--eval-perturbation', type=str, default='',
                        help='Perturbation for eval-only: joint_noise_5deg, target_offset_0.02, base_omega_0.03')
    parser.add_argument('--dynamics-feature-mode', type=str, default='none', choices=['none', 'critic'],
                        help='Ablation switch for Stage-1 GJM dynamics features. none=disabled; critic=append 10D features to centralized critic only')
    parser.add_argument("--success-mode", choices=["docking_hold", "base_constrained_reach", "fixed_base_reach"], default="docking_hold",
                        help='Switch info[is_success] between legacy docking and base-constrained reach')
    parser.add_argument("--base-attitude-threshold", type=float, default=0.20,
                        help='Maximum base attitude error in radians for base-constrained reach')
    parser.add_argument("--base-omega-threshold", type=float, default=0.03,
                        help='Maximum base angular velocity norm for base-constrained reach')
    parser.add_argument("--base-drift-threshold", type=float, default=0.50,
                        help='Maximum base position drift for base-constrained reach')
    parser.add_argument("--base-reward-scale", type=float, default=1.0,
                        help='Scale for the base-constrained reward component')
    parser.add_argument('--num-test-episodes', type=int, default=30,
                        help='Number of episodes per deterministic/stochastic evaluation')
    parser.add_argument('--video-every', type=int, default=0,
                        help='Render evaluation videos every N epochs (0=disabled)')
    args = parser.parse_args()
    prior_scale_factor = args.prior_scale_factor

    # 自动设置默认环境
    if args.env == 'SpaceRobotQuadArm-v0' and args.task_mode == 'capture_repair':
        args.env = 'SpaceRobotCaptureRepair-v0'
    elif args.env == 'SpaceRobotCaptureRepair-v0':
        args.task_mode = 'capture_repair'

    def make_env_compat(env_id, ori_weight_scale, event_reward_scale, ori_reward_mode, ori_quad_weight):
        env_kwargs = {
            "ori_weight_scale": ori_weight_scale,
            "event_reward_scale": event_reward_scale,
            "ori_reward_mode": ori_reward_mode,
            "ori_quad_weight": ori_quad_weight,
        }
        if env_id == "SpaceRobotQuadArm-v0":
            env_kwargs.update({
                "include_base_drift_in_obs": True,  # Fix 5
                "success_mode": args.success_mode,
                "base_attitude_threshold": args.base_attitude_threshold,
                "base_omega_threshold": args.base_omega_threshold,
                "base_drift_threshold": args.base_drift_threshold,
                "base_reward_scale": args.base_reward_scale,
            })
        try:
            env = gym.make(env_id, disable_env_checker=True, **env_kwargs)
        except TypeError as exc:
            if "disable_env_checker" not in str(exc):
                raise
            env = gym.make(env_id, **env_kwargs)
        return configure_base_constrained_env(
            env.unwrapped,
            success_mode=args.success_mode,
            base_attitude_threshold=args.base_attitude_threshold,
            base_omega_threshold=args.base_omega_threshold,
            base_drift_threshold=args.base_drift_threshold,
            base_reward_scale=args.base_reward_scale,
        )

    # Common kwargs shared across all stages
    common_kwargs = dict(
        env_fn=None,  # set per-stage
        hidden_sizes=[args.hid] * args.l,
        seed=args.seed,
        steps_per_epoch=args.steps_per_epoch,
        replay_size=args.replay_size,
        gamma=args.gamma,
        polyak=args.polyak,
        pi_lr=args.pi_lr,
        q_lr=args.q_lr,
        batch_size=args.batch_size,
        start_steps=args.start_steps,
        update_after=args.update_after,
        update_every=args.update_every,
        max_ep_len=args.max_ep_len,
        prior_scale_factor=args.prior_scale_factor,
        prior_gain=args.prior_gain,
        target_entropy=args.target_entropy,
        ori_target_entropy=args.ori_target_entropy,
        rl_weight_init=args.rl_weight_init,
        rl_weight_max=args.rl_weight_max,
        rl_weight_growth=args.rl_weight_growth,
        rl_weight_additive=args.rl_weight_additive,
        use_prior=args.prior,
        prior_warmstart_epochs=args.prior_warmstart_epochs,
        bc_warmstart=args.bc_warmstart,
        bc_lr=args.bc_lr,
        bc_updates_per_step=args.bc_updates_per_step,
        prior_reg_lambda=args.prior_reg_lambda,
        cql_alpha=args.cql_alpha,
        residual_action=args.residual_action,
        residual_act_scale=args.residual_act_scale,
        assignment_method=args.assignment,
        task_mode=args.task_mode,
        test_freq=args.test_freq,
        n_envs=args.n_envs,
        num_test_episodes=args.num_test_episodes,
        video_every=args.video_every,
        dynamics_feature_mode=args.dynamics_feature_mode,
        base_attitude_threshold=args.base_attitude_threshold,
        base_omega_threshold=args.base_omega_threshold,
        base_drift_threshold=args.base_drift_threshold,
        base_reward_scale=args.base_reward_scale,
    )

    if args.curriculum:
        # 3-stage curriculum: fixed_base → base_constrained → docking_hold
        # Inspired by Lagos Suarez (2025) + Li & Chen (IFAC 2025)
        import copy
        stages = [
            {
                "name": "stage1_fixed_base",
                "success_mode": "fixed_base_reach",
                "epochs": args.stage1_epochs,
                "save_freq": max(args.stage1_epochs // 4, 10),
            },
            {
                "name": "stage2_base_constrained",
                "success_mode": "base_constrained_reach",
                "epochs": args.stage2_epochs,
                "save_freq": max(args.stage2_epochs // 5, 10),
            },
            {
                "name": "stage3_docking_hold",
                "success_mode": "docking_hold",
                "epochs": args.stage3_epochs,
                "save_freq": args.save_freq,
            },
        ]
        print(f"[Curriculum] 3-stage curriculum: {[s['name'] for s in stages]}")
        print(f"[Curriculum] Epochs: {args.stage1_epochs} → {args.stage2_epochs} → {args.stage3_epochs}")

        prev_checkpoint = args.resume
        for idx, stage in enumerate(stages):
            stage_name = stage["name"]
            success_mode = stage["success_mode"]
            stage_epochs = stage["epochs"]
            stage_save_freq = stage["save_freq"]

            if stage_epochs <= 0:
                print(f"\n[Curriculum] Skipping {stage_name} (epochs={stage_epochs})")
                continue

            stage_log_dir = os.path.join(args.log_dir, stage_name)
            os.makedirs(stage_log_dir, exist_ok=True)

            print(f"\n{'='*60}")
            print(f"[Curriculum] Stage {idx+1}/3: {stage_name}")
            print(f"[Curriculum] success_mode={success_mode}, epochs={stage_epochs}")
            print(f"[Curriculum] log_dir={stage_log_dir}")
            if prev_checkpoint:
                print(f"[Curriculum] Loading from: {prev_checkpoint}")
            print(f"{'='*60}\n")

            def _make_stage_env(sm=success_mode):
                env_kwargs = {
                    "ori_weight_scale": args.ori_weight_scale,
                    "event_reward_scale": args.event_reward_scale,
                    "ori_reward_mode": args.ori_reward_mode,
                    "ori_quad_weight": args.ori_quad_weight,
                    "success_mode": sm,
                    "base_attitude_threshold": args.base_attitude_threshold,
                    "base_omega_threshold": args.base_omega_threshold,
                    "base_drift_threshold": args.base_drift_threshold,
                    "base_reward_scale": args.base_reward_scale,
                }
                try:
                    env = gym.make(args.env, disable_env_checker=True, **env_kwargs)
                except TypeError:
                    env = gym.make(args.env, **env_kwargs)
                return configure_base_constrained_env(
                    env.unwrapped,
                    success_mode=sm,
                    base_attitude_threshold=args.base_attitude_threshold,
                    base_omega_threshold=args.base_omega_threshold,
                    base_drift_threshold=args.base_drift_threshold,
                    base_reward_scale=args.base_reward_scale,
                )

            stage_kwargs = copy.deepcopy(common_kwargs)
            stage_kwargs.update({
                "env_fn": _make_stage_env,
                "epochs": stage_epochs,
                "save_freq": stage_save_freq,
                "success_mode": success_mode,
                "log_dir": stage_log_dir,
                "resume_from": prev_checkpoint,
            })

            marl_sac_quad(**stage_kwargs)

            # Save best checkpoint path for next stage
            prev_checkpoint = os.path.join(stage_log_dir, f"model_epoch{stage_epochs-1}.pt")
            if not os.path.exists(prev_checkpoint):
                # Try to find the latest saved checkpoint
                import glob as _glob
                ckpts = sorted(_glob.glob(os.path.join(stage_log_dir, "model_epoch*.pt")))
                prev_checkpoint = ckpts[-1] if ckpts else None
                if prev_checkpoint:
                    print(f"[Curriculum] Using latest checkpoint for transfer: {prev_checkpoint}")
            else:
                print(f"[Curriculum] Transfer checkpoint: {prev_checkpoint}")

        print(f"\n[Curriculum] All 3 stages complete!")
        print(f"[Curriculum] Final model: {prev_checkpoint}")
    else:
        marl_sac_quad(
            env_fn=lambda: make_env_compat(args.env, args.ori_weight_scale, args.event_reward_scale, args.ori_reward_mode, args.ori_quad_weight),
            hidden_sizes=[args.hid] * args.l,
            seed=args.seed,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            replay_size=args.replay_size,
        pi_lr=args.pi_lr,
        q_lr=args.q_lr,
        batch_size=args.batch_size,
        start_steps=args.start_steps,
        update_after=args.update_after,
        update_every=args.update_every,
        max_ep_len=args.max_ep_len,
        prior_scale_factor=prior_scale_factor,
        prior_gain=args.prior_gain,
        target_entropy=args.target_entropy,
        ori_target_entropy=args.ori_target_entropy,
        rl_weight_init=args.rl_weight_init,
        rl_weight_max=args.rl_weight_max,
        rl_weight_growth=args.rl_weight_growth,
        rl_weight_additive=args.rl_weight_additive,
        use_prior=args.prior,
        prior_warmstart_epochs=args.prior_warmstart_epochs,
        bc_warmstart=args.bc_warmstart,
        bc_lr=args.bc_lr,
        bc_updates_per_step=args.bc_updates_per_step,
        prior_reg_lambda=args.prior_reg_lambda,
        cql_alpha=args.cql_alpha,
        residual_action=args.residual_action,
        residual_act_scale=args.residual_act_scale,
        assignment_method=args.assignment,
        task_mode=args.task_mode,
        log_dir=args.log_dir,
        save_freq=args.save_freq,
        test_freq=args.test_freq,
        resume_from=args.resume,
        n_envs=args.n_envs,
        eval_only=args.eval_only,
        eval_perturbation=args.eval_perturbation,
        dynamics_feature_mode=args.dynamics_feature_mode,
        success_mode=args.success_mode,
        base_attitude_threshold=args.base_attitude_threshold,
        base_omega_threshold=args.base_omega_threshold,
        base_drift_threshold=args.base_drift_threshold,
        base_reward_scale=args.base_reward_scale,
        num_test_episodes=args.num_test_episodes,
        video_every=args.video_every,
    )
