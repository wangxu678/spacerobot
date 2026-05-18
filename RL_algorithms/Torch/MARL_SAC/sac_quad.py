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

from core_quad import DualAgentActorCriticQuad, POS_ACT_LIMIT, ORI_ACT_LIMIT, count_vars
from memory import ReplayBuffer
from utils.quad_arm_gjm_prior import QuadArmGJMPrior
from utils.task_assignment import ScoreCalculator, DifferentiableAssignment, greedy_assignment, random_assignment
from utils.training_logger import TrainingLogger, VideoRenderer


# ---- Observation splitting ----

# capture_repair 额外信息起始索引（119D obs 中）
_CAPTURE_REPAIR_EXTRA_START = 97  # qpos(38)+qvel(36)+tip(12)+vel(12)+goals(12)=110 + target_pos(3)+quat(4)+grasp(2)=119


def split_obs(obs, task_mode="reach"):
    """
    将全局观测拆分为8个臂的独立28D观测（双智能体架构）

    reach模式（97D）：
      [0:31]    qpos: base(7) + 4arm(24)
      [31:61]   qvel: base(6) + 4arm(24)
      [61:73]   tip_pos: 4×3
      [73:85]   tip_vel: 4×3
      [85:97]   goals: 4×3 (targetsat上的固定目标点)

    capture_repair模式（119D）：
      [0:38]    qpos: base(7) + 4arm(24) + targetsat(7)
      [38:74]   qvel: base(6) + 4arm(24) + targetsat(6)
      [74:86]   tip_pos: 4×3
      [86:98]   tip_vel: 4×3  (NOTE: starts at 74+12=86)
      [98:110]  goals: 4×3
      [110:113] target_pos: 3D
      [113:117] target_quat: 4D
      [117:119] grasp_state: 2D

    每臂局部观测（28D）：
      [0:7]   base_qpos
      [7:13]  arm_i_qpos
      [13:19] arm_i_qvel
      [19:22] tip_i_pos
      [22:25] tip_i_vel
      [25:28] goal_i

    返回：8个28D观测
      [arm0_obs, arm0_obs, arm1_obs, arm1_obs, arm2_obs, arm2_obs, arm3_obs, arm3_obs]
    每个臂的观测复制两次：position agent (索引 2*i) 和 orientation agent (索引 2*i+1) 共享相同观测
    """
    if task_mode == "capture_repair":
        base_qpos = obs[0:7]
        base_qvel = obs[38:44]
        arm_qpos_offsets = [(7, 13), (13, 19), (19, 25), (25, 31)]
        arm_qvel_offsets = [(44, 50), (50, 56), (56, 62), (62, 68)]
        tip_pos_offsets = [(74, 77), (77, 80), (80, 83), (83, 86)]
        tip_vel_offsets = [(86, 89), (89, 92), (92, 95), (95, 98)]
        goal_offsets = [(98, 101), (101, 104), (104, 107), (107, 110)]
    else:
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
            base_qpos,                                             # 7D
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],   # 6D
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],   # 6D
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],       # 3D
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],       # 3D
            obs[goal_offsets[i][0]:goal_offsets[i][1]],             # 3D
        ])  # 7+6+6+3+3+3 = 28D
        # 复制两次：position agent 和 orientation agent 共享同一臂的观测
        obs_list.append(arm_obs)
        obs_list.append(arm_obs)

    return obs_list  # 8 × 28D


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
    arm_obs_dim=28,
    raw_obs_dim=97,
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
    update_every=20,
    num_test_episodes=5,
    max_ep_len=200,
    rl_weight_init=0.3,
    rl_weight_max=0.95,
    rl_weight_growth=0.99999,
    use_prior=True,
    assignment_method="none",
    task_mode="reach",
    save_freq=10,
    log_dir="runs/marl_sac_quad",
    resume_from=None,
    n_envs=1,           # 并行环境数，1=串行（默认），>1=多进程并行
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

    # 自动检测obs维度
    if task_mode == "capture_repair":
        raw_obs_dim = 119
    else:
        raw_obs_dim = 97

    env = env_fn()
    test_env = env_fn()

    writer = SummaryWriter(log_dir)
    # 初始化训练数据记录器
    logger = TrainingLogger(log_dir=log_dir)
    print(f"[MARL-SAC-Quad] Training logger initialized: {log_dir}")
    num_agents = 8  # RL agents: position+orientation per arm
    num_arms = 4    # physical arms (used by assignment layer)
    act_dim_per_agent = 3
    global_obs_dim = arm_obs_dim * num_agents  # 28*8=224

    print(f"[MARL-SAC-Quad] Log dir: {log_dir}")
    print(f"[MARL-SAC-Quad] Task mode: {task_mode}, Assignment: {assignment_method}")

    # GPU 自动检测
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MARL-SAC-Quad] Device: {device}")

    # 创建双智能体网络（8 actors: position+orientation per arm）
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=arm_obs_dim,
        num_agents=num_agents,
        act_dim_per_agent=act_dim_per_agent,
        hidden_sizes=hidden_sizes,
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

    # 经验回放
    total_act_dim = act_dim_per_agent * num_agents  # 3*8=24
    replay_buffer = ReplayBuffer(obs_dim=raw_obs_dim, act_dim=total_act_dim, size=replay_size)

    # Prior策略
    prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)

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

    # SAC温度参数（自动调节）
    # 用每agent独立熵目标：-3 per 3D action（8个agent共-24）
    target_entropy = -2  # per agent (was -1, now -2 for better exploration balance)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    alpha_optimizer = Adam([log_alpha], lr=pi_lr)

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
            if 'log_alpha' in checkpoint:
                log_alpha.data = checkpoint['log_alpha']
            if 'alpha_optimizer' in checkpoint:
                alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
            print(f"[MARL-SAC-Quad] Resumed from epoch {start_epoch}, rl_weight={rl_weight:.4f}")
        else:
            print(f"[MARL-SAC-Quad] WARNING: Checkpoint {resume_from} not found, starting from scratch")
            start_epoch = 0

    # ---- 默认固定分配 ----
    default_assignment = np.eye(num_arms)

    # ---- 训练函数 ----

    def _batch_split_obs(obs_batch):
        """将(obs_batch_size, raw_obs_dim)拆分为8个(obs_batch_size, 28)"""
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

    def compute_loss_q(data):
        obs, action, reward, next_obs, done = (
            data['obs'].to(device), data['act'].to(device), data['rew'].to(device),
            data['obs2'].to(device), data['done'].to(device)
        )

        obs_t_list = _batch_split_obs(obs)
        next_obs_t_list = _batch_split_obs(next_obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)
        next_global_obs_t = torch.cat(next_obs_t_list, dim=1)

        alpha = log_alpha.exp().item()

        with torch.no_grad():
            next_actions = []
            next_logps = []
            for j in range(num_agents):
                if j >= 4:
                    next_actions.append(torch.zeros(next_obs_t_list[j].shape[0], 3, device=device))
                    continue
                a_j, logp_j = ac_target.actors[j](next_obs_t_list[j])
                next_actions.append(a_j)
                next_logps.append(logp_j)
            next_action = torch.cat(next_actions, dim=1)
            next_logp = sum(next_logps)

            q1_next, q2_next = ac_target.critic(next_global_obs_t, next_action)
            q_next = torch.min(q1_next, q2_next)
            # Clip Q-values to prevent explosion
            q_next = torch.clamp(q_next, -100.0, 100.0)
            backup = reward + gamma * (1 - done) * (q_next - alpha * next_logp)
            backup = torch.clamp(backup, -100.0, 100.0)

        q1_pred, q2_pred = ac.critic(global_obs_t, action)
        loss_q = ((q1_pred - backup) ** 2).mean() + ((q2_pred - backup) ** 2).mean()

        return loss_q, dict(Q1Vals=q1_pred.detach().cpu().numpy(), Q2Vals=q2_pred.detach().cpu().numpy())

    def compute_loss_pi(data):
        obs = data['obs']
        obs_t_list = _batch_split_obs(obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)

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

        alpha = log_alpha.exp().item()

        q1_pi, q2_pi = ac.critic(global_obs_t, action)
        q_pi = torch.min(q1_pi, q2_pi)

        loss_pi = (alpha * logp - q_pi).mean()
        return loss_pi, dict(LogPi=logp.detach().cpu().numpy())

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

        # Alpha自动调节
        obs_batch = data['obs']
        obs_t_list = _batch_split_obs(obs_batch)
        logps_for_alpha = []
        for j in range(num_agents):
            _, logp_j = ac.actors[j](obs_t_list[j])
            logps_for_alpha.append(logp_j)
        logp_alpha_total = sum(logps_for_alpha)

        alpha_loss = -(log_alpha * (logp_alpha_total.mean().detach() + target_entropy)).mean()
        alpha_optimizer.zero_grad()
        alpha_loss.backward()
        alpha_optimizer.step()
        # Clamp alpha to prevent runaway temperature
        with torch.no_grad():
            log_alpha.clamp_(-5.0, 5.0)  # alpha in [~0.007, ~148]
        writer.add_scalar("Alpha", log_alpha.exp().item(), step)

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

    def get_action(obs, deterministic=False):
        """获取24D动作：8个agent各自输出3D，RL策略 + Prior混合（按agent归一化）"""
        obs_list = split_obs(obs, task_mode)  # 8 × 28D

        # 如果有任务分配，根据分配重排目标
        assignment = get_assignment(obs)
        goals = extract_goals(obs, task_mode)
        assigned_goals = assignment @ goals  # (4, 3)

        # RL策略：8个独立Actor，Stage 1 只用 agent 0-3（侧臂），agent 4-7 输出零
        rl_actions = []
        for i in range(num_agents):
            if i >= 4:  # Stage 1: 顶臂 agent 不参与
                rl_actions.append(np.zeros(3))
                continue
            obs_i = obs_list[i].copy()
            # 如果有分配，替换目标部分[25:28]
            if assignment_method != "none":
                arm_idx = i // 2
                obs_i[25:28] = assigned_goals[arm_idx]
            obs_i_t = torch.as_tensor(obs_i, dtype=torch.float32).unsqueeze(0).to(device)
            a_i = ac.actors[i](obs_i_t, deterministic, False)[0].detach().cpu().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)  # 24D = 8 × 3D

        if use_prior:
            # 获取grasp_state（仅capture_repair模式有效）
            grasp_state = None
            if task_mode == "capture_repair" and len(obs) >= 119:
                grasp_state = [bool(obs[117]), bool(obs[118])]

            # 使用新的per-agent prior格式：[pos0, ori0, pos1, ori1, ...]
            prior_action = prior.compute_prior_action_per_agent(
                env.sim, assigned_goals, grasp_state=grasp_state
            )  # 24D = 8 × 3D
            # Stage 1: 顶臂 prior 置零
            prior_action[12:24] = 0.0

            # 按agent分别归一化prior到对应的action limit，加衰减缩放
            prior_normalized = np.zeros(24)
            prior_scale_factor = 0.3  # 先验缩放：只取30%，防止初始步幅过大
            for i in range(num_agents):
                act_limit = POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
                prior_i = prior_action[i * 3:(i + 1) * 3]
                prior_scale = np.max(np.abs(prior_i)) + 1e-6
                prior_normalized[i * 3:(i + 1) * 3] = prior_i * (act_limit / prior_scale) * prior_scale_factor

            action = rl_weight * rl_action + (1 - rl_weight) * prior_normalized
        else:
            action = rl_action

        return np.clip(action, env.action_space.low, env.action_space.high)

    def test_agent(step, epoch):
        successes = []
        total_rewards = []
        grasp_counts = []
        grasp_timings = []

        video_every = 10
        do_video = (epoch % video_every == 0)
        vid_renderer = VideoRenderer(log_dir) if do_video else None

        for ep_idx in range(num_test_episodes):
            obs_dict = test_env.reset()
            obs = obs_dict['observation']
            d = False
            ep_ret = 0
            ep_len = 0

            # 准备轨迹记录
            traj_rec = logger.traj_rec
            traj_rec.start_episode()

            # 视频录制（每 video_every 个 epoch 渲染一次）
            if do_video:
                vid_renderer.start_episode()

            grasp_found_at = None

            while not (d or (ep_len == max_ep_len)):
                a = get_action(obs, deterministic=True)
                o, r, terminated, truncated, info = test_env.step(a)
                d = terminated or truncated
                obs = o['observation'] if isinstance(o, dict) else o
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

            # 保存轨迹
            traj_rec.save_episode(epoch, ep_idx)

            # 保存视频
            if do_video:
                vid_renderer.save_episode(epoch, ep_idx)

        avg_ret = np.mean(total_rewards)
        success_rate = np.mean(successes)
        writer.add_scalar("Test/AvgReward", avg_ret, step)
        writer.add_scalar("Test/SuccessRate", success_rate, step)
        writer.add_scalar("RLWeight", rl_weight, step)

        # CSV日志
        for i, (success, reward, gc, gt) in enumerate(zip(successes, total_rewards, grasp_counts, grasp_timings)):
            logger.ep_csv.log({
                'epoch': epoch,
                'episode': f'test_{i}',
                'reward': reward,
                'success': success,
                'grasp_count': gc,
                'ep_len': 0,
                'grasp_timing': gt,
            })

        return avg_ret, success_rate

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
    print(f"[MARL-SAC-Quad] LR: pi={pi_lr}, q={q_lr}, batch={batch_size}, gamma={gamma}, polyak={polyak}")
    print(f"[MARL-SAC-Quad] Parallel envs: {n_envs}")
    if start_epoch > 0:
        print(f"[MARL-SAC-Quad] Resuming from epoch {start_epoch}")

    start_step = start_epoch * steps_per_epoch
    ep_reward_components = {}  # per-component reward accumulator

    for t in range(start_step, total_steps):
        t_global[0] = t
        # 更新 env 的 epoch 信息（用于 base disturbance warm-up）
        env._current_epoch = t // steps_per_epoch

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
                          f"rl_w={rl_weight:.3f}({'ON' if use_prior else 'OFF'}), alpha={log_alpha.exp().item():.4f}")
                writer.add_scalar("Train/EpRet", ep_ret_val, n_episodes)

        else:
            # ---- 串行模式: 原始逻辑 ----
            if t > start_steps:
                action = get_action(obs)
            else:
                action = env.action_space.sample()

            try:
                step_result = env.step(action)
                # step() 返回 (obs_arr, float, terminated, truncated, info)
                # 或被 wrapper 包装为 (obs_dict, ...) — 兼容两种
                if isinstance(step_result[0], dict):
                    next_obs = step_result[0]['observation']
                else:
                    next_obs = step_result[0]
                reward, terminated, truncated, info = step_result[1], step_result[2], step_result[3], step_result[4]
                done = terminated or truncated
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
            for key in ['r_pos', 'r_ori', 'r_smooth', 'r_energy', 'r_collision', 'r_base']:
                if key in rdict:
                    ep_reward_components[key] = ep_reward_components.get(key, 0.0) + rdict[key]
            if isinstance(reward, dict):
                reward = reward.get('dense', reward.get('sparse', 0.0))
            if not np.isfinite(reward):
                reward = 0.0
                done = True
            reward = np.clip(reward, -50.0, 50.0)
            ep_ret += reward
            ep_len += 1
            done = True if ep_len == max_ep_len else done

            replay_buffer.store(obs, action, reward, next_obs, done)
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
                n_episodes += 1
                if n_episodes % 10 == 0:
                    print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
                          f"rl_w={rl_weight:.3f}({'ON' if use_prior else 'OFF'}), alpha={log_alpha.exp().item():.4f}")
                obs_dict = env.reset()
                obs = obs_dict['observation']
                ep_ret, ep_len = 0, 0
                ep_reward_components = {}

        # 训练更新
        if t >= update_after and t % update_every == 0:
            for _ in range(update_every):
                batch = replay_buffer.sample_batch(batch_size)
                update(batch, t)

        # RL权重增长（prior引导逐步减弱，RL逐步接管）
        if use_prior:
            rl_weight = min(rl_weight * rl_weight_growth, rl_weight_max)

        # Epoch结束
        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch
            avg_ret, success_rate = test_agent(t, epoch)
            elapsed = time.time() - start_time
            print(f"\n[Epoch {epoch}/{epochs}] "
                  f"test_ret={avg_ret:.1f}, success={success_rate:.1%}, "
                  f"rl_w={rl_weight:.4f}({'ON' if use_prior else 'OFF'}), time={elapsed:.0f}s")

            if epoch % save_freq == 0:
                save_path = os.path.join(log_dir, f"model_epoch{epoch}.pt")
                torch.save({
                    'epoch': epoch,
                    'ac_state_dict': ac.state_dict(),
                    'ac_target_state_dict': ac_target.state_dict(),
                    'pi_optimizer': pi_optimizer.state_dict(),
                    'q_optimizer': q_optimizer.state_dict(),
                    'log_alpha': log_alpha.data,
                    'alpha_optimizer': alpha_optimizer.state_dict(),
                    'rl_weight': rl_weight,
                    'replay_buffer_size': replay_buffer.size,
                }, save_path)
                print(f"  Saved checkpoint: {save_path}")

            logger.traj_rec.save_all(epoch)

            # 同步权重到并行 workers
            if parallel_collector is not None:
                parallel_collector.sync_weights(ac.state_dict())

    if parallel_collector is not None:
        parallel_collector.stop()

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
    parser.add_argument('--hid', type=int, default=256)
    parser.add_argument('--l', type=int, default=2)
    parser.add_argument('--pi-lr', type=float, default=1e-3, help='Actor learning rate')
    parser.add_argument('--q-lr', type=float, default=5e-4, help='Critic learning rate')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-ep-len', type=int, default=200)
    parser.add_argument('--prior', action='store_true', default=True)
    parser.add_argument('--no-prior', dest='prior', action='store_false')
    parser.add_argument('--assignment', type=str, default='none',
                        choices=['none', 'greedy', 'random', 'learned'],
                        help='Task assignment method')
    parser.add_argument('--log-dir', type=str, default='runs/marl_sac_quad')
    parser.add_argument('--save-freq', type=int, default=10,
                        help='Save checkpoint every N epochs (default 10)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint, e.g., runs/M1_baseline/model_epoch50.pt')
    args = parser.parse_args()

    # 自动设置默认环境
    if args.env == 'SpaceRobotQuadArm-v0' and args.task_mode == 'capture_repair':
        args.env = 'SpaceRobotCaptureRepair-v0'
    elif args.env == 'SpaceRobotCaptureRepair-v0':
        args.task_mode = 'capture_repair'

    marl_sac_quad(
        env_fn=lambda: gym.make(args.env, disable_env_checker=True),
        hidden_sizes=[args.hid] * args.l,
        seed=args.seed,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        pi_lr=args.pi_lr,
        q_lr=args.q_lr,
        batch_size=args.batch_size,
        max_ep_len=args.max_ep_len,
        use_prior=args.prior,
        assignment_method=args.assignment,
        task_mode=args.task_mode,
        log_dir=args.log_dir,
        save_freq=args.save_freq,
        resume_from=args.resume,
        n_envs=args.n_envs,
    )
