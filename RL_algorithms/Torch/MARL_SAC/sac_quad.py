"""
Multi-Agent SAC with Prior Policy Guidance for Quad-Arm Space Robot
四臂多智能体SAC + 先验引导策略

核心流程：
  1. 分散执行：4个独立Actor各自输出6D动作
  2. Prior混合：u = α·u_π + (1-α)·u_prior
  3. 集中训练：Critic使用全局观测+联合动作
  4. Prior权重衰减：α从0.3衰减至0.05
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
_PROJECT_ROOT = '/home/wangxu/school/SpaceRobotEnv'
_SAC_ENV_DIR = os.path.join(_PROJECT_ROOT, 'RL_algorithms', 'Torch', 'SAC', 'SAC_ENV')
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'RL_algorithms', 'Torch', 'MARL_SAC'))
sys.path.insert(0, _SAC_ENV_DIR)

from core_quad import MultiAgentActorCriticQuad, count_vars
from memory import ReplayBuffer
from utils.quad_arm_gjm_prior import QuadArmGJMPrior
from utils.task_assignment import ScoreCalculator, DifferentiableAssignment, greedy_assignment, random_assignment
sys.path.insert(0, '/workspace/backup/spacerobot')
from utils.training_logger import TrainingLogger, VideoRenderer


# ---- Observation splitting ----

# capture_repair 额外信息起始索引（119D obs 中）
_CAPTURE_REPAIR_EXTRA_START = 97  # qpos(38)+qvel(36)+tip(12)+vel(12)+goals(12)=110 + target_pos(3)+quat(4)+grasp(2)=119


def split_obs(obs, task_mode="reach"):
    """
    将全局观测拆分为4个臂的独立28D观测

    reach模式（97D）：
      [0:31]    qpos: base(7) + 4arm(24)
      [31:61]   qvel: base(6) + 4arm(24)
      [61:73]   tip_pos: 4×3
      [73:85]   tip_vel: 4×3
      [85:97]   goals: 4×3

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
    """
    if task_mode == "capture_repair":
        # 119D结构：qpos(38) + qvel(36) + tip_pos(12) + tip_vel(12) + goals(12) + extra(9)
        base_qpos = obs[0:7]
        base_qvel = obs[38:44]

        arm_qpos_offsets = [(7, 13), (13, 19), (19, 25), (25, 31)]
        arm_qvel_offsets = [(44, 50), (50, 56), (56, 62), (62, 68)]
        tip_pos_offsets = [(74, 77), (77, 80), (80, 83), (83, 86)]
        tip_vel_offsets = [(86, 89), (89, 92), (92, 95), (95, 98)]
        goal_offsets = [(98, 101), (101, 104), (104, 107), (107, 110)]
    else:
        # 97D结构：qpos(31) + qvel(30) + tip_pos(12) + tip_vel(12) + goals(12)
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
            base_qpos,                                     # 7D
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],  # 6D
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],  # 6D
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],    # 3D
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],    # 3D
            obs[goal_offsets[i][0]:goal_offsets[i][1]],          # 3D
        ])  # 7+6+6+3+3+3 = 28D
        obs_list.append(arm_obs)

    return obs_list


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
    act_dim_per_arm=6,
    num_arms=4,
    hidden_sizes=(256, 256),
    seed=0,
    steps_per_epoch=4000,
    epochs=100,
    replay_size=int(1e6),
    gamma=0.99,
    polyak=0.995,
    lr=1e-3,
    batch_size=256,
    start_steps=10000,
    update_after=1000,
    update_every=50,
    num_test_episodes=5,
    max_ep_len=512,
    prior_weight_init=0.3,
    prior_weight_min=0.05,
    prior_weight_decay=0.9995,
    use_prior=True,
    assignment_method="none",  # "none" | "greedy" | "random" | "learned"
    task_mode="reach",          # "reach" | "capture_repair"
    save_freq=10,
    log_dir="runs/marl_sac_quad",
    resume_from=None,           # 续训checkpoint路径，如 "runs/M1_baseline/model_epoch50.pt"
):
    """
    四臂多智能体SAC训练主循环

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
    global_obs_dim = arm_obs_dim * num_arms  # 28*4=112

    print(f"[MARL-SAC-Quad] Log dir: {log_dir}")
    print(f"[MARL-SAC-Quad] Task mode: {task_mode}, Assignment: {assignment_method}")

    # 创建网络
    ac = MultiAgentActorCriticQuad(
        arm_obs_dim=arm_obs_dim,
        num_arms=num_arms,
        act_dim_per_arm=act_dim_per_arm,
        hidden_sizes=hidden_sizes,
    )
    ac_target = deepcopy(ac)
    for p in ac_target.parameters():
        p.requires_grad = False

    # 优化器（所有actor共享一个optimizer）
    pi_params = []
    for actor in ac.actors:
        pi_params += list(actor.parameters())
    q_params = list(ac.critic.parameters())
    pi_optimizer = Adam(pi_params, lr=lr)
    q_optimizer = Adam(q_params, lr=lr)

    # 经验回放
    total_act_dim = act_dim_per_arm * num_arms
    replay_buffer = ReplayBuffer(obs_dim=raw_obs_dim, act_dim=total_act_dim, size=replay_size)

    # Prior策略
    prior = QuadArmGJMPrior(gain=0.3, damping=1e-4)

    # Prior权重
    prior_weight = prior_weight_init

    # Learned assignment 网络（可选）
    score_calculator = None
    diff_assignment = None
    assignment_optimizer = None
    if assignment_method == "learned":
        score_calculator = ScoreCalculator(hidden_dim=64)
        diff_assignment = DifferentiableAssignment(num_arms=num_arms, temperature=0.1, num_iters=20)
        assignment_optimizer = torch.optim.Adam(score_calculator.parameters(), lr=lr * 0.5)
        print("[MARL-SAC-Quad] Learned assignment: ScoreCalculator + DifferentiableAssignment initialized")

    # SAC温度参数（自动调节）
    target_entropy = -act_dim_per_arm * num_arms
    log_alpha = torch.zeros(1, requires_grad=True)
    alpha_optimizer = Adam([log_alpha], lr=lr)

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
            prior_weight = checkpoint.get('prior_weight', prior_weight_init)
            start_epoch = checkpoint.get('epoch', 0)
            if 'log_alpha' in checkpoint:
                log_alpha.data = checkpoint['log_alpha']
            if 'alpha_optimizer' in checkpoint:
                alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
            print(f"[MARL-SAC-Quad] Resumed from epoch {start_epoch}, prior_weight={prior_weight:.4f}")
        else:
            print(f"[MARL-SAC-Quad] WARNING: Checkpoint {resume_from} not found, starting from scratch")
            start_epoch = 0

    # ---- 默认固定分配 ----
    default_assignment = np.eye(num_arms)

    # ---- 训练函数 ----

    def _batch_split_obs(obs_batch):
        """将(obs_batch_size, raw_obs_dim)拆分为4个(obs_batch_size, 28)"""
        batch_list = [[] for _ in range(num_arms)]
        for i in range(obs_batch.shape[0]):
            obs_list_i = split_obs(obs_batch[i], task_mode)
            for j in range(num_arms):
                batch_list[j].append(obs_list_i[j])
        return [torch.as_tensor(np.array(batch_list[j]), dtype=torch.float32)
                for j in range(num_arms)]

    def compute_loss_q(data):
        obs, action, reward, next_obs, done = (
            data['obs'], data['act'], data['rew'], data['obs2'], data['done']
        )

        obs_t_list = _batch_split_obs(obs)
        next_obs_t_list = _batch_split_obs(next_obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)
        next_global_obs_t = torch.cat(next_obs_t_list, dim=1)

        alpha = log_alpha.exp().item()

        with torch.no_grad():
            next_actions = []
            next_logps = []
            for j in range(num_arms):
                a_j, logp_j = ac_target.actors[j](next_obs_t_list[j])
                next_actions.append(a_j)
                next_logps.append(logp_j)
            next_action = torch.cat(next_actions, dim=1)
            next_logp = sum(next_logps)

            q1_next, q2_next = ac_target.critic(next_global_obs_t, next_action)
            q_next = torch.min(q1_next, q2_next)
            backup = reward + gamma * (1 - done) * (q_next - alpha * next_logp)

        q1_pred, q2_pred = ac.critic(global_obs_t, action)
        loss_q = ((q1_pred - backup) ** 2).mean() + ((q2_pred - backup) ** 2).mean()

        return loss_q, dict(Q1Vals=q1_pred.detach().numpy(), Q2Vals=q2_pred.detach().numpy())

    def compute_loss_pi(data):
        obs = data['obs']
        obs_t_list = _batch_split_obs(obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)

        actions = []
        logps = []
        for j in range(num_arms):
            a_j, logp_j = ac.actors[j](obs_t_list[j])
            actions.append(a_j)
            logps.append(logp_j)
        action = torch.cat(actions, dim=1)
        logp = sum(logps)

        alpha = log_alpha.exp().item()

        q1_pi, q2_pi = ac.critic(global_obs_t, action)
        q_pi = torch.min(q1_pi, q2_pi)

        loss_pi = (alpha * logp - q_pi).mean()
        return loss_pi, dict(LogPi=logp.detach().numpy())

    def update(data, step):
        # Q网络更新
        q_optimizer.zero_grad()
        loss_q, q_info = compute_loss_q(data)
        loss_q.backward()
        q_optimizer.step()
        writer.add_scalar("Loss_Q", loss_q.item(), step)

        for p in q_params:
            p.requires_grad = False

        # 策略网络更新
        pi_optimizer.zero_grad()
        loss_pi, pi_info = compute_loss_pi(data)
        loss_pi.backward()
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
            tips_t = torch.as_tensor(np.array(tips_list), dtype=torch.float32)  # (B, 4, 3)
            goals_t = torch.as_tensor(np.array(goals_list), dtype=torch.float32)  # (B, 4, 3)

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
        for j in range(num_arms):
            _, logp_j = ac.actors[j](obs_t_list[j])
            logps_for_alpha.append(logp_j)
        logp_alpha_total = sum(logps_for_alpha)

        alpha_loss = -(log_alpha * (logp_alpha_total.mean().detach() + target_entropy)).mean()
        alpha_optimizer.zero_grad()
        alpha_loss.backward()
        alpha_optimizer.step()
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
            tips_t = torch.as_tensor(tips, dtype=torch.float32).unsqueeze(0)  # (1, 4, 3)
            goals_t = torch.as_tensor(goals, dtype=torch.float32).unsqueeze(0)  # (1, 4, 3)
            with torch.no_grad():
                scores = score_calculator(tips_t, goals_t)  # (1, 4, 4)
                hard_ass = diff_assignment.get_hard_assignment(scores)  # (1, 4, 4)
            return hard_ass.squeeze(0).numpy()
        else:
            return default_assignment

    def get_action(obs, deterministic=False):
        """获取24D动作：RL策略 + Prior混合（含归一化）"""
        obs_list = split_obs(obs, task_mode)

        # 如果有任务分配，根据分配重排目标
        assignment = get_assignment(obs)
        goals = extract_goals(obs, task_mode)
        assigned_goals = assignment @ goals  # (4, 3)

        # RL策略：4个独立Actor
        rl_actions = []
        for i in range(num_arms):
            obs_i = obs_list[i].copy()
            # 如果有分配，替换目标部分[25:28]
            if assignment_method != "none":
                obs_i[25:28] = assigned_goals[i]
            obs_i_t = torch.as_tensor(obs_i, dtype=torch.float32).unsqueeze(0)
            a_i = ac.actors[i](obs_i_t, deterministic, False)[0].detach().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)

        if use_prior:
            # 获取grasp_state（仅capture_repair模式有效）
            grasp_state = None
            if task_mode == "capture_repair" and len(obs) >= 119:
                grasp_state = [bool(obs[117]), bool(obs[118])]

            prior_action = prior.compute_prior_action(
                env.sim, assigned_goals, grasp_state=grasp_state
            )
            # 归一化prior到RL动作范围 [-act_limit, +act_limit]
            act_limit = 2.0942
            prior_scale = np.max(np.abs(prior_action)) + 1e-6
            prior_normalized = prior_action * (act_limit / prior_scale)
            action = prior_weight * rl_action + (1 - prior_weight) * prior_normalized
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
            o, d, ep_ret, ep_len = test_env.reset(), False, 0, 0
            obs = o['observation']

            # 准备轨迹记录
            traj_rec = logger.traj_rec
            traj_rec.start_episode()

            # 视频录制（每 video_every 个 epoch 渲染一次）
            if do_video:
                vid_renderer.start_episode()

            grasp_found_at = None

            while not (d or (ep_len == max_ep_len)):
                a = get_action(obs, deterministic=True)
                o, r, d, info = test_env.step(a)
                obs = o['observation']
                r_val = r.get('dense', r.get('sparse', 0.0)) if isinstance(r, dict) else r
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
                    rgb = test_env.render(mode='rgb_array', width=640, height=480)
                    if rgb is not None:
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
        writer.add_scalar("PriorWeight", prior_weight, step)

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
    obs_dict = env.reset()
    obs = obs_dict['observation']
    ep_ret, ep_len = 0, 0
    n_episodes = 0
    score_history = []

    print(f"[MARL-SAC-Quad] Training: {epochs} epochs, {steps_per_epoch} steps/epoch")
    print(f"[MARL-SAC-Quad] Task mode: {task_mode}, obs_dim: {raw_obs_dim}")
    print(f"[MARL-SAC-Quad] Prior: {'ON' if use_prior else 'OFF'} (w={prior_weight:.3f} → {prior_weight_min})")
    if start_epoch > 0:
        print(f"[MARL-SAC-Quad] Resuming from epoch {start_epoch}")

    # 计算起始步数
    start_step = start_epoch * steps_per_epoch

    for t in range(start_step, total_steps):

        # 动作选择
        if t > start_steps:
            action = get_action(obs)
        else:
            action = env.action_space.sample()

        # 环境交互
        obs_dict, reward, done, info = env.step(action)
        next_obs = obs_dict['observation']
        if isinstance(reward, dict):
            reward = reward.get('dense', reward.get('sparse', 0.0))
        ep_ret += reward
        ep_len += 1
        done = False if ep_len == max_ep_len else done

        replay_buffer.store(obs, action, reward, next_obs, done)
        obs = next_obs

        # Episode结束
        if done or (ep_len == max_ep_len):
            score_history.append(ep_ret)
            avg_score = np.mean(score_history[-100:])
            # 记录 domain params
            domain_params = {}
            if hasattr(env, 'get_domain_params'):
                domain_params = env.get_domain_params()
            logger.domain_params.log(domain_params)
            writer.add_scalar("Train/EpRet", ep_ret, n_episodes)
            writer.add_scalar("Train/AvgRet", avg_score, n_episodes)
            n_episodes += 1
            if n_episodes % 10 == 0:
                print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
                      f"prior_w={prior_weight:.3f}, alpha={log_alpha.exp().item():.4f}")
            obs_dict = env.reset()
            obs = obs_dict['observation']
            ep_ret, ep_len = 0, 0

        # 训练更新
        if t >= update_after and t % update_every == 0:
            for _ in range(update_every):
                batch = replay_buffer.sample_batch(batch_size)
                update(batch, t)

        # Prior权重衰减
        if use_prior:
            prior_weight = max(prior_weight * prior_weight_decay, prior_weight_min)

        # Epoch结束
        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch
            avg_ret, success_rate = test_agent(t, epoch)
            elapsed = time.time() - start_time
            print(f"\n[Epoch {epoch}/{epochs}] "
                  f"test_ret={avg_ret:.1f}, success={success_rate:.1%}, "
                  f"prior_w={prior_weight:.4f}, time={elapsed:.0f}s")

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
                    'prior_weight': prior_weight,
                    'replay_buffer_size': replay_buffer.size,
                }, save_path)
                print(f"  Saved checkpoint: {save_path}")

            # 保存当前 epoch 的所有轨迹到 npz 文件
            logger.traj_rec.save_all(epoch)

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
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hid', type=int, default=256)
    parser.add_argument('--l', type=int, default=2)
    parser.add_argument('--prior', action='store_true', default=True)
    parser.add_argument('--no-prior', dest='prior', action='store_false')
    parser.add_argument('--assignment', type=str, default='none',
                        choices=['none', 'greedy', 'random', 'learned'],
                        help='Task assignment method')
    parser.add_argument('--log-dir', type=str, default='runs/marl_sac_quad')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint, e.g., runs/M1_baseline/model_epoch50.pt')
    args = parser.parse_args()

    # 自动设置默认环境
    if args.env == 'SpaceRobotQuadArm-v0' and args.task_mode == 'capture_repair':
        args.env = 'SpaceRobotCaptureRepair-v0'
    elif args.env == 'SpaceRobotCaptureRepair-v0':
        args.task_mode = 'capture_repair'

    marl_sac_quad(
        env_fn=lambda: gym.make(args.env),
        hidden_sizes=[args.hid] * args.l,
        seed=args.seed,
        epochs=args.epochs,
        use_prior=args.prior,
        assignment_method=args.assignment,
        task_mode=args.task_mode,
        log_dir=args.log_dir,
        resume_from=args.resume,
    )
