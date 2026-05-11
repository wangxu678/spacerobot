"""
Multi-Agent SAC with Prior Policy Guidance for Dual-Arm Space Robot
多智能体SAC + 先验引导策略

核心流程：
  1. 分散执行：每个Actor独立输出动作
  2. Prior混合：u = α·u_π + (1-α)·u_prior
  3. 集中训练：Critic使用全局观测+联合动作
  4. Prior权重衰减：α从0.3衰减至0.05

参考：
  - EfficientLPT (2209.01434): Prior Policy Guidance
  - SpaceOctopus (2403.08219): 分散式MARL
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

from core_marl import MultiAgentActorCritic, count_vars
from memory import ReplayBuffer
from utils.inverse_kinematics import DualArmGJMPrior


def split_obs(obs):
    """
    将37维全局观测拆分为臂1和臂2的独立观测

    全局obs结构（37维）：
      [0:19]   qpos (base[7] + arm1[6] + arm2[6])
      [19:37]  qvel (base[6] + arm1[6] + arm2[6])
      [37:40]  tip_frame pos
      [40:43]  tip_frame1 pos
      [43:46]  tip_frame vel
      [46:49]  tip_frame1 vel
      [49:52]  goal1
      [52:55]  goal2

    臂1观测（19维）：base_qpos[7] + arm1_qpos[6] + arm1_qvel[6]
    臂2观测（19维）：base_qpos[7] + arm2_qpos[6] + arm2_qvel[6]
    """
    # 臂1：base状态 + 臂1关节 + 臂1末端位置/速度 + 臂1目标
    obs1 = np.concatenate([
        obs[0:7],     # base qpos (x,y,z + quaternion)
        obs[7:13],    # arm1 qpos (6 joints)
        obs[19:25],   # arm1 qvel (6 joints)
        obs[37:40],   # tip_frame pos
        obs[43:46],   # tip_frame vel
        obs[49:52],   # goal1
    ])  # 7+6+6+3+3+3 = 28

    # 臂2：base状态 + 臂2关节 + 臂2末端位置/速度 + 臂2目标
    obs2 = np.concatenate([
        obs[0:7],     # base qpos
        obs[13:19],   # arm2 qpos (6 joints)
        obs[25:31],   # arm2 qvel (6 joints)
        obs[40:43],   # tip_frame1 pos
        obs[46:49],   # tip_frame1 vel
        obs[52:55],   # goal2
    ])  # 7+6+6+3+3+3 = 28

    return obs1, obs2


def marl_sac(
    env_fn,
    arm_obs_dim=28,
    raw_obs_dim=55,
    act_dim_per_arm=6,
    hidden_sizes=(256, 256),
    seed=0,
    steps_per_epoch=4000,
    epochs=100,
    replay_size=int(1e6),
    gamma=0.99,
    polyak=0.995,
    lr=1e-3,
    alpha_init=0.2,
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
    save_freq=10,
    log_dir="runs/marl_sac",
):
    """
    多智能体SAC训练主循环

    Args:
        env_fn: 环境创建函数
        arm_obs_dim: 每个臂的观测维度
        global_obs_dim: 全局观测维度（双臂拼接）
        act_dim_per_arm: 每个臂的动作维度
        hidden_sizes: 网络隐藏层大小
        seed: 随机种子
        steps_per_epoch: 每个epoch的交互步数
        epochs: 训练epoch数
        replay_size: 经验回放缓冲区大小
        gamma: 折扣因子
        polyak: 目标网络软更新系数
        lr: 学习率
        alpha_init: SAC温度参数初始值
        batch_size: 批次大小
        start_steps: 随机探索步数
        update_after: 开始训练的步数
        update_every: 每隔多少步训练一次
        num_test_episodes: 测试episode数
        max_ep_len: 最大episode长度
        prior_weight_init: Prior权重初始值
        prior_weight_min: Prior权重最小值
        prior_weight_decay: Prior权重衰减率
        use_prior: 是否使用Prior引导
        save_freq: 保存频率
        log_dir: TensorBoard日志目录
    """

    # ---- 初始化 ----
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_fn()
    test_env = env_fn()

    writer = SummaryWriter(log_dir)
    global_obs_dim = arm_obs_dim * 2  # 28*2=56（split后拼接维度）
    print(f"[MARL-SAC] Log dir: {log_dir}")

    # 创建多智能体Actor-Critic（Critic输入是split后拼接的56维）
    ac = MultiAgentActorCritic(
        arm_obs_dim=arm_obs_dim,
        global_obs_dim=global_obs_dim,
        act_dim_per_arm=act_dim_per_arm,
        hidden_sizes=hidden_sizes,
    )
    ac_target = deepcopy(ac)
    for p in ac_target.parameters():
        p.requires_grad = False

    # 优化器
    pi_params = list(ac.pi1.parameters()) + list(ac.pi2.parameters())
    q_params = list(ac.critic.parameters())
    pi_optimizer = Adam(pi_params, lr=lr)
    q_optimizer = Adam(q_params, lr=lr)

    # 经验回放（存储原始55维obs，训练时再split为28+28）
    total_act_dim = act_dim_per_arm * 2
    replay_buffer = ReplayBuffer(obs_dim=raw_obs_dim, act_dim=total_act_dim, size=replay_size)

    # Prior策略
    prior = DualArmGJMPrior(gain=0.3, damping=1e-4)
    sim = env.sim
    arm1_joint_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="")
    arm2_joint_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="1")

    # Prior权重
    prior_weight = prior_weight_init

    # 网络参数统计
    var_counts = (
        count_vars(ac.pi1),
        count_vars(ac.pi2),
        count_vars(ac.critic),
    )
    print(f"[MARL-SAC] Actor1: {var_counts[0]}, Actor2: {var_counts[1]}, Critic: {var_counts[2]}")

    # SAC温度参数（自动调节）
    target_entropy = -act_dim_per_arm
    log_alpha = torch.zeros(1, requires_grad=True)
    alpha_optimizer = Adam([log_alpha], lr=lr)

    # ---- 训练函数 ----
    def compute_loss_q(data):
        obs, action, reward, next_obs, done = (
            data['obs'], data['act'], data['rew'], data['obs2'], data['done']
        )

        # 拆分观测
        obs1_batch, obs2_batch = [], []
        next_obs1_batch, next_obs2_batch = [], []
        for i in range(obs.shape[0]):
            o1, o2 = split_obs(obs[i])
            no1, no2 = split_obs(next_obs[i])
            obs1_batch.append(o1)
            obs2_batch.append(o2)
            next_obs1_batch.append(no1)
            next_obs2_batch.append(no2)

        obs1_t = torch.as_tensor(np.array(obs1_batch), dtype=torch.float32)
        obs2_t = torch.as_tensor(np.array(obs2_batch), dtype=torch.float32)
        next_obs1_t = torch.as_tensor(np.array(next_obs1_batch), dtype=torch.float32)
        next_obs2_t = torch.as_tensor(np.array(next_obs2_batch), dtype=torch.float32)
        global_obs_t = torch.cat([obs1_t, obs2_t], dim=1)
        next_global_obs_t = torch.cat([next_obs1_t, next_obs2_t], dim=1)

        alpha = log_alpha.exp().item()

        with torch.no_grad():
            next_a1, next_logp1 = ac_target.pi1(next_obs1_t)
            next_a2, next_logp2 = ac_target.pi2(next_obs2_t)
            next_action = torch.cat([next_a1, next_a2], dim=1)
            next_logp = next_logp1 + next_logp2

            q1_next, q2_next = ac_target.critic(next_global_obs_t, next_action)
            q_next = torch.min(q1_next, q2_next)
            backup = reward + gamma * (1 - done) * (q_next - alpha * next_logp)

        q1_pred, q2_pred = ac.critic(global_obs_t, action)
        loss_q1 = ((q1_pred - backup) ** 2).mean()
        loss_q2 = ((q2_pred - backup) ** 2).mean()
        loss_q = loss_q1 + loss_q2

        return loss_q, dict(Q1Vals=q1_pred.detach().numpy(), Q2Vals=q2_pred.detach().numpy())

    def compute_loss_pi(data):
        obs = data['obs']

        obs1_batch, obs2_batch = [], []
        for i in range(obs.shape[0]):
            o1, o2 = split_obs(obs[i])
            obs1_batch.append(o1)
            obs2_batch.append(o2)

        obs1_t = torch.as_tensor(np.array(obs1_batch), dtype=torch.float32)
        obs2_t = torch.as_tensor(np.array(obs2_batch), dtype=torch.float32)
        global_obs_t = torch.cat([obs1_t, obs2_t], dim=1)

        a1, logp1 = ac.pi1(obs1_t)
        a2, logp2 = ac.pi2(obs2_t)
        action = torch.cat([a1, a2], dim=1)
        logp = logp1 + logp2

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

        # 冻结Q网络梯度
        for p in q_params:
            p.requires_grad = False

        # 策略网络更新
        pi_optimizer.zero_grad()
        loss_pi, pi_info = compute_loss_pi(data)
        loss_pi.backward()
        pi_optimizer.step()

        # 解冻Q网络
        for p in q_params:
            p.requires_grad = True
        writer.add_scalar("Loss_Pi", loss_pi.item(), step)

        # Alpha（温度参数）自动调节
        # 重新计算logp用于alpha更新
        obs_batch = data['obs']
        obs1_b, obs2_b = [], []
        for i in range(obs_batch.shape[0]):
            o1, o2 = split_obs(obs_batch[i])
            obs1_b.append(o1)
            obs2_b.append(o2)
        obs1_t = torch.as_tensor(np.array(obs1_b), dtype=torch.float32)
        obs2_t = torch.as_tensor(np.array(obs2_b), dtype=torch.float32)
        _, logp_alpha_update = ac.pi1(obs1_t)
        _, logp_alpha_update2 = ac.pi2(obs2_t)
        logp_for_alpha = logp_alpha_update + logp_alpha_update2

        alpha_loss = -(log_alpha * (logp_for_alpha.mean().detach() + target_entropy)).mean()
        alpha_optimizer.zero_grad()
        alpha_loss.backward()
        alpha_optimizer.step()
        writer.add_scalar("Alpha", log_alpha.exp().item(), step)

        # 目标网络软更新
        with torch.no_grad():
            for p, p_targ in zip(ac.parameters(), ac_target.parameters()):
                p_targ.data.mul_(polyak)
                p_targ.data.add_((1 - polyak) * p.data)

    def get_action(obs, deterministic=False):
        """获取动作：RL策略 + Prior引导混合"""
        obs1, obs2 = split_obs(obs)

        obs1_t = torch.as_tensor(obs1, dtype=torch.float32).unsqueeze(0)
        obs2_t = torch.as_tensor(obs2, dtype=torch.float32).unsqueeze(0)

        # RL策略
        a1_rl = ac.act1(obs1_t, deterministic)
        a2_rl = ac.act2(obs2_t, deterministic)
        rl_action = np.concatenate([a1_rl.flatten(), a2_rl.flatten()])

        if use_prior:
            # Prior策略
            prior_action = prior.compute_prior_from_obs(obs, sim, arm1_joint_ids, arm2_joint_ids)
            # 混合
            action = prior_weight * rl_action + (1 - prior_weight) * prior_action
        else:
            action = rl_action

        return np.clip(action, env.action_space.low, env.action_space.high)

    def test_agent(step):
        """测试智能体"""
        successes = []
        total_rewards = []
        for _ in range(num_test_episodes):
            o, d, ep_ret, ep_len = test_env.reset(), False, 0, 0
            obs = o['observation']
            while not (d or (ep_len == max_ep_len)):
                a = get_action(obs, deterministic=True)
                o, r, d, info = test_env.step(a)
                obs = o['observation']
                if isinstance(r, dict):
                    r = r.get('dense', r.get('sparse', 0.0))
                ep_ret += r
                ep_len += 1
            successes.append(info.get('is_success', False))
            total_rewards.append(ep_ret)

        avg_ret = np.mean(total_rewards)
        success_rate = np.mean(successes)
        writer.add_scalar("Test/AvgReward", avg_ret, step)
        writer.add_scalar("Test/SuccessRate", success_rate, step)
        writer.add_scalar("PriorWeight", prior_weight, step)
        return avg_ret, success_rate

    # ---- 主训练循环 ----
    total_steps = steps_per_epoch * epochs
    start_time = time.time()
    obs_dict = env.reset()
    obs = obs_dict['observation']
    ep_ret, ep_len = 0, 0
    n_episodes = 0
    score_history = []

    print(f"[MARL-SAC] Starting training: {epochs} epochs, {steps_per_epoch} steps/epoch")
    print(f"[MARL-SAC] Prior: {'ON' if use_prior else 'OFF'} (α={prior_weight:.3f} → {prior_weight_min})")

    for t in range(total_steps):

        # 动作选择
        if t > start_steps:
            action = get_action(obs)
        else:
            action = env.action_space.sample()

        # 环境交互
        obs_dict, reward, done, info = env.step(action)
        next_obs = obs_dict['observation']
        # reward可能是字典（compute_reward返回dict），提取dense reward
        if isinstance(reward, dict):
            reward = reward.get('dense', reward.get('sparse', 0.0))
        ep_ret += reward
        ep_len += 1
        done = False if ep_len == max_ep_len else done

        # 存储经验
        replay_buffer.store(obs, action, reward, next_obs, done)
        obs = next_obs

        # Episode结束处理
        if done or (ep_len == max_ep_len):
            score_history.append(ep_ret)
            avg_score = np.mean(score_history[-100:])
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
            avg_ret, success_rate = test_agent(t)
            elapsed = time.time() - start_time
            print(f"\n[Epoch {epoch}/{epochs}] "
                  f"test_ret={avg_ret:.1f}, success={success_rate:.1%}, "
                  f"prior_w={prior_weight:.4f}, time={elapsed:.0f}s")

            # 保存模型
            if epoch % save_freq == 0:
                save_path = os.path.join(log_dir, f"model_epoch{epoch}.pt")
                torch.save({
                    'epoch': epoch,
                    'ac_state_dict': ac.state_dict(),
                    'ac_target_state_dict': ac_target.state_dict(),
                    'pi_optimizer': pi_optimizer.state_dict(),
                    'q_optimizer': q_optimizer.state_dict(),
                    'prior_weight': prior_weight,
                }, save_path)

    print(f"\n[MARL-SAC] Training complete! Total time: {time.time() - start_time:.0f}s")
    writer.close()
    env.close()
    test_env.close()


if __name__ == "__main__":
    import argparse
    import gym
    import SpaceRobotEnv

    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='SpaceRobotDualArm-v0')
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hid', type=int, default=256)
    parser.add_argument('--l', type=int, default=2)
    parser.add_argument('--prior', action='store_true', default=True)
    parser.add_argument('--no-prior', dest='prior', action='store_false')
    parser.add_argument('--log-dir', type=str, default='runs/marl_sac')
    args = parser.parse_args()

    marl_sac(
        env_fn=lambda: gym.make(args.env),
        hidden_sizes=[args.hid] * args.l,
        seed=args.seed,
        epochs=args.epochs,
        use_prior=args.prior,
        log_dir=args.log_dir,
    )
