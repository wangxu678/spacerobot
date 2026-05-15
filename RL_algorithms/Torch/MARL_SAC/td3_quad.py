"""
Multi-Agent TD3 with GJM Prior for Quad-Arm Space Robot
四臂多智能体 TD3 + GJM先验

核心区别 vs SAC:
  1. 无 alpha 自动调节（TD3 不需要）
  2. 确定性策略（SquashedGaussian → DeterministicMLP）
  3. 延迟策略更新（每2次Q更新才更新1次策略）
  4. Target policy smoothing（target action 添加裁剪噪声）
  5. 探索噪声（高斯噪声替代 Prior）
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
sys.path.insert(0, '/workspace/backup/spacerobot')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')
sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')

from core_quad import DualAgentTD3Quad, SharedCritic, count_vars, POS_ACT_LIMIT, ORI_ACT_LIMIT
from memory import ReplayBuffer
from utils.quad_arm_gjm_prior import QuadArmGJMPrior
from utils.training_logger import TrainingLogger, VideoRenderer


# ---- Observation splitting ----

def split_obs(obs, task_mode="reach"):
    """将全局观测拆分为8个agent的28D观测"""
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
    if task_mode == "capture_repair":
        return np.array([obs[98:101], obs[101:104], obs[104:107], obs[107:110]])
    else:
        return np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])


# ---- Main training loop ----

def td3_quad(
    env_fn,
    arm_obs_dim=28,
    raw_obs_dim=97,
    hidden_sizes=(256, 256),
    seed=0,
    steps_per_epoch=4000,
    epochs=500,
    replay_size=int(1e6),
    gamma=0.99,
    polyak=0.995,
    pi_lr=3e-4,
    q_lr=3e-4,
    batch_size=256,
    start_steps=10000,
    update_after=1000,
    update_every=1,
    policy_delay=2,
    exploration_noise=0.1,
    target_noise=0.2,
    target_noise_clip=0.5,
    num_test_episodes=5,
    max_ep_len=50,
    prior_weight_init=0.3,
    prior_weight_min=0.05,
    prior_weight_decay=0.9995,
    use_prior=True,
    task_mode="reach",
    save_freq=10,
    log_dir="runs/td3_quad",
    resume_from=None,
    n_envs=1,
):
    """
    四臂双智能体TD3训练主循环
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_fn()
    test_env = env_fn()

    writer = SummaryWriter(log_dir)
    logger = TrainingLogger(log_dir=log_dir)

    num_agents = 8
    act_dim_per_agent = 3
    global_obs_dim = arm_obs_dim * num_agents

    print(f"[TD3-Quad] Training: {epochs} epochs, {steps_per_epoch} steps/epoch, total {steps_per_epoch * epochs} steps")
    print(f"[TD3-Quad] Task: {task_mode}, Prior: {'ON' if use_prior else 'OFF'}")
    print(f"[TD3-Quad] LR: pi={pi_lr}, q={q_lr}, batch={batch_size}, noise={exploration_noise}")
    print(f"[TD3-Quad] Policy delay={policy_delay}, target smoothing={target_noise}")

    # 创建 TD3 网络
    ac = DualAgentTD3Quad(
        arm_obs_dim=arm_obs_dim,
        num_agents=num_agents,
        act_dim_per_agent=act_dim_per_agent,
        hidden_sizes=hidden_sizes,
    )
    ac_target = deepcopy(ac)

    # 优化器
    pi_params = list(ac.actors.parameters())
    q_params = list(ac.critic.parameters())
    pi_optimizer = Adam(pi_params, lr=pi_lr)
    q_optimizer = Adam(q_params, lr=q_lr)

    replay_buffer = ReplayBuffer(obs_dim=raw_obs_dim, act_dim=act_dim_per_agent * num_agents, size=replay_size)
    prior = QuadArmGJMPrior(gain=0.6, damping=1e-4)
    prior_weight = prior_weight_init

    # Actor 参数统计
    actor_counts = [count_vars(actor) for actor in ac.actors]
    critic_count = count_vars(ac.critic)
    print(f"[TD3-Quad] Actors: {[c for c in actor_counts]}, Critic: {critic_count}")

    start_epoch = 0
    if resume_from and os.path.exists(resume_from):
        checkpoint = torch.load(resume_from)
        ac.load_state_dict(checkpoint['ac_state_dict'])
        ac_target.load_state_dict(checkpoint['ac_target_state_dict'])
        pi_optimizer.load_state_dict(checkpoint['pi_optimizer'])
        q_optimizer.load_state_dict(checkpoint['q_optimizer'])
        prior_weight = checkpoint.get('prior_weight', prior_weight_init)
        start_epoch = checkpoint.get('epoch', 0)
        print(f"[TD3-Quad] Resumed from epoch {start_epoch}")

    # ---- 训练函数 ----

    def _batch_split_obs(obs_batch):
        batch_list = [[] for _ in range(num_agents)]
        for i in range(obs_batch.shape[0]):
            obs_list_i = split_obs(obs_batch[i], task_mode)
            for j in range(num_agents):
                batch_list[j].append(obs_list_i[j])
        return [torch.as_tensor(np.array(batch_list[j]), dtype=torch.float32) for j in range(num_agents)]

    def compute_loss_q(data):
        obs, action, reward, next_obs, done = data['obs'], data['act'], data['rew'], data['obs2'], data['done']
        obs_t_list = _batch_split_obs(obs)
        next_obs_t_list = _batch_split_obs(next_obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)
        next_global_obs_t = torch.cat(next_obs_t_list, dim=1)

        with torch.no_grad():
            # Target policy smoothing
            next_actions_list = []
            for i in range(num_agents):
                a_i = ac_target.actor_targets[i](next_obs_t_list[i])
                noise = torch.clamp(torch.randn_like(a_i) * target_noise, -target_noise_clip, target_noise_clip)
                a_i = torch.clamp(a_i + noise, -1, 1)
                next_actions_list.append(a_i)
            next_action = torch.cat(next_actions_list, dim=1)

            q1_next, q2_next = ac_target.get_target_q_values(next_global_obs_t, next_action)
            q_next = torch.min(q1_next, q2_next)
            q_next = torch.clamp(q_next, -100.0, 100.0)
            backup = reward + gamma * (1 - done) * q_next
            backup = torch.clamp(backup, -100.0, 100.0)

        q1_pred, q2_pred = ac.get_q_values(global_obs_t, action)
        loss_q = ((q1_pred - backup) ** 2).mean() + ((q2_pred - backup) ** 2).mean()
        return loss_q, dict(Q1Vals=q1_pred.detach().numpy(), Q2Vals=q2_pred.detach().numpy())

    def compute_loss_pi(data):
        obs = data['obs']
        obs_t_list = _batch_split_obs(obs)
        global_obs_t = torch.cat(obs_t_list, dim=1)

        actions = [ac.actors[i](obs_t_list[i]) for i in range(num_agents)]
        action = torch.cat(actions, dim=1)

        q1_pi, q2_pi = ac.get_q_values(global_obs_t, action)
        q_pi = torch.min(q1_pi, q2_pi)
        loss_pi = -q_pi.mean()
        return loss_pi, dict(QPi=q_pi.detach().numpy())

    def update(data, step):
        # Q 网络更新
        q_optimizer.zero_grad()
        loss_q, q_info = compute_loss_q(data)
        if loss_q.item() > 1e8:
            return
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 10.0)
        q_optimizer.step()
        writer.add_scalar("Loss_Q", loss_q.item(), step)

        for p in q_params:
            p.requires_grad = False

        # 延迟策略更新
        loss_pi_val = 0
        if step % policy_delay == 0:
            pi_optimizer.zero_grad()
            loss_pi, pi_info = compute_loss_pi(data)
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(ac.actors.parameters(), 10.0)
            pi_optimizer.step()
            loss_pi_val = loss_pi.item()

            # 软更新 actor target
            with torch.no_grad():
                for p, pt in zip(ac.actors.parameters(), ac.actor_targets.parameters()):
                    pt.data.mul_(polyak)
                    pt.data.add_((1 - polyak) * p.data)

        for p in q_params:
            p.requires_grad = True

        writer.add_scalar("Loss_Pi", loss_pi_val, step)

        # 软更新 critic target
        with torch.no_grad():
            for p, pt in zip(ac.critic.parameters(), ac.critic_target.parameters()):
                pt.data.mul_(polyak)
                pt.data.add_((1 - polyak) * p.data)

    def get_action(obs, deterministic=False):
        obs_list = split_obs(obs, task_mode)
        rl_actions = []
        for i in range(num_agents):
            obs_i = torch.as_tensor(obs_list[i], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a_i = ac.actors[i](obs_i).numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)

        if use_prior:
            grasp_state = None
            prior_action = prior.compute_prior_action_per_agent(env.sim, extract_goals(obs, task_mode), grasp_state)
            # 归一化 prior
            prior_normalized = np.zeros(24)
            for i in range(num_agents):
                act_limit = POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
                prior_i = prior_action[i*3:(i+1)*3]
                prior_scale = np.max(np.abs(prior_i)) + 1e-6
                prior_normalized[i*3:(i+1)*3] = prior_i * (act_limit / prior_scale)
            action = prior_weight * rl_action + (1 - prior_weight) * prior_normalized
        else:
            action = rl_action
            if not deterministic:
                noise = np.random.normal(0, exploration_noise, size=action.shape)
                action = action + noise

        return np.clip(action, env.action_space.low, env.action_space.high)

    def test_agent(step, epoch):
        successes = []
        total_rewards = []
        for _ in range(num_test_episodes):
            obs_dict = test_env.reset()
            obs = obs_dict['observation']
            ep_ret = 0
            for _ in range(max_ep_len):
                a = get_action(obs, deterministic=True)
                obs_dict, reward, terminated, truncated, info = test_env.step(a)
                obs = obs_dict['observation']
                if isinstance(reward, dict):
                    reward = reward.get('dense', reward.get('sparse', 0.0))
                ep_ret += reward
            successes.append(info.get('is_success', False))
            total_rewards.append(ep_ret)
            # Record video
            if _ == 0:
                try:
                    rgb = test_env.render(mode='rgb_array', width=640, height=480)
                    if rgb is not None:
                        vid = VideoRenderer(log_dir)
                        vid.start_episode()
                        vid.add_frame(rgb[0] if isinstance(rgb, tuple) else rgb)
                        vid.save_episode(epoch, 0)
                except Exception:
                    pass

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

    start_step = start_epoch * steps_per_epoch

    for t in range(start_step, total_steps):
        if t > start_steps:
            action = get_action(obs)
        else:
            action = env.action_space.sample()

        try:
            obs_dict, reward, terminated, truncated, info = env.step(action)
            next_obs = obs_dict['observation']
            done = terminated or truncated
        except Exception:
            done, reward, next_obs = True, 0.0, obs

        if isinstance(reward, dict):
            reward = reward.get('dense', reward.get('sparse', 0.0))
        if not np.isfinite(reward):
            reward, done = 0.0, True
        reward = np.clip(reward, -50.0, 50.0)

        ep_ret += reward
        ep_len += 1
        done = done or (ep_len == max_ep_len)

        replay_buffer.store(obs, action, reward, next_obs, done)
        obs = next_obs

        if done or (ep_len == max_ep_len):
            score_history.append(ep_ret)
            avg_score = np.mean(score_history[-100:])
            writer.add_scalar("Train/EpRet", ep_ret, n_episodes)
            writer.add_scalar("Train/AvgRet", avg_score, n_episodes)
            n_episodes += 1
            if n_episodes % 10 == 0:
                print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
                      f"prior_w={prior_weight:.3f}({'ON' if use_prior else 'OFF'})")
            obs_dict = env.reset()
            obs = obs_dict['observation']
            ep_ret, ep_len = 0, 0

        if t >= update_after and t % update_every == 0:
            for _ in range(update_every):
                batch = replay_buffer.sample_batch(batch_size)
                update(batch, t)

        if use_prior:
            prior_weight = max(prior_weight * prior_weight_decay, prior_weight_min)

        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch
            avg_ret, success_rate = test_agent(t, epoch)
            elapsed = time.time() - start_time
            print(f"\n[Epoch {epoch}/{epochs}] test_ret={avg_ret:.1f}, success={success_rate:.1%}, "
                  f"prior_w={prior_weight:.4f}({'ON' if use_prior else 'OFF'}), time={elapsed:.0f}s")

            if epoch % save_freq == 0:
                save_path = os.path.join(log_dir, f"model_epoch{epoch}.pt")
                torch.save({
                    'epoch': epoch,
                    'ac_state_dict': ac.state_dict(),
                    'ac_target_state_dict': ac_target.state_dict(),
                    'pi_optimizer': pi_optimizer.state_dict(),
                    'q_optimizer': q_optimizer.state_dict(),
                    'prior_weight': prior_weight,
                    'replay_buffer_size': replay_buffer.size,
                }, save_path)
                print(f"  Saved checkpoint: {save_path}")

            logger.traj_rec.save_all(epoch)

    print(f"\n[TD3-Quad] Training complete! Total time: {time.time() - start_time:.0f}s")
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
    parser.add_argument('--task-mode', type=str, default='reach', choices=['reach', 'capture_repair'])
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--steps-per-epoch', type=int, default=4000)
    parser.add_argument('--hid', type=int, default=256)
    parser.add_argument('--l', type=int, default=2)
    parser.add_argument('--pi-lr', type=float, default=3e-4)
    parser.add_argument('--q-lr', type=float, default=3e-4)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-ep-len', type=int, default=50)
    parser.add_argument('--prior', action='store_true', default=True)
    parser.add_argument('--no-prior', dest='prior', action='store_false')
    parser.add_argument('--n-envs', type=int, default=1)
    parser.add_argument('--save-freq', type=int, default=10)
    parser.add_argument('--log-dir', type=str, default='runs/td3_quad')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    td3_quad(
        env_fn=lambda: gym.make(args.env),
        hidden_sizes=[args.hid] * args.l,
        seed=args.seed,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        pi_lr=args.pi_lr,
        q_lr=args.q_lr,
        batch_size=args.batch_size,
        max_ep_len=args.max_ep_len,
        use_prior=args.prior,
        task_mode='reach',
        log_dir=args.log_dir,
        resume_from=args.resume,
        n_envs=args.n_envs,
        save_freq=args.save_freq,
    )
