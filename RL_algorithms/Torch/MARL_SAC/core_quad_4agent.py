"""
Multi-Agent Actor-Critic Networks for Quad-Arm CTDE — 4-Agent Variant
四臂 4-Agent Actor-Critic 网络（每侧臂 2 个 Agent：position + orientation）

架构：
  - 4个独立 Actor（分散）：agent 0,2 = position (joints 1-3), agent 1,3 = orientation (joints 4-6)
  - 1个共享 Critic（集中）：接收全局观测 (4×obs_dim D) + 联合动作 (12D = 4×3D)

Position Agent:   控制 joints 1-3 (shoulder_pan, shoulder_lift, elbow)，action limit ±2.0942
Orientation Agent: 控制 joints 4-6 (wrist_1, wrist_2, wrist_3)，action limit ±3.14

这是 core_quad.py 的 4-agent 副本。与原版的区别：
  - num_agents 默认值 8 → 4
  - 所有 8-agent 注释/文档已更新
  - 移除 agent 4-7 (顶臂) 相关逻辑
  - 网络结构本身通过 num_agents 参数化，无需其他改动
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


def count_vars(module):
    return sum([np.prod(p.shape) for p in module.parameters()])


LOG_STD_MAX = 2
LOG_STD_MIN = -20

# Position agent: joints 1-3, action limit ±2.0942
POS_ACT_LIMIT = 2.0942
# Orientation agent: joints 4-6, action limit ±3.14
ORI_ACT_LIMIT = 3.14


class SquashedGaussianMLPActor(nn.Module):
    """单 Agent Actor（SAC）：obs_dim → act_dim，squashed gaussian 策略"""

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation, act_limit):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes), activation, activation)
        self.mu_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.log_std_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.act_limit = act_limit

    def forward(self, obs, deterministic=False, with_logprob=True, return_mu=False):
        net_out = self.net(obs)
        mu = self.mu_layer(net_out)
        log_std = self.log_std_layer(net_out)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)

        pi_distribution = Normal(mu, std)
        if deterministic:
            pi_action = mu
        else:
            pi_action = pi_distribution.rsample()

        if with_logprob:
            logp_pi = pi_distribution.log_prob(pi_action).sum(axis=-1)
            logp_pi -= (2 * (np.log(2) - pi_action - F.softplus(-2 * pi_action))).sum(axis=-1)
        else:
            logp_pi = None

        pi_action = torch.tanh(pi_action)
        pi_action = self.act_limit * pi_action

        if return_mu:
            mu_squashed = self.act_limit * torch.tanh(mu)
            return pi_action, logp_pi, mu_squashed

        return pi_action, logp_pi


class DeterministicMLPActor(nn.Module):
    """单 Agent Actor（TD3）：obs_dim → act_dim，确定性策略"""

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation, act_limit):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes), activation, activation)
        self.mu_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.act_limit = act_limit

    def forward(self, obs):
        net_out = self.net(obs)
        mu = self.mu_layer(net_out)
        mu = torch.tanh(mu) * self.act_limit
        return mu


class SharedCritic(nn.Module):
    """共享双Q Critic：输入 critic observation + action。"""

    def __init__(self, global_obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        input_dim = global_obs_dim + act_dim
        self.q1 = mlp([input_dim] + list(hidden_sizes) + [1], activation)
        self.q2 = mlp([input_dim] + list(hidden_sizes) + [1], activation)

    def forward(self, global_obs, act):
        x = torch.cat([global_obs, act], dim=-1)
        return torch.squeeze(self.q1(x), -1), torch.squeeze(self.q2(x), -1)


class DualAgentActorCriticQuad(nn.Module):
    """
    四臂 4-Agent CTDE Actor-Critic
    - actors: nn.ModuleList of 4 SquashedGaussianMLPActors
      agents 0,2: position (joints 1-3, 3D action, limit ±2.0942)
      agents 1,3: orientation (joints 4-6, 3D action, limit ±3.14)
    - critic: SharedCritic (4×obs_dim D obs + 12D action)
    """

    def __init__(
        self,
        arm_obs_dim=28,
        num_agents=4,
        act_dim_per_agent=3,
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
        residual_act_scale=1.0,
        critic_extra_dim=0,
    ):
        super().__init__()
        self.arm_obs_dim = arm_obs_dim
        self.num_agents = num_agents
        self.act_dim_per_agent = act_dim_per_agent
        self.critic_extra_dim = critic_extra_dim

        pos_limit = POS_ACT_LIMIT * residual_act_scale
        ori_limit = ORI_ACT_LIMIT * residual_act_scale
        self.actors = nn.ModuleList([
            SquashedGaussianMLPActor(
                arm_obs_dim, act_dim_per_agent, hidden_sizes, activation,
                pos_limit if i % 2 == 0 else ori_limit
            )
            for i in range(num_agents)
        ])

        total_act_dim = act_dim_per_agent * num_agents  # 4 * 3 = 12
        self.critic = SharedCritic(
            arm_obs_dim * num_agents + critic_extra_dim, total_act_dim, hidden_sizes, activation
        )

    def act_i(self, obs_i, agent_idx, deterministic=False):
        if not isinstance(obs_i, torch.Tensor):
            obs_i = torch.as_tensor(obs_i, dtype=torch.float32)
        with torch.no_grad():
            a_i, _ = self.actors[agent_idx](obs_i, deterministic, False)
            return a_i.numpy()

    def act_all(self, obs_list, deterministic=False):
        """4个 agent 各自输出 3D action，拼接为 12D"""
        actions = []
        for i in range(self.num_agents):
            a_i = self.act_i(obs_list[i], i, deterministic)
            actions.append(a_i.flatten())
        return np.concatenate(actions)

    def get_q_values(self, global_obs, action):
        return self.critic(global_obs, action)


class DualAgentTD3Quad(nn.Module):
    """
    TD3 四臂双智能体网络
    - actors: 8 个确定性 Actor（DeterministicMLPActor）
    - critic: 共享 Twin-Q
    - actor_target: 8 个目标 Actor
    - critic_target: 共享目标 Twin-Q
    """

    def __init__(
        self,
        arm_obs_dim=28,
        num_agents=4,
        act_dim_per_agent=3,
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
    ):
        super().__init__()
        self.arm_obs_dim = arm_obs_dim
        self.num_agents = num_agents
        self.act_dim_per_agent = act_dim_per_agent

        # Actors
        self.actors = nn.ModuleList([
            DeterministicMLPActor(
                arm_obs_dim, act_dim_per_agent, hidden_sizes, activation,
                POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
            )
            for i in range(num_agents)
        ])

        # Target actors
        self.actor_targets = nn.ModuleList([
            DeterministicMLPActor(
                arm_obs_dim, act_dim_per_agent, hidden_sizes, activation,
                POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
            )
            for i in range(num_agents)
        ])
        # 初始化 target 网络与主网络相同
        for p, pt in zip(self.actors.parameters(), self.actor_targets.parameters()):
            pt.data.copy_(p.data)

        total_act_dim = act_dim_per_agent * num_agents

        # Critic 和 target critic
        self.critic = SharedCritic(arm_obs_dim * num_agents, total_act_dim, hidden_sizes, activation)
        self.critic_target = SharedCritic(arm_obs_dim * num_agents, total_act_dim, hidden_sizes, activation)
        # 初始化 target critic
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(p.data)

    def act_i(self, obs_i, agent_idx):
        """确定性策略：返回 mu (无 logprob)"""
        if not isinstance(obs_i, torch.Tensor):
            obs_i = torch.as_tensor(obs_i, dtype=torch.float32)
        with torch.no_grad():
            return self.actors[agent_idx](obs_i).numpy()

    def act_all(self, obs_list, deterministic=False):
        """8 个 agent 各自输出 3D，拼接为 24D"""
        actions = []
        for i in range(self.num_agents):
            a_i = self.act_i(obs_list[i], i)
            actions.append(a_i.flatten())
        return np.concatenate(actions)

    def get_q_values(self, global_obs, action):
        return self.critic(global_obs, action)

    def get_target_q_values(self, global_obs, action):
        return self.critic_target(global_obs, action)