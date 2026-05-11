"""
Multi-Agent Actor-Critic Networks for CTDE (Centralized Training, Decentralized Execution)
集中训练-分散执行的多智能体Actor-Critic网络

架构：
  - Actor（分散）：每个臂独立的SquashedGaussianMLPActor，仅接收本臂观测
  - Critic（集中）：共享的Q网络，接收全局观测拼接（o1 ⊕ o2）+ 联合动作（a1 ⊕ a2）

参考：
  - SpaceOctopus (2403.08219, IROS 2024): 分散式MARL空间机器人
  - SAC (Spinning Up): SquashedGaussianMLPActor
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


class SquashedGaussianMLPActor(nn.Module):
    """
    单臂SAC Actor网络（与标准SAC一致）
    输入：本臂观测 o_i
    输出：动作 a_i（tanh squashed Gaussian）
    """

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation, act_limit):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes), activation, activation)
        self.mu_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.log_std_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.act_limit = act_limit

    def forward(self, obs, deterministic=False, with_logprob=True):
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
            logp_pi -= (2 * (np.log(2) - pi_action - F.softplus(-2 * pi_action))).sum(axis=1)
        else:
            logp_pi = None

        pi_action = torch.tanh(pi_action)
        pi_action = self.act_limit * pi_action

        return pi_action, logp_pi


class SharedCritic(nn.Module):
    """
    共享Critic网络（集中训练）
    输入：全局观测拼接 (o1 ⊕ o2) + 联合动作 (a1 ⊕ a2)
    输出：Q值

    双Q网络结构，取最小值防止过估计
    """

    def __init__(self, global_obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        input_dim = global_obs_dim + act_dim
        self.q1 = mlp([input_dim] + list(hidden_sizes) + [1], activation)
        self.q2 = mlp([input_dim] + list(hidden_sizes) + [1], activation)

    def forward(self, global_obs, act):
        """
        Args:
            global_obs: (batch, global_obs_dim) 全局观测拼接
            act: (batch, act_dim) 联合动作
        Returns:
            q1, q2: 各一个Q值估计
        """
        x = torch.cat([global_obs, act], dim=-1)
        return torch.squeeze(self.q1(x), -1), torch.squeeze(self.q2(x), -1)


class MultiAgentActorCritic(nn.Module):
    """
    多智能体Actor-Critic（CTDE架构）

    - pi1: 臂1 Actor（输入o1，输出a1）
    - pi2: 臂2 Actor（输入o2，输出a2）
    - critic: 共享Critic（输入o1⊕o2 + a1⊕a2，输出Q值）
    """

    def __init__(
        self,
        arm_obs_dim,
        global_obs_dim,
        act_dim_per_arm,
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
    ):
        super().__init__()

        self.arm_obs_dim = arm_obs_dim
        self.act_dim_per_arm = act_dim_per_arm
        act_limit = 2.0942  # 从env获取的最大动作值

        # 分散的Actor（每个臂一个）
        self.pi1 = SquashedGaussianMLPActor(
            arm_obs_dim, act_dim_per_arm, hidden_sizes, activation, act_limit
        )
        self.pi2 = SquashedGaussianMLPActor(
            arm_obs_dim, act_dim_per_arm, hidden_sizes, activation, act_limit
        )

        # 集中的Critic（共享）
        total_act_dim = act_dim_per_arm * 2
        self.critic = SharedCritic(
            global_obs_dim, total_act_dim, hidden_sizes, activation
        )

    def act1(self, obs1, deterministic=False):
        """臂1的分散执行"""
        with torch.no_grad():
            a1, _ = self.pi1(obs1, deterministic, False)
            return a1.numpy()

    def act2(self, obs2, deterministic=False):
        """臂2的分散执行"""
        with torch.no_grad():
            a2, _ = self.pi2(obs2, deterministic, False)
            return a2.numpy()

    def act(self, obs1, obs2, deterministic=False):
        """双臂联合执行"""
        a1 = self.act1(obs1, deterministic)
        a2 = self.act2(obs2, deterministic)
        return np.concatenate([a1, a2])

    def get_q_values(self, global_obs, action):
        """获取Critic的Q值估计"""
        return self.critic(global_obs, action)
