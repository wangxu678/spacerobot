"""
Multi-Agent Actor-Critic Networks for Quad-Arm CTDE (Centralized Training, Decentralized Execution)
四臂分散执行-集中训练 Actor-Critic 网络

架构：
  - 4个独立 Actor（分散）：每个臂仅接收28D局部观测，输出6D动作
  - 1个共享 Critic（集中）：接收全局观测拼接（o1⊕o2⊕o3⊕o4）+ 联合动作（a1⊕a2⊕a3⊕a4）

观测空间设计：
  每臂局部观测（28D）：
    [0:7]   base qpos (x,y,z + quaternion)
    [7:13]  arm_i qpos (6 joints)
    [13:19] arm_i qvel (6 joints)
    [19:22] arm_i tip position
    [22:25] arm_i tip velocity
    [25:28] arm_i goal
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
    """单臂SAC Actor：28D obs → 6D action"""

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
    """共享双Q Critic：输入 global_obs(4*28D) + action(24D)"""

    def __init__(self, global_obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        input_dim = global_obs_dim + act_dim
        self.q1 = mlp([input_dim] + list(hidden_sizes) + [1], activation)
        self.q2 = mlp([input_dim] + list(hidden_sizes) + [1], activation)

    def forward(self, global_obs, act):
        x = torch.cat([global_obs, act], dim=-1)
        return torch.squeeze(self.q1(x), -1), torch.squeeze(self.q2(x), -1)


class MultiAgentActorCriticQuad(nn.Module):
    """
    四臂 CTDE Actor-Critic
    - actors: nn.ModuleList of 4 SquashedGaussianMLPActors
    - critic: SharedCritic
    """

    def __init__(
        self,
        arm_obs_dim=28,
        num_arms=4,
        act_dim_per_arm=6,
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
    ):
        super().__init__()
        self.arm_obs_dim = arm_obs_dim
        self.num_arms = num_arms
        self.act_dim_per_arm = act_dim_per_arm
        act_limit = 2.0942

        self.actors = nn.ModuleList([
            SquashedGaussianMLPActor(
                arm_obs_dim, act_dim_per_arm, hidden_sizes, activation, act_limit
            )
            for _ in range(num_arms)
        ])

        total_act_dim = act_dim_per_arm * num_arms
        self.critic = SharedCritic(
            arm_obs_dim * num_arms, total_act_dim, hidden_sizes, activation
        )

    def act_i(self, obs_i, arm_idx, deterministic=False):
        if not isinstance(obs_i, torch.Tensor):
            obs_i = torch.as_tensor(obs_i, dtype=torch.float32)
        with torch.no_grad():
            a_i, _ = self.actors[arm_idx](obs_i, deterministic, False)
            return a_i.numpy()

    def act_all(self, obs_list, deterministic=False):
        actions = []
        for i in range(self.num_arms):
            a_i = self.act_i(obs_list[i], i, deterministic)
            actions.append(a_i.flatten())
        return np.concatenate(actions)

    def get_q_values(self, global_obs, action):
        return self.critic(global_obs, action)
