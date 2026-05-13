# 双智能体四臂架构实现方案

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将四臂 MARL SAC 从 4-agent (1 per arm, 6D action) 改造为 8-agent (2 per arm, 3D action per agent)，对齐 SpaceOctopus 架构，结合 GJM Prior 引导。

**Architecture:** 8个独立Actor（position agent 控制 joints 1-3，orientation agent 控制 joints 4-6）+ 1个共享Critic（224D global obs + 24D action）。Prior 注入时拆分为 position/orientation 两组，统一权重衰减。

**Tech Stack:** PyTorch, NumPy, MuJoCo (mujoco_py), Gym, SAC (off-policy CTDE)

---

## 文件结构

```
修改文件：
  RL_algorithms/Torch/MARL_SAC/core_quad.py      — 8-actor 网络结构
  RL_algorithms/Torch/MARL_SAC/sac_quad.py       — 训练循环改造
  utils/quad_arm_gjm_prior.py                     — prior 输出拆分
  EXPERIMENT_LOG.md                              — 实验记录更新
```

---

## Task 1: 创建 `core_quad.py` — 8-actor 双智能体网络

**文件:** Create: `RL_algorithms/Torch/MARL_SAC/core_quad.py`

- [ ] **Step 1: 创建文件，复制原有结构并添加 8-actor 类**

```python
"""
Multi-Agent Actor-Critic Networks for Quad-Arm CTDE — Dual-Agent (SpaceOctopus-style)
四臂双智能体 Actor-Critic 网络（每臂 2 个 Agent）

架构：
  - 8个独立 Actor（分散）：position agent (0,2,4,6) + orientation agent (1,3,5,7)
  - 1个共享 Critic（集中）：接收全局观测 (224D = 8×28D) + 联合动作 (24D = 8×3D)

Position Agent:  控制 joints 1-3 (shoulder_pan, shoulder_lift, elbow)，action limit ±2.0942
Orientation Agent: 控制 joints 4-6 (wrist_1, wrist_2, wrist_3)，action limit ±3.14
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


class DualAgentActor(nn.Module):
    """
    单个双智能体 Actor（Position + Orientation 合并为一个模块管理两条臂的一半）
    注意：这个类管理的是同一个 arm 的两个 agent
    但为了代码简洁，我们直接用 8 个独立 Actor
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
            logp_pi -= (2 * (np.log(2) - pi_action - F.softplus(-2 * pi_action))).sum(axis=-1)
        else:
            logp_pi = None

        pi_action = torch.tanh(pi_action)
        pi_action = self.act_limit * pi_action

        return pi_action, logp_pi


class SharedCritic(nn.Module):
    """共享双Q Critic：输入 global_obs(224D) + action(24D)"""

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
    四臂双智能体 CTDE Actor-Critic（SpaceOctopus 风格）
    - actors: nn.ModuleList of 8 SquashedGaussianMLPActors
      agents 0,2,4,6: position (joints 1-3, 3D action, limit ±2.0942)
      agents 1,3,5,7: orientation (joints 4-6, 3D action, limit ±3.14)
    - critic: SharedCritic (224D obs + 24D action)
    """

    def __init__(
        self,
        arm_obs_dim=28,
        num_agents=8,
        act_dim_per_agent=3,  # 3D per agent (position or orientation)
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
    ):
        super().__init__()
        self.arm_obs_dim = arm_obs_dim
        self.num_agents = num_agents
        self.act_dim_per_agent = act_dim_per_agent

        self.actors = nn.ModuleList([
            SquashedGaussianMLPActor(
                arm_obs_dim, act_dim_per_agent, hidden_sizes, activation,
                POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
            )
            for i in range(num_agents)
        ])

        total_act_dim = act_dim_per_agent * num_agents  # 8 * 3 = 24
        self.critic = SharedCritic(
            arm_obs_dim * num_agents, total_act_dim, hidden_sizes, activation
        )

    def act_i(self, obs_i, agent_idx, deterministic=False):
        if not isinstance(obs_i, torch.Tensor):
            obs_i = torch.as_tensor(obs_i, dtype=torch.float32)
        with torch.no_grad():
            a_i, _ = self.actors[agent_idx](obs_i, deterministic, False)
            return a_i.numpy()

    def act_all(self, obs_list, deterministic=False):
        """8个 agent 各自输出 3D action，拼接为 24D"""
        actions = []
        for i in range(self.num_agents):
            a_i = self.act_i(obs_list[i], i, deterministic)
            actions.append(a_i.flatten())
        return np.concatenate(actions)

    def get_q_values(self, global_obs, action):
        return self.critic(global_obs, action)


class SquashedGaussianMLPActor(nn.Module):
    """单 Agent Actor：obs_dim → act_dim，squashed gaussian 策略"""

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
            logp_pi -= (2 * (np.log(2) - pi_action - F.softplus(-2 * pi_action))).sum(axis=-1)
        else:
            logp_pi = None

        pi_action = torch.tanh(pi_action)
        pi_action = self.act_limit * pi_action

        return pi_action, logp_pi
```

- [ ] **Step 2: 运行语法检查**

Run: `python -c "import sys; sys.path.insert(0, 'RL_algorithms/Torch/MARL_SAC'); from core_quad import DualAgentActorCriticQuad, count_vars; ac = DualAgentActorCriticQuad(); print('OK, actors:', len(ac.actors), 'act_dim:', ac.act_dim_per_agent, 'critic in:', ac.critic.q1[0].in_features)"`
Expected: 类的基本结构正确，无语法错误

- [ ] **Step 3: 验证网络形状**

Run: `python -c "import sys; sys.path.insert(0, 'RL_algorithms/Torch/MARL_SAC'); import torch; from core_quad import DualAgentActorCriticQuad; ac = DualAgentActorCriticQuad(); obs8 = [torch.randn(28) for _ in range(8)]; act = ac.act_all(obs8); print('act shape:', act.shape)"` (should be (24,))
Expected: `act shape: torch.Size([24])`

- [ ] **Step 4: 提交**

```bash
git add RL_algorithms/Torch/MARL_SAC/core_quad.py
git commit -m "feat: add 8-agent dual architecture (pos+ori per arm)"
```

---

## Task 2: 改造 `quad_arm_gjm_prior.py` — Prior 输出拆分

**文件:** Modify: `utils/quad_arm_gjm_prior.py`

- [ ] **Step 1: 在 `QuadArmGJMPrior` 类中添加 `compute_prior_action_per_agent` 方法**

在 `compute_prior_action` 方法后添加：

```python
    def compute_prior_action_per_agent(
        self,
        sim,
        goal_positions: np.ndarray,
        grasp_state=None,
    ) -> np.ndarray:
        """
        计算四臂先验动作（24D），按 agent 顺序排列：
        [pos0(3D), ori0(3D), pos1(3D), ori1(3D), pos2(3D), ori2(3D), pos3(3D), ori3(3D)]

        与 compute_prior_action() 的区别：
          compute_prior_action:    [arm0_j1-3, arm0_j4-6, arm1_j1-3, arm1_j4-6, ...] (按臂组织)
          compute_prior_action_per_agent: [pos0, ori0, pos1, ori1, ...] (按 agent 组织)

        Args:
            sim: MjSim
            goal_positions: (4, 3) 每条臂的目标位置
            grasp_state: list of bool, True表示该臂已抓取（输出零动作）
        Returns: (24,) 8个 agent 的先验动作
        """
        actions_per_agent = []
        for i in range(4):
            suffix = self.ARM_SUFFIXES[i]
            # 只有前两个臂（侧臂）可能被抓取
            if grasp_state is not None and i < len(grasp_state) and grasp_state[i]:
                pos_prior = np.zeros(3)
                ori_prior = np.zeros(3)
            else:
                u_arm = self.compute_single_arm_prior(sim, i, goal_positions[i])
                pos_prior = u_arm[:3]    # joints 1-3
                ori_prior = u_arm[3:6]  # joints 4-6
            actions_per_agent.append(pos_prior)
            actions_per_agent.append(ori_prior)
        return np.concatenate(actions_per_agent)
```

- [ ] **Step 2: 验证方法存在**

Run: `python -c "from utils.quad_arm_gjm_prior import QuadArmGJMPrior; p = QuadArmGJMPrior(); print('method exists:', hasattr(p, 'compute_prior_action_per_agent'))"`
Expected: `method exists: True`

- [ ] **Step 3: 提交**

```bash
git add utils/quad_arm_gjm_prior.py
git commit -m "feat: add compute_prior_action_per_agent method for dual-agent split"
```

---

## Task 3: 改造 `sac_quad.py` — 8-agent 训练循环

**文件:** Modify: `RL_algorithms/Torch/MARL_SAC/sac_quad.py`

核心改动点：

1. **Actor-Critic 初始化**: `MultiAgentActorCriticQuad` → `DualAgentActorCriticQuad`，参数更新
2. **`split_obs`**: 97D → 8 × 28D（每臂拆分为 position + orientation）
3. **动作获取**: 8 个 agent 分别输出 3D，拼接为 24D
4. **Prior 注入**: 使用 `compute_prior_action_per_agent()` 拆分 prior
5. **Target entropy**: 6 → 3（per 3D action）
6. **Critic 输入**: 112D → 224D global obs

### 3.1 修改 import 和网络初始化（约 line 39）

将 `from core_quad import MultiAgentActorCriticQuad` 改为：

```python
from core_quad import DualAgentActorCriticQuad
```

### 3.2 修改 `marl_sac_quad` 函数签名（约 line 143）

- `num_arms=4` → `num_agents=8`
- `act_dim_per_arm=6` → `act_dim_per_agent=3`
- `arm_obs_dim=28` 保持
- `num_arms` 在函数内重新计算：`num_arms = num_agents // 2`

### 3.3 修改网络初始化（约 line 211）

```python
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=arm_obs_dim,
        num_agents=num_agents,
        act_dim_per_agent=act_dim_per_agent,
        hidden_sizes=hidden_sizes,
    )
    # global_obs_dim: 8 * 28 = 224
    global_obs_dim = arm_obs_dim * num_agents
```

### 3.4 修改 `split_obs` 函数（约 line 52）

替换整个 `split_obs` 函数，实现 8 个 agent 的观测拆分：

```python
def split_obs(obs, task_mode="reach"):
    """
    将 97D 全局观测拆分为 8 个 28D agent 观测
    agents 0,2,4,6: position agent (joints 1-3)
    agents 1,3,5,7: orientation agent (joints 4-6)

    每臂局部观测（28D）：
      [0:7]   base_qpos
      [7:13]  arm_i_qpos (joints 1-6)
      [13:19] arm_i_qvel (joints 1-6)
      [19:22] tip_i_pos
      [22:25] tip_i_vel
      [25:28] goal_i

    返回：8 个 28D 观测数组的列表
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

    # 每臂 2 个观测（position + orientation），共 8 个
    obs_list = []
    for i in range(4):
        arm_obs = np.concatenate([
            base_qpos,
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],
            obs[goal_offsets[i][0]:goal_offsets[i][1]],
        ])  # 28D
        # 每臂两个 agent 共享同一观测
        obs_list.append(arm_obs)   # position agent (i*2)
        obs_list.append(arm_obs)   # orientation agent (i*2+1)

    return obs_list  # 8 个 28D 数组
```

### 3.5 修改 `_batch_split_obs`（约 line 286）

```python
    def _batch_split_obs(obs_batch):
        """将 (B, 97D) 拆分为 8 个 (B, 28D)"""
        batch_list = [[] for _ in range(num_agents)]  # 8 个 agent
        for i in range(obs_batch.shape[0]):
            obs_list_i = split_obs(obs_batch[i], task_mode)
            for j in range(num_agents):
                batch_list[j].append(obs_list_i[j])
        return [torch.as_tensor(np.array(batch_list[j]), dtype=torch.float32)
                for j in range(num_agents)]
```

### 3.6 修改 `compute_loss_q`（约 line 296）

循环数 `num_arms` → `num_agents`（8）：

```python
        with torch.no_grad():
            next_actions = []
            next_logps = []
            for j in range(num_agents):  # 8 个 agent
                a_j, logp_j = ac_target.actors[j](next_obs_t_list[j])
                next_actions.append(a_j)
                next_logps.append(logp_j)
            next_action = torch.cat(next_actions, dim=1)
            next_logp = sum(next_logps)
```

### 3.7 修改 `compute_loss_pi`（约 line 330）

循环数 `num_arms` → `num_agents`：

```python
        actions = []
        logps = []
        for j in range(num_agents):  # 8 个 agent
            a_j, logp_j = ac.actors[j](obs_t_list[j])
            actions.append(a_j)
            logps.append(logp_j)
        action = torch.cat(actions, dim=1)
        logp = sum(logps)
```

### 3.8 修改 `get_action`（约 line 450）

```python
    def get_action(obs, deterministic=False):
        """获取 24D 动作：8 个 RL agent + Prior 混合"""
        obs_list = split_obs(obs, task_mode)

        # 任务分配（仅 position agent 需要分配）
        assignment = get_assignment(obs)
        goals = extract_goals(obs, task_mode)
        assigned_goals = assignment @ goals  # (4, 3)

        # RL 策略：8 个独立 Agent
        rl_actions = []
        for i in range(num_agents):
            obs_i = obs_list[i].copy()
            arm_idx = i // 2
            agent_type = i % 2  # 0=pos, 1=ori

            # Position agent: 用 assigned goal 替换
            if agent_type == 0 and assignment_method != "none":
                obs_i[25:28] = assigned_goals[arm_idx]

            obs_i_t = torch.as_tensor(obs_i, dtype=torch.float32).unsqueeze(0)
            a_i = ac.actors[i](obs_i_t, deterministic, False)[0].detach().numpy().flatten()
            rl_actions.append(a_i)
        rl_action = np.concatenate(rl_actions)  # 24D

        if use_prior:
            grasp_state = None
            if task_mode == "capture_repair" and len(obs) >= 119:
                grasp_state = [bool(obs[117]), bool(obs[118])]

            # 使用新的 per-agent prior 方法
            prior_action = prior.compute_prior_action_per_agent(
                env.sim, assigned_goals, grasp_state=grasp_state
            )
            # 归一化 prior 到各 agent 的动作范围
            act_limits = [POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT for i in range(8)]
            prior_normalized = np.zeros(24)
            for i in range(8):
                prior_i = prior_action[i * 3:(i + 1) * 3]
                scale = np.max(np.abs(prior_i)) + 1e-6
                prior_normalized[i * 3:(i + 1) * 3] = prior_i * (act_limits[i] / scale)

            action = prior_weight * rl_action + (1 - prior_weight) * prior_normalized
        else:
            action = rl_action

        return np.clip(action, env.action_space.low, env.action_space.high)
```

**注意：** `POS_ACT_LIMIT` 和 `ORI_ACT_LIMIT` 需要 import，从 `core_quad` 导入：
```python
from core_quad import POS_ACT_LIMIT, ORI_ACT_LIMIT, DualAgentActorCriticQuad
```

### 3.9 修改 Alpha target entropy（约 line 251）

```python
    target_entropy = -act_dim_per_agent  # -3 per 3D action agent (was -6 for 6D)
```

### 3.10 修改 alpha 更新循环（约 line 409）

循环数 `num_arms` → `num_agents`：

```python
        logps_for_alpha = []
        for j in range(num_agents):
            _, logp_j = ac.actors[j](obs_t_list[j])
            logps_for_alpha.append(logp_j)
```

### 3.11 修改命令行参数（可选，保持向后兼容）

```bash
# 旧用法（4-agent, 6D/action）:
python sac_quad.py --env SpaceRobotQuadArm-v0 --no-prior --epochs 3

# 新用法（8-agent, 3D/action）:
python sac_quad.py --env SpaceRobotQuadArm-v0 --no-prior --epochs 3 --log-dir runs/dual_agent_smoke
```

- [ ] **Step 1: 修改 import 行**

在 sac_quad.py 顶部：
- 将 `from core_quad import MultiAgentActorCriticQuad, count_vars` 改为 `from core_quad import DualAgentActorCriticQuad, count_vars, POS_ACT_LIMIT, ORI_ACT_LIMIT`

- [ ] **Step 2: 修改 split_obs 函数**

用 Task 3.4 的完整实现替换原有 `split_obs` 函数。

- [ ] **Step 3: 修改 marl_sac_quad 签名和内部引用**

- 函数签名：将 `num_arms=4, act_dim_per_arm=6` 改为 `num_agents=8, act_dim_per_agent=3`
- 网络初始化：将 `MultiAgentActorCriticQuad` 改为 `DualAgentActorCriticQuad`
- `global_obs_dim = arm_obs_dim * num_agents`（112 → 224）
- `total_act_dim = act_dim_per_agent * num_agents`（24 保持）

- [ ] **Step 4: 修改 get_action 函数**

用 Task 3.8 的实现替换 `get_action` 函数。

- [ ] **Step 5: 修改 alpha 目标**

`target_entropy = -act_dim_per_agent`（-3）

- [ ] **Step 6: 运行 smoke test**

```bash
cd /workspace/backup/spacerobot
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --no-prior \
    --epochs 3 \
    --log-dir runs/dual_agent_smoke
```

Expected:
- 无 crash
- Loss_Q < 1000
- Alpha ~1.0
- 8 actors initialized

- [ ] **Step 7: 提交**

```bash
git add RL_algorithms/Torch/MARL_SAC/sac_quad.py
git commit -m "feat: migrate to 8-agent dual architecture in training loop"
```

---

## Task 4: Smoke test 验证

**文件:** 直接在 `runs/dual_agent_smoke` 验证

- [ ] **Step 1: 带 Prior 的 smoke test**

```bash
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --prior \
    --epochs 3 \
    --log-dir runs/dual_agent_smoke_prior
```

Expected: Prior 权重正确注入，无 NaN

- [ ] **Step 2: 确认 prior_action_per_agent 输出形状**

在 smoke test 中临时加打印：
```python
# 在 get_action 中 prior 分支内添加
print(f"  prior_action shape: {prior_action.shape}, prior_action[:6]: {prior_action[:6]}")
```
预期: `prior_action shape: (24,)`, `prior_action[:6]` 含 2 个 3D 向量

- [ ] **Step 3: 提交 smoke test 结果**

```bash
git add EXPERIMENT_LOG.md
git commit -m "docs: update experiment log with dual-agent smoke test results"
```

---

## Task 5: 启动正式 M1/M2 训练

- [ ] **Step 1: 更新 EXPERIMENT_LOG.md**

更新实验配置部分，说明新架构参数：
- Agent 数：8（position + orientation per arm）
- 每 agent action: 3D
- Prior: 每 agent 分别注入 position/orientation prior
- 其他参数不变

- [ ] **Step 2: 提交实验记录**

```bash
git add EXPERIMENT_LOG.md
git commit -m "docs: update experiment config for 8-agent dual architecture"
```

- [ ] **Step 3: 启动 M1（无 Prior）训练后台运行**

```bash
cd /workspace/backup/spacerobot
nohup python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --no-prior \
    --epochs 5000 \
    --steps-per-epoch 4000 \
    --max-ep-len 50 \
    --pi-lr 1e-3 \
    --q-lr 5e-4 \
    --batch-size 128 \
    --log-dir runs/reach_M1_v2 > runs/reach_M1_v2/train.log 2>&1 &
echo "M1 PID: $!"
```

- [ ] **Step 4: 启动 M2（Prior）训练后台运行**

```bash
cd /workspace/backup/spacerobot
nohup python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --prior \
    --epochs 5000 \
    --steps-per-epoch 4000 \
    --max-ep-len 50 \
    --pi-lr 1e-3 \
    --q-lr 5e-4 \
    --batch-size 128 \
    --log-dir runs/reach_M2_v2 > runs/reach_M2_v2/train.log 2>&1 &
echo "M2 PID: $!"
```

---

## 自我审查清单

- [ ] `core_quad.py` 中 8 个 actor 的 act_limit 正确（pos: ±2.0942, ori: ±3.14）
- [ ] `split_obs` 返回 8 个观测（每臂 2 个共享同一 28D 观测）
- [ ] `compute_prior_action_per_agent` 输出 24D，排列为 `[pos0, ori0, pos1, ori1, ...]`
- [ ] `get_action` 中 prior 归一化到各 agent 的 act_limit
- [ ] `target_entropy = -3`（每个 3D action agent）
- [ ] Critic 输入 224D global obs + 24D action
- [ ] Smoke test 3 epochs 无 crash，Loss_Q 稳定
- [ ] EXPERIMENT_LOG.md 已更新

---

## 关键索引速查

| 修改位置 | 行号（约） | 内容 |
|---------|----------|------|
| import | line 39 | 添加 POS_ACT_LIMIT, ORI_ACT_LIMIT |
| split_obs | line 52 | 改为 8 × 28D 拆分 |
| 函数签名 | line 143 | num_agents=8, act_dim_per_agent=3 |
| 网络初始化 | line 211 | DualAgentActorCriticQuad |
| global_obs_dim | line 205 | arm_obs_dim * num_agents |
| target_entropy | line 251 | -act_dim_per_agent |
| _batch_split_obs | line 286 | num_agents 循环 |
| compute_loss_q | line 296 | num_agents 循环 |
| compute_loss_pi | line 330 | num_agents 循环 |
| get_action | line 450 | 8-agent RL + prior 拆分 |
| alpha 循环 | line 409 | num_agents 循环 |