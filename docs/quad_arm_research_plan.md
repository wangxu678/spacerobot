# 自适应任务分配引导的多臂空间机器人协调控制
## Task-Adaptive Multi-Arm Coordination for Free-Floating Space Robot Manipulation

---

## 一、论文基本信息

| 项目 | 内容 |
|------|------|
| **研究主题** | 面向多臂自由漂浮空间机器人的自适应任务分配与协同控制 |
| **目标期刊** | IEEE Robotics and Automation Letters (RAL) / IROS |
| **发表级别** | Q2 |
| **算法基础** | CTDE-MARL + GJM先验策略 + 自适应任务分配层 |
| **实验平台** | Mujoco仿真（四臂环境）+ 气浮卫星真机（规划） |

---

## 二、问题定义与研究动机

### 2.1 问题背景

自由漂浮空间机器人是多自由度的复杂系统，其控制面临三大挑战：

1. **高维动作空间**：多臂协同的动作空间随臂数线性增长，纯RL从零探索效率极低
2. **动态耦合**：机械臂运动与卫星base相互耦合（动量守恒），单臂操作会影响整体姿态
3. **任务分配**：多条臂如何分配目标？随机分配？固定分配？还是自适应？

现有工作（如 SpaceOctopus、EfficientLPT）均聚焦于**固定任务分配**下的协调控制，未解决"谁来做什么"的问题。

### 2.2 核心问题

> **给定 N 条机械臂和 M 个目标点（通常 N=M），如何让每条臂自主选择最优目标，实现协同到达？**

这个问题在双臂场景下不突出（双臂各负责一个目标，几乎没有分配自由度），但到了四臂：
- 4条臂 × 4个目标，有 `4! = 24` 种可能的分配方式
- 不同安装位置的臂有不同的运动学约束，最优分配取决于当前位姿
- **任务分配本身就是决策的一部分**

### 2.3 研究价值

1. **工程价值**：真实空间机器人场景中，多机械臂协同操作多个载荷是常态
2. **学术价值**：首次在MARL框架下将**任务分配**作为显式决策变量
3. **发表价值**：RAL/IROS审稿人喜欢"解决真实问题"的工作，任务分配是多臂机器人领域的开放问题

---

## 三、现有工作基础与可复用代码

### 3.1 已完成模块（可直接复用）

| 模块 | 文件 | 功能 | 状态 |
|------|------|------|------|
| GJM先验策略 | `utils/inverse_kinematics.py` | 物理引导的关节速度指令 | ✅ 已实现 |
| CTDE MARL框架 | `RL_algorithms/Torch/MARL_SAC/core_marl.py` | 双臂Actor-Critic网络 | ✅ 已实现 |
| 训练主循环 | `RL_algorithms/Torch/MARL_SAC/sac_marl.py` | Prior + SAC训练 | ✅ 已实现 |
| 四臂仿真环境 | `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` | Mujoco四臂环境 | ✅ 已实现 |
| 四臂XML模型 | `assets/spacerobot/spacerobot_quadarm.xml` | 四臂机器人模型 | ✅ 已实现 |
| 域随机化 | `utils/domain_randomization.py` | sim-to-real参数随机化 | ✅ 已实现 |

### 3.2 现有双臂MARL架构

```
当前双臂架构（可扩展到四臂）：
┌──────────────────────────────────────────────────┐
│  Global Obs (55D)                                 │
│  ├── base_qpos (7)                                │
│  ├── arm1_qpos (6), arm2_qpos (6)                 │
│  ├── base_qvel (6), arm1_qvel (6), arm2_qvel (6)  │
│  ├── tip1_pos (3), tip2_pos (3)                   │
│  ├── tip1_vel (3), tip2_vel (3)                   │
│  └── goal1 (3), goal2 (3)                         │
└──────────────────────────────────────────────────┘
                    ↓
              split_obs()
                    ↓
        ┌───────────┴───────────┐
        ↓                       ↓
   Arm1 Obs (28D)         Arm2 Obs (28D)
   ├── base_qpos (7)       ├── base_qpos (7)
   ├── arm1_qpos (6)       ├── arm2_qpos (6)
   ├── arm1_qvel (6)       ├── arm2_qvel (6)
   ├── tip1_pos (3)        ├── tip2_pos (3)
   ├── tip1_vel (3)        ├── tip2_vel (3)
   └── goal1 (3)           └── goal2 (3)
        ↓                       ↓
   Actor πθ1            Actor πθ2
   (28D→6D)             (28D→6D)
        ↓                       ↓
        └───────────┬───────────┘
                    ↓
         Critic Q(o1⊕o2, a1⊕a2)
         (56D global obs + 12D action)
```

**现有Prior策略**：
- `DualArmGJMPrior.compute_prior_action()` 返回12D关节速度
- 混合策略：`a = α·πθ(a|o) + (1-α)·u_prior`
- Prior来自GJM逆运动学，独立计算每条臂的关节速度

---

## 四、核心创新点

### 创新点1：任务感知的先验策略（Task-Aware Prior）

**一句话概括**：GJM先验策略从"只算IK"升级为"先推荐最优分配，再算IK"，让先验从一开始就知道该做什么。

**现有Prior的问题**：
```python
# 当前：先验不知道该分配给谁
prior_action = gjm.compute_prior_from_obs(obs)  # 输出12D，假设arm1→goal1, arm2→goal2
# 但如果物理上arm1更适合去goal2呢？先验无法判断
```

**改进后的Task-Aware Prior**：
```python
# 新：先验可以推荐分配方案
class TaskAwareGJMPrior:
    def recommend_assignment(self, obs, goals):
        """基于运动学可达性推荐最优分配
        输入: 4条臂的当前位置, 4个目标位置
        输出: 分配矩阵 + 每条臂的先验动作
        """
        scores = self._compute_reachability_scores(obs, goals)
        assignment = self._hungarian_matching(scores)  # 最优二分图匹配
        prior_actions = self._compute_prior_per_arm(obs, assignment)
        return assignment, prior_actions
```

**创新点2：分层MARL架构（分配层 + 协调层）**

**一句话概括**：将任务分配作为独立决策层，在MARL之上增加一个轻量级的分配网络，实现"先选目标，再做动作"的分层决策。

**架构设计**：
```
┌─────────────────────────────────────────────────────────────┐
│                    分层多智能体决策架构                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────────────────────────────┐    │
│  │           Layer 1: 任务分配层（Task Assignment）     │    │
│  │  输入: 全局状态 o + 所有目标位置 g_1,...,g_4          │    │
│  │  输出: 分配矩阵 A (4×4)，A[i,j]=1 表示臂i→目标j      │    │
│  │  方式: 轻量级MLP + Hungarian匹配（可微）               │    │
│  └─────────────────────────┬───────────────────────────┘    │
│                            ↓                                 │
│  ┌─────────────────────────────────────────────────────┐    │
│  │        Layer 2: 协调控制层（Coordination Control）   │    │
│  │  输入: 分配后每条臂的(观测, 目标)                      │    │
│  │  输出: 每条臂的关节动作 a_i = π_i(o_i | g_assigned)   │    │
│  │  方式: CTDE-MARL（现有框架扩展）                      │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**创新点3：分配感知的奖励塑造（Assignment-Aware Reward Shaping）**

**一句话概括**：奖励不仅衡量"到达目标的距离"，还衡量"分配的合理性"。

**奖励函数**：
```
r_total = r_reach + r_sync + r_assignment + r_smooth

其中:
r_reach    = -λ₁·Σᵢ ||tip_i - g_assigned(i)||      # 到达奖励
r_sync     = -λ₂·Σᵢ||tip_i - tip_j|| (相关臂对)   # 同步奖励
r_assignment = -λ₃·D(assignment, uniform)           # 分配多样性奖励（鼓励探索不同分配）
r_smooth  = -λ₄·||a - a_prev||²                    # 动作平滑
```

**创新点4：双臂到四臂的扩展验证（实验层面的贡献）**

**一句话概括**：在同构框架下系统验证分配策略随臂数增加的有效性。

**实验设计**：
- 双臂（2臂2目标）：固定分配 vs 自适应分配
- 四臂（4臂4目标）：随机分配 vs 固定分配 vs 自适应分配
- 关键指标：分配决策质量（与最优分配的差距）、任务成功率、计算效率

---

## 五、技术方案详解

### 5.1 四臂观测与动作空间扩展

#### 当前双臂55D观测 → 四臂107D观测

```
四臂全局观测 (107D):
├── base_qpos (7)                                      # 卫星base位置+四元数
├── arm1_qpos (6), arm2_qpos (6), arm3_qpos (6), arm4_qpos (6)  # 4臂关节位置
├── base_qvel (6)                                      # base速度
├── arm1_qvel (6), arm2_qvel (6), arm3_qvel (6), arm4_qvel (6)  # 4臂关节速度
├── tip1_pos (3), tip2_pos (3), tip3_pos (3), tip4_pos (3)      # 4臂末端位置
├── tip1_vel (3), tip2_vel (3), tip3_vel (3), tip4_vel (3)      # 4臂末端速度
└── goal1 (3), goal2 (3), goal3 (3), goal4 (3)                  # 4个目标位置
                                                                     ───────
Total: 7 + 24 + 6 + 24 + 12 + 12 + 12 + 12 = 107D

每条臂的局部观测 (29D):
├── base_qpos (7)
├── arm_i_qpos (6)
├── arm_i_qvel (6)
├── tip_i_pos (3)
├── tip_i_vel (3)
└── goal_assigned_i (3)
Total: 7 + 6 + 6 + 3 + 3 + 3 = 28D ← 需修正

四臂总动作空间: 4 × 6 = 24D 关节速度
```

#### 修正后的观测维度计算

```
实际维度:
base_qpos: 7
arm1~arm4 qpos: 4 × 6 = 24
base_qvel: 6
arm1~arm4 qvel: 4 × 6 = 24
tip1~tip4 pos: 4 × 3 = 12
tip1~tip4 vel: 4 × 3 = 12
goal1~goal4: 4 × 3 = 12
─────────────────────────────────
总计: 7 + 24 + 6 + 24 + 12 + 12 + 12 = 97D
```

每臂局部观测（分配后）：
```
├── base_qpos (7)
├── arm_i_qpos (6)
├── arm_i_qvel (6)
├── tip_i_pos (3)
├── tip_i_vel (3)
└── goal_assigned_i (3)
总计: 7 + 6 + 6 + 3 + 3 + 3 = 28D
```

### 5.2 任务分配层设计

#### 5.2.1 分配问题的数学形式

**问题定义**：
- 臂集合：A = {a₁, a₂, a₃, a₄}
- 目标集合：G = {g₁, g₂, g₃, g₄}
- 分配矩阵：A ∈ {0,1}^{4×4}，满足行和=1，列和=1（双随机矩阵）

**分配质量评分**：
```python
def compute_assignment_score(obs, goals):
    """
    对每个(臂, 目标)对计算可达性分数
    输入: 4条臂的末端位置, 4个目标位置
    输出: 分数矩阵 S (4×4)，S[i,j] = 臂i到目标j的分数

    分数设计:
    S[i,j] = w₁·reachability - w₂·distance - w₃·singularity_penalty

    其中:
    - reachability: 逆运动学是否可解（1可解，0.5接近奇异，0不可达）
    - distance: ||tip_i - g_j|| 的归一化（越近越高）
    - singularity_penalty: GJM条件数的惩罚项（奇异位形扣分）
    """
    scores = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            tip_pos = obs[f'tip{i+1}_pos']
            goal_pos = goals[j]

            # 距离分数（越近越高）
            dist = np.linalg.norm(tip_pos - goal_pos)
            dist_score = np.exp(-dist / 0.5)  # 0.5m参考距离

            # 可达性分数（逆运动学是否能解）
            reachable = check_gjm_reachable(tip_pos, goal_pos, arm_id=i)

            # 奇异位形惩罚
            cond_num = compute_gjm_condition_number(arm_id=i)
            singularity_penalty = 0.1 * np.clip(cond_num - 10, 0, 100)

            scores[i, j] = dist_score * reachable - singularity_penalty
    return scores
```

#### 5.2.2 可微的分配模块

**方法：Soft Assignment + Hungarian Matching**

```python
class DifferentiableAssignment(nn.Module):
    """
    可微的任务分配模块
    输入: 分数矩阵 S (4×4)
    输出: 软分配矩阵 A_soft (4×4)，行和=1
    方法: Sinkhorn-Knopp 算法（可微的行列归一化）
    """
    def __init__(self, num_arms=4, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, scores):
        # Step 1: 温度缩放
        S = scores / self.temperature

        # Step 2: Softmax得到软分配
        A_soft = F.softmax(S, dim=-1)

        # Step 3: Sinkhorn迭代（确保行和=1）
        for _ in range(10):
            A_soft = A_soft / A_soft.sum(dim=1, keepdim=True)
            A_soft = A_soft / A_soft.sum(dim=0, keepdim=True)

        return A_soft  # (4, 4)，A_soft[i,j]表示臂i分到目标j的概率

    def get_hard_assignment(self, scores):
        """输出硬分配（用于推理）"""
        A_soft = self.forward(scores)
        # Hungarian matching
        row_idx, col_idx = linear_sum_assignment(-A_soft.detach().numpy())
        A_hard = np.zeros_like(A_soft.detach().numpy())
        A_hard[row_idx, col_idx] = 1.0
        return torch.tensor(A_hard, dtype=torch.float32)
```

### 5.3 分层MARL训练算法

#### 5.3.1 训练流程

```python
def hierarchical_marl_train(env, num_epochs=200):
    """
    分层多智能体强化学习训练

    步骤:
    1. 初始化: 4个Actor + 1个共享Critic + 1个分配器
    2. 每条轨迹:
       a) 当前状态 s_t
       b) 分配器输出 A = assign(s_t)  # 可微
       c) 对每个臂i: 计算 g_assigned_i = Σ_j A[i,j] * g_j  # 软分配
       d) 对每个臂i: 计算动作 a_i = π_i(o_i | g_assigned_i)
       e) 执行动作，得到 r_t, s_{t+1}
       f) 存储经验
    3. 训练更新:
       a) 更新Critic: Q(o, a)拟合TD目标
       b) 更新Actor: 策略梯度
       c) 更新分配器: 从Critic的Q值信号学习分配
    4. 周期性评估 & 保存
    """

    # Step 1: 网络初始化
    assigner = DifferentiableAssignment(num_arms=4, temperature=1.0)
    actors = [MLPActor(obs_dim=28, act_dim=6) for _ in range(4)]
    critic = SharedCritic(global_obs_dim=4*28, act_dim=24)
    prior = TaskAwareGJMPrior(gain=0.5, damping=1e-4)

    optimizer_assigner = Adam(assigner.parameters(), lr=3e-4)
    optimizer_actors = [Adam(actor.parameters(), lr=1e-3) for actor in actors]
    optimizer_critic = Adam(critic.parameters(), lr=1e-3)

    # Step 2: Prior权重衰减
    prior_weight = 0.3
    prior_decay = 0.9995
    prior_min = 0.05

    for epoch in range(num_epochs):
        for step in range(steps_per_epoch):
            # === 采集数据 ===
            obs = env.get_obs()

            # 1. 任务分配（可学习层）
            scores = compute_scores(obs)  # (4, 4) 分数矩阵
            assignment = assigner(scores)  # (4, 4) 软分配

            # 2. 计算分配后的目标
            goals = obs[97:109].reshape(4, 3)  # 4个目标位置
            assigned_goals = (assignment @ goals).reshape(-1)  # 每个臂的分配目标

            # 3. Prior引导 + Actor动作
            prior_actions = prior.compute_prior(obs, assigned_goals)  # 24D

            rl_actions = torch.cat([
                actors[i](get_arm_obs(obs, i)) for i in range(4)
            ])

            actions = prior_weight * rl_actions + (1 - prior_weight) * prior_actions

            # 4. 环境交互
            next_obs, reward, done, info = env.step(actions)

            # 5. 存储
            replay_buffer.push(obs, actions, reward, next_obs, done)

            # === 训练更新 ===
            if step % update_every == 0:
                for _ in range(update_every):
                    batch = replay_buffer.sample(batch_size)
                    update_critic(batch)
                    update_actors(batch)
                    update_assigner(batch)  # 新增：分配器更新

            # 6. Prior权重衰减
            prior_weight = max(prior_weight * prior_decay, prior_min)
```

#### 5.3.2 分配器梯度更新

**问题**：分配器的损失函数是什么？

**方法：从Critic的Q值信号学习**

```python
def update_assigner(assigner, actors, critic, batch):
    """
    分配器的梯度更新

    思想：分配应该最大化未来的累积Q值
    即：选择让Critic给出最高Q值的分配方案

    Loss = -E[Q(o, A·g, a)]
    其中: A 是分配的软矩阵，g 是目标位置
    """
    obs = batch['obs']
    goals = obs[97:109].reshape(4, 3)

    # 当前分配的分数
    scores = compute_scores(obs)
    assignment = assigner(scores)

    # 分配的梯度需要反传，通过assignment计算
    # 但直接优化assignment可能不稳定

    # 替代方案1：基于熵的奖励
    #   鼓励分配多样化，避免总是选择同一个分配
    #   Loss = -λ * H(assignment) + E[Q]

    # 替代方案2：从轨迹中学习
    #   记录每次分配的"好/坏"结果
    #   正样本：成功的分配（到达目标）
    #   负样本：失败的分配（冲突/超时）

    # 我们采用混合方案：熵正则 + Critic信号
    assignment_entropy = -(assignment * torch.log(assignment + 1e-8)).sum()
    critic_values = critic(obs, actions)  # 需要知道动作才能算Q

    loss = -critic_values.mean() - 0.1 * assignment_entropy
    # 梯度反传时，assignment的梯度会让分配倾向于提高Q值
```

**更简单有效的方案：基于优先级的先验分配**

由于分配器训练复杂，一个更实用的方案是：

```python
def simple_assignment(obs, goals):
    """
    简单有效的分配策略（可作为Baseline）

    方法：基于距离的贪心分配
    1. 计算所有(臂, 目标)对的距离
    2. 每次选择当前最近的(臂, 目标)对
    3. 重复直到分配完毕

    这是一个确定性的启发式算法，
    可以作为MARL分配的对比Baseline。
    """
    num_arms = 4
    distances = np.zeros((num_arms, num_arms))
    for i in range(num_arms):
        for j in range(num_arms):
            tip_pos = obs[f'tip{i+1}_pos']
            goal_pos = goals[j]
            distances[i, j] = np.linalg.norm(tip_pos - goal_pos)

    # Hungarian matching（最小总距离）
    row_ind, col_ind = linear_sum_assignment(distances)

    assignment = np.zeros((num_arms, num_arms))
    assignment[row_ind, col_ind] = 1.0
    return assignment
```

### 5.4 Prior策略扩展到四臂

#### 5.4.1 现有GJM先验的扩展

```python
class QuadArmGJMPrior(GJMPrior):
    """
    四臂GJM先验策略
    在DualArmGJMPrior基础上扩展
    """

    def __init__(self, sim, gain=0.5, damping=1e-4):
        super().__init__(sim, gain, damping)
        self.arm_ids = {
            'arm1': [joint_ids for arm1],
            'arm2': [joint_ids for arm2],
            'arm3': [joint_ids for arm3],
            'arm4': [joint_ids for arm4],
        }
        self.tip_names = ['tip_frame', 'tip_frame1', 'tip_frame2', 'tip_frame3']

    def compute_prior_from_assignment(self, obs, assignment, goals):
        """
        根据分配方案计算四臂先验动作

        输入:
        - obs: 107D全局观测
        - assignment: (4, 4) 分配矩阵，A[i,j]=1 表示臂i负责目标j
        - goals: (4, 3) 四个目标位置

        输出:
        - prior_actions: (24,) 四臂关节速度
        """
        # 1. 计算每条臂被分配的目标
        assigned_goals = assignment @ goals  # (4, 3)

        # 2. 获取每条臂的末端位置
        tip_positions = self._get_tip_positions(obs)  # (4, 3)

        # 3. 计算每条臂的先验动作
        prior_actions = np.zeros(24)
        for i in range(4):
            arm_joint_ids = self.arm_ids[f'arm{i+1}']
            tip_name = self.tip_names[i]

            # GJM先验（单臂IK）
            u_prior_i = self._compute_single_arm_prior(
                tip_name, assigned_goals[i], arm_joint_ids
            )

            prior_actions[i*6:(i+1)*6] = u_prior_i

        return prior_actions

    def _compute_single_arm_prior(self, tip_name, goal_pos, joint_ids):
        """计算单臂的GJM先验"""
        # 1. 获取当前末端位置和GJM
        current_pos = self.sim.data.get_body_xpos(tip_name)
        J_G = self.compute_gjm(tip_name, 'chasersat')

        # 2. 位置误差
        error = goal_pos - current_pos

        # 3. 期望末端速度
        v_desired = self.gain * error

        # 4. GJM伪逆求解
        J_G_pinv = self._damped_pinv(J_G)
        q_vel = J_G_pinv @ v_desired

        # 5. 提取对应关节的速度
        u_prior = np.zeros(24)  # 全部关节速度
        for j_idx, joint_id in enumerate(joint_ids):
            u_prior[joint_id] = q_vel[j_idx]

        return u_prior
```

### 5.5 奖励函数设计

```python
def compute_reward(obs, assigned_goals, next_obs, info):
    """
    分层MARL的奖励函数

    组成:
    r_total = r_reach + r_sync + r_collision + r_smooth
    """
    reward = 0.0

    # 1. 到达奖励（核心）
    tip_positions = get_tip_positions(next_obs)  # (4, 3)
    distances = np.linalg.norm(tip_positions - assigned_goals, axis=1)  # 4个距离
    r_reach = -np.sum(distances)  # 距离越小越好

    # 2. 同步奖励（鼓励协作）
    # 相邻臂之间的距离约束
    r_sync = 0.0
    for pair in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        offset = tip_positions[pair[0]] - tip_positions[pair[1]]
        desired_offset = assigned_goals[pair[0]] - assigned_goals[pair[1]]
        r_sync -= 0.1 * np.linalg.norm(offset - desired_offset)

    # 3. 碰撞惩罚
    r_collision = -10.0 * info.get('collision', 0)

    # 4. 动作平滑
    r_smooth = -0.01 * np.sum(np.square(info.get('action_diff', 0)))

    reward = r_reach + r_sync + r_collision + r_smooth

    return reward
```

---

## 六、实验设计

### 6.1 实验1：分配策略对比（主实验）

**目的**：验证自适应任务分配的有效性

**配置（6组）**：

| 组别 | 分配策略 | Prior引导 | 说明 |
|------|----------|-----------|------|
| M1 | 随机分配 | 无 | 基线1 |
| M2 | 贪心分配（距离最近） | 无 | 基线2 |
| M3 | 贪心分配 | 有 | 基线3 |
| M4 | MARL自适应分配 | 无 | 对比组 |
| M5 | MARL自适应分配 | 有 | **我们的方法** |
| M6 | 预定义的固定分配 | 有 | 对比组 |

**训练配置**：
- 200 epochs，每 epoch 4000 步
- 评估：每 10 epochs 测试 100 次，计算成功率

**关键指标**：
1. 成功率（末端到达目标 5cm 内）
2. 分配质量（与最优分配的差距）
3. 训练收敛速度

**预期结果**：M5 > M4 > M3 > M2 > M6 > M1

### 6.2 实验2：Prior权重影响（消融实验）

**目的**：验证Prior引导在多臂场景的效果

**配置**：
- 固定Prior权重：α = 0.5, 0.3, 0.1, 0.0
- 自适应Prior权重（APS）

**关键指标**：
- 收敛后的成功率
- Prior权重变化曲线

### 6.3 实验3：臂数扩展性（2臂 vs 4臂）

**目的**：验证框架随臂数增加的有效性

**配置**：
- 2臂环境：SpaceRobotDualArm-v0
- 4臂环境：SpaceRobotQuadArm-v0
- 相同算法参数，对比性能

**关键指标**：
- 每臂平均成功率（归一化）
- 协调误差

### 6.4 实验4：域随机化鲁棒性

**目的**：验证sim-to-real迁移能力

**配置**：
- base质量：±0%, ±20%, ±50%
- 关节阻尼：±0%, ±30%
- 目标距离：0-30cm, 30-60cm

**关键指标**：
- 域内性能 vs 域外性能
- sim-to-real gap估算

---

## 七、文件结构与实现清单

### 7.1 新增文件

```
SpaceRobotEnv/
├── utils/
│   └── task_assignment.py          # 新增：任务分配模块
├── RL_algorithms/Torch/MARL_SAC/
│   ├── core_quad.py               # 新增：四臂Actor-Critic网络（从core_marl.py扩展）
│   ├── sac_quad.py                # 新增：四臂训练主循环（从sac_marl.py扩展）
│   └── assign_mlp.py               # 新增：可学习分配网络
├── envs/
│   └── SpaceRobotQuadArm.py       # 修改：适配107D观测（修改_get_obs等）
└── docs/
    └── quad_arm_research_plan.md  # 本文档
```

### 7.2 修改文件

| 文件 | 修改内容 |
|------|----------|
| `SpaceRobotQuadArm.py` | 1. 扩展`_get_obs()`到107D<br>2. 添加`goal3`, `goal4`的sample<br>3. 修改`compute_reward()`支持4臂<br>4. 修改`_set_action()`支持24D动作 |
| `core_marl.py` → `core_quad.py` | 扩展为4个Actor + 1个共享Critic |
| `sac_marl.py` → `sac_quad.py` | 四臂训练循环，Prior扩展 |
| `inverse_kinematics.py` → `quad_arm_prior.py` | 四臂GJM先验 |

### 7.3 实现顺序

```
Phase 1: 环境适配（1-2天）
├── 修改 SpaceRobotQuadArm._get_obs() 支持107D
├── 修改 _sample_goal() 支持4个目标
├── 修改 _set_action() 支持24D
└── 验证环境能正常运行

Phase 2: Prior扩展（1天）
├── 创建 QuadArmGJMPrior 类
├── 扩展compute_prior_from_assignment()
└── 测试Prior单独控制四臂

Phase 3: MARL网络扩展（2天）
├── 创建 core_quad.py（4个Actor）
├── 修改观测切分逻辑
└── 验证网络前向传播

Phase 4: 任务分配模块（2-3天）
├── 创建 task_assignment.py
├── 实现 DifferentiableAssignment 类
├── 实现 HungarianMatching
└── 集成到训练循环

Phase 5: 训练与调参（3-5天）
├── 运行短训练（10 epochs）调通流程
├── 长训练（200 epochs）
└── 消融实验

Phase 6: 论文写作（待定）
```

---

## 八、代码设计细节

### 8.1 SpaceRobotQuadArm._get_obs() 修改

```python
# 当前（双臂，55D）
def _get_obs(self):
    obs = np.concatenate([
        self.sim.data.qpos[:31].copy(),  # base(7) + 4×6臂关节(24)
        self.sim.data.qvel[:30].copy(),  # base(6) + 4×6臂关节(24)
        grip_pos, grip_pos1,  # tip1, tip2
        grip_velp, grip_velp1,  # tip1_vel, tip2_vel
        self.goal.copy(), self.goal1.copy(),  # goal1, goal2
    ])
    return obs  # 长度: 31 + 30 + 3 + 3 + 3 + 3 + 3 + 3 = 79D（需核实）

# 修改后（四臂，97D）
def _get_obs(self):
    # 1. qpos: base(7) + 4臂(24) = 31D
    qpos = self.sim.data.qpos[:31].copy()

    # 2. qvel: base(6) + 4臂(24) = 30D
    qvel = self.sim.data.qvel[:30].copy()

    # 3. 4个末端位置
    tip_pos = np.concatenate([
        self.sim.data.get_body_xpos("tip_frame"),
        self.sim.data.get_body_xpos("tip_frame1"),
        self.sim.data.get_body_xpos("tip_frame2"),
        self.sim.data.get_body_xpos("tip_frame3"),
    ])  # 12D

    # 4. 4个末端速度
    tip_vel = np.concatenate([
        self.sim.data.get_body_xvelp("tip_frame") * dt,
        self.sim.data.get_body_xvelp("tip_frame1") * dt,
        self.sim.data.get_body_xvelp("tip_frame2") * dt,
        self.sim.data.get_body_xvelp("tip_frame3") * dt,
    ])  # 12D

    # 5. 4个目标位置
    goals = np.concatenate([
        self.goal.copy(),   # goal1 (arm1)
        self.goal1.copy(),  # goal2 (arm2)
        self.goal2.copy(),  # goal3 (arm3)
        self.goal3.copy(),  # goal4 (arm4)
    ])  # 12D

    obs = np.concatenate([qpos, qvel, tip_pos, tip_vel, goals])
    # 31 + 30 + 12 + 12 + 12 = 97D
    return obs
```

### 8.2 任务分配模块核心代码

```python
# utils/task_assignment.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment


class ScoreCalculator(nn.Module):
    """
    可学习的分配分数计算器
    输入: (batch, 4, 3) tip位置 + (batch, 4, 3) 目标位置
    输出: (batch, 4, 4) 分数矩阵
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tip_positions, goal_positions):
        """
        tip_positions: (batch, 4, 3)
        goal_positions: (batch, 4, 3)
        输出scores: (batch, 4, 4)，scores[i,j] = 臂i到目标j的分数
        """
        batch_size = tip_positions.shape[0]
        scores = torch.zeros(batch_size, 4, 4, device=tip_positions.device)

        for i in range(4):
            for j in range(4):
                # 计算臂i到目标j的特征
                diff = tip_positions[:, i] - goal_positions[:, j]  # (batch, 3)
                feat = torch.cat([tip_positions[:, i], goal_positions[:, j]], dim=1)
                scores[:, i, j] = self.net(feat).squeeze(-1)

        # 也加上基于距离的先验分数
        distances = torch.cdist(tip_positions, goal_positions)  # (batch, 4, 4)
        dist_scores = -distances  # 距离越近分数越高
        scores = scores + 0.5 * dist_scores

        return scores


class DifferentiableAssignment(nn.Module):
    """
    可微的任务分配模块
    使用Sinkhorn算法实现可微的行列归一化
    """
    def __init__(self, num_arms=4, temperature=1.0, hard=False):
        super().__init__()
        self.num_arms = num_arms
        self.temperature = temperature
        self.hard = hard  # True时输出硬分配

    def forward(self, scores):
        """
        scores: (batch, 4, 4)
        输出: (batch, 4, 4) 软分配矩阵
        """
        S = scores / self.temperature

        # Sinkhorn迭代
        A = F.softmax(S, dim=-1)
        for _ in range(10):
            # 行归一化
            A = A / (A.sum(dim=2, keepdim=True) + 1e-8)
            # 列归一化
            A = A / (A.sum(dim=1, keepdim=True) + 1e-8)

        return A

    def get_hard_assignment(self, scores):
        """
        输出硬分配（用于推理/评估）
        使用Hungarian算法
        """
        if scores.dim() == 3:
            # batch模式
            batch_size = scores.shape[0]
            hard_ass = torch.zeros_like(scores)
            for b in range(batch_size):
                row_ind, col_ind = linear_sum_assignment(-scores[b].detach().cpu().numpy())
                hard_ass[b, row_ind, col_ind] = 1.0
            return hard_ass
        else:
            # 单样本模式
            row_ind, col_ind = linear_sum_assignment(-scores.detach().cpu().numpy())
            hard_ass = torch.zeros_like(scores)
            hard_ass[row_ind, col_ind] = 1.0
            return hard_ass


def greedy_assignment(tip_positions, goal_positions):
    """
    贪心分配策略（简单Baseline）
    每次选择最近的(臂, 目标)对

    tip_positions: (4, 3)
    goal_positions: (4, 3)
    返回: (4, 4) 硬分配矩阵
    """
    distances = np.linalg.norm(
        tip_positions[:, np.newaxis, :] - goal_positions[np.newaxis, :, :],
        axis=2
    )
    row_ind, col_ind = linear_sum_assignment(distances)
    assignment = np.zeros((4, 4))
    assignment[row_ind, col_ind] = 1.0
    return assignment
```

---

## 九、理论分析（可选，如需增强论文深度）

### 9.1 分配稳定性分析

**问题**：当两个目标非常接近时，分配可能震荡

** Proposition**：在一定条件下，MARL分配的期望收敛到最优分配

**证明思路**：
1. 定义分配误差：ε = ||A - A*||，A*为最优分配
2. 证明E[ε_t] 随时间递减
3. 在稳态时，ε收敛到一个小量

### 9.2 计算复杂度分析

| 方法 | 时间复杂度 | 空间复杂度 |
|------|-----------|-----------|
| 随机分配 | O(1) | O(1) |
| 贪心分配 | O(N²) | O(1) |
| Hungarian | O(N³) | O(N²) |
| 可学分配 | O(N²) 推理 | O(N²) 存储 |

四臂场景下，N=4，所有方法计算开销均可忽略。

---

## 十、预期结果与时间线

### 10.1 预期结果

| 指标 | 预期值 | 说明 |
|------|--------|------|
| 仿真4臂协同成功率 | > 80% | 200 epochs训练后 |
| 自适应 vs 贪心提升 | > 15% | 成功率相对提升 |
| Prior引导加速 | 收敛速度提升2-3倍 | 与双臂实验一致 |
| sim-to-real gap | < 25% | 估算值 |

### 10.2 时间线

| 阶段 | 时间 | 内容 |
|------|------|------|
| Phase 1 | 第1-2周 | 环境适配 + Prior扩展 |
| Phase 2 | 第3-4周 | MARL网络扩展 + 分配模块 |
| Phase 3 | 第5-6周 | 短训练调通 + 消融实验 |
| Phase 4 | 第7-10周 | 长训练 + 结果分析 |
| Phase 5 | 第11-16周 | 论文写作 + 投稿 |

---

## 十一、参考文献

1. **EfficientLPT** (2209.01434): Prior Policy Guidance for single-arm space robot
2. **SpaceOctopus** (2403.08219, IROS 2024): Decentralized MARL for space robots
3. **Hungarian Algorithm** (Kuhn, 1955): Optimal assignment
4. **Sinkhorn** (Sinkhorn & Knopp, 1967): Differentiable assignment
5. **MADDPG** (Lowe et al., 2017): CTDE multi-agent RL
6. **GJM** (Nakamura & Mukherjee, 1991): Generalized Jacobian Matrix

---

*文档版本：v1.0*
*创建日期：2026-05-08*
*作者：wangxu*
*目标：RAL/IROS Q2期刊*