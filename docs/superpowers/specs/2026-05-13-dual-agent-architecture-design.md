# 四臂双智能体架构设计

**日期**: 2026-05-13
**项目**: 基于先验引导的四臂自由浮动空间机器人多智能体运动规划

---

## 1. 背景与目标

SpaceOctopus 论文采用 8-agent 架构（每臂 2 个 agent：position + orientation），这是经过验证的设计。我们采用相同的架构，结合 GJM Prior 引导，形成有别于 SpaceOctopus 的创新点。

### 架构对比

| | SpaceOctopus | 本文（双智能体架构） |
|---|---|---|
| 算法 | MAPPO (on-policy) | SAC (off-policy) |
| Agent 数 | 8 | 8 |
| Prior | 无 | GJM Prior |
| Critic | 8 个独立 Critic | 共享 Critic |
| 创新点 | 分层分布式控制 | Prior 引导提升样本效率 |

---

## 2. 架构设计

### 2.1 整体架构

```
环境 (24D action: 4 arms × 6 joints)
         │
         ▼
   ┌─────────────┐
   │  8 Actor    │
   └─────────────┘
         │
    ┌────┴────┐
    │ 2 per arm │   arm[i]: position agent + orientation agent
    │ position │   3D action: joints 1-3 (shoulder_pan, shoulder_lift, elbow)
    │ orient.  │   3D action: joints 4-6 (wrist_1, wrist_2, wrist_3)
    └─────┬─────┘
          │
          ▼
   ┌──────────────┐
   │ Shared Critic │  224D obs + 24D action → Q value
   └──────────────┘
```

### 2.2 Agent 编号

| Agent ID | 角色 | 控制关节 | 关节范围 |
|----------|------|---------|---------|
| 0 | Position Arm0 | 1-3 | ±2.0942 rad |
| 1 | Orientation Arm0 | 4-6 | ±3.14 rad |
| 2 | Position Arm1 | 1-3 | ±2.0942 rad |
| 3 | Orientation Arm1 | 4-6 | ±3.14 rad |
| 4 | Position Arm2 | 1-3 | ±2.0942 rad |
| 5 | Orientation Arm2 | 4-6 | ±3.14 rad |
| 6 | Position Arm3 | 1-3 | ±2.0942 rad |
| 7 | Orientation Arm3 | 4-6 | ±3.14 rad |

---

## 3. 观测空间设计

### 3.1 决策：统一 28D 观测

**选择：Position agent 和 Orientation agent 使用相同 28D 观测结构**

SpaceOctopus 论文为 position agent（agents 1,3,5,7）和 orientation agent（agents 2,4,6,8）分别设计了不同的观测维度，但实际内容高度重叠。考虑到以下因素，我们选择统一观测结构：

1. **实现简洁性**：一份 `split_obs` 函数，代码量减少一半
2. **信息完整性**：orientation agent 需要知道 base joints 位置来正确调整姿态
3. **已有先验**：SAC 的探索特性弥补了部分冗余信息的效率损失
4. **Prior 兼容性**：GJM prior 需要全臂状态计算雅可比矩阵，统一观测便于 prior 注入

### 3.2 Position Agent 观测 (28D)

```
[0:7]   base_qpos    — 基座位姿 (x,y,z + quaternion)
[7:13]  arm_i_qpos   — 臂 i 关节位置 (6 joints, joints 1-6)
[13:19] arm_i_qvel   — 臂 i 关节速度 (6 joints)
[19:22] tip_i_pos    — 末端位置 (3D)
[22:25] tip_i_vel    — 末端速度 (3D)
[25:28] goal_i       — 目标位置 (3D)
```

### 3.3 Orientation Agent 观测 (28D)

观测结构与 Position agent 完全相同。

在训练时，RL 学习区分：position agent 关注 `tip_pos - goal_pos` 的误差，orientation agent 关注关节配置对姿态的影响。

---

## 4. Critic 设计

### 4.1 决策：共享 Critic（选项 A）

**选择理由：**

1. **SAC 特性**：SAC 是 off-policy，共享 Critic 能充分利用所有交互样本学习协调策略
2. **训练稳定性**：共享 Critic 在 CTDE 框架下更稳定，避免了独立 Critic 间的梯度冲突
3. **与 Prior 互补**：GJM Prior 已经提供了物理层面的协调（逆运动学），不需要 Critic 再额外学习协调
4. **计算效率**：参数数量减半，训练速度更快

**反对分离 Critic 的理由（对齐 SpaceOctopus 的反驳）：**

SpaceOctopus 用 MAPPO（on-policy），每次 rollout 后独立更新每个 Critic，天然支持分离 Critic。SAC 用 replay buffer，不同 agent 的样本混在一起更新，共享 Critic 是更自然的选择。

### 4.2 共享 Critic 结构

```
输入: global_obs (224D = 8 × 28D) + joint_action (24D = 8 × 3D)
结构: (248,) → (256,) → (256,) → (1,)
     Twin-Q: Q1, Q2 取 min
```

---

## 5. Prior 引导设计

### 5.1 决策：统一权重衰减

**选择：prior 权重统一衰减（0.3 → 0.05）**

理由：
1. **简单性**：单一超参数，易于调优
2. **物理一致性**：GJM prior 的位置和姿态分解都是物理约束，整体引导更自然
3. **已有先验**：EfficientLPT 也用统一权重，表现良好

### 5.2 Prior 注入方式

```
prior_action (24D) = [prior_pos0(3D), prior_ori0(3D), prior_pos1(3D), prior_ori1(3D), ...]

prior_action[pos_agent_i]  → 注入 position agent
prior_action[ori_agent_i]  → 注入 orientation agent

action_agent_i = weight × rl_action_i + (1 - weight) × prior_action_i
```

Prior 权重统一衰减意味着两个 agent 类型接收相同比例的 prior 引导。

---

## 6. 关键实现细节

### 6.1 Prior 计算（扩展 GJM Prior）

现有的 `QuadArmGJMPrior` 输出 24D action（4 arms × 6 joints）。需要扩展为输出 24D action 并在 `sac_quad.py` 中拆分：

```python
# 拆分 prior_action
prior_action = prior.compute_prior_action(...)
# prior_action: 24D = [arm0_j1-3, arm0_j4-6, arm1_j1-3, arm1_j4-6, ...]

prior_pos = [prior_action[0:3], prior_action[6:9], ...]   # 4 × 3D
prior_ori = [prior_action[3:6], prior_action[9:12], ...]  # 4 × 3D

# 构建 prior_action_per_agent (24D)
prior_action_per_agent = interleave(prior_pos, prior_ori)
```

### 6.2 动作执行

```python
# 每 arm 6D action
arm_action_0 = np.concatenate([pos_agent_0, ori_agent_0])  # 6D
arm_action_1 = np.concatenate([pos_agent_1, ori_agent_1])  # 6D
...
joint_action = np.concatenate([arm_action_0, arm_action_1, ...])  # 24D
```

### 6.3 训练流程变化

| 步骤 | 旧（4-agent） | 新（8-agent） |
|------|--------------|---------------|
| 观测拆分 | 4 × 28D | 8 × 28D |
| Critic 输入 | 112D + 24D | 224D + 24D |
| Prior 注入 | 4 × 6D | 8 × 3D |
| Prior 计算 | 24D 直接注入 | 24D 拆分后注入 |
| Alpha target | -6 | -3 (per 3D action) |

---

## 7. 参数设置

| 参数 | 值 | 来源 |
|------|-----|------|
| Agent 数 | 8 | SpaceOctopus |
| Position agent obs | 28D | 复用现有 |
| Orientation agent obs | 28D | 同上 |
| Action dim per agent | 3D | SpaceOctopus |
| Critic 结构 | 共享 (256, 256) | EfficientLPT |
| Actor 学习率 | 1e-3 | EfficientLPT |
| Critic 学习率 | 5e-4 | EfficientLPT |
| Batch size | 128 | EfficientLPT |
| Target entropy | -3 (per agent) | -6 × 0.5 |
| Prior weight init | 0.3 | 现有 |
| Prior weight min | 0.05 | 现有 |
| Prior weight decay | 0.9995 | 现有 |

---

## 8. 待修改文件清单

| 文件 | 修改内容 |
|------|---------|
| `core_quad.py` | 新增 `DualActorQuad`：8 个 Actor，每 agent 3D action |
| `sac_quad.py` | 观测拆分、prior 拆分、动作拼接、alpha target 调整 |
| `utils/quad_arm_gjm_prior.py` | 输出拆分逻辑（返回 pos/ori 分离的 prior） |
| `EXPERIMENT_LOG.md` | 更新为双智能体架构实验记录 |

---

## 9. 验证计划

1. **Smoke test**：3 epochs，确认 Loss_Q < 1000, Alpha 稳定
2. **对比实验**：M1 (8-agent, no prior) vs M2 (8-agent, prior)
3. **收敛曲线**：对比 4-agent vs 8-agent 架构的收敛速度

---

## 10. 决策汇总

| 问题 | 决策 | 依据 |
|------|------|------|
| 观测空间 | 统一 28D（两个 agent 类型相同） | 物理一致性、实现简洁、Prior 兼容 |
| Critic | 共享 Critic | SAC 特性、训练稳定、与 Prior 互补 |
| Prior 注入 | 统一权重衰减 | 简单性、物理一致性 |