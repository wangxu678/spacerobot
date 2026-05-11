# Decentralized MARL + Prior Policy Guidance for Dual-Arm Free-Floating Space Robot
## 含真机验证的完整研究方案

---

## 一、论文信息

| 项目 | 内容 |
|------|------|
| **研究主题** | 面向双机械臂自由漂浮空间机器人的先验引导多智能体强化学习方法 |
| **目标期刊** | IEEE Robotics and Automation Letters (RAL) / IROS |
| **发表级别** | Q2 |
| **算法基础** | Soft Actor-Critic (SAC) + 分散式多智能体架构 |
| **核心创新** | Prior Policy Guidance 引入多智能体强化学习 + 气浮卫星真机验证 |

---

## 二、创新点汇总

### 创新点1：Prior Policy Guidance 引入多智能体强化学习

**一句话概括**：将单智能体强化学习中的先验引导策略（Prior Policy Guidance）首次扩展到多智能体设置，用于协调双臂协同操作。

**出自论文**：EfficientLPT: Efficient Large-Scale Reinforcement Learning with Sample-Efficient Prior Policy Guidance (arXiv: 2209.01434)

**原论文方法**：
- 背景任务：单机械臂空间机器人末端抓取
- 核心思想：混合策略 $u_k(s) = w \cdot u_\theta(s) + (1-w) \cdot u_{prior}(s)$
- $w$ 从 0.8 线性衰减至 0.1，训练初期依赖先验引导探索，后期逐步切换到纯RL策略
- 先验策略 $u_{prior}$ 基于逆运动学（广义雅可比矩阵，GJM）计算
- 效果：显著提升样本效率，加速训练收敛

**本论文的扩展**：
- 从**单智能体**扩展到**多智能体**（双臂各作为一个智能体）
- 从**单臂逆运动学先验**扩展到**双臂协调逆运动学先验**（考虑双臂间约束）
- $w$ 从 0.3 衰减至 0.05（相较原论文更早让RL主导，适应多智能体复杂性）

**理论意义**：Prior Policy Guidance 在单智能体中已被验证有效（2209.01434），但其在多智能体设置下的理论分析和效果尚未被充分探索，这是本论文的核心理论贡献。

---

### 创新点2：CTDE架构下的隐式协调机制

**一句话概括**：采用集中训练-分散执行（CTDE）架构，通过一致性协议（Consensus Protocol）实现双臂隐式协调，无需显式通信。

**出自论文**：SpaceOctopus: Multi-Arm Coordination of Free-Floating Space Robots via Decentralized RL (arXiv: 2403.08219, IROS 2024)

**原论文方法**：
- 每个机械臂作为独立智能体，采用分散式策略
- Critic 接受全局观测（集中训练），Actor 仅接受本臂观测（分散执行）
- 隐式协调通过共享 base 姿态状态实现（base姿态同时影响两臂的运动学）

**本论文的改进**：
- 引入 Prior Policy Guidance 作为每个智能体的先验引导，增强初期探索效率
- 设计双臂同步约束奖励 $r_{sync} = -\lambda_2 \cdot ||pos_1 - pos_2 - offset_{desired}||$，强制两臂在协同任务中保持相对位姿
- 在 Prior 策略中加入双臂相对位置约束，不仅考虑单臂逆运动学，还考虑臂间协调约束

**理论意义**：CTDE是多智能体强化学习的主流架构，但如何设计有效的隐式协调机制仍是开放问题。本论文通过Prior引导+协调奖励的组合设计，为这一问题提供了新的解决思路。

---

### 创新点3：基于CMDP的安全约束层

**一句话概括**：将base姿态稳定性建模为 Constrained MDP (CMDP) 的代价约束，确保双臂操作过程中卫星base姿态偏差始终在安全范围内。

**出自论文**：本项目已有实现（SpaceRobotCost.py），参考安全强化学习标准方法

**本论文的采用方式**：
- 代价函数（Cost）：base姿态四元数偏差超过阈值（0.1 rad）时触发
- CMDP约束：通过拉格朗日乘子法将代价约束融入RL训练目标
- 与Prior策略结合：Prior策略计算时同时考虑末端位置和base姿态两个目标

**理论意义**：CMDP是处理安全约束的标准框架，在空间机器人领域尤为重要（base姿态失控会导致任务失败甚至碰撞）。本论文将CMDP与多智能体Prior引导结合，是方法论上的创新组合。

---

### 创新点4：气浮卫星平台真机验证

**一句话概括**：在真实气浮卫星平台上验证所提方法的sim-to-real迁移能力，填补空间机器人RL领域"仿真到真机"的实验空白。

**出自论文**：不直接出自论文，是本项目的实验验证创新

**实验价值**：
- 气浮卫星是自由漂浮空间机器人的地面模拟金标准（零重力环境模拟）
- 真机实验数据可用于系统辨识，改进仿真模型
- sim-to-real gap分析和域随机化策略的有效性是RL领域的前沿问题
- 有真机验证的论文在RAL/IROS审稿中显著更受认可

---

## 三、技术路线

### 3.1 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    训练阶段（Simulation）                      │
├─────────────────────────────────────────────────────────────┤
│  域随机化仿真环境                                              │
│  ┌──────────┐  ┌──────────┐                                 │
│  │  Arm 1   │  │  Arm 2   │  ← 独立Actor（分散执行）          │
│  │  π_θ1   │  │  π_θ2   │                                 │
│  └────┬─────┘  └────┬─────┘                                 │
│       │            │                                         │
│       └─────┬──────┘                                         │
│             ↓                                                │
│  ┌─────────────────────┐  ← 共享Critic（集中训练）            │
│  │    Q_θ(o1⊕o2, a)   │                                    │
│  └─────────────────────┘                                    │
│             ↑                                                │
│  Prior引导：u_prior = IK(o, goal) + 臂间约束                  │
└─────────────────────────────────────────────────────────────┘
             ↓
        Sim-to-Real Transfer
             ↓
┌─────────────────────────────────────────────────────────────┐
│                  真机验证阶段（Real Robot）                   │
├─────────────────────────────────────────────────────────────┤
│  气浮卫星平台                                                  │
│  ┌──────────┐  ┌──────────┐                                 │
│  │ Real Arm1│  │ Real Arm2│  ← OptiTrack动捕反馈              │
│  └──────────┘  └──────────┘                                 │
│       ↑                                                   │
│  ROS通信接口（关节状态订阅 + 控制指令发布）                      │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 方法流程

#### 第一步：构建广义雅可比矩阵（GJM）先验策略

**目标**：生成 $u_{prior}(s)$ 作为 Prior Policy Guidance 的基础

**方法**：
- 自由漂浮空间机器人的逆运动学需使用 GJM 而非标准伪逆
- GJM 定义：$J_G = J_t - J_b \cdot (I - J_b^+ \cdot J_b)$，其中 $J_t$ 为末端雅可比，$J_b$ 为base雅可比
- 给定期望末端速度 $v_d$，关节速度 $u_{prior} = J_G^+ \cdot v_d$（$J_G^+$ 为伪逆）
- 双臂先验需同时考虑两臂的相对位置约束

**输入**：当前状态（关节角、base姿态）+ 目标位置
**输出**：12维关节速度指令
**实现位置**：`utils/inverse_kinematics.py`

**预期效果**：Prior策略能使末端从初始位置收敛到目标位置（无RL，纯IK），作为RL训练的基准baseline

---

#### 第二步：构建CTDE多智能体SAC框架

**目标**：将标准SAC扩展为支持双臂独立策略的MARL框架

**架构**：
- **Actor网络**（每个臂一个）：
  - 输入：本臂观测 $o_i$（qpos[i] + qvel[i] + tip_pos_i + tip_vel_i + goal_i）
  - 输出：高斯策略 $\pi(a_i | o_i)$
  - 结构：MLP (256, 256)，tanh激活，log_std在[-20, 2]区间

- **Critic网络**（共享）：
  - 输入：全局观测拼接 $o_1 \oplus o_2$ + 联合动作 $a_1 \oplus a_2$
  - 输出：Q值估计
  - 结构：双Q网络（Q1, Q2），取最小值防止过估计

**实现位置**：`RL_algorithms/Torch/MARL_SAC/core_marl.py`、`sac_marl.py`

**混合策略执行**：
$$a_i = \alpha \cdot \pi_\theta(a_i | o_i) + (1-\alpha) \cdot u_{prior}(o_i)$$
其中 $\alpha$ 从 0.3 线性衰减至 0.05

**预期效果**：双臂可以独立学习各自的策略，Critic提供全局协调信号

---

#### 第三步：设计协调奖励函数

**目标**：确保双臂协同完成操作任务，而非各自独立优化

**奖励函数**：
$$r = \lambda_1 \cdot r_{reach} + \lambda_2 \cdot r_{sync} + \lambda_3 \cdot r_{base} + r_{smooth}$$

| 奖励项 | 公式 | 权重 | 说明 |
|--------|------|------|------|
| $r_{reach}$ | $-\max(d_1, d_2)$，d为末端与目标距离 | 0.4 | 末端到达各自目标 |
| $r_{sync}$ | $-||pos_1 - pos_2 - offset_{desired}||$ | 0.3 | 双臂同步约束 |
| $r_{base}$ | $-||att_{base} - att_{initial}||$ | 0.2 | base姿态保持 |
| $r_{smooth}$ | $-||a - a_{prev}||^2$ | 0.1 | 动作平滑 |

**CMDP代价约束**：
$$c = \begin{cases} 1 & \text{if } ||att_{base} - att_{initial}|| > 0.1 \text{ rad} \\ 0 & \text{otherwise} \end{cases}$$

**预期效果**：双臂协同到达各自目标的同时，base姿态保持在允许范围内

---

#### 第四步：域随机化训练

**目标**：提升sim-to-real迁移能力，避免策略过拟合仿真参数

**随机化参数**：

| 参数 | 标称值 | 随机范围 | 说明 |
|------|--------|----------|------|
| base质量 | 400 kg | ±20%, ±50% | 模拟不同有效载荷 |
| 关节阻尼 | 0 | ±30% | 模拟摩擦不确定性 |
| 末端负载 | 0 kg | ±15% | 模拟末端工具变化 |
| 观测噪声 | 0 | σ=0.01 | 模拟传感器噪声 |
| 目标距离 | 0-40cm | ±10% | 保持训练分布 |

**训练策略**：
- 前30%训练步数使用固定标称参数（建立基础策略）
- 后70%训练步数应用域随机化（提升鲁棒性）
- 每4个epoch随机采样一组域参数

**预期效果**：训练出的策略对参数不确定性具有鲁棒性

---

#### 第五步：Sim-to-Real桥接层开发

**目标**：将仿真训练的策略迁移到真实机械臂

**桥接层组成**：

```
真实机器人 ←→ ROS通信 ←→ 桥接层 ←→ Mujoco仿真状态
```

**关键技术**：

1. **坐标系标定**：
   - 动捕坐标系 → Mujoco世界坐标系：$T_{mjp} = R \cdot T_{opt} + t$
   - 通过标定靶标测量旋转矩阵 $R$ 和平移向量 $t$
   - 标定精度目标：< 5mm

2. **通信接口**：
   - 关节状态订阅：`/joint_states` (ROS topic)
   - 末端位置订阅：OptiTrack SDK
   - 控制指令发布：`/arm_controller/command` (velocity mode)
   - 目标频率：100 Hz（与Mujoco仿真步长匹配）

3. **延迟补偿**：
   - 实测通信延迟：约20-50ms
   - 补偿方法：状态预测 $\hat{s}(t+\Delta t) = s(t) + \dot{s} \cdot \Delta t$

**实现位置**：`utils/real_robot_bridge.py`

**预期效果**：能够将仿真训练的策略无差别地部署到真实机械臂上运行

---

#### 第六步：真机验证实验

**实验A：单臂末端定位精度验证**
- 目的：验证Prior策略在真机上的有效性
- 设置：固定目标位置，OptiTrack记录末端轨迹
- 指标：末端定位误差（< 5cm为成功）
- 对比：纯IK vs 纯RL vs 混合策略

**实验B：双臂协同定位成功率验证**
- 目的：验证协调策略的真机效果
- 设置：双臂同时到达各自目标，间距40-80cm随机
- 指标：成功率、平均完成时间、base姿态最大偏差
- 对比：仿真成功率 vs 真机成功率（sim-to-real gap分析）

**实验C：Base姿态保持验证**
- 目的：验证CMDP约束在真机上的有效性
- 设置：操作过程中测量base姿态角偏差
- 指标：姿态角偏差RMS值
- 对比：有无CMDP约束的对比

**预期效果**：
- sim-to-real gap < 20%（真机成功率/仿真成功率 > 0.8）
- 单臂定位精度 < 5cm
- 双臂协同成功率 > 70%

---

## 四、实验设计

### 4.1 仿真实验

#### 实验1：训练收敛性对比

**实验设置**：
- 训练500 epochs，每epoch 4000步
- 对比4种方法：标准SAC、SpaceOctopus（无Prior）、Pure IK、本方法（MARL+Prior）
- 评估指标：成功率曲线、reward曲线、base姿态误差曲线

**预期结果**：本方法在训练初期收敛速度显著快于SpaceOctopus（Prior引导的效果），最终成功率相当或更高

#### 实验2：Prior权重衰减速率的影响

**实验设置**：
- 对比3种衰减曲线：0.5→0.05、0.3→0.05、0.1→0.05
- 评估指标：最终成功率、训练稳定性

**预期结果**：0.3→0.05为最优，兼顾探索效率和最终性能

#### 实验3：协调奖励系数的影响

**实验设置**：
- 对比不同 $\lambda_2$（同步权重）：0.1, 0.3, 0.5
- 评估指标：双臂同步误差、任务成功率

**预期结果**：存在最优值（预期0.3），过大会限制探索，过小则协调不足

#### 实验4：域随机化幅度的影响

**实验设置**：
- 对比：无域随机化、小幅度域随机化（±20%）、大幅度域随机化（±50%）
- 评估指标：sim-to-real gap大小

**预期结果**：中等幅度（±20%~±30%）域随机化最优，平衡鲁棒性和训练效率

#### 实验5：鲁棒性测试

**实验设置**：
- base质量变化：±20%, ±50%, ±80%
- 单臂失效：随机令一臂停止响应
- 外部扰动：施加随机冲击力

**预期结果**：本方法在各种扰动下保持 > 60% 成功率

### 4.2 真机实验

#### 实验6：Sim-to-Real Gap测量

**实验设置**：
- 相同任务（双臂协同定位）在仿真和真机上各运行50次
- 测量成功率、定位精度、完成时间

**预期结果**：真机成功率 > 仿真成功率的80%，定位误差 < 8cm（含标定误差）

#### 实验7：Base姿态保持效果验证

**实验设置**：
- 对比有无CMDP约束两种策略在各30次试验中的姿态偏差
- 使用IMU测量base姿态角

**预期结果**：CMDP约束下姿态偏差RMS < 5°，无约束时 > 15°

---

## 五、实现清单

### 5.1 文件结构

```
SpaceRobotEnv/
├── envs/
│   ├── SpaceRobotDualArm.py          # 双臂环境基类（已有）
│   └── SpaceRobotCost.py             # CMDP代价函数（已有）
├── RL_algorithms/Torch/
│   ├── SAC/SAC_ENV/
│   │   ├── sac.py                    # 标准SAC（已有）
│   │   └── core.py                   # 网络定义（已有）
│   └── MARL_SAC/                    # 新建：多智能体SAC
│       ├── sac_marl.py               # MARL训练主循环
│       └── core_marl.py              # 多智能体网络定义
├── utils/
│   ├── inverse_kinematics.py        # 新建：GJM逆运动学
│   ├── domain_randomization.py       # 新建：域随机化
│   └── real_robot_bridge.py         # 新建：真机桥接层
└── assets/spacerobot/
    └── spacerobot_dualarm.xml       # 双臂Mujoco模型（已有）
```

### 5.2 核心代码模块

#### 模块1：`utils/inverse_kinematics.py`

```python
"""
GJM-based Inverse Kinematics for Dual-Arm Space Robot
基于广义雅可比矩阵的双臂空间机器人逆运动学
"""

import numpy as np
from typing import Tuple

class DualArmGJM:
    def __init__(self, sim):
        self.sim = sim

    def compute_gjm(self, arm_id: int) -> np.ndarray:
        """计算广义雅可比矩阵
        J_G = J_t - J_b * (I - J_b^+ * J_b)
        """
        J_t = self.sim.data.get_jacobi(arm_id, 'tip_frame')
        J_b = self.sim.data.get_jacobi_base()
        I = np.eye(J_b.shape[0])
        J_b_pinv = np.linalg.pinv(J_b)
        J_G = J_t - J_b @ (I - J_b_pinv @ J_b)
        return J_G

    def compute_prior_action(self, goal_pos1: np.ndarray, goal_pos2: np.ndarray) -> np.ndarray:
        """计算Prior动作（双臂）
        输入：两个末端的目标位置
        输出：12维关节速度
        """
        pos1 = self.sim.data.get_body_xpos('tip_frame')
        pos2 = self.sim.data.get_body_xpos('tip_frame1')

        # 期望末端速度
        v_d1 = goal_pos1 - pos1
        v_d2 = goal_pos2 - pos2

        # 加入双臂协调约束
        offset = pos2 - pos1
        offset_desired = goal_pos2 - goal_pos1
        v_sync = offset_desired - offset

        # GJM伪逆求解
        J_G1 = self.compute_gjm(1)
        J_G2 = self.compute_gjm(2)

        u_prior1 = J_G1.T @ np.linalg.inv(J_G1 @ J_G1.T + 1e-6 * np.eye(3)) @ v_d1
        u_prior2 = J_G2.T @ np.linalg.inv(J_G2 @ J_G2.T + 1e-6 * np.eye(3)) @ (v_d2 + 0.3 * v_sync)

        return np.concatenate([u_prior1, u_prior2])
```

#### 模块2：`RL_algorithms/Torch/MARL_SAC/sac_marl.py`

```python
"""
Multi-Agent SAC with Prior Policy Guidance
多智能体SAC + 先验引导策略
"""

import torch
import numpy as np
from copy import deepcopy
from torch.optim import Adam
from memory import ReplayBuffer

class MultiAgentSAC:
    def __init__(self, obs_dim1, obs_dim2, act_dim, prior_weight_init=0.3):
        # 双臂各自的Actor网络
        self.pi1 = MLPActor(obs_dim1, act_dim)
        self.pi2 = MLPActor(obs_dim2, act_dim)
        # 共享Critic网络（接受全局观测）
        self.critic = SharedCritic(obs_dim1 + obs_dim2, act_dim * 2)
        self.critic_target = deepcopy(self.critic)
        # Prior权重
        self.alpha = prior_weight_init
        self.alpha_decay = 0.9995  # 衰减到0.05
        self.alpha_min = 0.05

    def act(self, obs1, obs2, deterministic=False):
        """分散执行：每个Actor仅接收本臂观测"""
        a1 = self.pi1.act(torch.as_tensor(obs1, dtype=torch.float32), deterministic)
        a2 = self.pi2.act(torch.as_tensor(obs2, dtype=torch.float32), deterministic)
        return np.concatenate([a1, a2])

    def compute_loss(self, batch):
        """计算CTDE架构下的Q-loss和策略loss"""
        # 使用全局观测训练Critic
        obs_concat = torch.cat([batch['obs1'], batch['obs2']], dim=1)
        with torch.no_grad():
            a1_next, logp_a1 = self.pi1(batch['obs2'])
            a2_next, logp_a2 = self.pi2(batch['obs2'])
            a_next = torch.cat([a1_next, a2_next], dim=1)
            q1_target = self.critic_target(obs_concat, a_next)
            q2_target = self.critic_target(obs_concat, a_next)
            q_target = torch.min(q1_target, q2_target)
            backup = batch['rew'] + self.gamma * (1 - batch['done']) * (q_target - self.alpha * (logp_a1.mean() + logp_a2.mean()))

        q1_pred = self.critic(batch['obs_concat'], batch['act'])
        loss_critic = ((q1_pred - backup)**2).mean()

        # 策略loss（每个Actor独立优化）
        a1, logp_a1 = self.pi1(batch['obs1'])
        a2, logp_a2 = self.pi2(batch['obs2'])
        a = torch.cat([a1, a2], dim=1)
        q_pi = self.critic(obs_concat, a)
        loss_pi = (self.alpha * (logp_a1.mean() + logp_a2.mean()) - q_pi).mean()

        return loss_critic, loss_pi

    def mix_with_prior(self, rl_action, prior_action):
        """Prior引导混合策略"""
        return self.alpha * rl_action + (1 - self.alpha) * prior_action

    def update_alpha(self):
        """衰减Prior权重"""
        self.alpha = max(self.alpha * self.alpha_decay, self.alpha_min)
```

---

## 六、预期结果

| 指标 | 预期值 | 说明 |
|------|--------|------|
| 仿真双臂协同成功率 | > 85% | 500 epochs训练后 |
| 训练初期收敛速度 | 比SpaceOctopus快2-3倍 | Prior引导效果 |
| sim-to-real gap | < 20% | 真机成功率/仿真成功率 |
| 真机单臂定位精度 | < 5cm | 含标定误差 |
| 真机双臂协同成功率 | > 70% | 50次试验统计 |
| Base姿态偏差RMS | < 5°（有CMDP） | 操作过程中 |

---

## 七、时间线

| 阶段 | 时间 | 内容 |
|------|------|------|
| **Phase 1** | 第1-2月 | 环境理解 + GJM先验策略实现 |
| **Phase 2** | 第2-3月 | CTDE MARL框架搭建 |
| **Phase 3** | 第3-4月 | 协调奖励设计 + Prior引导训练 |
| **Phase 4** | 第4-5月 | 域随机化训练 + 仿真调优 |
| **Phase 5** | 第5-6月 | 真机接口开发 + 单臂调试 |
| **Phase 6** | 第6-7月 | 真机实验 + 对比实验 |
| **Phase 7** | 第7-8月 | 鲁棒性测试 |
| **Phase 8** | 第8-10月 | 论文写作 + 投稿 |

---

## 八、论文结构规划

```
Title: Prior Policy Guided Multi-Agent Reinforcement Learning for Dual-Arm Free-Floating Space Robot Manipulation

Abstract
├── Problem: Dual-arm coordination on free-floating space robot
├── Method: MARL + Prior Policy Guidance + CTDE + CMDP
├── Experiment: Simulation + Air-floating satellite validation
└── Results: >85% success rate, sim-to-real gap <20%

1. Introduction
   ├── Space robot dual-arm manipulation challenges
   ├── Prior works limitations (SAC, SpaceOctopus, EfficientLPT)
   └── Our contributions

2. Related Work
   ├── Space robot control methods
   ├── Multi-agent RL (SpaceOctopus)
   ├── Prior policy guidance (EfficientLPT 2209.01434)
   └── Safe RL / CMDP

3. Background
   ├── Free-floating space robot dynamics
   ├── GJM-based IK
   └── CMDP formulation

4. Method
   ├── System architecture (CTDE)
   ├── Prior policy design (GJM-based)
   ├── Coordination reward design
   ├── Mixed policy execution
   └── CMDP safety constraint

5. Experiments
   ├── Simulation setup
   ├── Ablation study (Prior weight, coordination reward)
   ├── Comparative results (vs SAC, SpaceOctopus, Pure IK)
   └── Domain randomization effectiveness

6. Real Robot Validation
   ├── Platform description (air-floating satellite)
   ├── Sim-to-real bridge
   ├── Real robot experiments
   └── Sim-to-real gap analysis

7. Conclusion

References
```

---

## 九、潜在风险与应对

| 风险 | 概率 | 影响 | 应对策略 |
|------|------|------|----------|
| 真机调试周期过长 | 中 | 高 | 仿真优先，所有算法仿真验证通过后再上真机 |
| sim-to-real gap过大 | 中 | 中 | 增大域随机化幅度，添加观测噪声 |
| Prior权重衰减速率不适 | 低 | 中 | 通过消融实验选取最优值 |
| 双臂协调失败 | 中 | 高 | 分阶段调试：先单臂、再双臂同步 |
| 动捕标定误差大 | 低 | 高 | 多次标定取平均，实时误差补偿 |

---

## 十、参考文献

1. **EfficientLPT** (2209.01434): SAC + Prior Policy Guidance，混合策略思想来源
2. **SpaceOctopus** (2403.08219, IROS 2024): 分散式MARL空间机器人，作者团队已有工作
3. **SAC (Spinning Up)**: PyTorch SAC标准实现参考
4. **CMDP Survey**: 安全强化学习约束处理方法
5. **Domain Randomization Survey**: sim-to-real迁移的域随机化策略

---

*文档版本：v1.0*
*创建日期：2026-04-23*
*目标：RAL/IROS Q2期刊*
