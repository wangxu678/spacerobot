# 四臂空间机器人 MARL 研究思路

**版本**: v2.0  
**更新**: 2026-05-08

---

## 一、研究动机

### 1.1 背景
空间机器人在轨服务（On-Orbit Servicing, OOS）是未来空间任务的关键技术，包括：
- 卫星捕获与稳定
- 在轨维修与部件更换
- 空间碎片清理
- 航天器组装

### 1.2 挑战
1. **动力学耦合**：机械臂运动导致基座漂移（自由漂浮）
2. **多臂协调**：四条臂需要协同工作，避免干涉
3. **任务分配**：动态分配臂到目标，优化效率
4. **样本效率**：空间环境训练成本高，需要快速学习

### 1.3 现有方法局限
- **传统控制**：需要精确建模，对扰动敏感
- **单臂RL**：无法处理多臂协调
- **集中式MARL**：动作空间爆炸（6^4 = 1296维）
- **纯RL**：样本效率低，训练时间长

---

## 二、核心思路

### 2.1 整体框架
```
先验知识（GJM逆运动学）
    ↓
  引导探索
    ↓
强化学习（SAC）
    ↓
  策略优化
    ↓
任务分配（Sinkhorn）
    ↓
  协调执行
```

### 2.2 三大创新点

#### 创新1：Prior-RL 混合策略
**问题**：纯RL探索效率低，难以学习复杂运动学

**解决方案**：
- **Prior**: GJM（广义雅可比矩阵）逆运动学
  - 物理约束：考虑基座漂移
  - 解析解：快速计算期望关节速度
  - 归一化：匹配RL动作范围
  
- **混合策略**：
  ```
  action = α·RL_action + (1-α)·Prior_action
  α: 0.3 → 0.05 (exponential decay)
  ```

- **优势**：
  - 初期：Prior主导，快速接近目标
  - 后期：RL主导，精细优化
  - 样本效率提升 ~2-3倍

#### 创新2：CTDE 多智能体架构
**问题**：集中式动作空间过大，分散式缺乏协调

**解决方案**：
- **训练阶段**：Critic使用全局信息（112D obs + 24D action）
- **执行阶段**：每个Actor仅用局部信息（28D obs）
- **优势**：
  - 训练时学习协调策略
  - 执行时分散决策，可扩展
  - 避免动作空间爆炸

#### 创新3：可学习任务分配
**问题**：固定分配效率低，贪心分配不可微

**解决方案**：
- **ScoreCalculator**: 学习臂-目标匹配分数
  - 输入：tip_pos + goal_pos (6D)
  - 输出：匹配分数 + 距离先验
  
- **Sinkhorn算法**: 可微软分配
  - 双随机矩阵：行和=1，列和=1
  - 温度参数：控制软硬程度
  - 梯度回传：端到端优化

- **训练目标**：
  ```
  L_assign = E[soft_assign × distance_matrix]
  ```

- **优势**：
  - 端到端学习最优分配
  - 考虑动态障碍和干涉
  - 比贪心更优（理论上）

---

## 三、技术路线

### 3.1 阶段划分

```
Phase 1: 基础到达任务（已完成）
  ├─ 环境：SpaceRobotQuadArm-v0
  ├─ 任务：四臂末端到达随机目标
  └─ 目标：验证框架可行性

Phase 2: 复杂协调任务（已完成）
  ├─ 环境：SpaceRobotCaptureRepair-v0
  ├─ 任务：侧臂捕获 → 顶臂维修
  └─ 目标：验证两阶段协调能力

Phase 3: 对比实验（进行中）
  ├─ M1-M6配置对比
  ├─ 消融实验
  └─ 目标：量化各组件贡献

Phase 4: 论文撰写（待开始）
  ├─ 实验分析
  ├─ 可视化
  └─ 论文投稿
```

### 3.2 实验设计逻辑

#### 对比维度
1. **Prior vs No-Prior**：验证先验引导效果
2. **Assignment方法**：none < greedy < learned
3. **任务复杂度**：reach < capture_repair

#### 实验矩阵
```
         │ None │ Greedy │ Learned │
─────────┼──────┼────────┼─────────┤
No-Prior │  M1  │   M3   │    -    │
Prior    │  M2  │   M4   │   M5    │
```

#### 预期结果
```
成功率: M1 < M3 < M2 < M4 < M5
样本效率: M1 < M3 < M2 < M4 < M5
```

---

## 四、关键技术细节

### 4.1 GJM Prior 原理

**问题**：自由漂浮机器人，基座会漂移

**GJM定义**：
```
J_G = J_t @ (I - J_b^+ @ J_b)
```
- `J_t`: 末端雅可比矩阵
- `J_b`: 基座雅可比矩阵
- `J_b^+`: 阻尼伪逆

**物理意义**：
- `J_b^+ @ J_b`: 投影到基座运动空间
- `I - J_b^+ @ J_b`: 零空间投影（不影响基座）
- `J_G`: 最小化基座扰动的末端雅可比

**求解**：
```python
v_des = gain * (goal - current_pos)  # 期望速度
qvel = J_G^+ @ v_des  # 关节速度
```

### 4.2 虚拟焊接机制

**问题**：抓取后如何保持相对位置？

**解决方案**：PD力约束
```python
rel_pos = target_pos - chaser_pos
rel_vel = target_vel - chaser_vel
F = -Kp * (rel_pos - grasp_rel_pos) - Kd * rel_vel
sim.data.qfrc_applied[0:3] += F  # 施加到基座
```

**参数**：
- Kp = 50.0（位置增益）
- Kd = 10.0（速度增益）

**效果**：
- 抓取后两卫星相对位置稳定
- 允许小幅相对运动（柔性约束）

### 4.3 Sinkhorn 算法

**目标**：将分数矩阵转为双随机矩阵

**步骤**：
```python
S = scores / temperature  # 温度缩放
A = softmax(S, dim=-1)    # 初始化
for _ in range(num_iters):
    A = A / A.sum(dim=1, keepdim=True)  # 行归一化
    A = A / A.sum(dim=0, keepdim=True)  # 列归一化
```

**性质**：
- 可微：梯度可回传
- 软分配：训练时用软分配，推理时用硬分配（Hungarian）
- 收敛：迭代20次通常足够

---

## 五、理论分析

### 5.1 为什么 Prior 有效？

**信息论视角**：
- Prior提供了任务结构的先验知识
- 减少了策略搜索空间
- 相当于"warm start"

**优化视角**：
- Prior提供了好的初始化
- RL在Prior基础上微调
- 避免陷入局部最优

**样本效率**：
```
纯RL: 需要探索整个动作空间
Prior-RL: 只需探索Prior附近的局部空间
```

### 5.2 为什么 CTDE 有效？

**信息不对称**：
- 训练：全局信息 → 学习协调
- 执行：局部信息 → 分散决策

**Credit Assignment**：
- Critic评估联合动作价值
- 每个Actor学习自己的贡献
- 避免"lazy agent"问题

### 5.3 为什么 Learned Assignment 更优？

**贪心局限**：
- 只考虑当前距离
- 忽略未来干涉
- 无法学习任务特定模式

**Learned优势**：
- 端到端优化
- 考虑动态障碍
- 学习任务特定启发式

---

## 六、实验假设

### H1: Prior 提升样本效率
**假设**：Prior-RL比纯RL样本效率提升2-3倍

**验证**：
- 对比M1 vs M2的学习曲线
- 统计达到80%成功率所需步数

### H2: Assignment 提升性能
**假设**：learned > greedy > none

**验证**：
- 对比M2 vs M4 vs M5的最终成功率
- 分析分配质量（平均距离）

### H3: 组件协同效应
**假设**：Prior + Assignment > Prior + None + Assignment

**验证**：
- M5 > M2 + M4 - M1（超线性增益）

---

## 七、潜在问题与对策

### 问题1：训练不稳定
**原因**：
- 四臂协调难度大
- 奖励稀疏（成功奖励）
- 探索不足

**对策**：
- 增加密集奖励分量
- 调整Prior权重衰减速度
- 增大replay buffer

### 问题2：Learned Assignment 不收敛
**原因**：
- Sinkhorn梯度消失
- 分配loss与RL loss冲突
- 温度参数不合适

**对策**：
- 独立优化器（已实现）
- 调整温度参数（0.1 → 0.5）
- 增加距离先验权重

### 问题3：基座漂移过大
**原因**：
- Prior未完全消除基座扰动
- RL学习到"作弊"策略

**对策**：
- 增大coord_penalty权重
- 在奖励中显式惩罚基座速度
- 调整GJM阻尼参数

---

## 八、创新点总结

### 算法创新
1. **Prior-RL混合**：首次将GJM先验与SAC结合
2. **可学习分配**：端到端优化任务分配
3. **两阶段任务**：捕获-维修复杂协调

### 工程创新
1. **虚拟焊接**：PD力约束模拟抓取
2. **观测设计**：119D包含完整状态信息
3. **模块化架构**：易于扩展和复用

### 实验创新
1. **系统对比**：M1-M6全面评估
2. **消融实验**：量化各组件贡献
3. **可视化工具**：增强版viewer

---

## 九、论文结构（草案）

### Abstract
- 问题：多臂空间机器人协调控制
- 方法：Prior-RL + CTDE + Learned Assignment
- 结果：样本效率提升X倍，成功率达Y%

### 1. Introduction
- 背景与动机
- 现有方法局限
- 本文贡献

### 2. Related Work
- 空间机器人控制
- 多智能体强化学习
- 任务分配算法

### 3. Problem Formulation
- 环境建模（MuJoCo）
- 任务定义（捕获-维修）
- 奖励设计

### 4. Method
- 4.1 CTDE架构
- 4.2 GJM Prior
- 4.3 Learned Assignment
- 4.4 训练算法

### 5. Experiments
- 5.1 实验设置
- 5.2 对比实验（M1-M6）
- 5.3 消融实验
- 5.4 可视化分析

### 6. Discussion
- 结果分析
- 局限性
- 未来工作

### 7. Conclusion

---

## 十、时间规划

### Week 1（本周）
- [x] 框架搭建
- [x] 环境开发
- [x] 算法实现
- [ ] 冒烟测试
- [ ] 启动M1-M6实验

### Week 2
- [ ] 完成M1-M6训练
- [ ] 数据收集与分析
- [ ] 消融实验

### Week 3
- [ ] 可视化与图表
- [ ] 论文初稿
- [ ] 实验补充

### Week 4
- [ ] 论文修改
- [ ] 代码整理
- [ ] 投稿准备

---

## 十一、参考文献（待补充）

1. Dubowsky, S., & Papadopoulos, E. (1993). The kinematics, dynamics, and control of free-flying and free-floating space robotic systems. IEEE Transactions on Robotics and Automation.

2. Lowe, R., et al. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. NeurIPS.

3. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature.

4. Haarnoja, T., et al. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. ICML.

5. Mena, G., et al. (2018). Learning latent permutations with gumbel-sinkhorn networks. ICLR.

---

**最后更新**: 2026-05-08  
**状态**: 思路完整，进入实验阶段
