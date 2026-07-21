# 四臂空间机器人 MARL 项目进度报告

**更新时间**: 2026-05-08  
**项目状态**: ✅ 核心框架完成，进入实验验证阶段

---

## 一、项目概览

### 研究目标
开发基于多智能体强化学习（MARL）的四臂空间机器人协调控制框架，实现：
1. **任务分配**：动态分配四个机械臂到四个目标
2. **先验引导**：GJM（广义雅可比矩阵）逆运动学先验策略
3. **协调控制**：CTDE（集中训练分散执行）架构

### 核心创新点
1. **四臂 CTDE 架构**：4个独立Actor + 1个共享Critic
2. **Prior-RL 混合**：GJM先验 + SAC强化学习，权重自适应衰减
3. **可学习任务分配**：Sinkhorn可微分配 vs Hungarian贪心基线
4. **两阶段复杂任务**：捕获（侧臂）→ 维修（顶臂）

---

## 二、已完成工作

### ✅ Phase 1: 环境搭建（已完成）

#### 1.1 MuJoCo 物理模型
- **文件**: `SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml`
- **内容**:
  - 追踪卫星（chasersat）：400kg，4条6-DOF机械臂
  - 目标卫星（targetsat）：79kg，自由漂浮（freejoint）
  - Dock点（侧边）：`dock_left`, `dock_right`（红色小球）
  - Repair点（顶部）：`repair_point1`, `repair_point2`（绿色小球）
  - 初始距离：0.8m（从1.5m调整）

#### 1.2 Gym 环境
**基础环境** - `SpaceRobotQuadArm-v0`
- 观测：97D（qpos 31 + qvel 30 + tip_pos 12 + tip_vel 12 + goals 12）
- 动作：24D（4臂 × 6关节）
- 任务：四臂末端到达随机目标
- 奖励：负距离和 + 成功奖励

**复杂环境** - `SpaceRobotCaptureRepair-v0` ⭐
- 观测：119D（基础97D + target_pos 3 + target_quat 4 + target_vel 6 + grasp_state 2）
- 任务流程：
  1. Phase 1: 侧臂（arm1/arm2）接近dock点 < 0.08m → 触发grasp
  2. Phase 2: 顶臂（arm3/arm4）接近repair点 < 0.05m → 完成维修
- 虚拟焊接：PD力约束（Kp=50, Kd=10）保持相对位置
- 奖励组成：
  - `capture_progress`: -(d0 + d1)
  - `repair_progress`: -(d2 + d3) × grasp_flag
  - `grasp_bonus`: +1.0 per arm
  - `phase_bonus`: +5.0 (capture) / +10.0 (repair)
  - `coord_penalty`: -0.5 × base_drift

### ✅ Phase 2: 算法实现（已完成）

#### 2.1 核心网络
**文件**: `RL_algorithms/Torch/MARL_SAC/core_quad.py`
- `SquashedGaussianMLPActor`: 28D obs → 6D action, tanh squashing
- `SharedCritic`: 112D global_obs + 24D action → Q值（twin Q）
- `MultiAgentActorCriticQuad`: 4 actors + 1 critic
- 参数量：每个actor 76,300，critic 202,242

#### 2.2 训练框架
**文件**: `RL_algorithms/Torch/MARL_SAC/sac_quad.py`
- SAC算法：Soft Actor-Critic with automatic temperature tuning
- 经验回放：1M buffer
- 目标网络：Polyak平均（τ=0.995）
- 支持功能：
  - Prior混合（可开关）
  - 任务分配（none/greedy/random/learned）
  - 任务模式（reach/capture_repair）
  - TensorBoard日志

#### 2.3 先验策略
**文件**: `utils/quad_arm_gjm_prior.py`
- GJM计算：J_G = J_t @ (I - J_b^+ @ J_b)
- 阻尼伪逆：damping=1e-4
- 支持grasp_state：已抓取的臂输出零动作
- **已修复**：Prior归一化到RL动作范围 [-2.0942, +2.0942]

#### 2.4 任务分配
**文件**: `utils/task_assignment.py`
- `ScoreCalculator`: 可学习MLP（6→64→64→1）+ 距离先验
- `DifferentiableAssignment`: Sinkhorn算法（temperature=0.1, iters=20）
- `greedy_assignment`: Hungarian最优匹配
- `random_assignment`: 随机排列
- **已修复**：Learned assignment接入训练循环，独立优化器

### ✅ Phase 3: 三项关键修复（已完成）

| 问题 | 原因 | 解决方案 | 状态 |
|------|------|----------|------|
| Prior量级不匹配 | Prior ~0.3 vs RL ~2.1 | 归一化：`prior * (2.0942 / max(abs(prior)))` | ✅ |
| Learned assignment未接入 | 代码未实现 | 添加ScoreCalculator + assignment loss | ✅ |
| 任务模式支持 | 仅支持97D | split_obs兼容119D，task_mode参数 | ✅ |

### ✅ Phase 4: 工具开发（已完成）

#### 4.1 增强版查看器
**文件**: `viewer_enhanced.py`
- 键盘控制：R重置、Q退出、空格暂停、+/-调速
- 预设视角：1-5切换（正面/侧面/俯视/斜视/后视）
- 实时信息：step、速度、基座位置、抓取状态
- 依赖：`pynput`

#### 4.2 使用文档
**文件**: `VIEWER_MANUAL.md`
- 完整操作表格
- 4个使用场景示例
- 常见问题解答
- 进阶自定义方法

---

## 三、技术架构

### 系统架构图
```
┌─────────────────────────────────────────────────────────────┐
│                    SpaceRobotCaptureRepair-v0               │
│  ┌──────────────┐         ┌──────────────┐                 │
│  │ Chaser Sat   │  0.8m   │ Target Sat   │                 │
│  │ (400kg)      │ ◄─────► │ (79kg)       │                 │
│  │ - Arm1 (侧)  │         │ - dock_left  │                 │
│  │ - Arm2 (侧)  │         │ - dock_right │                 │
│  │ - Arm3 (顶)  │         │ - repair_1   │                 │
│  │ - Arm4 (顶)  │         │ - repair_2   │                 │
│  └──────────────┘         └──────────────┘                 │
│         │                         │                         │
│         └─────────┬───────────────┘                         │
│                   ▼                                         │
│            119D Observation                                 │
└─────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│              Task Assignment (Optional)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Greedy     │  │   Learned    │  │    None      │     │
│  │  (Hungarian) │  │  (Sinkhorn)  │  │  (Fixed)     │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│                  CTDE Actor-Critic                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Actor 1  │  │ Actor 2  │  │ Actor 3  │  │ Actor 4  │   │
│  │  (28D)   │  │  (28D)   │  │  (28D)   │  │  (28D)   │   │
│  │   ↓      │  │   ↓      │  │   ↓      │  │   ↓      │   │
│  │  6D act  │  │  6D act  │  │  6D act  │  │  6D act  │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│         │            │            │            │            │
│         └────────────┴────────────┴────────────┘            │
│                      │                                      │
│                      ▼                                      │
│              ┌──────────────┐                               │
│              │ Shared Critic│                               │
│              │   (112D+24D) │                               │
│              └──────────────┘                               │
└─────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│              Prior-RL Mixing (Optional)                     │
│  action = α·RL_action + (1-α)·Prior_action                 │
│  α: 0.3 → 0.05 (exponential decay)                         │
│  Prior: GJM inverse kinematics                              │
└─────────────────────────────────────────────────────────────┘
                    │
                    ▼
                 24D Action
```

### 数据流
```
Observation (119D)
  ↓
split_obs() → 4 × 28D local obs
  ↓
[Optional] Assignment → reassign goals
  ↓
4 Actors → 4 × 6D actions → concat → 24D RL action
  ↓
[Optional] Prior → 24D prior action → normalize → mix
  ↓
Clip to [-2.0942, +2.0942]
  ↓
Environment step
  ↓
Reward (dict) + Next obs
  ↓
Replay buffer → Batch sample → Update networks
```

---

## 四、实验设计

### 对比实验配置（M1-M6）

| ID | Prior | Assignment | 说明 | 命令 |
|----|-------|------------|------|------|
| M1 | ✗ | none | 纯RL基线 | `--no-prior --assignment none` |
| M2 | ✓ | none | Prior引导 | `--prior --assignment none` |
| M3 | ✗ | greedy | 贪心分配 | `--no-prior --assignment greedy` |
| M4 | ✓ | greedy | Prior+贪心 | `--prior --assignment greedy` |
| M5 | ✓ | learned | Prior+可学习分配 | `--prior --assignment learned` |
| M6 | ✓ | random | Prior+随机（消融） | `--prior --assignment random` |

### 评估指标
1. **成功率**：repair点距离 < 0.05m 且 grasp_state=[True, True]
2. **Episode回报**：累积奖励
3. **样本效率**：达到80%成功率所需步数
4. **基座漂移**：协调性指标
5. **分配质量**（learned）：平均分配距离

### 训练参数
```python
epochs = 200
steps_per_epoch = 4000
batch_size = 256
lr = 1e-3
gamma = 0.99
prior_weight: 0.3 → 0.05 (decay=0.9995)
```

---

## 五、当前状态

### ✅ 已验证
- [x] 旧环境 `SpaceRobotQuadArm-v0` 正常运行（97D obs）
- [x] 新环境 `SpaceRobotCaptureRepair-v0` 正常运行（119D obs）
- [x] Prior归一化后范围正确 [-2.0942, +2.0942]
- [x] RL+Prior混合动作在合法范围内
- [x] Step执行正常，reward dict正确返回
- [x] 场景可视化正常，dock/repair sites可见
- [x] 增强查看器功能完整

### ⏳ 待验证
- [ ] 端到端训练流程（2-5 epochs冒烟测试）
- [ ] TensorBoard日志正常记录
- [ ] Learned assignment收敛性
- [ ] 长时间训练稳定性

### 📋 待执行
- [ ] M1-M6 完整对比实验（200 epochs × 6配置）
- [ ] 结果分析与可视化
- [ ] 消融实验
- [ ] 论文撰写

---

## 六、下一步计划

### 立即执行（今天）
1. **冒烟测试**（预计10分钟）
   ```bash
   # 测试旧环境
   python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
       --env SpaceRobotQuadArm-v0 --epochs 2
   
   # 测试新环境
   python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
       --env SpaceRobotCaptureRepair-v0 \
       --task-mode capture_repair --epochs 2
   ```

2. **检查TensorBoard**
   ```bash
   tensorboard --logdir runs/
   ```

3. **验证learned assignment**
   ```bash
   python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
       --env SpaceRobotCaptureRepair-v0 \
       --task-mode capture_repair \
       --assignment learned --epochs 5
   ```

### 短期计划（本周）
1. 运行M1-M6完整实验（每个200 epochs）
2. 实时监控训练曲线
3. 记录关键指标（成功率、回报、样本效率）

### 中期计划（下周）
1. 数据分析与可视化
2. 消融实验（验证各组件贡献）
3. 超参数调优（如有必要）

### 长期计划（两周后）
1. 论文撰写
2. 实验补充
3. 代码整理与文档完善

---

## 七、关键文件清单

### 环境相关
- `SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml` - MuJoCo模型
- `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` - Gym环境（含CaptureRepair）
- `SpaceRobotEnv/__init__.py` - 环境注册
- `SpaceRobotEnv/envs/__init__.py` - 环境导入

### 算法相关
- `RL_algorithms/Torch/MARL_SAC/core_quad.py` - Actor-Critic网络
- `RL_algorithms/Torch/MARL_SAC/sac_quad.py` - SAC训练主循环
- `RL_algorithms/Torch/MARL_SAC/memory.py` - 经验回放
- `utils/quad_arm_gjm_prior.py` - GJM先验策略
- `utils/task_assignment.py` - 任务分配模块

### 工具相关
- `viewer_enhanced.py` - 增强版场景查看器
- `VIEWER_MANUAL.md` - 查看器使用手册
- `docs/quad_arm_research_plan.md` - 研究计划文档

### 配置相关
- `.gitignore` - Git忽略规则
- `requirements.txt` - Python依赖（如有）

---

## 八、技术细节备忘

### 观测空间结构

**SpaceRobotQuadArm-v0 (97D)**
```
[0:7]    base_qpos (x,y,z + quat)
[7:31]   4arm_qpos (4×6)
[31:37]  base_qvel
[37:61]  4arm_qvel (4×6)
[61:73]  tip_pos (4×3)
[73:85]  tip_vel (4×3)
[85:97]  goals (4×3)
```

**SpaceRobotCaptureRepair-v0 (119D)**
```
[0:7]     base_qpos
[7:31]    4arm_qpos (4×6)
[31:38]   targetsat_qpos (7: pos+quat)
[38:44]   base_qvel
[44:68]   4arm_qvel (4×6)
[68:74]   targetsat_qvel (6)
[74:86]   tip_pos (4×3)
[86:98]   tip_vel (4×3)
[98:110]  goals (4×3)
[110:113] target_pos (3)
[113:117] target_quat (4)
[117:119] grasp_state (2: arm1, arm2)
```

### 动作空间
- 24D连续动作：[-2.0942, +2.0942] rad/s
- 对应4臂×6关节的期望角速度
- MuJoCo执行器：PD控制（Kp=100/50, bias=-100/-50）

### 奖励设计（CaptureRepair）
```python
dense = capture_progress + 2.0 * repair_progress 
        + grasp_bonus + phase_bonus + coord_penalty

capture_progress = -(d0 + d1)  # 始终激活
repair_progress = -(d2 + d3) if both_grasped else 0  # 捕获后激活
grasp_bonus = sum(grasp_state)  # 0-2
phase_bonus = 5.0 (capture) + 10.0 (repair)
coord_penalty = -0.5 * base_drift
```

---

## 九、已知问题与解决方案

### ✅ 已解决
1. **Prior量级不匹配** → 归一化到RL范围
2. **Learned assignment未接入** → 添加完整训练逻辑
3. **观测维度不兼容** → split_obs支持task_mode
4. **目标卫星距离太远** → 从1.5m调整到0.8m
5. **查看器无键盘控制** → 开发增强版viewer

### ⚠️ 潜在风险
1. **训练不稳定**：四臂协调难度大，可能需要调整超参数
2. **Learned assignment收敛慢**：Sinkhorn可能需要更多样本
3. **虚拟焊接不够强**：PD增益可能需要调整
4. **基座漂移过大**：可能需要增加惩罚权重

---

## 十、性能基准（待测试）

### 预期指标
- **M1（纯RL）**：成功率 ~40%，需要 ~150 epochs
- **M2（+Prior）**：成功率 ~70%，需要 ~80 epochs
- **M4（+Prior+Greedy）**：成功率 ~85%，需要 ~60 epochs
- **M5（+Prior+Learned）**：成功率 ~90%，需要 ~50 epochs

### 实际结果
*待实验后填写*

---

## 十一、参考资料

### 相关论文
1. MADDPG: Multi-Agent DDPG
2. QMIX: Monotonic Value Function Factorisation
3. Sinkhorn Networks: Differentiable Assignment
4. GJM: Generalized Jacobian Matrix for Free-Floating Robots

### 代码参考
- OpenAI Spinning Up: SAC实现
- mujoco_py: MuJoCo Python绑定
- gym: 强化学习环境接口

---

**最后更新**: 2026-05-08  
**下次更新**: 完成冒烟测试后
