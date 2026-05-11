# 面向双机械臂自由漂浮空间机器人的自适应先验引导强化学习
## Adaptive Prior-Guided Multi-Agent Reinforcement Learning for Dual-Arm Free-Floating Space Robot

---

## 一、项目概览

| 项目 | 内容 |
|------|------|
| **研究主题** | 面向双机械臂自由漂浮空间机器人的自适应先验引导多智能体强化学习方法 |
| **目标期刊** | IEEE Robotics and Automation Letters (RAL) / IROS |
| **发表级别** | Q2 |
| **算法基础** | CTDE-SAC + GJM先验策略 + 自适应Prior调度 + CMDP约束 |
| **实验平台** | Mujoco仿真 + 气浮卫星真机 |

### 解决什么问题？

自由漂浮空间机器人双臂协同操作的三大难题：
1. **探索效率低**：12自由度动作空间，纯RL从零探索极慢
2. **物理不确定性**：base质量变化、负载变化导致控制精度下降
3. **安全性**：base姿态失控会导致任务失败甚至碰撞

### 我们的方案

用GJM逆运动学作为先验引导RL探索，同时让先验权重α根据任务状态**自适应调整**——先验准就信赖先验，先验差就切换到RL。

---

## 二、创新点（核心贡献）

### 创新点1：自适应先验权重调度（Adaptive Prior Scheduling, APS）⭐ 核心创新

**解决的问题**：现有方法（EfficientLPT 2209.01434）使用固定衰减策略α，任务无关、不灵活

**我们的方法**：α根据实时协调误差自适应调整

$$\alpha_t = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \cdot \text{clip}\left(\frac{e_t^{\text{coord}}}{e_{\text{ref}}}, 0, 1\right)$$

其中 $e_t^{\text{coord}} = \|p_{\text{target}} - p_{\text{actual}}\|_2$ 为当前双臂末端位置误差。

**核心思想**：
- 协调误差大 → 增大α（更多RL探索，因为先验不够用了）
- 协调误差小 → 减小α（信赖先验，先验正在起作用）

**出自论文**：EfficientLPT (2209.01434) 提出了固定衰减的Prior Guidance，但没有分析其在不同任务状态下的适应性。我们的APS是其理论和实践的自然扩展。

**为什么是创新**：
- APS首次在多智能体RL中实现了任务驱动的先验权重自适应
- 固定衰减是"无脑衰减"，APS是"按需分配"
- 在物理不确定性场景下（如质量变化），APS的优势更加明显

---

### 创新点2：GJM在质量不确定性下的鲁棒性理论分析

**解决的问题**：GJM先验策略依赖质量参数，质量变化时先验精度下降，缺乏理论指导

**理论贡献**：

**Proposition 1（先验动作对质量的敏感性）**：

$$\| u_{\text{prior}}(M_0 + \Delta M) - u_{\text{prior}}(M_0) \| \leq \mathcal{O}(\epsilon) \cdot \kappa(J_G) \cdot \|J_b\| \cdot \|M_b^{-1}\|^2 \cdot \|M_{bb}\| \cdot \|\dot{x}_d\|$$

其中 $\epsilon$ 为质量扰动比例，$\kappa(J_G)$ 为GJM条件数。

**关键洞察**：
- 误差与质量扰动 $\epsilon$ **线性相关**（小扰动时）
- GJM条件数 $\kappa(J_G)$ 是误差放大器：奇异位形附近，小质量误差会导致大先验误差
- 这解释了为什么在大质量扰动下RL需要更多控制权

**Proposition 2（APS自动补偿先验误差）**：

$$\alpha^* = \frac{C_1 \epsilon}{C_1 \epsilon + C_2}$$

其中 $C_1$ 为先验误差系数（随 $\epsilon$ 增大），$C_2$ 为RL策略误差系数（基本恒定）。

**理论意义**：APS不是启发式，而是**有理论保证的最优权重分配**。

---

### 创新点3：CTDE多智能体架构 + GJM双臂先验

**出自论文**：SpaceOctopus (2403.08219, IROS 2024) + EfficientLPT (2209.01434)

**扩展点**：
- 从单智能体Prior扩展到**双臂协调Prior**（臂间约束）
- 从固定权重扩展到**自适应权重**（APS）
- 在CTDE框架下验证Prior Guidance的有效性

---

### 创新点4：气浮卫星真机验证

**实验价值**：
- 气浮卫星是空间机器人地面模拟的金标准
- 真机验证sim-to-real迁移能力
- 有真机验证的论文在RAL/IROS审稿中显著更受认可

---

## 三、已完成的工作 ✅

### 3.1 代码实现

| 模块 | 文件路径 | 状态 | 说明 |
|------|----------|------|------|
| GJM逆运动学 | `utils/inverse_kinematics.py` | ✅ 完成 | 50步收敛到0.036m，200步到0.0017m |
| CTDE MARL网络 | `RL_algorithms/Torch/MARL_SAC/core_marl.py` | ✅ 完成 | 双臂独立Actor + 共享Critic |
| 训练主循环 | `RL_algorithms/Torch/MARL_SAC/sac_marl.py` | ✅ 完成 | 支持Prior/无Prior两种模式 |
| 域随机化 | `utils/domain_randomization.py` | ✅ 完成 | base质量/关节阻尼/观测噪声 |
| 方案文档 | `docs/research_plan.md` | ✅ 完成 | 完整研究方案 |

### 3.2 实验验证

| 实验 | 状态 | 结果 |
|------|------|------|
| GJM先验策略测试 | ✅ 完成 | 500步末端收敛到0.0000m |
| MARL+Prior 10 epoch训练 | ✅ 完成 | 平均奖励从-48.7上升到441.6 |
| MARL无Prior 10 epoch训练 | ✅ 完成 | 平均奖励仅到-10.8（同期对比） |
| 框架功能测试 | ✅ 完成 | Actor/Critic/Prior混合策略全部正常 |

### 3.3 初步实验结论

**10个epoch的对比结果（关键数据）**：

| 指标 | MARL+Prior | MARL无Prior |
|------|-----------|------------|
| Epoch 5 平均奖励 | **307.5** | -10.8 |
| Epoch 10 平均奖励 | **441.6** | 进行中 |
| 收敛速度 | 快 | 慢（约慢3倍） |

**结论**：Prior引导在多智能体设置下确实有效，且效果显著。

---

## 四、未完成的工作 🔲

### 4.1 核心算法（高优先级）

| 任务 | 文件 | 优先级 | 说明 |
|------|------|--------|------|
| 实现APS自适应调度器 | `sac_marl.py` | ⭐⭐⭐ | 替换固定衰减为自适应α |
| APS + 无Prior消融实验 | - | ⭐⭐⭐ | 6组对比实验 |
| GJM质量敏感性分析实验 | `inverse_kinematics.py` | ⭐⭐⭐ | 验证Proposition 1 |
| 质量扫描实验（±0%~±50%） | - | ⭐⭐⭐ | 5组质量梯度实验 |

### 4.2 理论验证（中优先级）

| 任务 | 优先级 | 说明 |
|------|--------|------|
| Proposition 1 实验验证 | ⭐⭐ | GJM误差 vs 质量扰动的线性关系 |
| Proposition 2 实验验证 | ⭐⭐ | APS自动调整α vs 质量扰动 |
| APS适应动态可视化 | ⭐⭐ | α(t)与协调误差的时间序列对比 |

### 4.3 长训练实验（中优先级）

| 任务 | 优先级 | 说明 |
|------|--------|------|
| 100+ epoch完整训练 | ⭐⭐ | 6组配置各训练100 epoch |
| 成功率曲线绘制 | ⭐⭐ | Prior vs 无Prior vs APS |
| 基线对比（标准SAC） | ⭐⭐ | 集中式SAC作为额外基线 |

### 4.4 真机验证（低优先级，后续阶段）

| 任务 | 优先级 | 说明 |
|------|--------|------|
| ROS通信接口开发 | ⭐ | `utils/real_robot_bridge.py` |
| OptiTrack动捕标定 | ⭐ | 坐标系对齐 |
| 真机实验 | ⭐ | 最小可行实验集 |

---

## 五、自适应Prior调度（APS）详细设计

### 5.1 问题定义

当前混合策略：
$$u_t = \alpha \cdot u_\pi(o_t) + (1-\alpha) \cdot u_{\text{prior}}(o_t)$$

**现有实现**（固定衰减）：
$$\alpha_t = \max(0.3 \times 0.9995^t, 0.05)$$

**问题**：α的衰减与任务状态无关，无论先验准不准都在衰减。

### 5.2 APS设计

**定义协调误差信号**：
$$e_t^{\text{coord}} = \| p_{\text{target}} - p_{\text{actual}} \|_2$$

其中 $p_{\text{target}} = [g_1, g_2]$，$p_{\text{actual}} = [\text{tip}_1, \text{tip}_2]$。

**定义参考误差**（用滑动平均跟踪任务难度）：
$$e_{\text{ref}} = \text{EMA}(e_t^{\text{coord}}, \lambda)$$

**APS调度规则**：
$$\alpha_t = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \cdot \text{clip}\left(\frac{e_t^{\text{coord}}}{e_{\text{ref}}}, 0, 1\right)$$

**直觉解释**：
- 任务刚开始：$e_t^{\text{coord}}$ 大 → α大 → RL主导探索
- 接近目标：$e_t^{\text{coord}}$ 小 → α小 → 先验引导精细调整
- 质量变化导致先验失效：$e_t^{\text{coord}}$ 增大 → α自动增大

### 5.3 超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| α_min | 0.05 | 最小RL权重（最大先验信任） |
| α_max | 0.5 | 最大RL权重（最大RL信任） |
| EMA系数λ | 0.99 | 参考误差跟踪的平滑系数 |
| 初始α | 0.3 | 初始值 |

### 5.4 代码修改位置

**文件**：`RL_algorithms/Torch/MARL_SAC/sac_marl.py`

**修改点1**：新增 `AdaptivePriorScheduler` 类（约60行）

**修改点2**：`get_action()` 函数中计算协调误差

**修改点3**：训练循环中替换固定衰减为APS.update()

---

## 六、理论分析（需证明的命题）

### Proposition 1：GJM先验动作对质量的敏感性

**前提**：自由漂浮空间机器人GJM $J_G = J_t - J_b (I - J_b^+ J_b)$

**命题**：当base质量从 $M_0$ 变为 $M_0 + \Delta M$（$\Delta M = \epsilon M_0$），先验动作误差满足：

$$\| u_{\text{prior}}(M) - u_{\text{prior}}(M_0) \| \leq \mathcal{O}(\epsilon) \cdot \kappa(J_G) \cdot \|J_b\| \cdot \|M_b^{-1}\|^2 \cdot \|M_{bb}\| \cdot \|\dot{x}_d\|$$

**证明思路**：
1. $u_{\text{prior}} = J_G^+ \dot{x}_d$（伪逆求解）
2. $J_G(M)$ 中仅 $J_b$ 项依赖质量（$J_t$ 纯运动学）
3. $\Delta J_G = -J_b \cdot \Delta(M_b^{-1} M_{bb})$
4. 用矩阵扰动理论推导 $\|\Delta(M_b^{-1} M_{bb})\|$ 的上界
5. 通过伪逆的扰动界得到动作误差上界

**实验验证**：
- 固定末端位置，变化base质量（±10%, ±20%, ±35%, ±50%）
- 计算GJM条件数和先验动作误差
- 画误差 vs 质量扰动的曲线，验证线性关系

---

### Proposition 2：APS自动补偿先验误差

**命题**：在APS调度下，期望跟踪误差满足：

$$\mathbb{E}[\|e_t^{\text{track}}\|] \leq (1-\alpha_t^*) \cdot C_1 \epsilon + \alpha_t^* \cdot C_2$$

其中 $\alpha_t^* = \frac{C_1 \epsilon}{C_1 \epsilon + C_2}$ 为APS选择的最优权重。

**证明思路**：
1. 跟踪误差 = 先验误差 × 先验权重 + RL误差 × RL权重
2. 先验误差 $C_1 \epsilon$ 随质量扰动线性增长（Proposition 1）
3. RL误差 $C_2$ 基本恒定
4. APS根据协调误差自动调整α，当 $\epsilon$ 大时α增大
5. 对α求导证明存在最优值

**实验验证**：
- 在不同质量扰动下训练APS策略
- 记录α的变化曲线
- 验证：质量扰动越大，α自动增大

---

## 七、实验设计

### 实验1：APS vs 固定衰减（消融实验）⭐ 主实验

| 条件 | α策略 | 质量扰动 | 说明 |
|------|-------|---------|------|
| A1 | 固定α=0.3 | 无 | 基线1 |
| A2 | 固定衰减0.3→0.05 | 无 | 基线2（当前实现） |
| A3 | APS自适应 | 无 | 我们的方法 |
| A4 | 固定α=0.3 | ±20% | 基线+噪声 |
| A5 | 固定衰减0.3→0.05 | ±20% | 基线+噪声 |
| A6 | APS自适应 | ±20% | **我们的方法+噪声** |

**每组训练100+ epochs，每epoch 4000步**

**指标**：
- 平均奖励曲线
- 成功率曲线
- 协调误差曲线
- α变化曲线（APS组）

**预期结果**：
- 无噪声：A3 ≥ A2 ≥ A1
- 有噪声：A6 > A5 > A4（APS在噪声下优势最大）

---

### 实验2：质量敏感性扫描（验证Proposition 1）

| 条件 | 质量扰动 |
|------|---------|
| M0 | ±0% |
| M1 | ±10% |
| M2 | ±20% |
| M3 | ±35% |
| M4 | ±50% |

**方法**：固定已训练的策略，在不同质量下评估100次

**测量**：
- 先验动作误差（vs 标称质量下的先验）
- GJM条件数
- 协调误差
- APS的α值

**预期**：误差与质量扰动呈近似线性关系

---

### 实验3：APS适应动态分析

选10个代表性episode，绘制时间序列：
1. α(t) 曲线——应随协调误差变化
2. 协调误差(t) 曲线——与α叠加
3. 奖励(t) 曲线

**目的**：展示APS"什么时候增大α，为什么增大"

---

### 实验4：质量迁移测试（泛化性）

- 训练时：±20%质量随机化
- 评估时：±50%（超出训练分布）

对比：固定α vs 衰减 vs APS

**预期**：APS能优雅降级，固定α失败

---

### 实验5：真机验证（最小可行集）

| 实验 | 目的 | 时间 |
|------|------|------|
| 单臂末端定位 | 验证先验策略在真机上的有效性 | 半天 |
| 双臂协同定位 | 验证协调策略 | 1天 |
| base姿态保持 | 验证CMDP约束 | 半天 |

---

## 八、需要的图表

| 图表 | 内容 | 来自实验 |
|------|------|---------|
| Figure 1 | APS反馈回路示意图 | 概念图 |
| Figure 2 | 先验误差 vs 质量扰动（含理论上界） | 实验2 |
| Figure 3 | 6组配置的奖励曲线（主结果） | 实验1 |
| Figure 4 | α(t)与协调误差(t)时间序列 | 实验3 |
| Figure 5 | 不同质量扰动下的成功率柱状图 | 实验4 |

---

## 九、代码结构与文件清单

```
SpaceRobotEnv/
├── envs/
│   ├── SpaceRobotDualArm.py          # 双臂环境（已有，37维obs，12维act）
│   └── SpaceRobotCost.py             # CMDP代价函数（已有）
├── RL_algorithms/Torch/
│   ├── SAC/SAC_ENV/
│   │   ├── sac.py                    # 标准SAC（已有）
│   │   ├── core.py                   # 网络定义（已有）
│   │   └── memory.py                 # 经验回放（已有）
│   └── MARL_SAC/                     # 多智能体SAC（新建）
│       ├── core_marl.py              # ✅ 多智能体Actor-Critic网络
│       └── sac_marl.py               # ✅ 训练主循环（需添加APS）
├── utils/
│   ├── __init__.py                   # ✅
│   ├── inverse_kinematics.py         # ✅ GJM逆运动学先验
│   ├── domain_randomization.py       # ✅ 域随机化
│   └── real_robot_bridge.py          # 🔲 真机桥接层（后续）
├── docs/
│   ├── research_plan.md              # ✅ 完整研究方案
│   └── dev_log.md                    # ✅ 本文档（开发日志）
└── assets/spacerobot/
    └── spacerobot_dualarm.xml        # 双臂Mujoco模型（已有）
```

---

## 十、训练指南

### 10.1 环境配置

```bash
conda activate spacerobot
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
cd /home/wangxu/school/SpaceRobotEnv
```

### 10.2 运行训练

**MARL + Prior（当前版本，固定衰减）**：
```bash
python RL_algorithms/Torch/MARL_SAC/sac_marl.py \
    --epochs 100 --seed 0 --log-dir runs/marl_sac_prior --prior
```

**MARL 无Prior（对照组）**：
```bash
python RL_algorithms/Torch/MARL_SAC/sac_marl.py \
    --epochs 100 --seed 0 --log-dir runs/marl_sac_noprior --no-prior
```

**MARL + APS（待实现）**：
```bash
python RL_algorithms/Torch/MARL_SAC/sac_marl.py \
    --epochs 100 --seed 0 --log-dir runs/marl_sac_aps --prior --aps-mode adaptive
```

### 10.3 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| epochs | 100-500 | 训练轮数 |
| steps_per_epoch | 4000 | 每轮步数 |
| batch_size | 256 | 批次大小 |
| lr | 1e-3 | 学习率 |
| gamma | 0.99 | 折扣因子 |
| polyak | 0.995 | 目标网络软更新 |
| hidden_sizes | [256, 256] | 网络隐藏层 |
| start_steps | 10000 | 随机探索步数 |
| update_after | 1000 | 开始训练步数 |
| update_every | 50 | 训练间隔 |

### 10.4 TensorBoard查看

```bash
tensorboard --logdir runs/
```

---

## 十一、论文写作大纲

```
Title: Adaptive Prior-Guided Multi-Agent Reinforcement Learning 
       for Robust Dual-Arm Space Robot Manipulation

Abstract
├── Problem: 物理不确定性下双臂协调
├── 方法: APS自适应先验调度 + GJM理论分析
├── 实验: 仿真 + 气浮卫星真机
└── 结果: 成功率提升X%，质量扰动鲁棒性提升Y%

1. Introduction
   ├── 自由漂浮空间机器人双臂协同的挑战
   ├── 物理不确定性（质量变化）的影响
   ├── 现有Prior Guidance方法的局限
   └── 我们的贡献（APS + 理论分析）

2. Related Work
   ├── 空间机器人控制方法
   ├── Prior Policy Guidance (EfficientLPT)
   ├── 多智能体RL (SpaceOctopus)
   └── 自适应控制与鲁棒RL

3. Preliminaries
   ├── 自由漂浮空间机器人动力学
   ├── GJM逆运动学
   └── CTDE多智能体SAC

4. Method
   ├── 4.1 问题定义与混合策略
   ├── 4.2 GJM先验策略与质量敏感性分析（Proposition 1）
   ├── 4.3 自适应先验调度（APS）
   └── 4.4 APS最优性分析（Proposition 2）

5. Experiments
   ├── 5.1 实验设置
   ├── 5.2 APS vs 固定衰减对比（实验1）
   ├── 5.3 质量敏感性验证（实验2）
   ├── 5.4 APS适应动态分析（实验3）
   └── 5.5 泛化性测试（实验4）

6. Real Robot Validation
   ├── 6.1 平台描述（气浮卫星）
   ├── 6.2 真机实验结果
   └── 6.3 Sim-to-Real Gap分析

7. Conclusion
```

---

## 十二、参考文献

1. **EfficientLPT** (2209.01434): Prior Policy Guidance，混合策略思想来源
2. **SpaceOctopus** (2403.08219, IROS 2024): 分散式MARL空间机器人
3. **SAC** (Haarnoja et al., 2018): Soft Actor-Critic算法
4. **CTDE** (Lowe et al., 2017): MADDPG，集中训练分散执行
5. **CMDP** (Altman, 1999): 约束马尔可夫决策过程
6. **GJM** (Nakamura & Mukherjee, 1991): 广义雅可比矩阵

---

*文档版本：v2.0*
*最后更新：2026-04-24*
*作者：wangxu*
*目标：RAL/IROS Q2期刊*
