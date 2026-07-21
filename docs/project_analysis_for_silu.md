# SpaceRobot 四臂平台双侧臂对接 RL 项目
## Stage 1 主线描述与实验规划

> 生成时间：2026-05-21  
> 主线状态：已收束为“自由漂浮空间机器人双侧臂对接 + GJM 先验引导 MARL”  
> 目标期刊：宇航学报

---

## 一、当前主线

**任务：** 在四臂自由漂浮空间机器人平台上，只启用双侧臂 arm0 + arm1，使两个末端分别到达目标卫星左右对接点，并使末端工具轴对准目标卫星中心。

**论文定位：** 面向自由漂浮空间机器人双侧臂协同对接的 GJM 先验引导多智能体强化学习方法。

**核心挑战：**
1. 自由漂浮基座-机械臂耦合导致动作会扰动基座姿态；
2. 双侧臂需要同时满足位置到达和朝向对准；
3. 纯 RL 在高维连续动作空间中探索效率低；
4. 位置-朝向混合 reward 容易出现 return 与朝向误差解耦。

**科学问题：** GJM（Generalized Jacobian Matrix）物理先验能否提升双侧臂对接任务中 MARL 的学习效率、姿态对准稳定性和成功率？

**不再作为当前论文核心的内容：**
- 四臂完整捕获-维修任务；
- `SpaceRobotCaptureRepair-v0` 的维修阶段；
- learned assignment；
- PPO/DDPG/TD3 大规模横向比较。

---

## 二、环境设计

### 2.1 为什么 XML 保留四臂

训练仍使用 `SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml`。顶部 arm2/arm3 不从 XML 删除，也不建议在训练物理模型中隐藏。原因是删除顶臂会改变整星质量分布、转动惯量和自由漂浮耦合特性，使实验不再对应四臂平台背景。

当前 Stage 1 的处理方式是：

- arm0/arm1：工作侧臂，参与动作、prior、reward 和 success；
- arm2/arm3：非工作顶臂，在动作层锁定，在 prior 中置零，在 reward 中不评价；
- 论文表述为“四臂平台上的双侧臂对接阶段任务”。

### 2.2 环境参数

| 参数 | 值 | 说明 |
|------|---|------|
| 主环境 | `SpaceRobotQuadArm-v0` | 四臂 XML + 双侧臂 Stage 1 控制 |
| 观测维度 | 97D | qpos + qvel + tip_pos + tip_vel + goals |
| 动作维度 | 24D | 8 个 agent × 3D，但 Stage 1 只使用前 4 个 agent |
| 工作臂 | arm0, arm1 | 侧臂对接 |
| 锁定臂 | arm2, arm3 | 顶臂保留但不参与当前论文主线 |
| episode 长度 | 200 step | 训练脚本默认 |

### 2.3 成功条件

论文建议使用统一成功条件：

```python
success = (
    d0 < 0.05 and d1 < 0.05
    and e0 < e_threshold and e1 < e_threshold
)
```

其中 `e0/e1` 当前是 cosine distance，不再是弧度角。建议论文中明确：

- 位置阈值：5 cm；
- 朝向阈值：cosine distance，例如 0.05；
- 结果图中标注 `orientation cosine distance`，不要写 rad。

---

## 三、方法设计

### 3.1 MARL-SAC 架构

当前网络仍是 8-agent 架构：

- agent 0/2/4/6：position agent；
- agent 1/3/5/7：orientation agent；
- Stage 1 只训练 agent 0-3；
- agent 4-7 输出零动作；
- critic 使用集中训练，接收 224D 拼接观测和 24D 联合动作。

### 3.2 GJM prior

GJM prior 输出 24D per-agent prior action：

```python
prior_action = prior.compute_prior_action_per_agent(sim, goals)
prior_action[12:24] = 0.0  # Stage 1 锁定顶臂 prior
```

动作混合采用固定权重：

```python
action = rl_weight * rl_action + (1 - rl_weight) * prior_action
```

后续正式实验不再使用衰减 schedule，默认：

```bash
--rl-weight-init 0.2 --rl-weight-max 0.2 --rl-weight-growth 1.0
```

---

## 四、历史实验结论

### 4.1 衰减 schedule 废弃

旧实验中 `rl_weight_growth = 0.99999` 会使 RL 权重持续衰减，导致已学到的策略被 prior 重新主导，出现后期性能回落。因此当前主线固定混合权重，不再使用衰减 schedule 作为主方法。

### 4.2 reward 与朝向误差曾经解耦

历史权重扫描显示，部分实验中 reward 提高但 e1 仍然很差，说明 return 改善不等于对接完成。后续所有实验必须同时报告：

- return；
- d0/d1；
- e0/e1；
- success rate；
- base drift。

---

## 五、与 2209.01434v1 / EfficientLPT 的关系

`2209.01434v1.pdf` 是本项目最接近的参考工作。该文提出 EfficientLPT，用固定基座逆运动学 prior 引导 SAC，解决双臂自由漂浮空间机器人同时考虑位置和朝向的捕获问题。它的核心贡献包括：

1. fixed-base IK prior 与 SAC 的混合策略；
2. 用 prior 限制早期探索空间，提高 sample efficiency；
3. 使用与朝向误差相关的 `L_∞` reward；
4. 实现对不同转速旋转目标的捕获。

因此，本项目不能简单宣称“首次使用 prior-guided RL 做双臂自由漂浮机器人”。更合适的定位是：

**在 EfficientLPT 的 prior-guided RL 思路基础上，进一步研究面向 docking 的 GJM 耦合先验和 MARL-CTDE 分解机制。**

| 对比项 | EfficientLPT | 本项目主线 |
|--------|--------------|------------|
| 先验类型 | 固定基座 IK prior | GJM coupling-aware prior |
| 算法结构 | 单 SAC 策略 | 8-agent MARL-SAC，Stage 1 训练前 4 个 agent |
| 任务对象 | 双臂捕获旋转目标 | 四臂平台上的双侧臂 docking 阶段 |
| 朝向处理 | 轴角误差 + `L_∞` reward | cosine distance + 独立朝向权重 + 稳定保持诊断 |
| 评估重点 | tracking/capture success 和 sample efficiency | d0/d1/e0/e1/base drift/success rate 的耦合分析 |
| 工程延展 | 双臂系统 | 四臂平台，顶臂锁定，维修阶段作为 future work |

### 可能的审稿质疑

审稿人可能会问：

> Prior-guided SAC for dual-arm free-floating space robots has already been proposed in EfficientLPT. What is the novelty of this work?

建议回应逻辑：

1. 承认 EfficientLPT 是直接相关基础，不回避；
2. 强调 EfficientLPT 的 prior 主要来自 fixed-base IK，而本文 prior 来自 GJM，直接编码自由漂浮耦合；
3. 强调本文不是单策略 SAC，而是 position/orientation agent 分解的 CTDE MARL；
4. 强调本文发现并处理 docking 中 return 与朝向误差解耦的问题；
5. 强调本文的四臂平台 Stage 1 设定服务于后续捕获-维修两阶段任务。

---

## 六、气浮台半物理验证路线

如果后续能使用气浮台和结构相似的多臂空间基座卫星，本工作可以从“纯仿真算法验证”升级为“仿真 + 半物理实验验证”。这会显著增强论文可信度，尤其适合《宇航学报》这类重视航天工程背景和可验证性的期刊。

建议论文中使用以下表述：

**基于气浮台的地面半物理验证**，或 **air-bearing table-based ground verification**。不要直接写“空间真机验证”，避免过度声称。

### 6.1 验证目标

气浮台实验优先验证 Stage 1，而不是立刻验证四臂完整维修流程：

1. 双侧臂接近目标对接点的可执行性；
2. 机械臂运动引起基座漂移/转角的自由漂浮耦合现象；
3. GJM prior 或训练策略能降低末端对接误差；
4. 仿真与实物实验在误差趋势和基座扰动趋势上基本一致。

### 6.2 实验分级

| 等级 | 内容 | 作用 |
|------|------|------|
| L0 | 展示气浮台、多臂基座卫星、坐标系和参数表 | 证明具备实验平台 |
| L1 | 在气浮台执行 GJM prior 或 open-loop 对接轨迹 | 验证任务可落地 |
| L2 | 部署训练策略或策略导出的参考轨迹 | 支撑半物理验证 |
| L3 | 不同目标点/扰动下重复实验 | 支撑鲁棒性 |

### 6.3 建议记录指标

- 末端到 docking point 的位置误差；
- 末端朝向误差或等效朝向指标；
- 基座平移和转角漂移；
- 关节速度/角度是否超限；
- 任务成功率；
- 仿真-气浮台误差差异。

### 6.4 对论文价值

如果能完成 L1/L2 级气浮台验证，论文可以形成更完整的证据链：

```text
GJM 理论先验
  → MuJoCo 四臂平台仿真
  → MARL 多 seed 定量曲线
  → demo_f4.png 风格任务场景图/rollout
  → 气浮台半物理实验验证
```

这会显著降低审稿人对“只是在仿真里调 reward”的质疑。

---

## 七、待验证假设

### H1：GJM prior 提升早期探索效率

验证方式：pure RL vs GJM+MARL，同 seed 对比收敛速度和误差曲线。

### H2：orientation reward 权重影响朝向保持

验证方式：对比不同 `--ori-weight-scale` 下 e0/e1 曲线和 success rate。

### H3：固定 prior/RL 权重比衰减更稳定

验证方式：固定权重作为主方法，衰减 schedule 只作为负面历史或消融补充，不再投入大量资源。

---

## 八、实验矩阵

### E0：纯 GJM prior sanity check

目标：确认 prior 动作方向是否能降低位置/朝向误差。

### E1：纯 MARL 基线

```bash
SEED=42 bash run_stage1_baseline.sh
```

### E2：GJM prior + MARL

```bash
SEED=42 RL_WEIGHT=0.2 bash run_stage1_prior.sh
```

### E3：朝向权重消融

```bash
SEED=42 RL_WEIGHT=0.2 ORI_WEIGHT_SCALE=5.0 bash run_stage1_prior.sh
SEED=42 RL_WEIGHT=0.2 ORI_WEIGHT_SCALE=10.0 bash run_stage1_prior.sh
```

### E4：3 seed 正式复现

推荐 seed：42、123、2026。

### E5：气浮台半物理验证

仿真主结果稳定后，选择最优策略或策略导出的参考轨迹，在气浮台多臂空间基座卫星上做关键实验。最小目标是完成 L1：GJM prior/open-loop 轨迹在气浮台上的可执行验证；理想目标是完成 L2：训练策略或蒸馏轨迹部署。

---

## 九、近期代码安排

1. 修复 `sac_quad.py` 中 dual-alpha Q target 的 `log_alpha` 未定义问题。
2. 修复 eval logging 中 `step` 未定义问题。
3. 接入 `ori_weight_scale` 到 `SpaceRobotQuadArm.compute_reward()`。
4. 新增 `test_stage1_mainline_static.py`，用静态测试锁住主线关键约束。
5. 新增干净脚本：
   - `run_stage1_smoke.sh`
   - `run_stage1_baseline.sh`
   - `run_stage1_prior.sh`
6. 后续再归档外部工具、旧脚本、旧视频和过期文档。

---

## 十、投稿最低标准

进入论文正式写作前，应至少满足：

1. GJM+MARL 比 pure MARL 更快收敛或终态误差更低；
2. d0/d1 与 e0/e1 同时改善，不能只看 reward；
3. 至少一组方法 success rate 明显非零；
4. 核心结论至少 3 seed 可复现；
5. 有 reward/orientation 消融支撑对失效机制的解释；
6. 如纳入气浮台实验，至少提供平台照片/参数、实验轨迹和误差曲线。

---

## 十一、论文题目推荐

**面向自由漂浮空间机器人双侧臂协同对接的 GJM 先验引导多智能体强化学习方法**

备选：

1. 基于广义雅可比先验的自由漂浮空间机器人双臂对接强化学习控制；
2. 考虑基座-机械臂耦合的空间机器人双侧臂对接多智能体强化学习方法。
