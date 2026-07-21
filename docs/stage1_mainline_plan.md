# 双侧臂对接论文主线方案与后续规划

> 更新时间：2026-05-24  
> 目标期刊：宇航学报  
> 当前主线：自由漂浮空间机器人双侧臂对接 + GJM 物理先验引导 MARL  
> **当前阶段**：Phase A — 先锁定 low-authority residual 稳定性，再做扰动摸底，验证 RL 的鲁棒性增益

---

## 0. 已废弃 / 被更新结论列表

本文档随着实验推进持续更新。以下结论已被后续实验推翻或更新，**不能直接写入论文**：

| 废弃/旧结论 | 位置 | 废弃原因 | 更新后结论 |
|------------|------|---------|-----------|
| "gain=1.0 是 prior 最佳点" | 旧版 13 节 | D 实验 gain sweep 发现 gain=2.0 才是最佳点 | gain=2.0 下 prior 能独立完成 relaxed docking hold（16.2 节） |
| "prior 只能 transient 进 basin，hold 必须 RL 学" | 12.2 节 | gain=2.0 prior 已能独立 hold 5 步 | prior 在名义工况可独立 hold；RL 价值在扰动/随机初始下体现（17 节） |
| "event reward ablation 无效是因为 basin 没进入" | 14 节 | B+ramp 让训练稳定进入 basin 后，event=0 vs 1 有了明确差异 | event reward 是防止 RL 漂移出 basin 的必要约束（B+ramp 实验结果） |
| "论文贡献 4 条（含气浮台）" | 旧版 4 节 | 重构为 3 条不可替代的核心贡献 | 见更新后第 4 节 |
| "RL 权重可升到 `rl_weight_max=0.10` 并稳定接管 prior" | 旧版 Phase A 配置 / 19.2 节 | 多组 μ 正则与连续掩码实验均在 E40 出现 late collapse，说明过大的 residual authority 会破坏 prior basin | 当前候选改为 low-authority residual：`rl_weight_max=0.04`；seed=42 在 E30/E40 均保持 `sr_det=100%`、`hold_docking=100%`，并消除了 `rl_weight_max=0.05` 在 seed=42/123 上出现的 E30 中途 collapse，需补多 seed 验证 |

**规则**：任何修改了早期实验结论的后续发现，必须在此表中登记，并在被废弃章节加 `⚠️ SUPERSEDED` 标记。

---

## 1. 主线收束结论

本项目后续只围绕一条可实现、可验证、可投稿的主线推进：

**面向自由漂浮空间机器人双侧臂协同对接的 GJM 先验引导多智能体强化学习控制方法。**

当前不再把“四臂完整捕获-维修”作为论文核心。四臂模型仍保留在 MuJoCo XML 中，但本文 Stage 1 只研究 arm0/arm1 两条侧臂对接；顶部 arm2/arm3 作为平台扩展能力保留并锁定，相关维修任务放入未来工作。

---

## 2. 为什么不删除或隐藏顶部两臂

`spacerobot_quadarm.xml` 是四臂自由漂浮空间机器人模型。虽然论文主线只训练双侧臂，但不建议从训练 XML 中删除顶部两臂，原因如下：

1. **删除顶部臂会改变整星惯量与自由漂浮耦合特性**，导致训练结果与四臂平台动力学背景不一致。
2. **当前动作层已经锁定顶臂**：`SpaceRobotQuadArm._set_action()` 中 `action_locked[12:24] = 0.0`。
3. **当前 reward 和 success 只评价侧臂**：`active_arms = [0, 1]`。
4. **论文可以合理表述为：四臂平台上的双侧臂对接阶段任务**，顶臂是后续维修阶段的扩展执行器。

因此，训练用 XML 保留四臂；论文图和视频如果需要突出双侧臂，可以后续做一个单独的可视化版本，让顶臂半透明或使用收拢姿态，但不改变训练动力学模型。

---

## 3. 论文科学问题

本文回答的问题不是“能否用 SAC 控制机械臂到达目标”，而是：

**在自由漂浮基座-机械臂耦合条件下，GJM 物理先验能否提升双侧臂对接任务中 MARL 的学习效率、姿态对准稳定性和成功率？**

围绕该问题，论文还分析一个关键失效机制：

**位置-朝向混合 reward 中，位置项可能主导回报，使策略获得高 reward 但朝向误差仍然较大。**

---

## 4. 论文贡献点（3 条，锁定）

> 气浮台验证已从核心贡献降级为 Discussion/Appendix 可选增强，不再作为独立贡献点。

### 贡献 1：Coupling-aware GJM prior 作为 free-floating 对接的强 model-based baseline

利用广义雅可比矩阵显式编码自由漂浮基座-机械臂动量耦合，生成物理合理的 prior action。通过 gain sweep（0.3→2.0）发现 prior capability 存在 sharp transition：gain≥2.0 时 prior 能独立完成 relaxed docking hold。这一非线性 transition 本身构成航天控制论文中的"参数敏感性/可行域"结果（Table 1 + Fig 1）。

**区别于 EfficientLPT**：EfficientLPT 的 prior 是 fixed-base IK，不编码自由漂浮耦合；本文 prior 的物理含义直接来自 GJM 动量耦合。

### 贡献 2：Strong prior + low-noise residual ramp + event constraint 的必要条件链条

实验揭示 prior-guided residual RL 在 free-floating 场景中的关键失效机制：即使有 prior warm-start 和 replay pre-fill，RL actor 的随机噪声仍会破坏 prior 的 basin 进入路径。本文验证了三条必要条件的联合作用：

1. Strong prior (gain=2.0) — prior 本身必须能到达 basin
2. Low-noise ramp (w_init=0.02, growth=0.9999) — RL 噪声从小开始
3. Event reward constraint — 给 RL 提供"留在 basin"的稀疏信号

缺一不可。这条"必要条件链条"是方法论贡献：它解释了为什么 naive prior-guided RL 在 free-floating 耦合下容易漂移，以及如何用事件约束把策略留在可行 basin。

### 贡献 3：在随机初始/扰动条件下，B+ramp 显著优于 prior-only 与 naive MARL

这是回答"为什么需要 RL"的唯一硬答案。通过对比三种方法（prior-only gain=2.0 / naive MARL / B+ramp）在 joint noise ±5-10°、base 初始角速度 0-0.05 rad/s 等扰动下的 success rate 退化曲线，证明 event-constrained residual RL 在分布外条件下提供统计显著的鲁棒性增益。

---

## 5. 地面气浮台验证路线

如果具备气浮台和结构相似的多臂空间基座卫星，本文可以从纯仿真工作升级为“仿真 + 半物理实验验证”的工作。建议论文中使用稳健表述：

**air-bearing table-based ground verification / semi-physical validation**，不要直接称为“空间真机验证”。

### 5.1 验证目标

气浮台验证不需要一开始完成四臂全流程，建议只验证 Stage 1 的关键能力：

1. 双侧臂在平面自由漂浮基座上接近目标对接点；
2. 机械臂运动引起基座反作用漂移；
3. GJM/MARL 策略能在存在基座扰动时降低对接误差；
4. 仿真和气浮台实验在误差趋势上保持一致。

### 5.2 建议实验分级

| 等级 | 实验内容 | 论文作用 |
|------|----------|----------|
| L0 | 只做气浮台系统照片、坐标系、参数表 | 增强工程可信度 |
| L1 | 复现实验初始构型和目标点，执行 GJM prior/open-loop 轨迹 | 验证模型和任务可落地 |
| L2 | 部署训练后的策略或策略导出的轨迹，比较仿真/实物误差曲线 | 支撑半物理验证 |
| L3 | 加入扰动或不同目标点，验证鲁棒性 | 作为高质量加分项 |

### 5.3 实验指标

气浮台实验建议记录：

- 末端到 docking point 的位置误差；
- 末端工具轴朝向误差或可观测的等效朝向误差；
- 基座平移/转角漂移；
- 关节速度/关节角限制；
- 单次任务成功率；
- 仿真-实物误差差异。

### 5.4 论文中的定位

气浮台实验可作为最后一个验证章节：

1. 先给 MuJoCo 多 seed 仿真主结果；
2. 再给 `demo_f4.png` 风格的任务场景和 rollout 图；
3. 最后给气浮台实验照片、平台参数和 1-2 组关键曲线。

这样审稿人会看到：方法不是只在仿真里调 reward，而是有真实多臂空间基座卫星平台作为验证对象。

---

## 6. 与 EfficientLPT（2209.01434v1）的区别

`2209.01434v1.pdf` 提出的 EfficientLPT 已经做了“双臂自由漂浮空间机器人 + prior-guided SAC + 位姿捕获”。因此本文不能把“先验引导强化学习”本身当作唯一创新点，否则审稿人很容易认为工作重复。

本文需要主动强调以下差异：

| 维度 | EfficientLPT / 2209.01434v1 | 本项目主线 |
|------|-----------------------------|------------|
| Prior 来源 | 固定基座机械臂 IK prior，主要用于降低冷启动探索难度 | GJM 物理先验，显式考虑自由漂浮基座-机械臂耦合 |
| RL 结构 | 单 SAC 框架，actor 输出双臂关节速度 | CTDE MARL-SAC，position/orientation agent 分工，共享 critic |
| 任务表述 | 双臂捕获旋转目标，强调 rotating target tracking/capture | 四臂平台上的双侧臂 docking Stage 1，强调对接点位置 + 工具轴朝向 + 基座扰动 |
| 朝向处理 | 轴角误差与 `L_∞` reward 设计 | cosine distance、独立朝向权重、朝向保持稳定性诊断 |
| 平台模型 | 双臂 UR5 自由漂浮机器人 | 四臂平台保留动力学背景，顶部两臂锁定，研究双侧臂阶段任务 |
| 论文重点 | prior policy guidance 提升 sample efficiency | GJM prior 是否能在耦合动力学下提升 MARL 协同对接与朝向稳定性 |

### 审稿风险

审稿人可能提出：

> prior-guided RL for dual-arm free-floating space robots has already been studied by EfficientLPT. What is new here?

本文应避免的弱表述：

- “我们提出了 prior-guided SAC”；
- “我们第一次把 prior 用到双臂自由漂浮空间机器人”；
- “我们只是换了一个任务和环境”。

本文应采用的强表述：

- EfficientLPT 的 prior 是固定基座 IK，用于近似提供可行探索方向；本文研究的是 **GJM-based coupling-aware prior**，prior 的物理含义直接来自自由漂浮系统动量耦合。
- EfficientLPT 是单策略 SAC；本文采用 **position/orientation 分解的 MARL-CTDE 架构**，研究双侧臂对接中位置和朝向子目标之间的信用分配与 reward 解耦问题。
- 本文不只报告 return，而是系统分析 `d0/d1/e0/e1/base drift/success rate`，把“高 return 但朝向失败”的问题作为方法诊断与改进的一部分。
- 本文任务定位为四臂平台的双侧臂对接阶段，为后续捕获-维修两阶段任务奠定基础，工程背景不同于直接双臂捕获旋转目标。

### 建议论文写法

在 related work 中应承认 EfficientLPT 是最接近工作：

> EfficientLPT demonstrates that a prior-guided mixed policy can improve SAC sample efficiency for dual-arm free-floating space robot motion planning. However, its prior is derived from fixed-base inverse kinematics and does not explicitly encode the generalized Jacobian coupling of a free-floating multi-arm platform. In contrast, this work investigates a GJM-based physics prior within a CTDE multi-agent SAC framework, with separate position/orientation agents and a reward diagnosis for docking-oriented pose alignment.

这样写可以把 EfficientLPT 放在“重要基础工作”位置，而不是竞争性否认；同时把本文创新点落在 **GJM 耦合先验 + MARL 分解 + docking 朝向稳定性诊断** 上。

---

## 7. 当前代码主线

### 环境

- 主环境：`SpaceRobotQuadArm-v0`
- 文件：`SpaceRobotEnv/envs/SpaceRobotQuadArm.py`
- 观测：97D 全局状态
- 动作：24D，8 个 agent 每个输出 3D
- Stage 1 实际控制：agent 0-3，对应 arm0/arm1 的 position/orientation agent
- 顶臂：agent 4-7 输出锁零

### 算法

- 主训练入口：`RL_algorithms/Torch/MARL_SAC/sac_quad.py`
- 网络：`RL_algorithms/Torch/MARL_SAC/core_quad.py`
- Prior：`utils/quad_arm_gjm_prior.py`
- Logger：`utils/training_logger.py`

### 推荐默认配置

- `--env SpaceRobotQuadArm-v0`
- `--task-mode reach`
- `--assignment none`
- `--n-envs 1`，在并行采样逻辑完全修复前不使用多进程采样
- `--rl-weight-growth 1.0`，固定 prior/RL 混合权重
- `--rl-weight-init 0.2` 或 `0.3`
- `--rl-weight-max` 与 init 相同

---

## 8. 最小可信实验矩阵

### E0：纯 GJM prior sanity check

目的：验证 prior 是否能降低 d0/d1/e0/e1。  
输出：短 rollout 的位置误差、朝向误差、base drift。

### E1：纯 MARL 基线

配置：`--no-prior`。  
目的：证明无物理先验时探索效率低或稳定性差。

### E2：GJM prior + MARL

配置：`--prior --rl-weight-init 0.2 --rl-weight-max 0.2 --rl-weight-growth 1.0`。  
目的：验证 GJM prior 对收敛速度、成功率和姿态误差的提升。

### E3：orientation reward 消融

对比：

1. 默认朝向权重；
2. 增大 `--ori-weight-scale`；
3. GJM prior + 增大朝向权重。

目的：证明 reward 失衡是朝向不稳定的重要原因。

### E4：多 seed 复现实验

推荐 seed：42、123、2026。  
当单 seed 趋势确认后再扩展到 3 seed；不再盲目启动 6 进程长时间扫描。

### E5：气浮台半物理验证

在仿真主结果稳定后，选择最优策略或由策略生成的参考轨迹，在气浮台多臂空间基座卫星上做 1-2 组关键实验。重点报告末端位置误差、基座漂移、任务成功率和仿真-实物趋势一致性。

---

## 9. 投稿最低线

建议达到以下结果后再进入正式写作：

1. GJM+MARL 相比 pure MARL 有更快收敛或更低终态误差。
2. 至少一组方法的 success rate 明显非零，并且不是单 seed 偶然结果。
3. d0/d1 与 e0/e1 同时改善，不能只提升 reward。
4. 至少 3 seed 验证核心结论。
5. 有 reward 修正消融，能解释过去 reward 与朝向误差解耦的问题。
6. 若加入气浮台验证，至少给出平台照片/参数、实验轨迹和误差曲线；即使只完成 L1/L2 级验证，也应作为工程可信度加分项。

---

## 10. 近期执行计划

### 第 1 阶段：主线整理与硬错误修复

- 修复 `sac_quad.py` 中 dual-alpha Q target 的未定义变量问题。
- 修复 epoch eval logging 中 `step` 未定义问题。
- 接入 `ori_weight_scale`，确保诊断参数真正影响 reward。
- 新增静态回归测试，避免这些问题再次出现。
- 更新 README 和旧分析文档，让项目入口只指向 Stage 1 主线。

### 第 2 阶段：安全清理

- 外部 Agent 工具目录移入 `external/agent_tools/` 或归档。
- 旧实验脚本和旧文档移入 `archive/`。
- 大视频、旧日志、临时输出不作为主线文件。
- 不删除训练必需的 XML 和资产。

### 第 3 阶段：smoke test

先跑小规模：

```bash
python -m pytest test_stage1_mainline_static.py -q
bash run_stage1_smoke.sh
```

如果 smoke test 通过，再开始正式实验。

### 第 4 阶段：正式实验

按 E0 → E1 → E2 → E3 → E4 的顺序执行，每步完成后更新本文件和 `docs/project_analysis_for_silu.md`。

### 第 5 阶段：气浮台验证准备

整理气浮台平台参数、关节/基座坐标系、可执行动作接口和可测量状态量。先做 GJM prior/open-loop 轨迹验证，再考虑部署训练策略或策略导出的参考轨迹。

---

## 11. 论文题目备选

1. 面向自由漂浮空间机器人双侧臂协同对接的 GJM 先验引导多智能体强化学习方法
2. 基于广义雅可比先验的自由漂浮空间机器人双臂对接强化学习控制
3. 考虑基座-机械臂耦合的空间机器人双侧臂对接多智能体强化学习方法

推荐使用第 1 个，强调任务、方法和航天机器人背景。

---

## 12. Docking event/hold 诊断阶段结果（2026-05-22）

### 12.1 已完成机制

已将 Stage 1 任务从“只看 episode 末端误差”扩展为“进入 docking basin 并连续保持”的事件式评价：

- `entered_pos_10cm`：episode 内是否曾进入双臂 10 cm 位置窗口；
- `max_hold_pos_10cm_steps`：episode 内双臂 10 cm 位置窗口最大连续保持步数；
- `entered_docking_relaxed`：是否曾进入位置 + relaxed 姿态窗口；
- `success_hold_docking_relaxed`：是否连续保持 relaxed docking 并成功终止；
- `event_reward_scale`：用于打开/关闭 event reward，支持消融实验。

### 12.2 prior-only 诊断结论（⚠️ SUPERSEDED — 已被 16.2 节 gain=2.0 sweep 更新）

> **注意**：下表基于 gain=1.0 的旧诊断。16.2 节的完整 gain sweep 显示 gain=2.0 时 prior 已能独立完成 relaxed docking hold（`success_hold_docking_relaxed=True`）。此表仅保留作为历史诊断记录，**不能写入论文**。论文 Table 1 必须使用 16.2 节 gain∈{0.3,0.6,1.0,1.5,2.0} 的完整 sweep。

`prior_only_diagnosis_v7.py --steps 200/500 --gains 1.0` 显示：

| 方法 | entered_pos_10cm | max_hold_pos_10cm_steps | entered_docking_relaxed | success_hold_docking_relaxed | 结论 |
|---|---:|---:|---:|---:|---|
| GJM prior-only, 200 steps | 1 | 7 | 0 | 0 | prior 能进入 10 cm basin，但姿态未进入 relaxed docking |
| GJM prior-only, 500 steps | 1 | 7 | 0 | 0 | 长时会漂离，说明 prior 不是稳定保持控制器 |

这个结果对论文有价值：GJM prior 的作用不是直接完成最终对接，而是把系统带入 docking basin；后续 MARL 应学习 residual stabilization 和姿态细化。

### 12.3 30 epoch 小规模训练诊断

配置统一为：`EPOCHS=30, STEPS=200, BATCH_SIZE=64, MAX_EP_LEN=120, TEST_FREQ=10, TEST_EPISODES=1, SEED=42`。

| 方法 | epoch 30 det reward | d0 | d1 | e0 | e1 | entered_pos_10cm | hold_docking | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GJM+MARL, RL_WEIGHT=0.1 | 585.87 | 0.762 | 1.109 | 0.132 | 0.158 | 0 | 0 | 姿态有所改善，但位置远离 10 cm basin |
| GJM+MARL, RL_WEIGHT=0.2 | 716.23 | 1.077 | 0.472 | 0.684 | 0.586 | 0 | 0 | return 更高，但位置/姿态都未达到 basin |
| pure MARL + event reward | 327.09 | 0.489 | 0.984 | 0.499 | 0.081 | 0 | 0 | 无 prior 时也未进入 basin，探索仍不足 |

### 12.4 当前实验判断

当前结果说明：

1. prior-only 可以进入 10 cm basin，但 MARL 混合训练的评估策略没有复现这一进入行为；
2. 30 epoch 小规模训练不足以学习稳定进入/保持；
3. event reward 机制已经可记录和消融，但由于训练策略没有进入 10 cm basin，event reward 在 MARL 训练中还很少被触发；
4. 现在不应把 `ORI_RELAXED_THRESHOLD` 从 `0.20` 收紧到 `0.10`，因为瓶颈还在位置 basin 进入，而不是 relaxed 姿态判据过宽。

### 12.5 下一步建议

下一阶段应优先解决“prior 能进、混合策略进不去”的问题：

1. 增加 prior 影响而不是减弱 prior：尝试 `RL_WEIGHT=0.0/0.05/0.1`，并重点比较 `entered_pos_10cm`；
2. 对训练阶段记录 step-level 或 episode-level `entered_pos_10cm`，不要只依赖评估 episode；
3. 增加 evaluation episodes 到 5 或 10，避免单 episode 偶然性；
4. 暂不收紧 relaxed 姿态阈值，维持 `ORI_RELAXED_THRESHOLD=0.20`；
5. 如果低 RL weight 仍无法复现 prior-only 进入行为，应检查 prior action 在 `sac_quad.py` 中的混合缩放是否过强削弱了 GJM prior。

## 13. Prior-only 与 MARL 训练不一致的根因（2026-05-22）

针对“prior-only 能进入 10cm basin，但 MARL 训练里 `entered_pos=0`”的问题，定位到两层不一致：

1. **Prior action 的额外缩放**：`sac_quad.py` 中对 GJM prior 又乘了一个硬编码 `prior_scale_factor=0.3`，使得即使 `RL_WEIGHT=0.0`，实际执行的 prior 也只有 30%。已将该缩放参数化（`--prior-scale-factor`），默认改为 `1.0`，与 `prior_only_diagnosis_v7.py` 完全一致。

2. **Warm-up 阶段全部使用随机动作（根因）**：`marl_sac_quad()` 默认 `start_steps=5000`，在前 5000 步（约 30-epoch×200=6000 step 的前 25 epoch）里训练循环走的是 `action = env.action_space.sample()`，prior **完全没有参与**。也就是说前 25 个 epoch 训练里所有 episode 都是 random uniform action 把自由漂浮系统不断打飞，replay buffer 里几乎不可能出现“接近 basin”的转移；只有最后 ~5 epoch 才真正走 `get_action(obs)`。这与 `prior_only_diagnosis_v7.py` 第 1 步就直接用 GJM prior 的行为完全不同。

修复：当 `use_prior=True` 时，warm-up 阶段也走 `get_action(obs)`，让 prior 主导初期探索；保留 `use_prior=False` 时的随机 warm-up 行为不变。

修复后预期：在 `RL_WEIGHT=0.0`、`PRIOR_SCALE_FACTOR=1.0` 的小规模训练里，应能稳定观测到 `train_entered_pos>0`、评估 `entered_pos`/`hold_pos` 显著上升。这是后续 `event_reward_scale` 消融、`ORI_RELAXED_THRESHOLD` 收紧实验的前提。

3. **Prior gain 与 prior-only 诊断不一致**：`marl_sac_quad()` 里硬编码 `QuadArmGJMPrior(gain=0.6)`，而 `prior_only_diagnosis_v7.py` 的结论是 `gain=1.0` 才能稳定进入 10cm basin。已将 `prior_gain` 参数化，默认 `1.0`，并新增 `--prior-gain` CLI 与 `PRIOR_GAIN` 环境变量。

4. **`test_agent` 用错 `sim`（最严重的隐藏 bug）**：训练里 `get_action(obs)` 内部调用 `prior.compute_prior_action_per_agent(env.sim, ...)`，闭包变量 `env` 是训练 `env`；而 `test_agent` 在 `test_env` 上 step，但 `get_action` 仍然读训练 `env.sim`，导致 prior 算出来的关节速度是基于**训练 env 的当前状态**，与 `test_env` 真实状态完全错位。修复：`get_action` 增加 `sim` 参数，默认 `env.sim`，`test_agent` 显式传 `test_env.sim`。

修复后 `EPOCHS=10, STEPS=200, MAX_EP_LEN=200, RL_WEIGHT=0.0, PRIOR_SCALE_FACTOR=1.0, PRIOR_GAIN=1.0, TEST_EPISODES=5` 的小规模验证结果：

- `entered_pos_det = 100.0%`、`entered_pos_stoch = 100.0%`（5 个 evaluation episodes 全部进入 10cm basin）
- `train_entered_pos = 1`（训练 episodes 也确实进入）
- `test_ret_det ≈ 2152.85`、`e1 ≈ 0.395`，与 prior-only `gain=1.0` 诊断结果吻合
- `hold_pos = 0%`：prior 只是“路过” basin，停不住，这是预期行为 —— 后续需要 RL 学习 residual stabilization 才能产生 hold

至此 “prior 能进、训练进不去” 的 root cause 全部对齐。这是后续 `event_reward_scale` 消融、`ORI_RELAXED_THRESHOLD` 收紧、`RL_WEIGHT` sweep 的可靠基线。

## 14. Event-reward-scale 消融实验（2026-05-22，首轮失败）

配置：`EPOCHS=30, STEPS=200, BATCH_SIZE=64, MAX_EP_LEN=200, TEST_FREQ=10, TEST_EPISODES=5, RL_WEIGHT=0.1, PRIOR_SCALE_FACTOR=1.0, PRIOR_GAIN=1.0, ORI_WEIGHT_SCALE=1.0`，对比 `EVENT_REWARD_SCALE ∈ {0.0, 1.0}` × `SEED ∈ {42, 123}`，共 4 个 run。

| Run | Epoch 30 `entered_pos_det` | `entered_pos_stoch` | `hold_pos` | `e1_det` | `test_ret_det` | `train_entered_pos` 累计 |
|---|---|---|---|---|---|---|
| scale=0.0 seed=42 | 0% | 0% | 0% | 0.998 | 1779.87 | 始终 0 |
| scale=0.0 seed=123 | 0% | 0% | 0% | 0.094 | 1526.97 | 始终 0 |
| scale=1.0 seed=42 | 0% | 0% | 0% | 0.998 | 1779.87 | 始终 0 |
| scale=1.0 seed=123 | 0% | 0% | 0% | 0.852 | 1805.50 | 始终 0 |

值得注意的负面发现：

1. **`scale=0.0 seed=42` 与 `scale=1.0 seed=42` 数值 bit-level 一致**：`Episode 10/20/30` 的 `ret`、`test_ret_det`、`e1_det` 完全相同。原因是 `train_entered_pos` 始终为 0，`event_bonus` 始终触发不到，所以 `event_reward_scale` 在两条 reward 轨迹上是数学等价的。
2. **`RL_WEIGHT=0.1` 让 prior 路径崩溃**：在前一节 `RL_WEIGHT=0.0` 的同配置下 `entered_pos=100%`；只把 RL_WEIGHT 提到 0.1，随机初始化的 RL actor 输出 10% 的动作就足以把 prior 的 IK 解打偏，导致训练全程无法进入 basin。
3. 评估 stoch 模式偶现 `entered_pos=40%/60%`：可能因为 stochastic 采样有时会落在“接近 prior 方向”的动作上，但完全不是稳定行为。

env 端验证：直接 `gym.make` 不同 scale 后 `raw._event_reward_scale` 字段确实分别为 `0.0` 和 `1.0`，`event_bonus *= self._event_reward_scale` 与 `dense += event_bonus` 逻辑也存在。这意味着 scale 没有起作用是**实验设计问题**，不是代码 bug：basin 没进入 → 没有 event 触发 → scale 无差异。

结论：本轮消融**无效**，不能证明也不能否定 event reward 的作用。要让 ablation 有意义，必须先解决“RL 加入后 prior 路径崩” 这个问题，让训练阶段稳定出现 `train_entered_pos > 0`。

下一步候选方向（待用户确认）：

- **A. 极低 RL_WEIGHT 起步**：用 `RL_WEIGHT=0.02` 配 `rl_weight_growth=0.99999` 缓慢增长，让 prior 主导早期，但仍留 RL 学习空间
- **B. 冻结 RL actor warm-start**：前 N epoch 完全 `RL_WEIGHT=0.0`（纯 prior 收集 replay），N epoch 后再启动 RL 更新与 RL action 混合
- **C. 把训练阶段 RL action 缩放（类似 prior_scale_factor）**：让 RL actor 输出乘以 `rl_action_scale<1`，避免初期随机大幅动作覆盖 prior
- **D. 加大训练规模**：`EPOCHS=100`，让 RL 学到的策略本身能产生“接近 prior”的输出后再评估 event_reward 的作用

## 15. B 方案：Prior warm-start + Residual RL（2026-05-22）

### 15.1 设计

为应对“RL_WEIGHT=0.1 加入后 prior 路径瞬间崩溃”的问题，在 `sac_quad.py` 中新增 prior warm-start 机制：

- Phase 1（`epoch ∈ [0, prior_warmstart_epochs)`）：
  - `RL_WEIGHT` 强制覆盖为 `0.0`（纯 prior 行为）
  - 冻结 SAC actor/critic/alpha 的全部更新
  - 仅让 replay buffer 装载“能进 basin”的高质量 prior 转移
  - 评估时同样覆盖 `rl_weight=0.0`，得到干净的 prior baseline
- Phase 2（`epoch ≥ prior_warmstart_epochs`）：
  - 恢复 `RL_WEIGHT` 与 `rl_weight_growth` 的原始增长
  - 启用 SAC 完整更新
  - 评估按真实策略（带 RL）

新增 CLI `--prior-warmstart-epochs`、env 变量 `PRIOR_WARMSTART_EPOCHS`、默认 `0` 保持旧实验可复现。`get_action` 与 `test_agent` 增加 `rl_weight_override` 参数，让 Phase 1 在训练循环和评估两端都干净地走 prior-only。

### 15.2 烟雾测试（`EPOCHS=15, PRIOR_WARMSTART_EPOCHS=5, RL_WEIGHT=0.1`）

Phase 1（Epoch 5）评估：`entered_pos_det = 100%`、`entered_pos_stoch = 100%`、`e1=0.395`、`test_ret_det=2153.04`，与 prior_only_diagnosis_v7 的 `gain=1.0` 结果完全一致 → **B 方案 Phase 1 工作正常**。

Phase 2（Epoch 10、15）评估：`entered_pos` 立刻从 100% → 0%。`train_entered_pos=1` 仅在 Phase 1 期间出现，Phase 2 期间训练也再也进不去 basin。说明 B 方案虽然提供了干净的 Phase 1 基线，但 Phase 2 内 RL_WEIGHT=0.1 加入后 prior 仍然立刻被打散。

### 15.3 Ablation 主实验（`EPOCHS=40, PRIOR_WARMSTART_EPOCHS=10, RL_WEIGHT=0.1`，4 run）

| Run | E10（Phase 1 末） | E20 | E30 | E40 |
|---|---|---|---|---|
| `scale=0.0 seed=42`  `entered_pos_det / e1 / hold_pos` | 100% / 0.395 / 0% | 0% / 0.004 / 0% | 0% / 0.097 / 0% | 0% / 0.069 / 0% |
| `scale=0.0 seed=123` `entered_pos_det / e1 / hold_pos` | 100% / 0.395 / 0% | 0% / 0.783 / 0% | 0% / 0.329 / 0% | 0% / 0.977 / 0% |
| `scale=1.0 seed=42`  `entered_pos_det / e1 / hold_pos` | 100% / 0.395 / 0% | 0% / 0.446 / 0% | 0% / 0.004 / 0% | 0% / 0.751 / 0% |
| `scale=1.0 seed=123` `entered_pos_det / e1 / hold_pos` | 100% / 0.395 / 0% | 0% / 0.483 / 0% | 0% / 0.247 / 0% | 0% / 0.748 / 2.0% |

Phase 1 末 4 个 run 全部命中 `entered_pos=100%`，是 B 方案有效性的直接证据。

但 Phase 2 期间 4 个 run **全部坍塌且不恢复**：`entered_pos` 持续 0%，`hold_pos` 至多 2%。`train_entered_pos=1` 只在 Phase 1 末出现一次，Phase 2 期间训练 30 epoch 内再无 basin 进入事件 → `event_bonus` 仍然几乎从不触发，`scale=0.0` 与 `scale=1.0` 在数值上没有系统差异（仅 RNG 噪声）。

### 15.4 结论

1. **B 方案技术上成功**：Phase 1 隔离生效，prior 在评估端可被干净地复现到 `entered_pos=100%`。这一阶段已经形成 paper 主线的 Stage-1 baseline（GJM prior 能稳定将双臂带入对接 basin）。
2. **B 方案没有解决 Phase 2 的 prior 崩溃问题**：进入 Phase 2 一旦 RL_WEIGHT=0.1（即使有 prior pre-fill 的 replay）仍然打掉 prior 路径，30 epoch 内无法重新学回。
3. **Event reward ablation 仍然无效**：根因不是 reward 设计，是 Phase 2 训练始终采集不到 `entered_pos` 事件 → bonus 无机会触发 → scale 数学等价。

至此可以确认：单纯 B 方案不足以让 paper 的“residual RL 学 hold”证据成立。下一阶段需要在 Phase 2 上做新的设计，而不是继续在 reward 层面 ablate。候选方向：

- **B + 极低 RL_WEIGHT**：Phase 2 从 `RL_WEIGHT=0.02` 起步、慢慢 ramp 到 0.1（让 RL 噪声小到不至于破坏 prior IK 方向）
- **B + RL action scaling**：给 RL action 乘 < 1 的系数（对照 `prior_scale_factor`，治标但容易实现）
- **B + behavior cloning warm-start**：Phase 1 期间用 prior 的 action 作为 supervised target 训练 RL actor，使 Phase 2 启动时 RL 输出本身已经接近 prior（最根本但最复杂）

实验脚本 `runs/stage1_prior_w0.1_ori1.0_event*_ps1.0_g1.0_ws10_seed*` 已全部保存，可用 TensorBoard 验证 Phase 切换点。

## 16. Prior-only capability 完整 sweep（2026-05-22）

### 16.1 目标

为论文 Section "GJM prior capability" 提供完整数据：GJM prior 在不同 gain 下能完成多大程度的 dual-arm docking。

`prior_only_diagnosis_v7.py` 新增 `--seed` 参数（同步设置 `env.seed`、`env.action_space.seed`、`np.random.seed`），CSV 文件名带 seed 标签防止互相覆盖。

### 16.2 Gain 扫描结果（500 steps, seed=42, prior-mode=goal, close_radius=0.15, hold_radius=0.08, velocity_damping=0.5）

| gain | `entered_pos_10cm` | `max_hold_pos_steps` | `entered_docking_relaxed` | `max_hold_docking_steps` | `success_pos_10cm` | final `d_mean` (m) | final `e_mean` (rad) |
|---|---|---|---|---|---|---|---|
| 0.30 | 0 | 0 | 0 | 0 | False | 1.5949 | 0.6502 |
| 0.60 | 0 | 0 | 0 | 0 | False | 1.3174 | 0.7846 |
| 1.00 | 1 | 7 | 0 | 0 | False | 1.0427 | 0.6672 |
| 1.50 | 1 | 7 | 0 | 0 | False | 1.0352 | 0.5399 |
| **2.00** | **1** | **23** | **1** | **5** | **True** | **0.0869** | **0.0937** |

**关键结论**（修正了第 13 节的旧理解）：

1. **`gain=2.0` 是 prior 的实际最佳点，不是 `gain=1.0`**。在 `gain=2.0` 下，500 步内 prior **可独立完成完整的 docking + hold（成功保持 5 步对接姿态）**，达到 `success_hold_docking_relaxed=True`。
2. **`gain=1.0` 只能 transient 进 basin**（`max_hold_pos=7 步`），仍是路过；之前文档把 `gain=1.0` 当作"最佳"是基于训练等价配置的判断，实际 prior 能做得更好。
3. **`gain ≤ 0.6` 完全无法进 basin**，prior 步长太小被自由漂浮 base 的反扰动吃光。
4. Prior capability 从 `gain=1.0` 到 `gain=2.0` 出现 sharp transition：`max_hold_pos` 从 7 跃升到 23，`d_mean` 从 1.04 m 跃降到 0.087 m。这条 transition 是论文里值得画图的非线性关系。

### 16.3 多 seed 实验（gain=1.0）暴露的环境性质

5 个 seed（42, 123, 1, 7, 2026）下 final summary **完全 bit-level 一致**：
`d_mean=1.0427, e_mean=0.6672, max_hold_pos_10cm_steps=7`

排查结果：当前 `SpaceRobotQuadArm._reset_sim()` 仅做 `sim.set_state(initial_state)`，`_sample_goal()` 用确定性的 `targetsat` body 几何。**整个 Stage-1 reset 流程没有任何随机性**，所以 seed 不会改变 trajectory。这不是 `--seed` 实现 bug，是环境本身的固定初始构型。

**对论文的影响**：
- 现状下 prior-only 实验不可能通过多 seed 显示鲁棒性，只能 report "single deterministic trajectory" 的结果
- 论文里讨论 prior 鲁棒性需要给 reset 注入随机初始关节角扰动（candidate: `±5°` joint angle noise），这是下一个 paper-related TODO
- RL 的多 seed 仍然有意义（actor 是 stochastic）

### 16.4 论文使用建议

1. **Table 1（GJM prior gain capability）**：直接用 16.2 表格，展示 `gain ∈ {0.3, 0.6, 1.0, 1.5, 2.0}` 的 capability transition
2. **Figure 1（prior trajectory）**：从 `runs/stage1_v7_prior_only_diag_paper/prior_only_goal_gain2.00_steps500_seed42.csv` 画 `d_mean` & `e_mean` vs step 的曲线，显示 prior 自己就能 hold 5 步
3. **Section "Discussion"**：明确指出 gain=2.0 时 prior 已能独立 hold；MARL 的价值在于：(a) 学习更通用的 residual（应对未来的初始扰动 ablation）、(b) 处理 prior 失败的边界条件、(c) 优化能耗与平滑度

---

## 17. 核心主张翻转：prior-only 能做 → RL 的价值在哪里？（2026-05-23）

### 17.1 致命审稿风险

gain=2.0 的 GJM prior 在当前确定性 reset 下已经能独立完成 relaxed docking + hold。审稿人最尖锐的问题：

> "Since prior-only (gain=2.0) already achieves relaxed docking hold in nominal conditions, what is the contribution of MARL?"

如果论文不能回答这个问题，投稿会被一击打穿。

### 17.2 翻转后的贡献叙事

**旧叙事（不可用）**：
> GJM prior 把系统带入 docking basin，MARL 学习 residual stabilization 完成对接。

→ 这个叙事在 gain=2.0 prior-only 已经能独立 hold 的事实下不成立。

**新叙事（论文唯一可用的主张）**：
> GJM prior 在名义工况下可以完成对接，但在随机初始构型与基座扰动条件下性能退化。Event-constrained residual MARL 的价值在于**对抗扰动、保持 basin 进入与稳定保持能力**，在 prior-only 失效的条件下仍能成功。

核心论文问题从 "Can MARL learn to dock?" 翻转为：

> **Under random initial configurations and base disturbances, does B+ramp (event-constrained residual RL) significantly outperform prior-only (gain=2.0)?**

### 17.3 主张成立的判决条件

- **必要证据 1**：扰动条件下 B+ramp 的 success rate 统计显著高于 prior-only
- **必要证据 2**：扰动条件下 B+ramp 的 post-success hold rate 统计显著高于 prior-only
- **支持证据**：naive MARL 在扰动条件下仍然完全失败（作为下界）

如果判决条件不成立（B+ramp 在扰动下与 prior-only 无差异或掉光），论文贡献就不成立，需要回退到方法设计层面（如带扰动的域随机化训练）。

### 17.4 论文各章节的叙事调整

| 章节 | 旧叙事 | 新叙事 |
|------|--------|--------|
| Introduction | prior 引导 MARL 提升采样效率 | prior 在名义工况可完成任务，但在扰动下退化；MARL 提供鲁棒性增益 |
| Method | GJM prior + SAC residual | GJM prior + event-constrained residual RL，强调 event reward 防止 prior basin 漂移 |
| Results | prior+MARL > prior-only > MARL | **扰动条件**下的三方法对比，展示 RL 在分布外条件下的增益 |
| Discussion | prior 的局限与 RL 的补充 | 明确声明：名义工况下 prior-only 是强基线；RL 的价值在对抗扰动 |

---

## 18. 锁定评估协议（2026-05-23）

以下协议写入后，所有后续实验必须遵守。违反协议的实验结果不能进入论文。

### 18.1 统计协议

| 参数 | 锁定值 | 说明 |
|------|--------|------|
| seeds | **≥5** | 底线 5；当前 B+ramp 只有 2 seeds，需补 3 |
| test_episodes（训练中监控） | **10** | 每 test_freq epoch 跑 10 episodes 看趋势 |
| test_episodes（论文统计） | **≥30（推荐 50）** | 对关键 checkpoint（epoch 40 / 最佳 epoch）单独跑 |
| 置信区间 | **mean ± 95% CI 或 ±1 std** | 所有曲线和表格必须带散布度量 |
| 统计检验 | 报告 seed 间 variance | 如 seed 间 success rate 方差大，说明方法不稳定 |

**分层测试策略**（节省算力）：
- 训练过程中：`--num-test-episodes 10`（趋势监控）
- 论文最终表格：对 epoch 40 checkpoint，额外跑一次 `test_episodes=30`（或 50）输出最终统计

### 18.2 Success / Hold 定义

**双层 success 指标**（论文必须同时报告）：

| 层级 | 名称 | 位置阈值 | 姿态阈值 | 用途 |
|------|------|---------|---------|------|
| 主指标 | **Relaxed success** | d≤0.10m | cosine_dist≤0.20 (≈11.5°) | 主训练曲线、主表格、事件式奖励 |
| 副指标 | **Strict success** | d≤0.05m | cosine_dist≤0.005 (≈5.7°) 即 `success_strict` | 表格补充列、展示方法精度上限 |

**理由**：只用 relaxed 阈值会被审稿人质疑"把任务放宽才成功"。同时报告 strict 作为副指标，展示方法的实际精度。

**Success 终止行为**：
- 训练中：success 后 episode 立即终止（early terminate）← 不变
- 测试中（新增）：success 后可选择继续运行 N=100 steps 用于 post-success hold rate 测量

**Post-success hold rate（新增）**：
- 测试时：episode 达成 success 后**不终止**，强制继续运行 N=100 steps
- 记录 post_success_hold_relaxed_rate = (保持在 relaxed success 阈值内的 steps) / 100
- 记录 post_success_hold_strict_rate = (保持在 strict success 阈值内的 steps) / 100
- 此指标只改 test，不改 train
- 实现方法：`test_agent()` 增加 `post_success_hold_steps` 参数，detect success 后进入 "hold 观测模式" 但不 terminate

**Derived metrics 汇总**：
| 指标 | 定义 |
|------|------|
| `success_rate_relaxed` | 达成 relaxed success 的 episode 比例 |
| `success_rate_strict` | 达成 strict success 的 episode 比例 |
| `entered_pos_rate` | 曾进入 10cm basin 的 episode 比例 |
| `post_success_hold_relaxed_rate` | success 后 100 steps 内保持 relaxed 成功的比例 |
| `post_success_hold_strict_rate` | success 后 100 steps 内保持 strict 成功的比例 |
| `d0_mean`, `d1_mean` | 双臂末端到目标距离均值 |
| `e0_mean`, `e1_mean` | 双臂朝向误差均值 |

### 18.3 对照组铁律

**任何涉及 B+ramp 的实验，必须同时报告 prior-only (gain=2.0) 和 naive MARL 的结果。**

三个方法构成完整的证据链：

| 方法 | 角色 | 配置 |
|------|------|------|
| **prior-only (gain=2.0)** | 上界 baseline — model-based 方法的能力与极限 | `--prior --prior-gain 2.0 --rl-weight-init 0.0 --rl-weight-max 0.0 --no-prior-warmstart` |
| **naive MARL** | 下界 baseline — 纯 learning 在 free-floating 的失败 | `--no-prior --event-reward-scale 1.0`（其余与 B+ramp 相同） |
| **B+ramp (event=1.0)** | proposed method — prior + event-constrained RL | 19.2 节锁定配置 |

**Naive MARL 锁定规则**（防止被质疑"故意做弱 baseline"）：
- 网络结构、训练步数、batch size、学习率 → 与 B+ramp **完全相同**
- event reward → **开**（`--event-reward-scale 1.0`），与 B+ramp 一致
- prior → **关**（`--no-prior`）
- 不设 warmstart、不设 ramp（纯 SAC 默认行为）
- **论文中必须解释**无 prior 的探索在 free-floating 下为什么会失败：高维动作空间 + 基座-机械臂耦合 + 可行域极窄 → 随机探索几乎不可能到达 basin

缺少任何一个对照，审稿人会直接质疑实验设计不完整。

---

## 19. Phase A 实验矩阵（本周完成）

### 19.1 目标

回答论文判决问题：**在随机初始与扰动下，B+ramp(event constraint) 是否显著优于 prior-only(gain=2.0)？**

### 19.2 流水线 1：补证据厚度（5 seeds）

**配置（锁定）**：
```
EPOCHS=40
STEPS=200
MAX_EP_LEN=200
TEST_FREQ=10
NUM_TEST_EPISODES=30       ← 从 5 提到 30
PRIOR_GAIN=2.0
PRIOR_SCALE_FACTOR=1.0
PRIOR_WARMSTART_EPOCHS=10
RL_WEIGHT_INIT=0.02
RL_WEIGHT_MAX=0.10
RL_WEIGHT_GROWTH=0.9999
EVENT_REWARD_SCALE=1.0
ORI_WEIGHT_SCALE=1.0
SEED ∈ {42, 123, 7, 2026, 99}   ← 已有 42, 123；补 7, 2026, 99
```

**产出**：
- `runs/stage1_prior_wInit0.02_wMax0.10_wGr0.9999_ori1.0_event1.0_ps1.0_g2.0_ws10_seed{7,2026,99}/`
- 目标：5 seeds 汇总表（success_rate ± std、entered_pos_rate ± std、d0/d1 mean ± std）

### 19.3 流水线 2：扰动/随机初始摸底对照

**目标**：用已有最优 policy（不重新训练）做泛化测试，对比三条方法。

**测试扰动类型（可复核分布协议）**：

| 扰动 | 分布 | 参数范围 | 随机种子规则 |
|------|------|---------|------------|
| 初始关节角噪声 | Gaussian, μ=0 | σ ∈ {0°, 5°, 10°} | `seed = base_seed + ep_idx * 100` |
| Base 初始角速度 (绕 z) | Uniform | ω ∈ {0, ±0.01, ±0.03, ±0.05} rad/s | `seed = base_seed + 1000 + ep_idx * 100` |
| Base 初始线速度 | Uniform | v ∈ {0, ±0.01, ±0.03} m/s | `seed = base_seed + 2000 + ep_idx * 100` |

**种子生成规则**：`base_seed = 42`，每个 episode 使用确定性递推种子，保证任意时间重跑可复现。

**扰动注入点**：`env.reset()` → `env.sim.forward()` 之后、第一个 `env.step()` 之前。注入后调用 `env.sim.forward()` 更新运动学。

**外力脉冲**（Phase B 可选）：通过 `env.sim.data.xfrc_applied` 在 base body 上施加，持续时间 10 steps（0.1s @ 100Hz）。暂不纳入 Phase A 最小闭环。

**对比方法（铁律）**：
1. prior-only (gain=2.0)
2. naive MARL（下界）
3. B+ramp (event=1.0) 最优策略（seed=42 和 seed=123 分别取最优 epoch checkpoint）

**产出**：
- 扰动-response 曲线：success_rate vs perturbation magnitude（三条方法）
- 典型 trajectory 对比（成功/失败各 1 条）
- 判断：B+ramp 在扰动下是否显著优于 prior-only？

### 19.4 流水线 1 输出文件命名

```
runs/
├── stage1_prior_wInit0.02_wMax0.10_wGr0.9999_ori1.0_event1.0_ps1.0_g2.0_ws10_seed7/
├── stage1_prior_wInit0.02_wMax0.10_wGr0.9999_ori1.0_event1.0_ps1.0_g2.0_ws10_seed2026/
└── stage1_prior_wInit0.02_wMax0.10_wGr0.9999_ori1.0_event1.0_ps1.0_g2.0_ws10_seed99/
```

### 19.5 Phase A 完成判据

- [ ] 5 seeds × 30 test_episodes 的 success_rate 汇总表产出
- [ ] 扰动对照曲线（三条方法 × 至少 2 类扰动）
- [ ] 判决问题有明确答案：B+ramp 在扰动下是否显著优于 prior-only？
- [ ] 如判决成立 → 进入 Phase B（classical baseline + 完整图表）
- [ ] 如判决不成立 → 启动 light 域随机化训练（reset 加 noise 重新训练 B+ramp × 3 seeds）

---

## 20. Phase B 规划（视 Phase A 结果决定）

### 20.1 如果 Phase A 判决成立

1. Classical baselines:
   - Fixed-base resolved-rate control（错模型示例）
   - Prior-only (gain=2.0) 作为最强 model-based baseline
2. 典型轨迹图：成功/失败各 1 条（d0, d1, e0, e1 vs step）
3. 三张正式主图（见 Section 21）

### 20.2 如果 Phase A 判决不成立

1. 域随机化训练：reset 加 joint noise ±5° + base 角速度 ∼U(0, 0.03) rad/s
2. 重跑 B+ramp × 3 seeds（带随机 reset）
3. 论文主张改为：event-constrained residual RL 让 prior-guided policy 在分布移位下仍能成功

---

## 21. 论文图表清单（目标投稿版本）

| 图号 | 类型 | 内容 | 状态 |
|------|------|------|------|
| Fig 1 | 轨迹图 | prior-only vs B+ramp 的末端轨迹（成功 + 失败各 1 条） | ❌ |
| Fig 2 | 学习曲线 | success_rate vs epoch（三条方法，mean±std, 5 seeds） | ❌ |
| Fig 3 | 学习曲线 | d_mean, e_mean vs epoch（三条方法） | ❌ |
| Fig 4 | 学习曲线 | entered_pos_rate + post_success_hold_rate vs epoch | ❌ |
| Fig 5 | 扰动响应 | success_rate vs perturbation magnitude（三条方法） | ❌ |
| Fig 6 | 架构图 | GJM prior → MARL action fusion → environment 的信息流 | ❌ |
| Table 1 | 表格 | GJM prior gain sweep（D 实验，已完成） | ✅ |
| Table 2 | 表格 | 主结果：名义工况 + 扰动条件下的三方法对比 | ❌ |

---

## 22. 2026-05-24 当前论文重定位与 low-authority residual 决策

### 22.1 一句话主线

本文不是证明 RL 能替代 GJM prior，而是证明在自由漂浮双臂对接中，强 GJM prior 定义可行 basin，低权重 event-constrained residual MARL 在不破坏该 basin 的前提下提升扰动鲁棒性。

### 22.2 当前不再采用的叙事

以下叙事已不再作为论文主线：

1. **"RL 让系统从不能对接变成能对接"**：`gain=2.0` 的 GJM prior 在 nominal deterministic reset 下已经能完成 relaxed docking + hold，因此不能把 nominal 成功作为 RL 的主要贡献。
2. **"RL 逐渐接管 prior"**：`rl_weight_max=0.10` 在多组正则配置下均出现 E40 late collapse，说明过大的 residual 权限会破坏 prior basin。
3. **"event reward 单独解决问题"**：event reward 必须与 strong prior、warm-start、low residual cap 共同作用，才可能稳定。

### 22.3 当前可用的论文主张

当前建议锁定三条主张：

1. **GJM prior 是强物理基线**：gain sweep 显示 `gain=2.0` 存在明显 capability transition，能够在 nominal 条件下独立完成 relaxed docking hold。
2. **prior-guided RL 存在 residual authority 边界**：在自由漂浮耦合系统中，naive/high-authority residual RL 会破坏先验轨迹；稳定学习需要 low residual cap、warm-start 和 event constraint。
3. **RL 的核心价值必须在扰动/随机初始条件下验证**：只有当 B+ramp 在 joint noise、base velocity 等扰动下显著优于 prior-only，论文主张才完全成立。

### 22.4 当前候选方法配置

基于 2026-05-24 的 nominal 多 seed 结果，`rl_weight_max=0.05` 虽然 seed=7/42/123 最终 E40 均恢复成功，但 seed=42 与 seed=123 在 E30 出现过中途 collapse。进一步降低 residual 上限后，`rl_weight_max=0.04` 的 seed=7/42/123 在 E30 均未 collapse，但 seed=123 在 E40 仍出现 late collapse。因此当前不能把 `0.04` 宣传为最终 safe B+ramp，只能作为 low-authority residual 的中期稳定候选，并需要继续比较 `0.035` 或更强 prior-consistency 正则。当前配置记录如下：

```bash
EPOCHS=40
STEPS=200
MAX_EP_LEN=200
TEST_FREQ=10
TEST_EPISODES=10
PRIOR_GAIN=2.0
PRIOR_SCALE_FACTOR=1.0
PRIOR_WARMSTART_EPOCHS=10
RL_WEIGHT_INIT=0.02
RL_WEIGHT_MAX=0.04
RL_WEIGHT_GROWTH=0.00001
RL_WEIGHT_ADDITIVE=true
PRIOR_REG_LAMBDA=0.001
EVENT_REWARD_SCALE=1.0
ORI_WEIGHT_SCALE=1.0
```

`rl_weight_max=0.05` 结果记录：

seed=7：

```text
[Epoch 40/40] test_ret_det=869.18 sr_det=100.0% e1_det=0.013 hold=0.0% entered_pos=100.0% hold_pos=100.0% hold_docking=100.0% | sr_stoch=90.0% e1_stoch=0.080 hold=12.6% entered_pos=100.0% hold_docking=90.0% | rl_w=0.0500
```

seed=42：

```text
[Epoch 20/40] sr_det=100.0% e1_det=0.038 hold_docking=100.0% | sr_stoch=90.0% hold_docking=90.0% | rl_w=0.0400
[Epoch 30/40] sr_det=0.0%   e1_det=0.455 hold_docking=0.0%   | sr_stoch=10.0% hold_docking=10.0% | rl_w=0.0500
[Epoch 40/40] sr_det=100.0% e1_det=0.041 hold_docking=100.0% | sr_stoch=100.0% hold_docking=100.0% | rl_w=0.0500
```

seed=123：

```text
[Epoch 20/40] sr_det=100.0% e1_det=0.095 hold_docking=100.0% | sr_stoch=100.0% hold_docking=100.0% | rl_w=0.0400
[Epoch 30/40] sr_det=0.0%   e1_det=0.547 hold_docking=0.0%   | sr_stoch=50.0%  hold_docking=50.0%  | rl_w=0.0500
[Epoch 40/40] sr_det=100.0% e1_det=0.114 hold_docking=100.0% | sr_stoch=100.0% hold_docking=100.0% | rl_w=0.0500
```

解释：`rl_weight_max=0.05` 是第一个在 E40 没有 late collapse 的候选配置；seed=7、42、123 最终 E40 均成功。但 seed=42 与 seed=123 都在 E30 出现过中途 collapse 后恢复，说明只看最终 E40 不够，论文统计需要同时报告 learning curve / intermediate stability。该配置不能宣传为全程单调稳定。

`rl_weight_max=0.04` 结果记录：

seed=42：

```text
[Epoch 20/40] test_ret_det=1051.22 sr_det=100.0% e1_det=0.038 hold=0.0% entered_pos=100.0% hold_pos=100.0% hold_docking=100.0% | sr_stoch=90.0% e1_stoch=0.080 hold=4.9% entered_pos=100.0% hold_docking=90.0% | gap=-0.042, phase=residual_rl, rl_w=0.0400
[Epoch 30/40] test_ret_det=639.23  sr_det=100.0% e1_det=0.053 hold=0.0% entered_pos=100.0% hold_pos=100.0% hold_docking=100.0% | sr_stoch=100.0% e1_stoch=0.059 hold=0.0% entered_pos=100.0% hold_docking=100.0% | gap=-0.006, phase=residual_rl, rl_w=0.0400
[Epoch 40/40] test_ret_det=792.45  sr_det=100.0% e1_det=0.044 hold=0.0% entered_pos=100.0% hold_pos=100.0% hold_docking=100.0% | sr_stoch=70.0%  e1_stoch=0.162 hold=6.1% entered_pos=100.0% hold_docking=70.0%  | gap=-0.118, phase=residual_rl, rl_w=0.0400
```

seed=7：

```text
[Epoch 20/40] test_ret_det=877.44 sr_det=100.0% e1_det=0.060 hold_docking=100.0% | sr_stoch=90.0% e1_stoch=0.138 hold_docking=90.0% | rl_w=0.0400
[Epoch 30/40] test_ret_det=751.12 sr_det=100.0% e1_det=0.010 hold_docking=100.0% | sr_stoch=90.0% e1_stoch=0.029 hold_docking=90.0% | rl_w=0.0400
[Epoch 40/40] test_ret_det=694.80 sr_det=100.0% e1_det=0.018 hold_docking=100.0% | sr_stoch=80.0% e1_stoch=0.075 hold_docking=80.0% | rl_w=0.0400
```

seed=123：

```text
[Epoch 20/40] test_ret_det=964.62  sr_det=100.0% e1_det=0.011 hold_docking=100.0% | sr_stoch=100.0% e1_stoch=0.016 hold_docking=100.0% | rl_w=0.0400
[Epoch 30/40] test_ret_det=814.56  sr_det=100.0% e1_det=0.045 hold_docking=100.0% | sr_stoch=90.0%  e1_stoch=0.086 hold_docking=90.0%  | rl_w=0.0400
[Epoch 40/40] test_ret_det=3179.43 sr_det=0.0%   e1_det=0.425 hold_docking=0.0%   | sr_stoch=40.0%  e1_stoch=0.335 hold_docking=40.0%  | rl_w=0.0400
```

解释：与 `rl_weight_max=0.05` 的 seed=42/123 E30 collapse 对比，`rl_weight_max=0.04` 在 seed=7/42/123 的 E30 均保持 `sr_det=100%`、`hold_docking=100%`，说明中期不稳定很可能来自 residual authority 过高。但 seed=123 在 E40 仍发生 late collapse，说明 `0.04` 不是最终安全边界；它只能说明中期稳定性改善，不能证明 long-horizon training stability。

`rl_weight_max=0.035` seed=123 复核结果记录：

```text
[Epoch 20/40] test_ret_det=857.94  sr_det=100.0% e1_det=0.026 hold_docking=100.0% | sr_stoch=100.0% e1_stoch=0.022 hold_docking=100.0% | rl_w=0.0350
[Epoch 30/40] test_ret_det=2935.62 sr_det=0.0%   e1_det=0.420 hold_docking=0.0%   | sr_stoch=40.0%  e1_stoch=0.298 hold_docking=40.0%  | rl_w=0.0350
[Epoch 40/40] test_ret_det=3549.06 sr_det=0.0%   e1_det=0.317 hold_docking=0.0%   | sr_stoch=50.0%  e1_stoch=0.198 hold_docking=50.0%  | rl_w=0.0350
```

解释：继续降低 cap 到 `0.035` 并未消除 seed=123 的不稳定，反而从 `0.04` 的 E40 late collapse 提前为 E30/E40 collapse。因此后续不应继续盲目扫描更小 residual cap；问题更可能是后期 policy drift、critic overfit 或 residual 与 prior basin 不一致。优先方向应转为 slower ramp、prior-action consistency regularization、checkpoint selection，以及针对扰动的 light domain randomization。

当前解释：`0.04` 不应被表述为任意调参常数或最终最优常数，而应表述为 low-authority residual cap 的中期稳定候选。本文的 RL 不是要随训练逐步接管 GJM prior，而是在 warm-start 后以小幅 residual 对 prior 进行局部修正；权重可以从 0.02 ramp 到低上限以避免早期噪声破坏 basin，但不应继续增大到 high-authority 区间。

### 22.5 后续推进优先级

短期只推进以下闭环，不再扩散调参：

1. **停止盲目降低 residual cap**：`rl_weight_max=0.035` seed=123 已在 E30/E40 collapse，说明问题不是简单的 cap 数值过大；优先比较 slower ramp、prior-action consistency regularization、checkpoint selection，或 light domain randomization。
2. **做 prior-only 扰动摸底**：不重新训练，评估 `gain=2.0` prior-only 在 joint noise 和 base velocity 下的退化曲线。
3. **做 B+ramp 扰动摸底**：用 safe checkpoint 测同一扰动协议，判断是否优于 prior-only。
4. **补 naive MARL 下界**：保持网络结构和 event reward 一致，仅关闭 prior。
5. **实现 post-success hold metric**：测试时 success 后继续运行 100 steps，记录 relaxed/strict hold rate。
6. **若扰动下 B+ramp 不优于 prior-only**：不要硬写，转入 light domain randomization 训练路线。

### 22.6 当前最稳论文路线

优先采用保守稳妥路线：

> GJM prior-guided low-authority residual MARL for robust dual-arm docking of free-floating space robots.

该路线承认 GJM prior 在 nominal 条件下很强，不夸大 RL；把 RL 的价值限定在低权重局部修正和扰动鲁棒性上，审稿风险最低。

### 22.7 当前扰动评估结论

已完成 `gain=2.0` prior-only 与 `rl_weight_max=0.04` seed=42 E40 checkpoint 的同协议扰动评估，结果文件：

```text
runs/perturbation_prior_gain2_episodes10.csv
runs/perturbation_bramp004_seed42_epoch39_episodes10.csv
```

阶段性结论：B+ramp 不应表述为全面提升所有扰动鲁棒性。它在 zero perturbation 下显著降低姿态误差，在 `joint_noise_5deg/10deg` 和 `target_offset_0.02/0.05` 下提高 success / hold_docking；但在 `base_omega_0.03/0.05` 与 `base_v_0.01/0.03` 下没有稳定优势，部分 case 还差于 prior-only。因此当前论文表述应收窄为：low-authority residual RL improves selected perturbation robustness, especially target-goal mismatch and moderate joint initialization error, while base-motion robustness remains unresolved and motivates domain-randomized residual training.

### 22.8 论文图表资产

已用 Python 生成 Stage-1 论文结果资产，输出目录：

```text
analysis/stage1_paper_assets/
```

核心文件：

```text
fig_stage1_mainline.svg/.pdf/.tiff
fig_authority_boundary.svg/.pdf/.tiff
fig_perturbation_robustness.svg/.pdf/.tiff
source_data_authority_boundary.csv
source_data_perturbation_compact.csv
table_perturbation_summary.csv
stage1_results_narrative.md
```

图表主结论：GJM prior 定义 nominal docking basin；low-authority residual MARL 可提供局部修正并改善 selected perturbations，但 residual authority 与训练后期 drift 仍限制稳定性，base-motion robustness 尚未解决。

