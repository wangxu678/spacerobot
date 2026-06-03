# Path 2 设计稿:双臂翻滚目标同步捕获(第一里程碑)

> 状态:设计待审。日期:2026-06-03。
> 上游:[path2_tumbling_capture_spec.md](../../path2_tumbling_capture_spec.md)(构建大纲)、
> [midterm_results_and_figures.md](../../midterm_results_and_figures.md)(gate 数据)。

---

## 1. 动机:为什么是这个方向(而非静态对接)

项目已用真实实验界定了 RL 的价值边界:

- **静态对接:prior 已充足,RL 净有害。** 四臂协调对接-保持 prior 单独 12/12=100%,基座扰动 ~5mm/~1.8°;端到端 SAC 结构性崩溃(>10⁴ 评估成功率≤0,Q-loss 1453);残差叠在完整 prior 上无增益且净有害(扰动下 0.83–0.92 → 0.0)。**结论:静态/准静态对接 RL 无提升空间。**
- **翻滚捕获:prior 不足,RL 有实测头部空间。** Gate(2026-06-03 通过):prior 持续跟踪随翻滚速率退化 5°/s→94%、20°/s→28%、40°/s→12%;贴近窗口内末端-抓取点相对速度 ≥ 抓取点自身速度 → 存在真实、可控的前馈空间。

**本方向只在 prior 不足的动态 regime 投入 RL。**

## 2. 任务定义

- 目标星绕固定轴翻滚,角速度 ω 每 episode 采自 [10, 30]°/s。
- 抓取点固定在目标星表面,随翻滚走圆弧。
- 臂需在其**可达窗口**内与某抓取点**同步**:最小化 (a) 位置误差 d_i 与 (b) 相对速度 ‖v_EE − v_point‖(最近贴近点)。
- **不做** 360° 全程跟踪(避开不可达远侧);**不需** 接触物理(同步质量用运动学打分)。

## 3. RL 职责(与 prior 的分工)

| | prior(GJM 解析,永久满血) | RL 残差(本方向要学的) |
|---|---|---|
| 角色 | 反馈跟踪:朝当前抓取点闭环 | 前馈预判:补抓取点运动 v_point=ω×r |
| 为何需要 | 慢翻滚下仍可用(5°/s→94%) | prior 无视界、纯反馈,快翻滚下滞后 → 相对速度大 |

结合规则沿用残差式:`u = u_prior + w·Δ_RL`,prior 永久满血,残差有界。

## 4. 范围(本里程碑)

**只做双臂(arm0/arm1)端到端第一里程碑,验证 RL 有正贡献后再扩。**

明确**不在**本轮:四臂;freejoint 真转(本轮用运动学代理);多种子 CI;接触物理;硬件。

## 5. 地基(复用,不重造)

- 训练器:`ppo_quad.py`(PPO + prior + 残差 + domain-rand,`--max-rl-scale` 控残差权限)。当前在 `worktree-stage1-fixed-base-reach` 分支。
- 环境:`SpaceRobotQuadArm` —— `targetsat` 为 freejoint;目标点由其表面 site + 0.1m 法向偏移导出([SpaceRobotQuadArm.py:675-697](../../../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L675-L697));现静止、每 episode 采一次。
- obs:reach 模式 97D = qpos(31)+qvel(30)+tip_pos(12)+tip_vel(12)+goals(12)。

## 6. 改动(按序,每步 smoke-test,不 fire-and-forget)

### Step 1 — 翻滚目标(运动学代理)
- reset 时采 ω 与翻滚轴;每步把 4 个目标绕目标星中心旋转 θ=ω·t,写回 `self.goal..goal3`(obs 的 goals 槽随之更新)。
- 代理:`targetsat` 本体可不动(视觉不一致可接受,本轮纯运动学训练)。
- Smoke:渲染/打印确认目标点走圆弧、ω 落在 [10,30]°/s。

### Step 2 — obs 增广 v_point(CRITICAL)
- 每臂追加抓取点速度 `v_point = ω × r`(r=抓取点相对翻滚轴位置),+3D。
- **全局 obs 结构改动**:97D → 109D,在尾部追加 4×3=12D 的 per-arm v_point(直接存 v_point,避免下游重算)。
- **三处 per-arm obs 构建都要改**,否则训练/评测/更新不一致:
  - `ArmActor` 输入 28→31;
  - rollout per-arm obs 构建;
  - eval per-arm obs 构建;
  - update 路径(经 `split_obs` 从 global obs 重建 per-arm obs)—— 因 v_point 已存进 global obs 尾部,`split_obs` 直接切片分给各臂即可。
- **失败模式警示**:若任一路径漏改,残差拿不到 v_point → 无法学前馈 → 退化为静态残差(已知净有害)。

### Step 3 — 同步奖励
- 加 dense 误差空间项 `−‖v_EE − v_point‖²`,保留既有位置项。
- 权重待 smoke 调:确保同步项与位置项量级可比,不被位置项淹没。

### Step 4 — 残差训练(PPO)
- error-space 残差(输入含 d 与 v_point);PPO;reward_scale 开;domain-rand 开。
- 残差权限 `max_rl_scale` 给够(静态用的 0.08 可能太小,前馈需要更大权限去预判)—— 作为待调超参,smoke 扫几个值。

### Step 5 — 评测(gate 对比)
- 指标:最近贴近点的**相对速度** + 位置误差;prior-only vs prior+RL;扫 ω。
- 多种子(本轮先 2–3 seed 看趋势,正式 CI 留扩展轮)。

## 7. 成功判据("Path 2 第一里程碑成立")

ω ≥ 20°/s 下,prior+RL 的贴近相对速度**明显** < prior-only,趋势在多 seed 一致。
达到 → RL 是真实正贡献,再进四臂/freejoint/CI。

## 8. 风险(诚实)

- 反馈 prior 很鲁棒,残差必须学到真前馈,**可能只部分有效**(spec 原文标注)。
- 若 ω≥20°/s 下相对速度无明显改善 → 记录为负结果(继续刻画 prior–RL 边界),不强行包装。
- v_point 增广是单点失败源(三处 obs 构建必须一致),列为首要 smoke 检查项。

## 9. 开发位置

从 `worktree-stage1-fixed-base-reach` 分支开新的干净 Path 2 worktree,隔离开发(实现阶段执行)。

## 10. 验证策略

- 每个 Step 后短 smoke run(数百 episode)确认无 NaN、loss 收敛、目标几何/obs 维度正确。
- 关键不变量:obs 维度链一致(env 97→109、ArmActor 28→31、split_obs 切片);ω=0 时行为退回静态(回归保护)。
