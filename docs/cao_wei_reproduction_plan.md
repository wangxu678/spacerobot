# Cao + Wei 复现/融合 修改计划 (v1)

> 目标:在现有 SpaceRobotQuadArm 代码库上,复现并融合
> **Cao 2022(双臂自由漂浮 + 先验混合 RL + 旋转目标捕获)**
> 与 **Wei 2025(降基座扰动 + 速度匹配 reward)**,
> 用**你自己的真·动量守恒 GJM** 当先验(优于 Cao 的纯位置先验)。
> 日期:2026-06-04

---

## 0. 一句话定位
**真 GJM 先验 + 残差 SAC(混合策略)在双臂自由漂浮上捕获旋转目标,奖励含位姿误差 + 基座扰动 + 速度匹配 + 可操作度。** 全程把抓取抽象成"零相对速度到达抓取点位姿"(不碰接触动力学)。

---

## 1. 现有可复用(不用重写)
| 组件 | 文件 | 状态 |
|---|---|---|
| 真 GJM 先验(动量守恒) | `utils/quad_arm_gjm_prior.py` (`gjm_mode="momentum"`) | ✅ 已实现并验证 |
| 可操作度(广义雅可比条件数) | `quad_arm_gjm_prior.compute_gjm_condition()` | ✅ 现成,直接做 Wei 的 Rm |
| 混合策略 u=α·u_RL+(1−α)·u_prior | `residual_policy.py` + `RL_algorithms/.../sac_quad.py` | ✅ 已有 |
| 残差 RL 训练(冻结先验上) | `train_onpolicy_residual.py` / `train_residual_bc.py` | ✅ 已有,改任务即可 |
| 自由漂浮双臂(2×UR5)| `SpaceRobotEnv/envs/SpaceRobotQuadArm.py`(锁顶臂=双臂)| ✅ 已有 |
| 旋转目标(targetsat 加角速度)| 探针 `analysis/probe_tumbling.py` 已实现写法 | ✅ 可搬进 env |
| 基座扰动量(姿态误差/漂移)| env `reward_dict`: `base_attitude_error`,`base_drift` | ✅ 已暴露 |
| 模型基线(GJM+速度前馈)| `analysis/probe_capture_feedforward.py` | ✅ 已有,作对照 |

**结论:核心"先验+RL"管线已经在,主要工作 = 新任务(旋转捕获)+ 新奖励项(Wei)。**

---

## 2. 需要新建/修改(逐文件)

### 2.1 新捕获任务:`success_mode="tumbling_capture"`(改 `SpaceRobotQuadArm.py`)
- **目标点 = 目标体上的抓取点,随目标旋转**(不再是 tip 附近的静态点)。
  - reset 时:给 targetsat freejoint 角速度 `qvel[adr_t+3:adr_t+6] = ω·axis`(ω、axis 课程化随机);
  - 每步:goal_i(t) = p_target + R_target · goal_local_i(把 dock_left/dock_right 这类抓取点锚定在目标系)。
- **侧臂双臂**(arm0/arm1)做捕获;顶臂锁定(沿用现有 `lock_top` 机制)。
- 新增 `_sample_goal` 分支 + step 里更新移动目标 + obs 里加入目标角速度/抓取点速度。

### 2.2 Wei 奖励项(改 env `compute_reward` / `reward_dict`)
组合奖励 `R = R_pos + R_ori + R_relvel + R_base + R_manip`:
| 项 | 定义 | 数据来源 |
|---|---|---|
| R_pos | 末端→抓取点位置误差(L∞,Cao 风格) | 现成 d_i |
| R_ori | 工具轴指向误差(cos) | 现成 `_compute_orientation_error` |
| **R_relvel** | 近距离时惩罚相对线/角速度(Wei,逼零相对速度) | 末端速度 `get_body_xvelp` − 抓取点速度 ω×r |
| **R_base** | 基座姿态扰动 + 漂移惩罚(Wei R0,核心新意) | 现成 `base_attitude_error`/`base_drift` |
| R_manip | 广义可操作度(远离奇异) | `compute_gjm_condition` |
- 各项权重做成 env 参数,便于消融(有/无 R_base、有/无 R_relvel)。

### 2.3 成功判据(改 env success 逻辑)
- 旋转捕获成功 = **所有激活臂**:位置 d_i<阈值 **且** 工具轴对齐 **且** 相对速度<阈值,**保持窗口数步**(Wei 的"零相对速度到达")。

### 2.4 训练接线(改 `train_onpolicy_residual.py` 或 SAC 脚本)
- 指向新 `tumbling_capture` env;
- 先验 = `QuadArmGJMPrior(gjm_mode="momentum")`(已默认);
- 混合权重 α 课程化(早期先验主导 → 后期 RL 增多,Cao 思想);
- obs 增加目标运动信息(角速度、抓取点相对位姿/速度)。

### 2.5 基线与消融脚本(新建 `analysis/eval_tumbling_baselines.py`)
- **模型基线**:纯 GJM、GJM+速度前馈(搬 `probe_capture_feedforward.py`);
- **RL**:真 GJM 先验 + 残差 SAC;
- **消融**:先验 momentum vs projection;有/无 R_base;不同 ω;
- 统一指标:捕获成功率、基座姿态扰动(°)、相对速度失配、收敛步数。

---

## 3. 分阶段执行(每阶段可独立验证)

**阶段 A — 旋转捕获任务搭建(不碰 RL)**
1. 加 `tumbling_capture` 任务(2.1);
2. 跑纯真 GJM + 速度前馈,确认"慢可、快崩"曲线(复用探针结论);
3. ✔ 验收:任务能跑、ω=0 退回静态、ω 升高先验退化曲线复现。

**阶段 B — Wei 奖励 + 成功判据**
4. 加 R_base/R_relvel/R_manip 与新成功判据(2.2/2.3);
5. ✔ 验收:reward_dict 输出各项、纯先验下数值合理。

**阶段 C — 复现 Cao(先验混合 SAC)**
6. 接线训练(2.4),先验混合 SAC,旋转目标多转速;
7. ✔ 验收:RL 训练收敛、在**先验失效的转速带**捕获成功率显著高于纯先验。

**阶段 D — 创新点 + 对照(诚实增量)**
8. 真 GJM vs 投影法先验消融;有/无 R_base 对基座扰动的影响;
9. RL vs 模型基线(GJM+前馈)在各 ω 的成功率对比;
10. ✔ 验收:能定量说"RL 的增量在哪条转速带、压低了多少基座扰动"。

**阶段 E(可选)— 系统扩展**
11. 四臂:双臂抓 + 双顶臂在维修点**定位/姿态保持**(诚实命名,非力控)。

---

## 4. 诚实红线(必须遵守,免得答辩翻车)
1. **抓取是抽象的**(零相对速度到达,不仿真接触/夹爪)——和 Cao/Wei 一致,如实写。
2. **必带模型基线对比**(GJM+前馈):RL 的增量要相对**强基线**成立,不能只跟弱基线/纯静态比。
3. **先验在旋转任务上同样不够**——这是 RL 有用的前提,要用数据(翻滚探针)说清,别说成"先验本来就强所以 RL 没用",也别说成"先验差所以 RL 神"。
4. **顶臂无接触工作叫"定位/协调",不叫"力控维修"**。
5. **基座线漂移/总角动量不可控**(动量守恒),消旋只能讲"稳定/重分配",不吹"消旋到零"。

---

## 5. 风险与决策点
- **RL 增量带可能很窄**(慢→前馈够,快→出可达域)。阶段 A/C 跑完若发现带子几乎为空 → 回退到"强先验 + 边界图"的系统论文(RL 配角),仍成立。
- **双臂协调**比单臂难(两末端同时匹配同一旋转目标)→ 若难收敛,先做单臂(对齐 Wei)再扩双臂。
- **算法选择**:先 SAC(对齐 Cao);若不稳,换 TD3(对齐 Wei)或 PPO(项目里更稳)。

---

## 6. 总成功标准
能在论文里给出一张图:**横轴目标转速 ω,纵轴捕获成功率**,三条线——纯 GJM、GJM+前馈(模型基线)、真 GJM 先验+RL——清楚显示 **RL 在某转速带显著超过强基线,并把基座扰动压低**。有这张图,RL 的必要性与增量就站得住。
