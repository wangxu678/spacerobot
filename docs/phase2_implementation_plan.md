# Phase 2 Implementation Plan: Post-Docking Repair Mission

> **状态：备忘录，阶段 1 跑通后按此执行。**
> 最后更新：2026-05-18

---

## 任务描述

阶段 1（当前）：双侧臂 (arm0+arm1) 自主到达目标卫星对接点 + 朝向对准
阶段 2（待做）：对接后 arm0/arm1 锁死，双顶臂 (arm2+arm3) 到达维修点

## 物理模型

### 阶段 2 与阶段 1 的物理差异

| | 阶段 1 (pre-docking) | 阶段 2 (post-docking) |
|---|---|---|
| 系统 | chasersat + targetsat（两个独立体） | chasersat + targetsat（weld 成组合体） |
| 质量 | ~400kg | ~800kg |
| 惯量 | 立方体 | 哑铃形（沿连接轴小，侧向大） |
| 重心 | chasersat 中心 | 两卫星之间 |
| 自由度 | 6 DoF (chasersat) + 6 DoF (targetsat) + 24 关节 | 6 DoF (组合体) + 12 关节 (arm2/arm3) |
| arm0/arm1 | 活跃 | 焊死（结构件） |
| arm2/arm3 | 锁定初始姿态 | 活跃 |
| GJM Prior | 基于单体 400kg | 基于组合体 ~800kg（需重算） |

## 实现步骤

### Step 1: MJCF 预置 weld constraint

在 `spacerobot_quadarm.xml` 的 `<equality>` 里添加（默认 inactive）：

```xml
<equality>
  <weld name="dock_left_weld" body1="arm:tip_frame" body2="targetsat" 
        active="false" solref="0.01 1" solimp="0.99 0.99 0.01"/>
  <weld name="dock_right_weld" body1="arm:tip_frame1" body2="targetsat" 
        active="false" solref="0.01 1" solimp="0.99 0.99 0.01"/>
</equality>
```

注意：body1 要用实际的 arm 末端刚体名称（需确认 MJCF 里的 body name）。

### Step 2: set_phase(2) 方法

```python
def set_phase(self, phase):
    if phase == 2:
        # 1. 激活 weld constraint
        for eq_name in ['dock_left_weld', 'dock_right_weld']:
            eq_id = self.sim.model.eq_name2id(eq_name)
            self.sim.model.eq_active[eq_id] = 1

        # 2. 锁死 arm0/arm1 所有关节
        for suffix in ['', '1']:
            for jnt in ['shoulder_pan', 'shoulder_lift', 'elbow',
                        'wrist_1', 'wrist_2', 'wrist_3']:
                jnt_id = self.sim.model.joint_name2id(f'arm:{jnt}{suffix}')
                qpos_adr = self.sim.model.jnt_qposadr[jnt_id]
                dof_adr = self.sim.model.jnt_dofadr[jnt_id]
                current_q = self.sim.data.qpos[qpos_adr]
                # 缩小 range 到当前角度 ±0.0001 rad
                self.sim.model.jnt_range[jnt_id] = [current_q - 1e-4, current_q + 1e-4]
                self.sim.model.dof_damping[dof_adr] = 1e3

        self.sim.forward()
        self.phase = 2

    elif phase == 1:
        # 重新加载 MJCF（或 reset sim）回到阶段 1
        pass
```

### Step 3: 阶段 2 reward 修改

```python
active_arms = [2, 3]  # 只训顶臂
# arm0/arm1 的 reward 和 action 都归零
```

### Step 4: 阶段 2 碰撞惩罚加大

```python
# arm0/arm1 焊死后占据空间，arm2/arm3 碰撞风险增加
r_collision = self._compute_collision_penalty() * 2.0  # 加倍碰撞惩罚
```

### Step 5: GJM Prior 适配组合体

GJM prior 计算依赖 `sim.model.body_mass` 和 `sim.model.body_inertia`。weld 后 MuJoCo 自动更新组合体参数，但 `compute_gjm()` 里的 `J_b` 是针对单体基座算的——需要确认 weld 后的雅可比是否自动反映组合体动力学。

**可能需要：** 在阶段 2 开始时把 `body_mass` 和 `body_inertia` 手动合并（如果 MuJoCo weld 没自动更新这些属性）。

## 训练计划

1. 阶段 1 训练完成 → 保存 checkpoint
2. 加载 checkpoint → `set_phase(2)` → 验证 weld 动力学正确
3. 用阶段 2 reward 训练 arm2/arm3
4. 阶段 2 预计比阶段 1 快（组合体更重、扰动更小、工作空间更近）

## 论文 framing

```
two-phase mission scenario:
Phase 1: dual-arm docking (agents 0-3)
Phase 2: post-docking servicing (agents 4-7)
8-agent topology maps to two-phase mission structure
```

## 待验证项（阶段 1 跑通后检查）

- [ ] weld constraint 在 MuJoCo 中的数值稳定性
- [ ] weld 激活后 sim.step() 是否产生 NaN/Inf
- [ ] arm2/arm3 在组合体上的工作空间范围
- [ ] 组合体惯量是否正确反映（通过基座扰动对比）
