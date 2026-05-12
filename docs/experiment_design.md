# 仿真实验设计方案

**版本**: v1.0  
**日期**: 2026-05-12

---

## 一、安全约束方案

### 1.1 碰撞分类与处理

| 碰撞类型 | MuJoCo geom 对照 | 惩罚力度 | 理由 |
|----------|------------------|----------|------|
| 臂与臂 | 不同suffix的arm link互碰 | 严格（-1.0） | 硬件损坏风险，必须避免 |
| 自碰撞（同臂） | 同suffix的link互碰 | 中等（-0.3） | CR5正常运动不会折叠至此，需惩罚但不严厉 |
| 臂与基座 | arm link ↔ chasersat box | 中等（-0.5） | 边界工况，应避免 |
| 臂与目标卫星 | arm link ↔ targetsat body | **不惩罚** | 抓取任务的正常接触 |

### 1.2 实现方案

在 `SpaceRobotCaptureRepair.step()` 中，每步检测 `sim.data.ncon`，按geom名称分类碰撞，累计惩罚加到reward中。

需要新增一个 `compute_collision_penalty()` 方法：

```python
def compute_collision_penalty(self):
    penalty = 0.0
    for ci in range(self.sim.data.ncon):
        c = self.sim.data.contact[ci]
        g1 = self.sim.model.geom_id2name(c.geom1)
        g2 = self.sim.model.geom_id2name(c.geom2)
        # ... 分类逻辑 ...
    return penalty
```

同时修改 `compute_reward`，加入 `collision_penalty` 项。

### 1.3 对 `SpaceRobotQuadArm-v0` 的处理

QuadArm 环境同样需要碰撞惩罚，逻辑相同但不需要区分"臂与目标卫星"（因为没有目标卫星实体）。

---

## 二、数据采集规范

### 2.1 训练过程日志（TensorBoard）

当前已有的指标：
- `Loss_Q`：Q网络损失
- `Loss_Pi`：策略网络损失
- `Alpha`：SAC温度参数
- `Train/EpRet`：每episode回报
- `Train/AvgRet`：滑动平均回报
- `Test/AvgReward`：测试集平均回报
- `Test/SuccessRate`：测试集成功率
- `PriorWeight`：Prior权重
- `Loss_Assignment`：learned assignment损失

**需要新增的指标：**

| 指标 | 标签 | 采集方式 | 论文用途 |
|------|------|----------|----------|
| 每臂末端误差 | `Metrics/TipError_Arm{i}` | norm(tip_i - goal_i) | 表格/对比图 |
| 基座位置漂移 | `Metrics/BasePosDrift` | norm(base_pos - init_pos) | 基座稳定性对比 |
| 基座姿态漂移 | `Metrics/BaseOrientDrift` | quaternion距离 | 基座稳定性对比 |
| 碰撞次数（每类） | `Collision/{type}` | 每episode累计 | 安全性分析 |
| 抓取成功率 | `Metrics/GraspRate` | episode内grasp=True占比 | CaptureRepair专用 |
| 阶段完成率 | `Metrics/PhaseCompleteRate` | 完成capture/repair的episode占比 | 任务难度分析 |
| Episode长度 | `Metrics/EpLen` | 步数 | 效率分析 |
| 每臂动作幅度 | `Metrics/ActionNorm_Arm{i}` | norm(action_i) | 动作平滑度 |
| Prior动作与RL动作相似度 | `Metrics/PriorRL_CosineSim` | cosine_sim(prior, rl) | Prior引导效果分析 |

### 2.2 每Epoch快照数据

每个save_freq epoch额外保存：

```python
{
    'epoch': epoch,
    'ac_state_dict': ...,
    # 新增：
    'eval_metrics': {
        'success_rate': float,
        'avg_return': float,
        'per_arm_tip_error': [float]*4,
        'base_drift': float,
        'collision_counts': dict,
        'grasp_rate': float,
        'phase_completion': dict,
    },
    'training_config': {
        'env': str, 'task_mode': str,
        'use_prior': bool, 'assignment_method': str,
        'all_hyperparams': dict,
    },
}
```

### 2.3 推理回放数据（用于可视化和论文）

每个实验完成后，用训练好的策略跑 N 个 episode，记录完整轨迹：

```python
{
    'episode_return': float,
    'episode_length': int,
    'is_success': bool,
    'trajectory': {
        'qpos': (T, 38),        # 全关节位置
        'qvel': (T, 36),        # 全关节速度
        'tip_positions': (T, 4, 3),  # 4个末端位置
        'tip_velocities': (T, 4, 3),
        'base_pos': (T, 3),     # 基座位置
        'base_quat': (T, 4),    # 基座姿态
        'goals': (4, 3),        # 目标位置
        'actions': (T, 24),     # 动作
        'rewards': (T,),        # 逐步奖励
        'grasp_events': list,   # grasp触发时间步
        'collision_events': list,  # 碰撞事件
    }
}
```

---

## 三、M1-M6 实验安排

### 3.1 实验配置（不变）

| ID | Prior | Assignment | 环境 |
|----|-------|------------|------|
| M1 | OFF | none | CaptureRepair |
| M2 | ON | none | CaptureRepair |
| M3 | OFF | greedy | CaptureRepair |
| M4 | ON | greedy | CaptureRepair |
| M5 | ON | learned | CaptureRepair |
| M6 | ON | random | CaptureRepair |

### 3.2 训练参数

```python
epochs = 200           # 从50提升到200
steps_per_epoch = 4000
batch_size = 256
lr = 1e-3
gamma = 0.99
prior_weight: 0.3 → 0.05 (decay=0.9995)
max_ep_len = 512       # 或从环境max_episode_steps读取
```

### 3.3 评估指标（论文用）

每个M配置训练完成后，用固定种子跑100个episode评估：

| 指标 | 计算方式 | 论文图表 |
|------|----------|----------|
| **成功率** | repair点<0.05m且双grasp | 主对比表 |
| **平均回报** | 100 episodes的mean return | 主对比表 |
| **样本效率** | 首次达到80%成功率的epoch | 学习曲线 |
| **每臂平均误差** | mean(norm(tip_i - goal_i)) | 分解分析 |
| **基座漂移** | mean(norm(base_pos - init_pos)) | 基座稳定性 |
| **碰撞率** | 碰撞steps / 总steps | 安全性分析 |
| **Episode平均长度** | mean(ep_len) | 效率分析 |

### 3.4 论文图表规划

1. **学习曲线**（6条线）：Success Rate vs Epoch，M1-M6
2. **回报曲线**（6条线）：Avg Return vs Epoch，M1-M6
3. **消融对比表**：M1-M6的最终成功率、样本效率、基座漂移
4. **碰撞分析图**：各M配置的碰撞类型分布
5. **轨迹可视化**：M1（最差）vs M5（最好）的末端轨迹3D图
6. **Prior效果分析**：Prior权重衰减曲线 + Prior/RL动作相似度

---

## 四、代码修改计划

### 4.1 必须修改

1. **`sac_quad.py` 路径硬编码** → 改为自动检测项目根目录
2. **`sac_quad.py` 新增数据采集指标** → 在训练循环中记录上述指标
3. **`SpaceRobotQuadArm.py` 添加碰撞惩罚** → `compute_collision_penalty()`
4. **`sac_quad.py` 新增推理回放函数** → `evaluate_and_record()`

### 4.2 建议修改

5. **`sac_quad.py` max_ep_len 从环境读取** → `env.spec.max_episode_steps`
6. **TensorBoard 指标整理** → 统一命名规范

### 4.3 暂不修改

- goal 随机化（CaptureRepair维持固定目标）
- grasp 判定方式（维持距离阈值）
- action 乘 0.2 的缩放（维持当前设计）

---

**确认后开始实施。**
