# M1-M3 实验记录

**实验日期**: 2026-05-09  
**实验目的**: 对比纯RL、Prior引导、贪心分配三种方法的性能
**实验策略**: 保守策略（先50 epochs测试，观察效果后再续训）

---

## 实验配置

### 通用参数
- **环境**: SpaceRobotCaptureRepair-v0
- **任务模式**: capture_repair
- **训练轮数**: 50 epochs（保守策略，先测试效果）
- **每轮步数**: 4000 steps
- **总训练步数**: 200,000 steps
- **Batch size**: 256
- **学习率**: 1e-3
- **折扣因子**: 0.99

### M1: 纯RL基线
```bash
python sac_quad.py \
    --env SpaceRobotCaptureRepair-v0 \
    --task-mode capture_repair \
    --no-prior \
    --assignment none \
    --epochs 200 \
    --log-dir runs/M1_baseline
```

**特点**:
- 无Prior引导，纯强化学习探索
- 固定任务分配（arm1→goal0, arm2→goal1, arm3→goal2, arm4→goal3）
- 作为性能基线

**预期**:
- 学习速度较慢
- 样本效率低
- 最终成功率 ~40-50%

---

### M2: Prior引导
```bash
python sac_quad.py \
    --env SpaceRobotCaptureRepair-v0 \
    --task-mode capture_repair \
    --prior \
    --assignment none \
    --epochs 200 \
    --log-dir runs/M2_prior
```

**特点**:
- GJM逆运动学先验引导
- Prior权重: 0.3 → 0.05 (exponential decay)
- 固定任务分配

**预期**:
- 学习速度快于M1（2-3倍样本效率）
- 初期回报提升明显
- 最终成功率 ~60-70%

---

### M3: 贪心分配
```bash
python sac_quad.py \
    --env SpaceRobotCaptureRepair-v0 \
    --task-mode capture_repair \
    --no-prior \
    --assignment greedy \
    --epochs 200 \
    --log-dir runs/M3_greedy
```

**特点**:
- 无Prior引导
- Hungarian算法动态分配任务（最小化总距离）
- 每步重新计算最优分配

**预期**:
- 比M1略好（更优的任务分配）
- 学习速度介于M1和M2之间
- 最终成功率 ~50-60%

---

## 实验时间表

| 实验 | 预计时长 | 开始时间 | 结束时间 | 实际时长 |
|------|----------|----------|----------|----------|
| M1   | ~3.5小时 |          |          |          |
| M2   | ~3.5小时 |          |          |          |
| M3   | ~3.5小时 |          |          |          |
| 总计 | ~10.5小时 |          |          |          |

**注**: 50 epochs为保守策略，先观察效果，再决定是否续训到200 epochs

---

## 关键指标记录

### M1: 纯RL基线

| Epoch | Train Ret | Test Ret | Success Rate | Loss_Q | Loss_Pi | Alpha | 备注 |
|-------|-----------|----------|--------------|--------|---------|-------|------|
| 10    |           |          |              |        |         |       |      |
| 50    |           |          |              |        |         |       |      |
| 100   |           |          |              |        |         |       |      |
| 150   |           |          |              |        |         |       |      |
| 200   |           |          |              |        |         |       |      |

### M2: Prior引导

| Epoch | Train Ret | Test Ret | Success Rate | Loss_Q | Loss_Pi | Alpha | Prior Weight | 备注 |
|-------|-----------|----------|--------------|--------|---------|-------|--------------|------|
| 10    |           |          |              |        |         |       |              |      |
| 50    |           |          |              |        |         |       |              |      |
| 100   |           |          |              |        |         |       |              |      |
| 150   |           |          |              |        |         |       |              |      |
| 200   |           |          |              |        |         |       |              |      |

### M3: 贪心分配

| Epoch | Train Ret | Test Ret | Success Rate | Loss_Q | Loss_Pi | Alpha | 备注 |
|-------|-----------|----------|--------------|--------|---------|-------|------|
| 10    |           |          |              |        |         |       |      |
| 50    |           |          |              |        |         |       |      |
| 100   |           |          |              |        |         |       |      |
| 150   |           |          |              |        |         |       |      |
| 200   |           |          |              |        |         |       |      |

---

## 实验结果分析

### 学习曲线对比
*（待实验完成后填写）*

### 样本效率对比
*（待实验完成后填写）*

### 最终性能对比
*（待实验完成后填写）*

---

## 观察与发现

### M1观察
*（待实验完成后填写）*

### M2观察
*（待实验完成后填写）*

### M3观察
*（待实验完成后填写）*

---

## 问题与解决

*（记录实验过程中遇到的问题和解决方案）*

---

## 下一步计划

- [ ] 完成M1-M3实验
- [ ] 分析结果，绘制对比图
- [ ] 根据结果决定是否运行M4-M6
- [ ] 撰写实验报告

---

**更新日志**:
- 2026-05-09: 创建实验记录文档，准备启动M1-M3
- 2026-05-09: 修改为保守策略（50 epochs），准备部署到4090云服务器
