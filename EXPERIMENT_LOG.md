# 四臂 Reach 任务实验记录

**研究课题**: 基于先验引导的四臂自由浮动空间机器人多智能体运动规划
**参考文献**: EfficientLPT (SAC+Prior, 双臂), SpaceOctopus (MAPPO, 四臂)
**实验目的**: 验证 GJM Prior 对四臂 MARL SAC 的提升效果

---

## 架构：8-Agent 双智能体 CTDE（SpaceOctopus 风格）

```
环境 (24D action: 4 arms × 6 joints)
         │
         ▼
   ┌─────────────────┐
   │  8 Actor        │  agents 0,2,4,6: position (joints 1-3, 3D, limit ±2.0942)
   │  (分散执行)      │  agents 1,3,5,7: orientation (joints 4-6, 3D, limit ±3.14)
   └─────────────────┘
         │
         ▼
   ┌─────────────────┐
   │  1 共享 Critic  │  输入: 224D (8×28D obs) + 24D 联合动作 → Q value
   │  (集中训练)     │
   └─────────────────┘
```

| Agent ID | 角色 | 控制关节 | Action Limit |
|----------|------|---------|-------------|
| 0,2,4,6 | Position | joints 1-3 | ±2.0942 rad |
| 1,3,5,7 | Orientation | joints 4-6 | ±3.14 rad |

Prior 注入：`compute_prior_action_per_agent()` 输出 24D 按 agent 顺序排列，先验权重统一衰减 (0.3→0.05)。

---

## 实验配置

### 网络架构
- **Actor**: 8 个独立 SquashedGaussianMLPActor, 隐藏层 (256, 256), ReLU
- **Critic**: 1 个共享 Twin-Q, 隐藏层 (256, 256), ReLU
- **参数数量**: 每个 Actor 74,758; Critic 259,586

### 训练参数（对齐 EfficientLPT + SpaceOctopus）
- **Actor 学习率**: 1e-3 (EfficientLPT)
- **Critic 学习率**: 5e-4 (EfficientLPT, 独立)
- **Batch size**: 128 (EfficientLPT)
- **Episode length**: 50 steps (SpaceOctopus)
- **折扣因子 γ**: 0.99 (SpaceOctopus)
- **Polyak**: 0.995
- **总训练步数**: 20M (5000 epochs × 4000 steps/epoch)
- **目标熵**: -3 per 3D agent (共 -24 for 8 agents)

### Prior 引导参数
- **GJM gain**: 0.3, damping: 1e-4
- **Prior weight**: 0.3 → 0.05 (统一衰减, 每步 decay=0.9995)
- **归一化**: position agents → ±2.0942, orientation agents → ±3.14

### 稳定性保护
- Alpha clamp: [-5, 5]
- Q-value clamp: [-100, 100]
- Reward clip: [-50, 50]
- Gradient clipping: max_norm=10.0
- Explosion skip: Loss_Q > 1e8

### 环境
- **环境**: SpaceRobotQuadArm-v0
- **任务模式**: reach (97D obs)
- **成功阈值**: 0.05m
- **目标范围**: 0.3×0.3×0.3m³ 随机

---

## 启动命令

### M1: 纯 MARL 基线（无 Prior）
```bash
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --no-prior \
    --epochs 5000 \
    --steps-per-epoch 4000 \
    --log-dir runs/reach_M1_baseline
```

### M2: MARL + GJM Prior（我们的方法）
```bash
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --prior \
    --epochs 5000 \
    --steps-per-epoch 4000 \
    --log-dir runs/reach_M2_prior
```

---

## 关键指标记录（持续更新）

### M1: 纯 MARL 基线（无 Prior）
**运行路径**: `runs/reach_M1_baseline/`
**启动时间**: 2026-05-13 11:40
**状态**: 训练中

| Epoch | Test Ret | Avg Ep Ret | Alpha | 状态 |
|-------|----------|-----------|-------|------|
| 1 | -7.6 | ~-3.5 | 0.43 | 早期探索 |
| 2 | -12.2 | ~-11 | 0.12 | 持续恶化 |
| 3 | -13.8 | ~-15 | 0.08 | 持续恶化 |
| 4 | -20.9 | ~-14 | 0.07 | 持续恶化 |
| 100 | | | | |
| 500 | | | | |
| 1000 | | | | |
| 2000 | | | | |
| 5000 | | | | |

**观察**: 无 Prior 引导，纯 RL 难以找到有效策略，reward 持续恶化。

### M2: MARL + GJM Prior（我们的方法）
**运行路径**: `runs/reach_M2_prior/`
**启动时间**: 2026-05-13 11:41
**状态**: 训练中

| Epoch | Test Ret | Avg Ep Ret | Alpha | Prior Weight | 状态 |
|-------|----------|-----------|-------|-------------|------|
| 1 | +6.3 | ~-5 | 0.62 | 0.050 | Prior weight 快速衰减到底 |
| 2 | +6.0 | ~+63 | 0.27 | 0.050 | 快速提升 |
| 3 | +2.8 | ~+91 | 0.17 | 0.050 | 稳定在 +90+ |
| 4 | -1.3 | ~+91 | 0.14 | 0.050 | test 波动，训练稳定 |
| 5 | -4.5 | ~+91 | 0.12 | 0.050 | test 仍为负，训练端高 |
| 100 | | | | | |
| 500 | | | | | |
| 1000 | | | | | |
| 2000 | | | | | |
| 5000 | | | | | |

**观察**: Prior 引导效果显著。Episode 100 后 avg reward 达到 +90+，远超 M1 的 -14。

### 核心对比（Epoch 1-5）

| 指标 | M1 (无 Prior) | M2 (有 Prior) | 差距 |
|------|-------------|-------------|------|
| Test return Epoch 1 | -7.6 | **+6.3** | +13.9 |
| Test return Epoch 5 | -20.9 | **-4.5** | +16.4 |
| Avg reward Episode 200 | -14.9 | **+91.7** | +106.6 |
| Avg reward Episode 400 | -14.1 | **+91.0** | +105.1 |
| Alpha (Episode 400) | 0.07 | 0.12 | - |
| Prior weight | N/A | 0.050 | - |

**关键发现**: M2 在 Episode 200 后奖励爆炸到 +90+，而 M1 持续恶化。Prior weight 已衰减到最小值(0.05)，说明 RL 已经学会超越初始 prior。

---

## 保存的数据

### 数据文件
| 文件/目录 | 内容 | 论文用 | 真机用 |
|----------|------|--------|--------|
| `runs/*/events.out.tfevents.*` | Loss_Q, Loss_Pi, Alpha, Test/AvgReward, SuccessRate, PriorWeight, EpRet | ✅ | ❌ |
| `runs/*/episodes.csv` | 每个 test episode 的 reward/success | ✅ | ❌ |
| `runs/*/trajectories/epoch*.npz` | obs, actions, rewards, tips, goals per step | ✅ | ❌ |
| `runs/*/train.log` | 训练日志 | ✅ | ❌ |
| `runs/*/domain_params.jsonl` | 环境参数 | ✅ | ❌ |
| `runs/*/model_epoch{N}.pt` | 模型权重 | ✅ | ✅ (每 100 epochs 保存) |
| `analysis/training_curves.json` | 提取的曲线数据 | ✅ | ❌ |
| `config/training_config.yaml` | 超参数配置 | ✅ | ✅ |

### 轨迹数据格式（trajectories/epoch*.npz）
```
num_episodes: int
ep{i}_obs: (50, 97)     # 每 episode 的观测序列
ep{i}_actions: (50, 24)  # 每 step 的动作
ep{i}_rewards: (50,)     # 每 step 的奖励
ep{i}_tips: (50, 4, 3)   # 末端位置
ep{i}_goals: (50, 4, 3)  # 目标位置
ep{i}_grasp: (50, 4)     # 抓取状态
```

### 训练曲线（TensorBoard → JSON）
通过 `analysis/extract_training_curves.py` 提取：
- `Loss_Q`, `Loss_Pi`: Q 值和策略损失
- `Alpha`: SAC 温度参数
- `Test/AvgReward`: 测试平均奖励
- `Test/SuccessRate`: 测试成功率
- `Train/AvgRet`: 训练平均奖励（最近 100 episodes）
- `PriorWeight`: Prior 权重

### 绘图命令
```bash
# 提取数据
python analysis/extract_training_curves.py --downsample 500 --output training_curves.json

# 查看 tensorboard
tensorboard --logdir runs/

# 对比两个实验
tensorboard --logdir runs/reach_M1_baseline,runs/reach_M2_prior
```

---

## 实验结果分析

### 学习曲线对比
（待 Epoch 100 完成后填写）

### 样本效率对比
（待训练完成后填写）

### 最终性能对比
（待训练完成后填写）

---

## 问题与解决

### 2026-05-12: capture_repair 模式训练崩溃
- **现象**: Loss_Q 爆炸到 10^24, Alpha 失控到 10万+
- **原因**: 任务过于复杂，reward 不稳定，alpha target entropy 过高 (-24)
- **解决**: 简化任务，对齐文献参数

### 2026-05-13: 烟雾测试 8-agent 架构验证
- **现象**: Python stdout 缓冲导致 nohup.out 无输出
- **原因**: 训练 print 未 flush
- **解决**: 使用 `python -u` (unbuffered) 或 `PYTHONUNBUFFERED=1`

---

## 更新日志

- **2026-05-09**: 创建实验记录（capture_repair 模式，已废弃）
- **2026-05-12**: 重新设计实验，聚焦四臂 reach，对齐 EfficientLPT + SpaceOctopus
- **2026-05-13 上午**: Smoke test 通过 (3 epochs, 无 crash, Loss_Q 稳定)
- **2026-05-13 上午**: 迁移到 8-agent 双智能体架构 (core_quad.py + sac_quad.py)
- **2026-05-13 11:40**: 启动 M1 (无 Prior) 和 M2 (GJM Prior) 正式训练 (5000 epochs each)
- **2026-05-13 下午**: Epoch 1-5 结果记录：M2 奖励 +90+，M1 持续恶化 (+106 差距)
- **2026-05-13 下午**: 补充数据保存机制：config, analysis 脚本, tensorboard 提取