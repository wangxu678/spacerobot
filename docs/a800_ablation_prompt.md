# A800 Reward 消融实验提示词

## 你的任务

在 A800 上并行运行 4 组不同 reward 设计的快速消融实验（每组 200 epoch），找出最优 reward 函数后再用该配置跑完整 5000 epoch 训练。

## 背景

这是一个四臂自由漂浮空间机器人的多智能体 SAC 训练项目。当前在 4090 上跑了 65 epoch 的 reward v3（test_ret ≈ -1000 到 -1250，success=0%），reward 卡住没有改善趋势。需要快速测试多个 reward 变体找到正确的奖励信号。

### 关键参数
- 环境：SpaceRobotQuadArm-v0，97D 观测，24D 动作（4臂×6关节）
- 臂长 0.856m，初始臂末端到 goal 平均距离 0.35m
- 每步仿真 0.02s，episode 200 步 = 4 秒
- success 判据：全部 4 臂 d < 0.05m 且 朝向误差 < 0.1 rad
- 网络：8 agent（每臂 pos+ori 各一个 actor），共享 critic
- 算法：SAC（off-policy），batch_size=256

### 当前 reward v3（卡在 -1000 不动）

在 `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` 的 `compute_reward()` 方法中：

```python
r_pos = -d - 0.5 * d²           # 线性+二次负距离
r_ori = 0.3 * (-e - 0.5 * e²)   # 缩放后的朝向
bonus = 2.0 * exp(-d/0.05) * exp(-e/0.1)  # 仅 d<0.05 且 e<0.1 时
r_smooth = -0.01 * ‖Δu‖²
r_energy = -0.005 * ‖u‖²
r_collision = -1.0(臂-臂) / -0.5(臂-基座)
r_base = -w_φ·θ² - w_ω·‖ω‖²  (warm-up: epoch 0-50 权重为0)
```

数值分析：
- d=0.35m（初始）→ 每步 -0.41（r_pos）- 0.79（r_ori）= -1.20
- d=0.05m → 每步 -0.05 - 0.03 + bonus ≈ +1.5
- 问题：梯度太弱，从 d=0.35 到 d=0.05 每步 reward 只差 ~0.36，agent 没动机精细调整

## 4 组消融实验

每组只跑 **200 epoch**（约 6 小时），同时启动 4 个进程：

### 实验 A：当前 v3（对照组）
不改代码，直接用当前 reward v3。

### 实验 B：加大梯度（更强的靠近信号）
把 r_pos 的线性项系数从 1.0 加大到 3.0，让远处亏损更大：
```python
r_pos = -3.0 * d - 0.5 * d²
r_ori = 0.9 * (-e - 0.5 * e²)  # 同比例放大
```
预估：d=0.35 → 每步 -1.05（r_pos），总梯度 ×3。

### 实验 C：阶梯式分段 reward（参考 SpaceOctopus 风格）
不用连续函数，改成距离分段 + 到达 bonus：
```python
# 分段递增的靠近奖励
if d < 0.05:
    r_pos = 5.0    # 精确到达
elif d < 0.1:
    r_pos = 1.0    # 很近
elif d < 0.2:
    r_pos = 0.0    # 一般
elif d < 0.5:
    r_pos = -1.0   # 还远
else:
    r_pos = -3.0   # 很远
# 朝向同理
if e < 0.1:
    r_ori = 2.0
elif e < 0.3:
    r_ori = 0.0
else:
    r_ori = -1.0
```
这样每一步都有明确的"离目标更近一步就有更好 reward"的信号。

### 实验 D：增大 bonus + 降低阈值门槛
保留 v3 结构但大幅增大 bonus 幅值，降低到达难度：
```python
k_bonus = 10.0          # 从 2.0 增到 10.0
pos_threshold = 0.10    # 从 0.05 放宽到 0.10m
ori_threshold = 0.2     # 从 0.1 放宽到 0.2 rad
r_pos = -d - 0.5 * d²  # 不变
r_ori = 0.3 * (-e - 0.5 * e²)  # 不变
```
更宽松的阈值 + 更大的 bonus → agent 更容易尝到甜头。

## 执行步骤

### 1. 拉取最新代码
```bash
cd /path/to/spacerobot
git pull origin main
```

### 2. 创建实验分支
为每组实验修改 `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` 的 `compute_reward()` 方法，用环境变量控制 reward 变体：
```python
import os
reward_variant = os.environ.get('REWARD_VARIANT', 'v3')
```
然后在 compute_reward() 里根据 reward_variant 切换不同公式。

### 3. 并行启动 4 个实验
```bash
# 每个实验用不同 REWARD_VARIANT 和 log_dir
REWARD_VARIANT=A nohup python -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
  --env SpaceRobotQuadArm-v0 --steps-per-epoch 1000 --max-ep-len 200 \
  --batch-size 256 --n-envs 16 --prior --epochs 200 \
  --log-dir runs/ablation_A > runs/ablation_A.log 2>&1 &

# B, C, D 同理，REWARD_VARIANT=B/C/D
```

### 4. 评估指标
每组实验关注：
1. **test_ret 曲线**：是否从 -1000 持续上升？
2. **success rate**：200 epoch 内是否出现非零？
3. **r_pos 均值**：是否在 epoch 100 时显著高于 epoch 1？
4. **base_drift**：基座漂移是否可控？

### 5. 选出最优配置
200 epoch 后，选 test_ret 最高 + success 率最高的配置，用该 reward 跑完整 5000 epoch：
```bash
REWARD_VARIANT=<winner> nohup python -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
  --env SpaceRobotQuadArm-v0 --steps-per-epoch 1000 --max-ep-len 200 \
  --batch-size 256 --n-envs 32 --no-prior --epochs 5000 \
  --log-dir runs/M1_final > runs/M1_final.log 2>&1 &

REWARD_VARIANT=<winner> nohup python -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
  --env SpaceRobotQuadArm-v0 --steps-per-epoch 1000 --max-ep-len 200 \
  --batch-size 256 --n-envs 32 --prior --epochs 5000 \
  --log-dir runs/M2_final > runs/M2_final.log 2>&1 &
```

## 注意事项

1. **不需要 GPU**——网络只有 860K 参数，CPU 更快。GPU 被其他任务占满没关系。
2. **n-envs 设为 16 或 32**——124 核 CPU 充足。
3. **reward 变体通过环境变量切换**——不要 git 分支，太慢。
4. **每个实验 200 epoch 约 6 小时**，4 组并行跑也是 6 小时出结果。
5. **结果回报格式**：每组的 epoch 50/100/150/200 的 test_ret 和 success rate。

## 4090 上的参考数据（reward v3, 65 epoch）

```
M1: test_ret ≈ -1100 ~ -1250，success=0%，无改善趋势
M2: test_ret ≈ -930 ~ -1010，success=0%，缓慢改善（prior 引导有效）
M2 比 M1 好约 10%，说明 GJM prior 本身有用，问题在 reward 梯度太弱
```
