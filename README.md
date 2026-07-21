# SpaceRobot Stage-1 双侧臂对接主线

本仓库当前收束为一条论文主线：**面向自由漂浮空间机器人双侧臂协同对接的 GJM 先验引导多智能体强化学习方法**。目标期刊为《宇航学报》。

> 原始 `SpaceRobotEnv` 是自由漂浮空间机器人 Gym/MuJoCo 环境。本项目在其基础上扩展了四臂平台、双侧臂对接任务、GJM 物理先验和 MARL-SAC 训练框架。

## 当前论文主线

- **任务对象**：四臂平台上的双侧臂对接阶段任务。
- **工作臂**：arm0 和 arm1 两条侧臂。
- **锁定臂**：arm2 和 arm3 顶部两臂保留在 MuJoCo XML 中，但在 Stage 1 训练中锁定。
- **核心问题**：自由漂浮基座-机械臂耦合条件下，GJM prior 能否提升 MARL 的学习效率、姿态对准稳定性和对接成功率。
- **论文方案**：见 `docs/stage1_mainline_plan.md`。

## 为什么 XML 仍保留四臂

训练模型仍使用 `SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml`。顶部两臂不从训练 XML 删除，因为删除会改变整星惯量和自由漂浮耦合背景。当前代码在动作、prior 和 reward 中锁定顶臂，只评价双侧臂对接表现。论文中应表述为“四臂平台上的双侧臂对接 Stage 1”。

## 环境配置

本项目使用定制虚拟环境，基于 Isaac Sim 自带的 Python 3.11 + MuJoCo 2.1。

| 组件 | 路径 |
|------|------|
| Python 虚拟环境 | `/workspace/backup/spacerobot-venv` |
| MuJoCo 2.1 程序库 | `/workspace/backup/mujoco210` |
| 一键激活脚本 | `/workspace/backup/activate_spacerobot.sh` |
| 项目源码 | `/workspace/backup/spacerobot` |

激活环境：

```bash
source /workspace/backup/activate_spacerobot.sh
```

安装项目：

```bash
cd /workspace/backup/spacerobot
pip install -e .
```

## 主训练入口

主入口：

```bash
RL_algorithms/Torch/MARL_SAC/sac_quad.py
```

核心文件：

- `SpaceRobotEnv/envs/SpaceRobotQuadArm.py`：Stage 1 双侧臂对接环境与 reward。
- `RL_algorithms/Torch/MARL_SAC/core_quad.py`：8-agent actor + shared critic 网络。
- `RL_algorithms/Torch/MARL_SAC/sac_quad.py`：MARL-SAC 训练入口。
- `utils/quad_arm_gjm_prior.py`：GJM 物理先验。
- `utils/training_logger.py`：实验日志记录。

## 推荐运行方式

先跑静态回归测试：

```bash
python -m pytest test_stage1_mainline_static.py -q
```

Smoke test：

```bash
bash run_stage1_smoke.sh
```

纯 MARL 基线：

```bash
bash run_stage1_baseline.sh
```

GJM prior + MARL：

```bash
bash run_stage1_prior.sh
```

## 实验原则

1. 在并行采样逻辑彻底统一前，默认使用 `--n-envs 1`。
2. 当前主线使用固定混合权重：`--rl-weight-growth 1.0`。
3. 不再把 `SpaceRobotCaptureRepair-v0` 作为当前论文主结果。
4. reward、d0/d1、e0/e1、success rate 必须同时报告，不能只看 return。
5. 单 seed 只用于调试，正式结论至少 3 seed。

## 历史资料

原始 `SpaceRobotEnv` 说明、四臂完整维修任务、旧实验脚本和外部 Agent 工具将逐步归档。当前 README 只服务 Stage 1 论文主线。
