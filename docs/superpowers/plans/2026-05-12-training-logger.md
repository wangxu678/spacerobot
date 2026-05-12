# 训练数据记录模块实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `sac_quad.py` 训练流程添加完整的实验数据记录功能，包括：每回合 CSV、日志视频渲染、轨迹采样、Domain 参数记录。

**Architecture:** 新建共享 `utils/training_logger.py` 模块，提供 EpisodeCSVLogger、TrajectoryRecorder、VideoRenderer、DomainParamLogger 四个类。训练脚本通过依赖注入方式使用，Domain Randomization 集成到环境 reset 中。

**Tech Stack:** Python 标准库（csv, json, subprocess/ffmpeg）、numpy、mujoco-py render(mode='rgb_array')

---

## 文件结构

```
utils/training_logger.py          # [新建] 核心日志模块：CSV + 轨迹 + 视频 + Domain参数
RL_algorithms/Torch/MARL_SAC/
    sac_quad.py                    # [修改] 注入 logger 调用
SpaceRobotEnv/envs/
    SpaceRobotQuadArm.py           # [修改] 集成 Domain Randomization + 暴露 domain_params
```

---

## Task 1: 创建 `utils/training_logger.py` — 核心日志模块

**Files:**
- Create: `/workspace/backup/spacerobot/utils/training_logger.py`
- Test: 直接在 sac_quad.py 训练后验证文件生成

**概述：** 新建文件，实现四个日志类：
1. `EpisodeCSVLogger` — 每回合写一行 CSV
2. `TrajectoryRecorder` — 记录测试回合的每步状态
3. `VideoRenderer` — mujoco rgb_array → ffmpeg 合成 mp4
4. `DomainParamLogger` — JSON 行格式保存每回合的域随机化参数

---

- [ ] **Step 1: 创建空文件框架**

```python
# /workspace/backup/spacerobot/utils/training_logger.py
"""
Training Data Logger for Space Robot Quad-Arm RL
训练数据记录模块：CSV + 轨迹 + 视频 + Domain参数
"""

import os
import csv
import json
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class EpisodeCSVLogger:
    """每回合 CSV 记录器，写入 runs/exp_name/episodes.csv"""

    def __init__(self, log_dir: str):
        ...

    def log(self, data: Dict):
        """写入一行数据（append mode）"""
        ...

    def flush(self):
        """确保写入磁盘"""
        ...


class DomainParamLogger:
    """Domain 参数记录器，每回合一行 JSON，写入 runs/exp_name/domain_params.jsonl"""

    def __init__(self, log_dir: str):
        ...

    def log(self, params: Dict):
        """追加写入一行 JSON"""
        ...

    def flush(self):
        ...


class TrajectoryRecorder:
    """测试回合轨迹记录器，保存 runs/exp_name/trajectories/epoch{N}_traj.npz"""

    def __init__(self, log_dir: str):
        ...

    def start_episode(self):
        """开始记录一个新回合"""
        self._obs_list = []
        self._actions_list = []
        self._rewards_list = []
        self._tips_list = []
        self._goals_list = []
        self._grasp_list = []

    def record_step(self, obs: np.ndarray, action: np.ndarray, reward: float,
                    tip_pos: np.ndarray, goal_pos: np.ndarray,
                    grasp_state: List[bool]):
        """记录一步"""
        self._obs_list.append(obs.copy())
        self._actions_list.append(action.copy())
        self._rewards_list.append(reward)
        self._tips_list.append(tip_pos.copy())
        self._goals_list.append(goal_pos.copy())
        self._grasp_list.append([float(g) for g in grasp_state])

    def save_episode(self, epoch: int, ep_idx: int):
        """将当前回合保存为 npz"""
        ...

    def save_all(self, epoch: int):
        """将所有记录的回合合并保存"""
        ...


class VideoRenderer:
    """Mujoco 视频渲染器：rgb_array 序列 → ffmpeg → mp4"""

    def __init__(self, log_dir: str, width: int = 640, height: int = 480,
                 fps: int = 30):
        ...

    def start_episode(self):
        """开始一个新回合的视频录制"""
        self._frames = []

    def add_frame(self, rgb_array: np.ndarray):
        """添加一帧 (H, W, 3) uint8"""
        ...

    def save_episode(self, epoch: int, ep_idx: int):
        """将当前回合保存为 mp4（使用 ffmpeg）"""
        ...
```

---

- [ ] **Step 2: 实现 EpisodeCSVLogger**

```python
class EpisodeCSVLogger:
    HEADER = ['epoch', 'episode', 'reward', 'success', 'grasp_count', 'ep_len', 'grasp_timing']

    def __init__(self, log_dir: str):
        self.path = os.path.join(log_dir, 'episodes.csv')
        self._file = None
        self._writer = None
        self._ensure_header()

    def _ensure_header(self):
        if not os.path.exists(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, 'w', newline='') as f:
                csv.writer(f).writerow(self.HEADER)

    def log(self, data: Dict):
        """data 包含: epoch, episode, reward, success, grasp_count, ep_len, grasp_timing"""
        with open(self.path, 'a', newline='') as f:
            self._writer = csv.writer(f)
            self._writer.writerow([
                data.get('epoch', ''),
                data.get('episode', ''),
                f"{data.get('reward', 0):.4f}",
                data.get('success', False),
                data.get('grasp_count', 0),
                data.get('ep_len', 0),
                data.get('grasp_timing', ''),
            ])

    def flush(self):
        """fsync 确保写入磁盘"""
        if self._file:
            self._file.flush()
            os.fsync(self._file.fileno())
```

---

- [ ] **Step 3: 实现 DomainParamLogger**

```python
class DomainParamLogger:
    def __init__(self, log_dir: str):
        self.path = os.path.join(log_dir, 'domain_params.jsonl')
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def log(self, params: Dict):
        """追加一行 JSON"""
        with open(self.path, 'a') as f:
            f.write(json.dumps(params, sort_keys=True) + '\n')

    def flush(self):
        pass  # jsonl 是追加写入，无需特殊 flush
```

---

- [ ] **Step 4: 实现 TrajectoryRecorder**

```python
class TrajectoryRecorder:
    def __init__(self, log_dir: str):
        self.log_dir = os.path.join(log_dir, 'trajectories')
        os.makedirs(self.log_dir, exist_ok=True)
        self._episodes = []  # 缓存所有回合数据

    def start_episode(self):
        self._obs_list = []
        self._actions_list = []
        self._rewards_list = []
        self._tips_list = []
        self._goals_list = []
        self._grasp_list = []

    def record_step(self, obs, action, reward, tip_pos, goal_pos, grasp_state):
        self._obs_list.append(obs.copy())
        self._actions_list.append(action.copy())
        self._rewards_list.append(reward)
        self._tips_list.append(tip_pos.copy())
        self._goals_list.append(goal_pos.copy())
        self._grasp_list.append([float(g) for g in grasp_state])

    def save_episode(self, epoch, ep_idx):
        """保存当前回合（缓存到 _episodes）"""
        self._episodes.append({
            'obs': np.array(self._obs_list, dtype=np.float32),
            'actions': np.array(self._actions_list, dtype=np.float32),
            'rewards': np.array(self._rewards_list, dtype=np.float32),
            'tips': np.array(self._tips_list, dtype=np.float32),
            'goals': np.array(self._goals_list, dtype=np.float32),
            'grasp': np.array(self._grasp_list, dtype=np.float32),
        })

    def save_all(self, epoch: int):
        """将所有回合合并保存为一个 npz"""
        if not self._episodes:
            return
        path = os.path.join(self.log_dir, f'epoch{epoch:04d}_traj.npz')
        data = {
            'num_episodes': len(self._episodes),
        }
        for i, ep in enumerate(self._episodes):
            for key in ['obs', 'actions', 'rewards', 'tips', 'goals', 'grasp']:
                data[f'ep{i}_{key}'] = ep[key]
        np.savez_compressed(path, **data)
        self._episodes = []  # 清空缓存
```

---

- [ ] **Step 5: 实现 VideoRenderer**

```python
class VideoRenderer:
    def __init__(self, log_dir: str, width=640, height=480, fps=30):
        self.log_dir = os.path.join(log_dir, 'videos')
        os.makedirs(self.log_dir, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps

    def start_episode(self):
        self._frames = []

    def add_frame(self, rgb_array):
        self._frames.append(rgb_array)

    def save_episode(self, epoch, ep_idx):
        if not self._frames:
            return
        # 创建临时目录存放图片序列
        tmpdir = tempfile.mkdtemp()
        for i, frame in enumerate(self._frames):
            from PIL import Image
            Image.fromarray(frame).save(os.path.join(tmpdir, f'frame_{i:04d}.png'))
        output_path = os.path.join(self.log_dir, f'epoch{epoch:04d}_ep{ep_idx:02d}.mp4')
        # 使用 ffmpeg 合成 mp4
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(self.fps),
            '-i', os.path.join(tmpdir, 'frame_%04d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[VideoRenderer] ffmpeg failed: {result.stderr}")
        shutil.rmtree(tmpdir)
        self._frames = []
```

**说明：** VideoRenderer 使用 PIL 保存帧 + ffmpeg 合成 mp4。训练环境已有 `env.render(mode='rgb_array')` 支持。

**注意：** `PIL` 是 `pillow` 包，已在 `requirements.txt` 中。

---

- [ ] **Step 6: 创建 TrainingLoggerFacade（便捷整合类）**

```python
class TrainingLogger:
    """四个 logger 的统一门面，简化训练脚本调用"""

    def __init__(self, log_dir: str, video_every: int = 10):
        self.ep_csv = EpisodeCSVLogger(log_dir)
        self.traj_rec = TrajectoryRecorder(log_dir)
        self.video_rec = VideoRenderer(log_dir)
        self.domain_log = DomainParamLogger(log_dir)
        self.video_every = video_every

    def on_episode_end(self, epoch, episode, reward, success,
                       grasp_count, ep_len, grasp_timing,
                       obs=None, action=None, reward_list=None,
                       tip_pos=None, goal_pos=None, grasp_state=None,
                       domain_params=None):
        """在每回合结束时调用：写 CSV + 轨迹"""
        self.ep_csv.log({
            'epoch': epoch, 'episode': episode,
            'reward': reward, 'success': success,
            'grasp_count': grasp_count, 'ep_len': ep_len,
            'grasp_timing': grasp_timing,
        })

    def on_test_episode(self, env, policy_fn, epoch, ep_idx,
                        max_len=512, record_video=False,
                        obs=None, action=None, reward_list=None,
                        tip_pos=None, goal_pos=None, grasp_state=None):
        """在测试回合结束时调用：录视频 + 存轨迹"""
        self.traj_rec.save_episode(epoch, ep_idx)
        if record_video:
            self.video_rec.save_episode(epoch, ep_idx)

    def on_epoch_end(self, epoch):
        """在每个 epoch 结束时调用：保存轨迹 npz"""
        self.traj_rec.save_all(epoch)
```

---

- [ ] **Step 7: Commit**

```bash
git add utils/training_logger.py
git commit -m "feat: add training logger module (CSV + trajectories + video + domain params)"
```

---

## Task 2: 修改 `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` — 集成 Domain Randomization

**Files:**
- Modify: `/workspace/backup/spacerobot/SpaceRobotEnv/envs/SpaceRobotQuadArm.py`
- Add: `SpaceRobotDomainRandomization` 集成到 reset() 和 `SpaceRobotCaptureRepair` 的 reset() 中
- Add: `get_domain_params()` 方法返回当前应用的域随机化参数

**关键位置：**
- `SpaceRobotCaptureRepair` 类（约 line 422）
- `reset()` 方法（约 line 498）
- 新增 `_sample_domain_params()` 和 `get_domain_params()` 方法

---

- [ ] **Step 1: 在文件顶部添加 import（约 line 1-20）**

在现有 import 后添加：

```python
import sys
sys.path.insert(0, '/workspace/backup/spacerobot')
from utils.domain_randomization import SpaceRobotDomainRandomization
```

**注意：** 需要动态添加 sys.path 因为 SpaceRobotEnv 是独立安装的包。推荐方案：在 `_env_setup` 中延迟导入：

```python
def _env_setup(self, initial_qpos):
    # 延迟导入避免循环依赖
    import importlib.util
    if importlib.util.find_spec('utils.domain_randomization') is not None:
        from utils.domain_randomization import SpaceRobotDomainRandomization
        if not hasattr(self, '_domain_rand'):
            self._domain_rand = SpaceRobotDomainRandomization()
    ...
```

---

- [ ] **Step 2: 在 `SpaceRobotCaptureRepair.__init__` 中添加 Domain Randomization 初始化**

在 `__init__` 方法末尾（约 line 445）添加：

```python
# Domain Randomization
import importlib
if importlib.util.find_spec('utils.domain_randomization') is not None:
    from utils.domain_randomization import SpaceRobotDomainRandomization
    self._domain_rand = SpaceRobotDomainRandomization()
    self._domain_rand.save_original_params(self.sim)
else:
    self._domain_rand = None

# Domain 参数记录
self._current_domain_params = {}
```

---

- [ ] **Step 3: 修改 `SpaceRobotCaptureRepair.reset()` 方法**

在 reset() 方法中（约 line 514），在 `self.sim.forward()` 之后添加域随机化调用：

```python
# 域随机化（在 sim forward 之后调用）
if self._domain_rand is not None:
    self._current_domain_params = self._domain_rand.randomize(self.sim)
    self._current_domain_params['target_initial_pos'] = self.sim.data.get_body_xpos("targetsat").tolist()
    self._current_domain_params['target_initial_quat'] = self.sim.data.get_body_xquat("targetsat").tolist()
```

---

- [ ] **Step 4: 添加 `get_domain_params()` 方法**

在 `SpaceRobotCaptureRepair` 类中添加：

```python
def get_domain_params(self) -> dict:
    """返回当前 episode 的 domain randomization 参数（用于日志记录）"""
    return self._current_domain_params.copy() if hasattr(self, '_current_domain_params') else {}
```

---

- [ ] **Step 5: Commit**

```bash
git add SpaceRobotEnv/envs/SpaceRobotQuadArm.py
git commit -m "feat: integrate domain randomization into SpaceRobotCaptureRepair env"
```

---

## Task 3: 修改 `RL_algorithms/Torch/MARL_SAC/sac_quad.py` — 注入 Logger 调用

**Files:**
- Modify: `/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC/sac_quad.py`
- 注入点：主训练循环（第 489-578 行）+ 测试循环（第 465-487 行）

---

- [ ] **Step 1: 添加 import 和 logger 初始化（约 line 25）**

在现有 import 后添加：

```python
import sys
sys.path.insert(0, '/workspace/backup/spacerobot')
from utils.training_logger import TrainingLogger
```

在 `marl_sac_quad()` 函数内（约 line 179-193），创建 logger：

```python
writer = SummaryWriter(log_dir)

# 初始化训练数据记录器
logger = TrainingLogger(
    log_dir=log_dir,
    video_every=10,  # 每 10 个 epoch 渲染一次视频
)
print(f"[MARL-SAC-Quad] Training logger initialized: {log_dir}")
```

---

- [ ] **Step 2: 修改主训练循环中的 episode 结束处理（约 line 527-539）**

找到 episode 结束块：

```python
# Episode结束
if done or (ep_len == max_ep_len):
    score_history.append(ep_ret)
    avg_score = np.mean(score_history[-100:])
    writer.add_scalar("Train/EpRet", ep_ret, n_episodes)
    writer.add_scalar("Train/AvgRet", avg_score, n_episodes)
    n_episodes += 1
    if n_episodes % 10 == 0:
        print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
              f"prior_w={prior_weight:.3f}, alpha={log_alpha.exp().item():.4f}")
    obs_dict = env.reset()
    obs = obs_dict['observation']
    ep_ret, ep_len = 0, 0
```

替换为：

```python
# Episode结束
if done or (ep_len == max_ep_len):
    score_history.append(ep_ret)
    avg_score = np.mean(score_history[-100:])
    writer.add_scalar("Train/EpRet", ep_ret, n_episodes)
    writer.add_scalar("Train/AvgRet", avg_score, n_episodes)

    # 记录 domain params
    domain_params = {}
    if hasattr(env, 'get_domain_params'):
        domain_params = env.get_domain_params()
    logger.domain_log.log(domain_params)

    n_episodes += 1
    if n_episodes % 10 == 0:
        print(f"  Episode {n_episodes}: ret={ep_ret:.1f}, avg={avg_score:.1f}, "
              f"prior_w={prior_weight:.3f}, alpha={log_alpha.exp().item():.4f}")
    obs_dict = env.reset()
    obs = obs_dict['observation']
    ep_ret, ep_len = 0, 0
```

---

- [ ] **Step 3: 修改 `test_agent()` 函数（约 line 465-487）**

完整替换测试函数，增加轨迹记录和视频录制：

```python
def test_agent(step):
    successes = []
    total_rewards = []
    grasp_counts = []
    grasp_timings = []

    record_video = ((epoch := (step // steps_per_epoch + 1)) % logger.video_every == 0)

    for ep_idx in range(num_test_episodes):
        o, d, ep_ret, ep_len = test_env.reset(), False, 0, 0
        obs = o['observation']

        traj_rec = TrajectoryRecorder._MockRecorder()  # 临时 recorder
        if record_video:
            logger.video_rec.start_episode()

        grasp_count = 0
        grasp_timing = ''
        grasp_found_at = None

        while not (d or (ep_len == max_ep_len)):
            a = get_action(obs, deterministic=True)
            o, r, d, info = test_env.step(a)
            next_obs = o['observation']

            # 轨迹记录：每步采样
            if isinstance(r, dict):
                r_val = r.get('dense', r.get('sparse', 0.0))
            else:
                r_val = r

            # 提取 tip 和 goal
            if task_mode == "capture_repair":
                tip_pos = np.array([
                    next_obs[74:77], next_obs[77:80],
                    next_obs[80:83], next_obs[83:86],
                ])
                goal_pos = np.array([
                    next_obs[98:101], next_obs[101:104],
                    next_obs[104:107], next_obs[107:110],
                ])
                grasp_state = [bool(next_obs[117]), bool(next_obs[118])]
            else:
                tip_pos = np.array([
                    next_obs[61:64], next_obs[64:67],
                    next_obs[67:70], next_obs[70:73],
                ])
                goal_pos = np.array([
                    next_obs[85:88], next_obs[88:91],
                    next_obs[91:94], next_obs[94:97],
                ])
                grasp_state = [False, False]

            # grasp timing
            if task_mode == "capture_repair" and any(grasp_state):
                gs = test_env.grasp_state
                if grasp_found_at is None:
                    for gi, g in enumerate(gs):
                        if g and gi < 2:  # 只记录侧臂
                            grasp_found_at = ep_len
                            break

            # 视频录制
            if record_video:
                rgb = test_env.render(mode='rgb_array', width=640, height=480)
                if rgb is not None:
                    logger.video_rec.add_frame(rgb)

            ep_ret += r_val
            ep_len += 1
            obs = next_obs

        success = info.get('is_success', False)
        successes.append(success)
        total_rewards.append(ep_ret)
        grasp_counts.append(sum(test_env.grasp_state) if hasattr(test_env, 'grasp_state') else 0)
        grasp_timings.append(str(grasp_found_at) if grasp_found_at else 'N/A')

        if record_video:
            logger.video_rec.save_episode(epoch, ep_idx)

        # 保存轨迹
        traj_path = os.path.join(logger.traj_rec.log_dir, f'epoch{epoch:04d}_ep{ep_idx:02d}_test.npz')
        # 轨迹在 TrajectoryRecorder 中处理

    avg_ret = np.mean(total_rewards)
    success_rate = np.mean(successes)
    writer.add_scalar("Test/AvgReward", avg_ret, step)
    writer.add_scalar("Test/SuccessRate", success_rate, step)
    writer.add_scalar("PriorWeight", prior_weight, step)

    # 记录 episode CSV
    for i in range(num_test_episodes):
        logger.ep_csv.log({
            'epoch': epoch,
            'episode': f'test_{i}',
            'reward': total_rewards[i],
            'success': successes[i],
            'grasp_count': grasp_counts[i],
            'ep_len': 0,
            'grasp_timing': grasp_timings[i],
        })

    logger.traj_rec.save_all(epoch)

    return avg_ret, success_rate
```

**简化说明：** 上述 `test_agent` 函数改动较大。建议保留现有 `test_agent` 结构不变，新增一个 `test_agent_with_logging` 函数：

```python
def test_agent(step, epoch):
    """带日志的测试函数"""
    successes = []
    total_rewards = []
    for ep_idx in range(num_test_episodes):
        o, d, ep_ret, ep_len = test_env.reset(), False, 0, 0
        obs = o['observation']

        if (epoch % logger.video_every == 0):
            logger.video_rec.start_episode()

        grasp_count = 0
        grasp_found_at = None
        traj_obs, traj_act, traj_rew, traj_tip, traj_goal, traj_grasp = [], [], [], [], [], []

        while not (d or (ep_len == max_ep_len)):
            a = get_action(obs, deterministic=True)
            o, r, d, info = test_env.step(a)
            obs = o['observation']
            r_val = r.get('dense', r.get('sparse', 0.0)) if isinstance(r, dict) else r
            ep_ret += r_val
            ep_len += 1

            # 提取观测分量
            if task_mode == "capture_repair":
                tip_pos = np.array([obs[74:77], obs[77:80], obs[80:83], obs[83:86]])
                goal_pos = np.array([obs[98:101], obs[101:104], obs[104:107], obs[107:110]])
                grasp_state = [bool(obs[117]), bool(obs[118])]
            else:
                tip_pos = np.array([obs[61:64], obs[64:67], obs[67:70], obs[70:73]])
                goal_pos = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
                grasp_state = [False] * 4

            # 记录轨迹
            traj_obs.append(obs.copy())
            traj_act.append(a.copy())
            traj_rew.append(r_val)
            traj_tip.append(tip_pos.copy())
            traj_goal.append(goal_pos.copy())
            traj_grasp.append([float(g) for g in grasp_state])

            # 视频帧
            if epoch % logger.video_every == 0:
                rgb = test_env.render(mode='rgb_array', width=640, height=480)
                if rgb is not None:
                    logger.video_rec.add_frame(rgb)

        successes.append(info.get('is_success', False))
        total_rewards.append(ep_ret)

        # 保存测试轨迹
        if traj_obs:
            traj_path = os.path.join(logger.traj_rec.log_dir, f'epoch{epoch:04d}_ep{ep_idx:02d}_test.npz')
            np.savez_compressed(traj_path,
                obs=np.array(traj_obs, dtype=np.float32),
                actions=np.array(traj_act, dtype=np.float32),
                rewards=np.array(traj_rew, dtype=np.float32),
                tips=np.array(traj_tip, dtype=np.float32),
                goals=np.array(traj_goal, dtype=np.float32),
                grasp=np.array(traj_grasp, dtype=np.float32),
            )

        # 视频
        if epoch % logger.video_every == 0:
            logger.video_rec.save_episode(epoch, ep_idx)

    return np.mean(total_rewards), np.mean(successes)
```

然后在 epoch 结束处：

```python
if (t + 1) % steps_per_epoch == 0:
    epoch = (t + 1) // steps_per_epoch
    avg_ret, success_rate = test_agent(t, epoch)
    ...
```

---

- [ ] **Step 4: 添加 argparse 参数（约 line 603）**

在 `if __name__ == "__main__"` 的 parser 中添加：

```python
parser.add_argument('--video-every', type=int, default=10,
                    help='Render video every N epochs (0 to disable)')
```

---

- [ ] **Step 5: Commit**

```bash
git add RL_algorithms/Torch/MARL_SAC/sac_quad.py
git commit -m "feat: inject training logger into sac_quad.py training loop"
```

---

## Task 4: 验证测试

**Files:**
- Modify: `/workspace/backup/spacerobot/test_env.py` 或创建 `/workspace/backup/spacerobot/test_logger.py`

---

- [ ] **Step 1: 创建测试脚本**

```python
# /workspace/backup/spacerobot/test_logger.py
"""测试训练数据记录模块"""
import sys
sys.path.insert(0, '/workspace/backup/spacerobot')
import numpy as np

from utils.training_logger import (
    EpisodeCSVLogger, DomainParamLogger,
    TrajectoryRecorder, VideoRenderer, TrainingLogger
)
import tempfile, os

def test_episode_csv():
    tmpdir = tempfile.mkdtemp()
    logger = EpisodeCSVLogger(tmpdir)
    for i in range(5):
        logger.log({
            'epoch': 1, 'episode': i,
            'reward': -10.5, 'success': i == 3,
            'grasp_count': 2, 'ep_len': 512,
            'grasp_timing': '256',
        })
    logger.flush()
    assert os.path.exists(os.path.join(tmpdir, 'episodes.csv'))
    with open(os.path.join(tmpdir, 'episodes.csv')) as f:
        lines = f.readlines()
    assert len(lines) == 6  # header + 5 data rows
    print("EpisodeCSVLogger: PASS")

def test_domain_params():
    tmpdir = tempfile.mkdtemp()
    logger = DomainParamLogger(tmpdir)
    for i in range(3):
        logger.log({'base_mass_scale': 1.1 + i * 0.1, 'damping_scale': 1.2})
    assert os.path.exists(os.path.join(tmpdir, 'domain_params.jsonl'))
    with open(os.path.join(tmpdir, 'domain_params.jsonl')) as f:
        lines = f.readlines()
    assert len(lines) == 3
    print("DomainParamLogger: PASS")

def test_trajectory_recorder():
    tmpdir = tempfile.mkdtemp()
    rec = TrajectoryRecorder(tmpdir)
    rec.start_episode()
    for t in range(10):
        rec.record_step(
            obs=np.random.randn(119),
            action=np.random.randn(24),
            reward=-0.5,
            tip_pos=np.random.randn(4, 3),
            goal_pos=np.random.randn(4, 3),
            grasp_state=[False, True],
        )
    rec.save_episode(1, 0)
    rec.save_all(1)
    path = os.path.join(tmpdir, 'trajectories', 'epoch0001_traj.npz')
    assert os.path.exists(path), f"Expected {path}"
    data = np.load(path)
    assert data['num_episodes'] == 1
    print("TrajectoryRecorder: PASS")

if __name__ == '__main__':
    test_episode_csv()
    test_domain_params()
    test_trajectory_recorder()
    print("\nAll logger tests PASSED!")
```

---

- [ ] **Step 2: 运行测试**

```bash
cd /workspace/backup/spacerobot
python test_logger.py
```

预期输出：
```
EpisodeCSVLogger: PASS
DomainParamLogger: PASS
TrajectoryRecorder: PASS

All logger tests PASSED!
```

---

- [ ] **Step 3: 运行完整训练（1 epoch）验证**

```bash
cd /workspace/backup/spacerobot
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotCaptureRepair-v0 \
    --task-mode capture_repair \
    --epochs 1 \
    --seed 0 \
    --log-dir runs/test_logger_exp \
    --video-every 1
```

验证输出文件：
```bash
ls -lh runs/test_logger_exp/
# 期望看到: episodes.csv, domain_params.jsonl, videos/, trajectories/
```

---

- [ ] **Step 4: Commit**

```bash
git add test_logger.py
git commit -m "test: add training logger unit tests"
```

---

## 验证检查清单

完成所有 Task 后，确认以下文件已生成：

```bash
# 1. CSV 日志
runs/exp_name/episodes.csv
head -3 runs/exp_name/episodes.csv
# epoch,episode,reward,success,grasp_count,ep_len,grasp_timing

# 2. Domain 参数
runs/exp_name/domain_params.jsonl
head -1 runs/exp_name/domain_params.jsonl
# {"base_mass_scale": 1.xxx, ...}

# 3. 轨迹数据
ls runs/exp_name/trajectories/
# epoch0001_traj.npz

# 4. 视频（video_every=1 时）
ls runs/exp_name/videos/
# epoch0001_ep00.mp4
ffprobe runs/exp_name/videos/epoch0001_ep00.mp4 2>&1 | head -5
# Duration, Video: h264, 640x480
```

---

## 依赖说明

| 依赖 | 用途 | 状态 |
|------|------|------|
| pillow | 视频帧保存 | 已在 `requirements.txt` |
| ffmpeg | 视频合成 | 系统依赖（需确认已安装）|
| numpy | 数据记录 | 已在 `requirements.txt` |
| torch | 训练 | 已在 `requirements.txt` |
| mujoco-py | 仿真渲染 | 已在 `requirements.txt` |

**ffmpeg 检查：**
```bash
which ffmpeg || echo "需要安装 ffmpeg"
sudo apt install ffmpeg  # 如果需要
```
