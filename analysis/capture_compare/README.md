# capture_compare — 翻滚目标捕获方法对比 (Tumbling-Capture Method Comparison)

双臂自由漂浮空间机器人捕获翻滚非合作目标的多方法对比分析框架。
所有方法在**同一固定实验条件**下评估，输出时序图、分布箱线图、雷达/退化对比图、
3D 轨迹图，以及目标自旋速率扫描图。

## 固定实验条件 (Fixed experimental condition)

定义于 `env_setup.py`：

| 量 | 值 |
|---|---|
| 基座质量 base mass | **250 kg**（固定实验条件，非泛化变量） |
| 目标自旋 target spin | **8°/s**（`SPIN_DEG`，扫描时由 `plot_sweeps.py` 覆盖） |
| ω 噪声模型 | **bias**（每回合一次性偏置 `frac·‖ω‖·N(0,I)`，对 prior 与 RL 同等施加） |
| clean 条件 | `COND_CLEAN=('clean',0.0)`，frac=0（完美 ω） |
| noise 条件 | `COND_NOISE=('noise',0.4)`，frac=0.4（噪声 ω） |
| 回合长度 | `MAX_EP_LEN=150` |
| 成功判据 | **严格 clean-window**：两侧臂同时 `d<5cm` 且 `vmis<5cm/s`（`info['clean']`），首次满足记为 `cap_step` |

prior 与所有 RL 方法在 noise 条件下接收**同一份**带偏置的 ω，保证对比公平。

## 方法集合 (Methods) — 定义于 `methods.py`

| method | 类型 | 来源 / 权重 |
|---|---|---|
| `prior` | 解析 | 先验前馈（base-frozen / 动量先验），无 RL |
| `ff` | 解析 | prior + 前馈预瞄（`LEAD=2.0`） |
| `ff_lpf` | 解析 | ff + ω 低通滤波（封堵 "只要滤波就行" 的反驳） |
| `rl_clean` | RL | `runs/ppo_quad/ppo_final_epoch30.pt`（BC 热启动残差 PPO，clean 训练） |
| `rl_dr` | RL | `runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt`（域随机化 PPO，frac≈0.4） |
| `bc` | RL | `runs/tumbling_bc.pt`（行为克隆 gate，见 `gate_bc.py`） |
| `sac` | RL | 经 `train_sac_tumbling.py` 重训（gate 见 `gate_sac.py`） |

RL 方法为 4 臂 actor，残差作用在解析先验之上（`RL_SCALE=0.4`）。

## 数据结构 (Data schema)

### 每回合 npz（`data/timeseries/{method}__{cond}__seed{seed}.npz`，由 `log_episode.run_episode`）
逐时间步序列：`t, ee0_pos, ee1_pos, ee0_vel, ee1_vel, site0_pos, site1_pos,
dist[T,2], vmis[T,2], e_ori, base_pos, base_quat, base_omega, base_att_deg,
base_drift_m, action[T,24], reward, clean, qpos, qvel`；
标量：`cap_step`（首次 clean 步，-1=未捕获）、`method, cond, seed`。

### `data/aggregate.csv`（由 `run_data.py` → `metrics.episode_metrics`）
每行一回合，列：`method, cond, seed, captured(0/1), time_to_capture,
contact_speed, base_att_peak, base_att_rms, base_drift_peak(mm),
energy, jerk_rms, final_dist(cm)`。

### `data/sweep_spin.csv`（由 `plot_sweeps.py`）
同上各 metric 列，外加 `spin`（该回合的目标自旋 °/s）。

## 绘图脚本与输出图 (Plot scripts → figures, all .png/.pdf/.svg)

| 脚本 | 产出图（`figures/`） |
|---|---|
| `plot_timeseries.py` | `ts_dist`, `ts_base_att`, `ts_vmis`, `ts_base_drift`, `ts_base_omega`, `ts_energy_cum` |
| `plot_distributions.py` | `box_contact_speed`, `box_base_att_peak`, `box_base_att_rms`, `box_base_drift_peak`, `box_time_to_capture`, `box_energy`, `box_final_dist` |
| `plot_comparison.py` | `radar_noise`, `degradation_bar` |
| `plot_failure.py` | `failure_offpolicy`（SAC 公平对照失败凸显：dist vs timestep，clean/noise） |
| `plot_3d.py` | `traj3d_clean`, `traj3d_noise` |
| `plot_sweeps.py` | `sweep_spin_capture`, `sweep_spin_baseatt` |

## 主结果 (Headline result) — 捕获率 clean vs noise（10 seeds，250kg/8°/s）

| method | clean | noise |
|---|---|---|
| prior | 0/10 | 0/10 |
| ff | 10/10 | 3/10 |
| ff_lpf | 10/10 | 3/10 |
| rl_clean | 10/10 | 10/10 |
| rl_dr | 10/10 | 10/10 |
| bc | 10/10 | 9/10 |
| sac | 0/10 | 0/10 |

核心论点 = **ω 噪声鲁棒性交叉**：解析先验在完美 ω 下很强，但 ω 带噪后显著退化；
域随机化 RL 保持鲁棒 → 噪声条件下 RL > prior。

- **SAC（gate=FLAILS）**：在与 PPO 方法**完全相同的任务/形式化**下重训的公平对照（fair-shot），
  off-policy SAC 始终无法收敛（`cap_step=-1`，最终 tip→point 距离 ~33cm，从未进入 5cm 窗口），
  clean/noise 均 **0/10**。诚实纳入对比，并配专门的失败凸显图（`failure_offpolicy`）。
- **BC（gate=MEANINGFUL）**：作为常规方法纳入；clean **10/10** 捕获，noise 下仅退化 1 回合（**9/10**）。
  BC 模仿前馈策略，却比 `ff`/`ff_lpf`（noise 3/10）显著更耐 ω 噪声——它对噪声 ω 的鲁棒性接近 RL。

## Gate 结论 (Gate outcomes)

- **BC gate = MEANINGFUL**：行为克隆策略在 8°/s 下能实际捕获（非平凡）；纳入对比为常规方法（clean 10/10，noise 9/10）。
- **SAC gate = FLAILS**：经 `train_sac_tumbling.py` 在**同一翻滚任务**上重训（公平对照），off-policy SAC
  始终不收敛（`cap_step=-1`，final dist ~33cm），clean/noise 均 0/10。诚实纳入，并配 `plot_failure.py` 失败凸显图。

## 扩展分析维度 (Adding a new analysis dimension)

无需新脚本：向对应脚本的 `SPECS` 列表追加一个元组即可。
- 新时序曲线 → `plot_timeseries.py` 的 `SPECS`：`(name, lambda d: <1D series>, ylabel, ylim_bottom0)`。
- 新分布箱线 → `plot_distributions.py` 的 `SPECS`：`(metric_col, title, succ_only)`（该 metric 须已在 `metrics.episode_metrics` 中产出）。

新增方法：在 `methods.py` 注册即可被所有脚本自动纳入（按 `plot_timeseries.METHOD_ORDER` 排序，`COLORS` 配色）。

## 运行 (Run everything)

```bash
bash analysis/capture_compare/run_all.sh
```

依次执行：`run_data.py`（10 seeds 聚合）→ 时序图 → 3D → 分布箱线 → 雷达/退化 → 自旋扫描，
输出到 `analysis/capture_compare/figures/`。

单独跑扫描：
```bash
LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin \
  /workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python \
  analysis/capture_compare/plot_sweeps.py --spins 6 8 10 11.5 --seeds 7000 7001 7002
```

> 注：本仓库中裸 `python` 不可用，须用上面带 `LD_LIBRARY_PATH` 前缀的 conda 解释器。
