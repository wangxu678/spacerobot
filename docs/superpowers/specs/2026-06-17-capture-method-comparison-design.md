# 多方法捕获过程对比 — 设计文档

日期：2026-06-17
状态：待用户评审

## 1. 目标与动机

当前头条结果（ω-noise 鲁棒性 crossover，基座 250kg）的展示**维度太单一**——只有"捕获成功率"一个标量指标，说服力不足。本工作围绕已有头条方法，补一组**多维度过程级对比分析**：运动轨迹、基座姿态、接触质量、关节/能耗等随时间变化的过程量，并把 off-policy SAC 作为失败对照纳入。

核心论点不变：**干净（完美 ω 信息）时各方法表现接近；加 ω 噪声后 prior/ff 崩溃、域随机 RL（rl_dr）依旧收敛。** 本工作用过程量把这个 crossover 讲透，而不只是给一个成功率数字。

非目标：不为凑数训练弱基线（TD3/BC 暂不纳入，除非后续明确要求）；不改动头条实验结论；不引入新的训练。

## 2. 架构方式：「记一次，画多张」

采用统一记录器 + 图库的分离架构（brainstorm 中的方案 A）：

```
analysis/capture_compare/
  methods.py            # 方法注册表：method_id -> 控制器工厂（含 SAC loader）
  log_episode.py        # 统一回放记录器：(method, condition, seed) -> data/*.parquet
  plot_timeseries.py    # 时间序列类图（距离/姿态/接触速度/漂移/关节/能耗）
  plot_3d.py            # EE 三维轨迹路径图
  plot_distributions.py # 分布类图（boxplot：接触速度/扰动峰值/用时）
  plot_sweeps.py        # 扫描类图（成功率/扰动 vs 噪声/自旋/基座质量）
  run_all.sh            # 一键编排
  data/                 # 逐时刻轨迹数据 + 聚合指标 CSV
  figures/              # 输出图
```

设计原则：所有方法走**同一条记录管线**，指标口径统一（与记忆中"边界口径要统一"纪律一致）；新增分析维度 = 加一个绘图脚本，**不用重跑仿真**。

记录器与绘图严格解耦：记录器只负责"跑一集并落盘每个时间步的物理量"，对"画什么图"无知；绘图脚本只消费落盘数据，不碰仿真。

## 3. 方法集（6 个）

| 代号 | 方法 | 来源 / 权重 | 角色 |
|---|---|---|---|
| `prior` | GJM 动量解（ω-free） | `utils/quad_arm_gjm_prior.py` | 解析基线 |
| `ff` | 解析前馈 lead·ω̂×r | `eval_omega_noise.py` 逻辑 | 强解析基线 |
| `ff_lpf` | ω 低通后前馈（alpha=0.8） | `eval_omega_noise.py` 逻辑 | 强解析基线（堵"滤波就行"质疑） |
| `rl_clean` | PPO 残差，无 DR | `runs/ppo_quad/ppo_final_epoch30.pt` | RL 对照 |
| `rl_dr` | PPO 残差，250kg+ω噪声frac0.4 域随机 | `runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt`（+`_s1`） | **主角** |
| `sac` | off-policy MARL-SAC 残差 | `runs/4agent_v200_seed42/model_epoch200.pt` | **失败对照（带验证闸）** |

checkpoint 路径均在 worktree `.claude/worktrees/stage1-fixed-base-reach/` 下。PPO 权重格式 `{actors, vnet, epoch}`，已被头条 eval 复用；SAC 格式 `{ac_state_dict, ...元数据}`。

## 4. 工况（双条件对照）

固定：基座 250kg、目标自旋 8°/s、lead=2.0、rl_scale=0.4。

- **C1 干净**：完美 ω 信息（noise frac = 0.0）→ 预期各方法过程曲线接近、几乎重叠。
- **C2 噪声**：ω-noise frac = 0.4（bias 噪声模型，逐步重采样）→ 预期 prior/ff 崩、rl_dr 依旧收敛。

成功口径沿用头条：strict clean window（d<5cm 且 vmis<5cm/s，双臂同一步）。

- **过程曲线**：固定一个代表性种子，保证 6 方法初始条件一致，逐时刻对比。
- **分布/扫描**：多种子多集（默认 ≥10 集/种子），出置信区间与 boxplot。

## 5. 数据 schema

每集落盘 tidy 长表（parquet 主、npz 备份），逐时间步一行：

```
key:    method, condition, seed, episode, t
基座:   base_x, base_y, base_z, base_qw, base_qx, base_qy, base_qz,
        base_att_deg, base_drift_mm, base_omega_norm
每臂×4: ee{i}_x/y/z, dist{i}, qpos{i}_1..6, qvel{i}_1..6, tau{i}_1..6   (i=0..3)
接触:   v_mismatch, contact_flag, capture_flag
```

聚合指标 CSV（每 method×condition×seed 一行）：
`capture_rate, time_to_capture, contact_speed_mean, base_att_peak, base_att_rms,
base_drift_peak, energy_total, jerk_rms`

字段来源：基座姿态/漂移取自 env `info['base_att_deg']` / `info['base_drift_m']`（headline eval 已暴露）；EE/距离/接触速度取自 `info['d']` / `info['vmis']`；关节 q/qdot 取自 `sim.data.qpos/qvel`；力矩取自施加的控制量。

## 6. 图表目录（三档）

**核心档（必做，讲透 crossover）**
1. 距离收敛曲线 vs t —— 6方法 × 2工况 面板
2. 基座姿态误差(°) vs t —— 同布局（反作用扰动）
3. 接触相对速度 vs t（捕获软硬）
4. EE 三维空间轨迹路径图
5. 成功率 vs ω-noise（复现已有 crossover，作锚点）

**扩展档**
6. 基座漂移(mm) / 基座 ω 范数 vs t
7. 关节角 / 关节速度 vs t（平滑性、是否撞限位）
8. 控制力矩 / 累计能耗 vs t
9. 接触速度分布 boxplot（软捕获质量）
10. 基座扰动峰值/RMS 分布 boxplot
11. 捕获用时分布

**拔高档（时间富余）**
12. 鲁棒性扫描：成功率/扰动 vs 自旋速率、vs 基座质量
13. jerk/平滑度柱状、成功 vs 失败轨迹相图

## 7. SAC 验证闸（风险控制）

SAC checkpoint 能正常加载，且重建网络所需元数据（`dynamics_feature_dim`、`critic_extra_dim`、`residual_act_scale`、`success_mode` 等）已存进 checkpoint，loader 成本可控。但其训练工况存疑（`domain_params.jsonl` 全空，episodes 显示在简单工况早早 success），250kg/8°/s 翻滚下未测。

闸门流程：
1. 写 SAC loader（按元数据重建 AC → load `ac_state_dict`）。
2. 在头条工况（250kg/8°/s）跑 1 集冒烟。
3. **若产生有意义运动** → 进主对比面板。
4. **若纯乱挥/不收敛** → 单独做一张"off-policy 连收敛都做不到"的失败图，**不混进主面板**，避免误导。

## 8. 实施顺序

1. 搭 `log_episode.py` 记录器 + `methods.py`（先接 `prior`/`ff`/`ff_lpf`/`rl_clean`/`rl_dr` 这 5 个已验证方法）。
2. 落盘 §5 schema，先跑双工况代表性种子。
3. 出核心 5 图。
4. 过 SAC 验证闸（§7），按结果决定 SAC 的呈现方式。
5. 多种子跑分布/扫描，出扩展档图。
6. 时间富余再做拔高档。

## 9. 验收标准

- 记录器对同一 (method, seed, condition) 可复现（同种子结果一致）。
- 6 方法（SAC 视闸门结果）在双工况下均有落盘数据与至少核心 5 图。
- 图表口径与头条一致（strict clean window；250kg；bias 噪声模型）。
- SAC 呈现方式诚实，不把失败基线伪装成强基线。
