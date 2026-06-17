# 多方法捕获过程对比 — 设计文档

日期：2026-06-17
状态：待用户评审

## 1. 目标与动机

当前头条结果（ω-noise 鲁棒性 crossover，基座 250kg）的展示**维度太单一**——只有"捕获成功率"一个标量指标，说服力不足。本工作围绕已有头条方法，补一组**多维度过程级对比分析**：运动轨迹、基座姿态、接触质量、关节/能耗等随时间变化的过程量，并把 off-policy SAC 作为失败对照纳入。

核心论点不变：**干净（完美 ω 信息）时各方法表现接近；加 ω 噪声后 prior/ff 崩溃、域随机 RL（rl_dr）依旧收敛。** 本工作用过程量把这个 crossover 讲透，而不只是给一个成功率数字。

非目标：不改动头条实验结论；不引入新的训练（BC/SAC 复用现成权重）。TD3 因无可用权重、需从零训练、且大概率重复 SAC 的 off-policy 结论，列为可选拔高项，暂不纳入。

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

## 3. 方法集（7 个 + 1 可选）

| 代号 | 方法 | 来源 / 权重 | 角色 |
|---|---|---|---|
| `prior` | GJM 动量解（ω-free） | `utils/quad_arm_gjm_prior.py` | 解析基线 |
| `ff` | 解析前馈 lead·ω̂×r | `eval_omega_noise.py` 逻辑 | 强解析基线 |
| `ff_lpf` | ω 低通后前馈（alpha=0.8） | `eval_omega_noise.py` 逻辑 | 强解析基线（堵"滤波就行"质疑） |
| `rl_clean` | PPO 残差，无 DR | `runs/ppo_quad/ppo_final_epoch30.pt` | RL 对照 |
| `rl_dr` | PPO 残差，250kg+ω噪声frac0.4 域随机 | `runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt`（+`_s1`） | **主角** |
| `bc` | 行为克隆（模仿 prior 演示） | `runs/tumbling_bc.pt` 优先；备选 `bc_armactor.pt` / `residual_bc_seed42.pt` | **对照（带验证闸）**：纯模仿 vs 残差RL |
| `sac` | off-policy MARL-SAC 残差 | `runs/4agent_v200_seed42/model_epoch200.pt` | **失败对照（带验证闸）** |
| `td3`（可选拔高） | off-policy TD3 残差 | 无现成权重，需训练 `td3_quad.py` | 暂不纳入；仅评审/完整性需要时再训 |

PPO 权重格式 `{actors, vnet, epoch}`（worktree 下），已被头条 eval 复用；SAC 格式 `{ac_state_dict, …元数据}`；BC 权重在主树 `runs/`，格式各异（`tumbling_bc.pt`=`{policy, residual_scale}`，`residual_bc_seed42.pt` 自描述含 `obs_dim/action_dim/hidden_sizes`）。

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

方法多（7 个）× 双工况 → 每张时间序列/分布/扫描图都自动是一组多方法对比。目标是"尽可能多角度"，故图表偏多并分档；核心档优先保证。

**核心档（必做，讲透 crossover）**
1. 距离收敛曲线 vs t —— 全方法 × 2工况 面板
2. 基座姿态误差(°) vs t —— 同布局（反作用扰动）
3. 接触相对速度 vs t（捕获软硬）
4. EE 三维空间轨迹路径图
5. 成功率 vs ω-noise（复现已有 crossover，作锚点）

**扩展档（时间序列 + 分布）**
6. 基座漂移(mm) vs t
7. 基座 ω 范数 vs t
8. 关节角 vs t（每臂面板，标限位线）
9. 关节速度 vs t（平滑性）
10. 控制力矩 vs t
11. 累计能耗 vs t
12. 接触速度分布 boxplot（软捕获质量）
13. 基座姿态扰动峰值分布 boxplot
14. 基座姿态扰动 RMS 分布 boxplot
15. 捕获用时分布
16. 收敛距离误差最终值分布

**综合/对比档（跨指标聚合）**
17. 多指标雷达图（成功率/软捕获/低基座扰动/低能耗/快收敛，每方法一条轮廓）
18. 干净→噪声"退化幅度"条形图（每方法各指标的鲁棒性下降，直观显出 crossover）
19. 成对差异热力图（方法×方法，按关键指标）
20. 综合评分表 / 排名（带多种子置信区间）

**拔高档（时间富余）**
21. 鲁棒性扫描：成功率/扰动 vs 自旋速率
22. 鲁棒性扫描：成功率/扰动 vs 基座质量
23. jerk/平滑度柱状
24. 成功 vs 失败轨迹相图
25.（可选）TD3 若训练后纳入对比线

## 7. SAC / BC 验证闸（风险控制）

SAC 与 BC 权重均能正常加载，但训练工况都存疑（SAC `domain_params.jsonl` 全空、早早 success；BC 训练条件未记录），在 250kg/8°/s 翻滚下均未测。两者共用同一套验证闸（先各自写 loader 再过闸）：

SAC loader：按 checkpoint 内元数据（`dynamics_feature_dim`、`critic_extra_dim`、`residual_act_scale`、`success_mode` 等）重建 AC → load `ac_state_dict`。
BC loader：优先用自描述的 `residual_bc_seed42.pt`（含 `obs_dim/action_dim/hidden_sizes`）或 `tumbling_bc.pt`（`{policy, residual_scale}`）重建策略网。

闸门流程（每个方法各跑一遍）：
1. 写 loader。
2. 在头条工况（250kg/8°/s）跑 1 集冒烟。
3. **若产生有意义运动** → 进主对比面板。
4. **若纯乱挥/不收敛** → 单独做失败图（"off-policy / 纯模仿在该工况失效"），**不混进主面板**，避免把失败基线伪装成强基线。

## 8. 实施顺序

1. 搭 `log_episode.py` 记录器 + `methods.py`（先接 `prior`/`ff`/`ff_lpf`/`rl_clean`/`rl_dr` 这 5 个已验证方法）。
2. 落盘 §5 schema，先跑双工况代表性种子。
3. 出核心 5 图。
4. 过 SAC + BC 验证闸（§7），按结果决定二者的呈现方式（主面板 or 单独失败图）。
5. 多种子跑分布/扫描，出扩展档 + 综合/对比档图。
6. 时间富余再做拔高档（含可选 TD3 训练后纳入）。

## 9. 验收标准

- 记录器对同一 (method, seed, condition) 可复现（同种子结果一致）。
- 7 方法（SAC/BC 视闸门结果）在双工况下均有落盘数据与至少核心 5 图。
- 图表口径与头条一致（strict clean window；250kg；bias 噪声模型）。
- SAC/BC 呈现方式诚实，不把失败基线伪装成强基线。
