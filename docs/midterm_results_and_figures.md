# 中期答辩 — 结果清单 + 图表清单（交接用）

> 用途：(1) 中期答辩的"已完成工作/初步结果"骨架；(2) 交给画图对话框的图表需求。
> 所有数字均为**已验证的真实实验结果**（脚本+CSV 在 `analysis/`）。日期：2026-06-03

---

## A. 论文/答辩主线（一句话）

> 面向**多臂自由漂浮空间机器人对接**：提出**反应式 GJM 解析 prior + 残差 RL**框架；系统**诊断了端到端 RL 在自由漂浮下的失效机理**，并**界定了 RL 的价值边界**（静态对接 prior 充分、动态翻滚捕获才需 RL）；下一步攻多臂翻滚同步捕获（已用 gate 实验验证 RL 有空间）。

---

## B. 已完成的核心结果（带真实数字）

### 结果① 四臂协调对接-保持（正向头条）
- **四条臂同时**到达目标星上的 4 个抓取点（位置 <10cm + 工具轴指向目标）并保持 ≥5 步：**12/12 = 100%**（多种子，gain=2.0）。
- 顶臂锁死时同判据 **0/12**（证明"真四臂"必要）。
- 四臂运动期间基座扰动小：位置漂移 ~5mm、姿态 ~1.8°（质量比 arm/系统 ≈16%，强于文献 Yang 的 4%）。
- 数据/脚本：`analysis/eval_4arm_hold.py`、`analysis/test_4arm_prior.py`
- ⚠️诚实标注：朝向判据为"工具轴指向目标中心"，非严格 SO(3) 位姿；答辩措辞用"位置对接 + 指向对齐"。

### 结果② GJM prior 的必要性
- **Fixed-IK（忽略基座耦合）全条件失败**：位置勉强（d≈3–5cm)但**朝向偏 ~55°（e≈0.96 rad）→ 成功率 0%**。
- **GJM+CAG 在 gain≥1.0 时 100%**（d=0、e=0）；gain=0.5 失败 → **相变在 gain≤1.0**。
- CAG vs 无CAG：nominal 成功率相同，CAG 仅减少 ~10% 步数。
- 数据：`analysis/figures/exp_gjm_vs_fixedik.csv`（注：旧 CSV 的 d/e 列为占位 999，真实 d/e 用复跑值：GJM 0/0，Fixed-IK 0.03/0.96）

### 结果③ 端到端 RL 失效机理（最具研究深度，诊断性贡献）
- **可行域病态**：自由漂浮广义雅可比条件数 κ 高达 **1748.9**，固定基座仅 **~15**。
- **off-policy SAC 结构性崩溃**：7 种配置、>10,000 次评估、成功率 ≤0（仅 1 次瞬态）；**Q-loss 峰值 1453**（稳定区间 ~16，50×）；**熵系数 α 从 0.99 崩到 0.03**。
- **残差在完整 prior 上无增益、且净有害**：扰动下 prior-only 0.83–0.92 → prior+残差 0.0（朝向被搞崩，e→0.65）。
- **结论(可控性边界)**：静态/准静态对接中反应式 prior 充分，RL 无提升空间；RL 价值只在 prior 不足的动态 regime。
- 数据：`analysis/offpolicy_failure_analysis.md`、`analysis/ppo_4arm_pert_s42.csv`、`analysis/training_curves_20260513.json`

### 结果④ 扰动鲁棒性刻画
- prior-only 在扰动下退化：关节噪声 5°→40%、目标偏移 5cm→50%、base_omega 0.03→10%、base_v 0.03→0%。
- **可控性物理边界**：关节噪声/目标偏移 = 臂可控；base 线漂移 = 动量守恒下不可控（诚实写入 limitation）。
- 数据：`analysis/stage1_paper_assets/source_data_perturbation_compact.csv`

### 结果⑤ Path 2 可行性 gate（下一步的依据）
- **快速翻滚目标下 prior 持续跟踪失效**：5°/s→94%、10°/s→81%、20°/s→28%、40°/s→12%。
- **同步质量差**：贴近窗口内末端-对接点相对速度 ≥ 对接点自身速度（侧臂 0.07/0.14/0.28 m/s @10/20/40°/s）→ **RL 有真实、可控的前馈空间**。
- 数据：`analysis/eval_4arm_strict_ori.py`、`/tmp/scan_sustained.py`、`/tmp/sync_gate.py`（结果已记录在对话）

---

## C. 图表清单（交给画图对话框）

| 图 | 内容 | 数据源 | 状态 |
|---|---|---|---|
| **Fig 1** | GJM 条件数：自由漂浮 κ≈1749 vs 固定基座 ~15 | `offpolicy_failure_analysis.md` κ表;`plot_gjm_condition.py` | ✅可画 |
| **Fig 2** | 端到端 RL 失效:左 SAC 成功率≡0+Q-loss 飙到1453;右 PPO 成功率震荡 | `training_curves_20260513.json`;PPO `[Eval]`日志 | ✅可画(中性措辞) |
| **Fig 3** | Q 崩溃机理:Q-loss 发散 + 熵 α 0.99→0.03 + 瞬态→崩溃 | `offpolicy_failure_analysis.md` | ✅可画 |
| **Fig 4** | GJM gain 相变 + vs Fixed-IK(成功率对 gain;Fixed-IK 全0%) | `exp_gjm_vs_fixedik.csv` | ✅可画(相变≤1.0;别用999) |
| **Fig 5** | 四臂协调对接-保持示意 + 成功率柱(四臂100% vs 锁顶臂0%) | `eval_4arm_hold.py` 输出 | ✅可画 |
| **Fig 6** | 扰动鲁棒性:prior 在 12 扰动下成功率 | `source_data_perturbation_compact.csv` | ✅可画(诚实呈现) |
| **Fig 7** | Path 2 gate:prior 跟踪占比 vs 翻滚速率(94→12%) + 同步相对速度增长 | scan_sustained / sync_gate 结果 | ✅可画 |
| Fig 8(可选) | 残差权限边界 rl_weight≈0.04 | `source_data_authority_boundary.csv` | ✅可画 |

**画图规范**：Python+matplotlib;复用 `analysis/fig1_pub_*.py`/`fig2_pub_*.py` 风格;PDF+SVG+TIFF;双栏宽、灰度可读、嵌字体。
**先画 Fig 1/3/4/5/6**(数据全、与最终框架无关);Fig 2/7 用中性措辞(别把 PPO 定性为"永久失败")。

---

## D. 答辩讲法 + 预期提问

**主线讲法**：强 prior 已实现多臂对接 → 系统诊断 RL 失效机理 → 界定 RL 价值边界 → 下一步攻翻滚捕获(gate 已验证)。**把负面结果讲成"系统刻画了 prior–RL 边界",是严谨,不是失败。**

**预期提问 + 答案**：
- "prior 够了为何还要 RL?" → 静态够、翻滚捕获不够(同步相对速度 0.28m/s,gate 数据)。
- "vs 本所 Zhang TAES'25?" → 多臂 vs 单臂、反应式解析 prior vs 离线NLP、翻滚同步捕获 vs 非翻滚跟踪。
- "为什么多臂?" → 协调锚定、整星耦合、文献空白。

**中期足够;终期/投稿还需**:Path 2 出正向 RL 结果 + 多种子 CI + 硬件。
