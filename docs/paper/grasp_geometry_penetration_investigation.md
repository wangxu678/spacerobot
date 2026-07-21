# 捕获点几何与穿模防护：Step 0/0.5/1 调查与定案

> 日期：2026-07-05。用途：论文方法节"捕获判据几何"+ Limitation"无接触代理与穿模"的技术底稿 + 一个诚实的 standoff 敏感性分析点。
> 动机：原始仿真中目标为无碰撞虚体，抓取点(dock)距目标表面仅~1cm，而成功容差5cm > 间隙 → 判定"成功"时末端可能已穿入目标表面~4cm。变实物即碰撞。本调查在**不破坏已有 crossover headline** 的前提下，收窄该穿模漏洞并诚实量化残余。

## 1. 最终定案（TL;DR）

| 项 | 定案 |
|---|---|
| 抓取点 | dock 点沿径向外移 **grasp_standoff = 0.02 m**（dock 0.31 → grasp 0.33；目标半size 0.30，间隙 3 cm） |
| 成功窗口 | 位置 5 cm、速度 5 cm/s，双臂同时，持续 K=5 步（保持原判据，**不收紧**） |
| 策略 | 沿用既有 DR ckpt `ppo_dr_250kg_w04/ppo_final_epoch30.pt`，**零重训** |
| 结果 | sustained_all **30/30 = 100%**（8°/s，250 kg base） |
| 残余穿模 | 成功步中约 25% 末端参考点浅穿表面，**最深 1.5 cm、P50 1.1 cm**（原始贴面构型约 4 cm） |
| headline | 几何几乎未变（dock 0.31→0.33），ω-noise crossover **无需重跑** |
| 穿模量化 | **纯后处理**（目标局部坐标下 tip-to-surface 带符号距离），零物理副作用 |

## 2. 关键物理：为什么不能外移更多 / 不能收更紧

**standoff 敏感性扫描**（纯前馈 ff+lead，8°/s，250 kg，eps=15，`diag_standoff_sweep.py`）：

| standoff | 离表面间隙 | 双臂**同步**地板 max(d0,d1) P50 |
|---|---|---|
| 0.00（旧dock） | 1.0 cm | 5.3 cm |
| **0.02** | **3.0 cm** | 5.7 cm |
| 0.03 | 4.0 cm | 5.9 cm |
| 0.05 | 6.0 cm | 6.0 cm |
| 0.08 | 9.0 cm | 6.7 cm |

**机理**：外移使抓取半径 r 增大 → 抓取点线速度 v=ω×r 增大（0.31→0.41 快约 45%）→ **双臂在自由漂浮基座上通过反作用互相耦合、越难同时够到转得更快的两个对点**。故同步地板随外移单调抬升。

**双重约束**：
- 防穿模要 standoff **大**（间隙≥窗口才零穿模，即 standoff≥0.06）；
- 双臂可同步要 standoff **小**（残差只能把同步地板压~0.5 cm 进 5 cm 窗口，历史验证）。
- **甜点 = 0.02**：间隙 3 cm 大幅收窄穿模，同步地板 5.7 cm 仍在残差可及范围 → 旧策略零重训 100%。

**能力边界（诚实）**：把成功窗口从 5 cm 收到 2/3 cm 属残差能力之外——同步地板恒在 5–6 cm，残差历史压缩量仅~0.5 cm。收窗口曾致重训死锁 / 前馈 0/50。**不是调参能破，是物理约束。**

## 3. 残余穿模的诚实量化（`step1_postproc.py`，eps=30）

- 三级度量：instant_any 30/30、instant_all 30/30、**sustained_all(K=5) 30/30 = 100%**。
- max_streak P50=12 步；first_closure_step P50≈104。
- **penetration_events**：成功步中 90/360 = 25% 末端参考点在目标 box 内；**深度 max 1.5 cm、P50 1.1 cm**。
- 度量法：目标局部坐标 q=Rᵀ(tip−c)，`max|q|−HALF`（HALF=0.30）；<0 为穿入深度。已在 `diag_penetration.py` 独立验证（88% 步安全、之前 −0.22 m 是方盒无穷范数脚本 bug，已修正）。

## 4. 建议的论文表述（Limitation / 方法节）

> 捕获点设于目标表面外 3 cm 的自由空间，末端以 5 cm 位置精度、双臂同步交会并持续保持（30/30，K=5 步，8°/s）。成功保持步中末端到目标表面的中位间隙为正（表面外）；少数步（约 25%）末端参考点浅穿表面 ≤1.5 cm——远小于原始贴面构型的约 4 cm，且在无接触运动学代理下不产生真实接触力。完全消除浅穿需更大退避距离，但会牺牲双臂同步可行性（见退避距离敏感性分析，§2）。真实接触抓持、柔顺/避撞控制与气浮台验证列为后续工作。

## 5. 资产与脚本

- 几何改动（worktree `_WT`）：`tumbling_capture_wrapper.py`（GRASP_STANDOFF=0.02, D_TOL=0.05, `_grasp_point` 径向外移）；`spacerobot_quadarm.xml`（grasp_left/right @ ±0.33，dock 保留可视，collision geom 已移除）。
- ppo_quad.py：新增 `extract_vpoints`/`lead_goals` + `prior_lead` 参数（**默认 0，本方案不用；lead 走残差经 BC**，勿传 2.0）。默认 0 保护旧实验复现。
- 诊断脚本（根目录）：`step0_validate.py`（新旧度量+P50/95/99+穿透）、`diag_lead_reach.py`（reach/hold）、`diag_sync.py`（双臂同步地板）、`diag_standoff_sweep.py`（§2 表）、`diag_penetration.py`（穿模真坐标）、`step1_postproc.py`（§3 三级度量+穿模）。
- 日志：`runs/diag_standoff_sweep.log`、`runs/diag_penetration.log`、`runs/step1_postproc.log`、`runs/eval_standoff002.log`。

## 6. 弯路记录（防重蹈）

1. standoff 0.15/0.10 + 收紧 2/3 cm → warm-start 重训**死锁**（ret 焊死 −90、holdSR 0）。根因：目标转太快双臂追不上 + 窗口太严超残差能力。
2. 把 lead 加进**训练 prior** → 门控激活率反降（0.14→0.08，KL 爆表）。**lead 应在残差里（经 BC 克隆），不在 prior**。
3. in-sim collision geom："检测不产力"两次踩坑（gap=1.0 误报 94%；solimp=0.0 把物理弄崩 100%→0）。→ 改**纯后处理**判穿模，零副作用。
4. 结论：**双变量（大外移 + 严窗口）叠加**才是死锁真因；小外移(0.02) + 原窗口(5cm) 是数据指向的干净解。
