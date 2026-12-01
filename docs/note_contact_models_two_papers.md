# 两篇关键文献的接触建模对照（原文核对）

> 来源：`C:\Users\14398\Desktop\毕设论文参考paper\碰碰消旋.pdf`（Chen 2020 CJA，14 页）
> 与 `C:\Users\14398\Desktop\ppo双臂捕获26年10月工作.pdf`（Belmonte-Baeza 2026，20 页）。
> 抽出的纯文本：`probe_out/chen.txt`、`probe_out/rl.txt`（仅本地，不入库）。

---

## 1. Chen 2020（CJA 33(3):1093–1106）—— 双臂 + **单点** + LuGre

| 项 | 原文 | 位置 |
|---|---|---|
| 末端 | 杆端单点（Fig. 4 "Contact force of contact point"） | §2.3.1 |
| 法向 | **弹簧-阻尼**：`‖Fn‖ = K·Δp + D·Δṗ` | 式 (17) |
| 切向 | **LuGre**：`‖Ff‖ = r0·δ + r1·δ̇ + r2·v`，`Fc = λ‖Fn‖` | 式 (18)–(21) |
| 钻孔力矩 | **没有**（LuGre 只描述切平面内的摩擦，无 `τ_c`） | §2.3 |
| 目标 | 圆柱 r=0.2 m、h=0.25 m、m=250 kg、表面刚度 `k_o = 1000 N/m` | §4 |
| 自旋 | `ω_o = 20 (°)/s`，**单轴**（圆柱轴） | §4 |
| 末端运动 | 在目标表面**滑移 0.88 m**（惯性系只动 0.17 m）——本质是"滑动摩擦刹车" | §4.2.1 |
| 力分配 | 有选择矩阵 `S`（12×12 对角）做任务/内力分解，内力跟踪误差 ~1e-5 N | Table 2 / Fig. 10 |

**关键**：垫片压在圆柱侧面，两接触点连线（直径）**垂直于**自旋轴 ⇒ 正好落在定理允许的那一轴上。

## 2. Belmonte-Baeza 2026（arXiv:2610.15491）—— 双臂 + **平盘** + 软法向

| 项 | 原文 | 位置 |
|---|---|---|
| 末端 | "a flat, **disk-shaped** end effector"（两条 7-DoF 臂） | §III-A |
| 接触假设 | **A4**: "Both bodies are rigid. Contact is modelled with **Coulomb friction and compliant normal response**." | §III-F |
| 摩擦约束 | `‖f_t,i‖ ≤ μ·f_n,i`, `f_n,i ≥ 0` | 式 (5) |
| 接触力矩 | 目标转动方程**显式含** `τ_c,i`：`I_t ω̇_t + ω_t×I_t ω_t = Σ(r_c,i×f_c,i + τ_c,i)` | 式 (4) |
| 求解器 | Isaac Gym + Isaac Lab（PhysX） | §I / [29][30] |
| 目标 | 立方体 0.25 m，15–45 kg，各轴 |ω| ≤ 0.25 rad/s | §III-B |
| 接触力上限 | **20 N**（安全约束） | Table IV |
| 基座 | 推力器 5 N/轴 + 反作用轮 2 N·m/轴，一阶滞后 0.05 s | §III-A / Table IV |

### 2.1 全文**没有**给出的东西（逐项检索确认）

- `μ` 的数值（只在式 (5) 说 "µ is the friction coefficient of the contact pair"）
- 接触刚度 / 阻尼数值
- `τ_c,i` 的**本构关系与上限**——它只是式 (4) 里的一个符号
- 盘的半径 / 厚度
- "torsion"、"rolling friction" 两个词全文**一次都没有出现**

也就是说：**让双盘能消任意轴自旋的那个力矩机制，不在他们写下的任何一条方程里，只在 PhysX 内部。**

### 2.2 但他们自己点明了三件事（§VII 与 §VI-F1）

1. > "The results are obtained in simulation; a hardware demonstration is the necessary next step, and **the sim-to-real gap for the contact dynamics on which the method depends is not characterized here**."

2. > "finer residual control, whether through **a third contact point** or momentum-aware placement of the two, is left to future work."

3. 他们用"contact patch"当**一等解释变量**：曲面几何上 patch 更小 ⇒ 基座速度约束违反率"roughly twice as often"，唯一一次抓取丢失也发生在 patch 最小的曲面上。

> **这三条对我们的价值**：第 2 条是 SOTA 作者亲口把"第三个接触点"列为 next step——
> 这正是我们四臂多接触方向的**最强外部依据**；第 1、3 条说明接触模型保真度是整个子领域的共同软肋。

---

## 3. 三者对照：我们的定理如何解释整个领域

| 工作 | 末端 | 接触点数 | 钻孔力矩 | 实际自旋轴 | 纯力偶扭矩维数 |
|---|---|---|---|---|---|
| Chen 2020 | 杆端球 | **1/臂 = 2** | **无** | 单轴，⊥ 两点连线 | **2/3**（定理） |
| Belmonte-Baeza 2026 | 平盘 | 盘面多点（引擎生成，**未建模**） | 有，但**无本构** | 任意 3 轴 | 3/3（靠未建模的面接触） |
| 我们 G1 / P3-04 | 球垫 + 探针 | **1/臂** | `condim=3` 时无 | z（⊥）可、**y（∥）不可** | **2/3**（定理 + 实测 −0.07%） |

**结论**：双臂文献普遍只做单轴自旋，**不是简化，是被它们的点接触模型逼出来的**。
Chen 的 0.88 m 滑移正好说明它只能靠"沿表面拖"来产生力矩，而不是靠接触斑。

因此我方的表述应修正为：

> **单点接触末端下，双臂的纯力偶扭矩映射恒为 2 维（C-203 定理，P3-04 实测 −0.07%）。
> 要 3 轴，只有两条路：换成面接触末端（盘/多点），或用 ≥3 个接触点。
> 前者是本领域现做法但接触机制未建模；后者被 Belmonte-Baeza 2026 §VII 明确列为 future work。**
