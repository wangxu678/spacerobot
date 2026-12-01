# 文献调研：非合作翻滚目标的消旋与捕获（2020–2026）

> 用途：定位本课题要解决的**具体问题**。
> 方法：以"接触式消旋 / 捕获 / 接触动力学 / 基座动量管理 / 学习类方法 / 验证手段"六条线索检索，
> 优先收录**明确写出"现有研究没有考虑 X"**的句子——这类句子就是可做的缺口。
> 日期：2026-12-01

---

## 1. 领域地图

| 类别 | 干什么 | 代表工作 | 状态 |
|---|---|---|---|
| **A 非接触消旋** | 电磁涡流、离子束、静电、柔性杆拍打 | 综述见 BIT 2025；[静电消旋 Weber 2026](http://hanspeterschaub.info/Papers/Weber2026.pdf)；[柔性杆 ASMC](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/431002/1/ASMC%20scheme%20for%20satellite%20detumbling%20using%20flexible%20rod%20with%20improved%20dyn%20model.pdf) | 活跃，但需要特殊物理场/长时接触 |
| **B 接触消旋（不抓持）** | 摩擦垫片、弹性半球爪、柔性杆 | [Chen 2020 CJA 摩擦控制双臂](https://www.sciencedirect.com/science/article/pii/S100093611930202X)；[Adv. Space Res. 2022 弹性半球爪](https://www.sciencedirect.com/science/article/abs/pii/S0273117722001351)；[Khan 柔性杆](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/431002/1/ASMC%20scheme%20for%20satellite%20detumbling%20using%20flexible%20rod%20with%20improved%20dyn%20model.pdf) | **最贴近本课题；双臂方案已被占满** |
| **C 捕获机构与抓取规划** | 对接环、多臂抓取、碰撞-free 接近 | [Zhang 2024 ASR 双臂无碰撞轨迹](https://ouci.dntb.gov.ua/en/works/7pXNXXkR/)；[Aghili 2026 转动基座无冲击捕获](https://export.arxiv.org/pdf/2611.04176)；[多臂抓取规划 2025 JAE](https://ascelibrary.org/doi/10.1061/JAEEEZ.ASENG-6197)；[Xu 2022 任务相容性地图](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/364951/1/Xu-2022-Optimal%20configuration%20for%20dual-arm%20spa.pdf) | 双臂饱和；**多臂抓取刚起步** |
| **D 接触动力学建模** | 弹簧-阻尼+LuGre、罚函数、互补、ANCF | [Flores-Abad 综述：接触动力学仍是活跃课题](https://www.sciencedirect.com/topics/engineering/contact-dynamics)；[2026 irrotational contact field](https://www.sciencedirect.com/science/article/abs/pii/S1270963826004979) | **公认未解决** |
| **E 基座姿态/动量管理** | 预撞击轨迹、bias momentum、阻抗、分布式动量 | [CJA 2015 预撞击轨迹](https://www.sciencedirect.com/science/article/pii/S1000936115001053)；[捕获后镇定](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002888894)；[北邮 2026 HOP 协调镇定](https://www.spacejournal.cn/yhxb/en/article/pdf/preview/10.3873/j.issn.1000-1328.2026.05.020.pdf) | 活跃，**与力分配仍分离处理** |
| **F 学习类方法** | 端到端 RL、约束 MDP | [Belmonte-Baeza 2026 端到端摩擦捕获+消旋](https://arxiv.org/abs/2610.15491)（1000 次试验 99.5%） | **刚被填满** |
| **G 验证手段** | 气浮台、6-DOF HIL、抛物线飞行 | [COSPAR 6-DOF HIL testbed](https://app.cospar-assembly.org/2022/browser/presentation/34578) | **公认鸿沟** |

---

## 2. 文献里被明确点名的 open problems（原话）

### OP-1 接触动力学精度不足
> "Although the Absolute Nodal Coordinate Formulation (ANCF) has been effective for large deformations, **further studies are needed to achieve more accurate contact dynamics and robust control**."
> —— [Khan et al., 柔性杆消旋](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/431002/1/ASMC%20scheme%20for%20satellite%20detumbling%20using%20flexible%20rod%20with%20improved%20dyn%20model.pdf)

> "Contact dynamics is **one of the most difficult areas in multibody dynamics** and is still an active research subject."
> —— [Flores-Abad 综述](https://www.sciencedirect.com/topics/engineering/contact-dynamics)

### OP-2 轨迹规划与力分配被分离处理
> "**Existing studies often treat trajectory planning and force allocation as independent issues**, which may overlook the strong constraints imposed by closed-chain kinematics."
> —— [NMPC 双臂闭链 2026](https://www.sciencedirect.com/science/article/abs/pii/S1270963826012319)

### OP-3 接触力分配 ↔ 基座姿态稳定的耦合
> "The dual arms drive the space target through contact wrenches, which **simultaneously introduce reaction loads to the base**. This creates a coupled control challenge in which **contact-wrench distribution affects base-attitude stability** and the relative motion control accuracy of the space target."
> —— 同上

### OP-4 目标惯性参数未知
> "以上抓捕后的消旋策略是在**目标惯性参数（质量、惯性张量和质心位置）已知**的前提下发展起来的。"
> —— [机器人 2023 任务相容性消旋](https://robot.sia.cn/article/doi/10.13973/j.cnki.robot.210328)

### OP-5 服务卫星（基座）输入限制未考虑
> "已有的消旋策略大多将末端执行器的力/力矩限制作为约束条件，而**没有考虑服务卫星的力/力矩输入限制**。"
> —— 同上

### OP-6 章动抑制与消旋耦合
只降转速不抑章动会加剧抖动，需分级处理：[NWPU 2023 Optimal nutation suppressing](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/373815/1/Chen-2023-Optimal%20nutation%20suppressing%20method.pdf) 给出低/高/大章动三档测试集。

### OP-7 碰撞动力学效应导致抓取失败
> "避免因**碰撞动力学效应导致的抓捕失败或航天器结构损伤**，提出基于分层二次规划（HOP）的协调镇定控制。"
> —— [北邮 2026](https://www.spacejournal.cn/yhxb/en/article/pdf/preview/10.3873/j.issn.1000-1328.2026.05.020.pdf)

### OP-8 地面验证鸿沟 + 全流程协同
- "Ground-based testing and verification … **exceptionally complex**"（[COSPAR](https://app.cospar-assembly.org/2022/browser/presentation/34578)）
- 应从单一环节走向"交会-消旋-捕获-拖曳-离轨"全流程（[信息与控制 2025](https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2025.3002.pdf)）

---

## 3. 饱和区 vs 空白区

| 子问题 | 判定 | 依据 |
|---|---|---|
| 双臂抓持后消旋的规划与控制 | 🔴 饱和 | 2020–2025 大量；Chen、Zhou、Yan、Wang、Xia、Han 等 |
| 端到端 RL 摩擦捕获+消旋 | 🔴 刚饱和 | Belmonte-Baeza 2026，1000 次试验 99.5% |
| 章动抑制 | 🟠 活跃 | NWPU 2023 已有成套方法 |
| 接触动力学建模 | 🟢 **真空白（公认）** | OP-1，2026 仍在提新模型 |
| 力分配与基座姿态联合 | 🟢 **真空白（被点名）** | OP-2/OP-3 |
| 多臂（≥3）非抓持摩擦消旋 | 🟢 **空白** | 现有均为 1–2 臂或**闭合抓持链**；多臂工作都假设"已抓住" |
| 摩擦消旋的几何可行性/持续性边界 | 🟢 **空白** | 无人讨论"臂身会不会撞上去"、"接触能维持多久" |
| 目标惯性未知 + 非学习式控制 | 🟠 半空白 | 学习类已做；解析类仍假设已知 |
| 地面/HIL 验证 | 🌑 不可及 | 无硬件 |

---

## 4. 候选课题（收敛到三个）

### 候选 I（推荐）：多臂非抓持摩擦消旋的「力分配–基座姿态」联合控制
**问题**：当用 ≥3 条臂以摩擦接触消旋一个翻滚目标时，如何在满足摩擦锥、接触力上限、臂身净空的同时，把"消旋力矩"与"基座反作用配平"统一在一个优化里？
**文献依据**：OP-2、OP-3 被明确点名，且**所有现有工作都是 1–2 臂**——少于 3 个接触点时，6 维力旋量根本配不全，"联合优化"这个提法本身不可能出现。
**我们的优势**：四臂平台；可行性矩阵已证明 arm0/1（±y）、arm2（+z/−x）、arm3（+z/−x）都能到达。
**产出**：一个力旋量分配律 + 一个 Pareto（消旋时间 vs 基座扰动）+ 与双臂基线的对比。

### 候选 II：摩擦消旋的几何可行性与接触持续性边界
**问题**：给定目标几何（非旋转对称平面）、自转速率、臂可达域，摩擦接触能建立吗？能维持多久？末端需要伸出多少才不撞？
**文献依据**：无人讨论臂身干涉与接触窗口；现有论文默认"末端能贴上去且一直贴着"。
**我们的优势**：已有 7200 次 IK 矩阵 + 实测 94 mm 穿入 + 探针三档验证。
**弱点**：偏描述性，需要配一个"边界 → 性能"的因果链才够分量。

### 候选 III：接触模型对消旋结论的影响
**问题**：罚函数接触 vs LuGre vs 刚性库仑，结论差多少？
**文献依据**：OP-1。
**弱点**：容易做成"仿真器对比"，缺物理洞察；且需要实现多套接触模型。

---

## 5. 推荐路线（候选 I）

1. **几何可行性预判**（2 天）：arm0/1 压 ±y + arm2/3 压 +z/−x，四个接触点同时成立且臂身净空 > 0 的位形是否存在？
2. **力旋量分配表述**（3 天）：构造 4×焊点分配矩阵 $W$，把"目标 6 维力旋量 + 基座 6 维反作用"写成联合约束，求零空间解。
3. **MuJoCo 真接触验证**（5 天）：在现有 `detumble_run` 上加第二对接触与基座姿态反馈。
4. **对比**（3 天）：双臂基线（只有 ±y 两点）vs 四臂，指标：消旋时间、基座角速度峰值、接触力峰值、脱开次数。
5. **可信度**（3 天）：多 seed、接触参数敏感性。

**若第 1 步否决** → 退到候选 II + 候选 III 组合成一篇"几何边界 + 模型敏感性"的论文。

---

## 6. 参考文献（可直接用于综述）

1. Chen et al., *Detumbling strategy based on friction control of dual-arm space robot for capturing tumbling target*, CJA 2020. https://www.sciencedirect.com/science/article/pii/S100093611930202X
2. Belmonte-Baeza et al., *Phase-Gated Constrained RL for End-to-End Capture and Detumbling of Non-Cooperative Targets*, arXiv:2610.15491, 2026. https://arxiv.org/abs/2610.15491
3. Aghili, *Grasping and Stabilizing Tumbling Objects with Rotating-Base Multi-Arm Space Manipulators*, arXiv:2611.04176, 2026. https://export.arxiv.org/pdf/2611.04176
4. Zhang et al., *Optimal collision-free trajectory planning for space dual-arm robots capturing tumbling targets*, Adv. Space Res. 2024. https://ouci.dntb.gov.ua/en/works/7pXNXXkR/
5. Xu et al., *Optimal configuration for dual-arm space robot*（任务相容性地图）, NWPU 2022. https://ir.nwpu.edu.cn/bitstream/39AN3IGR/364951/1/Xu-2022-Optimal%20configuration%20for%20dual-arm%20spa.pdf
6. *Capture and detumble of a non-cooperative target without a specific gripping point by a dual-arm space robot*, Adv. Space Res. 2022. https://www.sciencedirect.com/science/article/abs/pii/S0273117722001351
7. *NMPC for dual-arm space manipulator under closed-chain constraints*, 2026. https://www.sciencedirect.com/science/article/abs/pii/S1270963826012319
8. 高贤渊等，*基于 HOP 的双臂空间机器人协调镇定控制*，宇航学报 2026. https://www.spacejournal.cn/yhxb/en/article/pdf/preview/10.3873/j.issn.1000-1328.2026.05.020.pdf
9. 周逸群等，*空间机器人抓捕目标后基于任务相容性的消旋策略*，机器人 2023. https://robot.sia.cn/article/doi/10.13973/j.cnki.robot.210328
10. *Optimal nutation suppressing method*, NWPU 2023. https://ir.nwpu.edu.cn/bitstream/39AN3IGR/373815/1/Chen-2023-Optimal%20nutation%20suppressing%20method.pdf
11. *Irrotational contact model for on-orbit assembly*, 2026. https://www.sciencedirect.com/science/article/abs/pii/S1270963826004979
12. Flores-Abad et al., *A review of space robotics technologies for on-orbit servicing*（接触动力学章节）. https://www.sciencedirect.com/topics/engineering/contact-dynamics
13. Ledkov & Aslanov, *Review of contact and contactless active space debris removal approaches*, Prog. Aerosp. Sci. 2022. https://www.sciencedirect.com/science/article/abs/pii/S0376042122000501
14. *Pre-impact trajectory planning for minimizing base attitude disturbance*, CJA 2015. https://www.sciencedirect.com/science/article/pii/S1000936115001053
15. *Grasp Planning for Multiarm Space Manipulators Based on Global Stable Contact Optimization*, J. Aerospace Eng. 2025. https://ascelibrary.org/doi/10.1061/JAEEEZ.ASENG-6197
16. Khan et al., *Adaptive sliding mode control for satellite detumbling using flexible rod*, NWPU. https://ir.nwpu.edu.cn/bitstream/39AN3IGR/431002/1/ASMC%20scheme%20for%20satellite%20detumbling%20using%20flexible%20rod%20with%20improved%20dyn%20model.pdf
17. COSPAR, *Towards 6DOF HIL Ground Testbed for Space Robotic Manipulators*, 2024. https://app.cospar-assembly.org/2022/browser/presentation/34578
18. *空间非合作目标非接触式电磁消旋方法综述*, 2025. https://pure.bit.edu.cn:443/zh/publications/
19. Airbus DS, *The Detumbler: present and future products*, ESA CleanSpace Days. https://indico.esa.int/event/644/contributions/12237/attachments/7582/14673/Detumbler%20@CleanSpace%20Days%20Final.pdf
20. *Review of Autonomous Space Robotic Manipulators for On-Orbit Servicing and ADR*, Space: Sci. & Tech. 2025. https://spj.science.org/doi/full/10.34133/space.0291
