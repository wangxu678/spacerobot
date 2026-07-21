# 中期答辩 PPT - Design Spec

> 自由漂浮多臂空间机器人翻滚非合作目标捕获的先验引导强化学习鲁棒控制研究 —— 硕士学位论文中期答辩。
> Machine-readable contract: `spec_lock.md` (Executor re-reads before every page; on divergence spec_lock wins).

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | midterm_defense (王旭 24S118204 · 航天学院/机械 · 导师 齐乃明) |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 20 正片 + 4 备份页 (B1/B2/B4/B6) = 24 |
| **Design Style** | swiss-minimal · 学术工科严谨 |
| **Target Audience** | 学位中期答辩委员会（航天/机器人/控制方向导师与评审专家） |
| **Use Case** | 现场答辩投影（约 15 min 讲述）+ 评委细读 |
| **Delivery Purpose** | `balanced`（投影 + 细读；body 24px） |
| **Content Strategy** | 贴近源：严格沿 v2 大纲 S1–S20 结构与口径（用户自定，权威），不重排页序、不杜撰；仅做视觉实现与密度编排。所有事实来自《王旭中期报告 v5》与既有图表资产。 |
| **Created Date** | 2026-06-24 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | 左右 64px，上下 52px |
| **Content Area** | 1152×616 |

---

## III. Visual Theme

### Theme Style
- **Mode**: briefing（中期进度报告 register；结果页 S12–S15 内部按"结论先行 + 对比"pyramid 倾向处理，仍属 briefing 内的页级倾斜，不另立 custom）
- **Visual style**: swiss-minimal（模块网格、锐利几何、激进留白、近零装饰；rx=0；纯平无阴影；一个强调色仅出现在单点）
- **Theme**: Light theme
- **Tone**: 严谨、克制、工科、可信、数据驱动

### Color Scheme
| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | 页面底，近白场 |
| **Secondary bg** | `#F5F7FA` | 面板 / 表格底 / 分区块 |
| **Grid / hairline** | `#E3E8EF` | 网格细线、表格分隔（比 border 更浅） |
| **Primary** | `#00529B` | 哈工大蓝：标题分隔、关键分区、图标、轴线 |
| **Primary deep** | `#16263F` | 标题正文深色、公式色、强结论 |
| **Accent** | `#E8920C` | 琥珀：唯一强调，标注头条/交叉点/关键数字（≤画面 5%） |
| **Body text** | `#16263F` | 正文主色 |
| **Secondary text** | `#44515F` | 副文、图注 |
| **Tertiary text** | `#7A8694` | 脚注、页码、被降级项（投影式近似） |
| **Border/divider** | `#D5DCE5` | 卡片描边、分隔线 |
| **Success** | `#2E9E8F` | 判据"成立侧"、完成项、✓ |
| **Warning** | `#C0392B` | 判据"失效侧"、ω 噪声实线放大路径、✗ |

> **方法配色（对齐报告 §6 与既有图）**：ff=红 `#C0392B` / RL-clean=蓝 `#2E6FB0` / RL-DR=深蓝 `#103D73` / prior=灰 `#9AA6B2` / ff+LPF=橙灰 `#E08A3C`。嵌入的真实期刊图已自带此配色；本规范声明同口径，便于本地自绘的小结果条/表沿用。

> 无 AI 生成图片，故省略 AI Image Strategy 段。

---

## IV. Typography System

### Font Plan
**Typography direction**: 工科严谨中文黑体体系 —— 标题用黑体（SimHei）承担硬朗权威，正文雅黑保证投影清晰，公式/数字用 Consolas 等宽。swiss-minimal §2 要求单一无衬线家族 + 字重/字号对比承担层级，本组合以"黑体显示×雅黑正文"的字符对比实现。

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | `SimHei`, `"Microsoft YaHei"` | — | `sans-serif` |
| **Body** | `"Microsoft YaHei"`, `"PingFang SC"` | `Arial` | `sans-serif` |
| **Code/Number** | — | `Consolas`, `"Courier New"` | `monospace` |

**Per-role font stacks**:
- Title: `SimHei, "Microsoft YaHei", sans-serif`
- Body: `"Microsoft YaHei", "PingFang SC", Arial, sans-serif`
- Emphasis: same as Body（字重承担强调）
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy
**Baseline (px)**: Body = **24**（balanced）。

| Slot | px | 用途 |
| ---- | -- | ---- |
| cover_title | 60 | 封面主标题 |
| title | 42 | 页标题 |
| subtitle | 32 | 副标题 / 章节小标 |
| lead | 30 | 每页核心信息句（core message，≥body） |
| subheading | 28 | 内容区块小标 |
| hero_number | 56 | 关键数字英雄（如 +74pp / 64% / 98%） |
| body | 24 | 正文 |
| annotation | 18 | 图注 / 表注 |
| footnote | 16 | 页码 / 来源 / 脚注 |

> 结构角色（title/body/subtitle/annotation/footnote）锁定一值、全册一致。公式策略 **mixed**：复杂式（GJM、前馈、放大、判据等 9 式）已渲染为透明 PNG（§VIII formula 行）；简单内联量（`v=ω×r` 之外的 `ρ`、`d≤0.2m`、`8°/s` 等）保留为可编辑 Unicode 文本。

---

## V. Layout Principles

### Page Structure
- **Header**: 顶部 52–104px，页标题（左对齐 flush）+ 右上页码/章节号；标题下一条 primary 细分隔线（swiss rule）。
- **Content**: 中部，按 §V 模式选型；网格对齐严格。
- **Footer**: 底部 ~36px，左脚注（题目缩写/章节）+ 右页码。

### Layout Pattern（按页信息权重选，勿一律卡片网格）
- 左图右文 / 非对称 3:7（建模、机理、半物理）
- 三/四栏卡片（难点、创新卡、有利条件）
- 表格主导（现状对比、三重校验、八类边界、消融）
- 整页英雄图 + 浮注（S12 头条、S10 架构）
- 横向时间轴（进度甘特 S6/S17）
- 2×2 拼版（S15 稳健性四角）

### Spacing
- 安全边距 64px（左右）/ 52px（上下）；内容块间距 28–36px；图文间距 12–16px。
- 卡片：间距 24px、内边距 24px、圆角 **0**（swiss）、描边 1px `#D5DCE5`；三栏卡宽 ~360px。
- 表格：行高 ≥40px，表头底 `#F5F7FA`，分隔线 `#E3E8EF` 1px，无竖线（swiss）。
- 线宽统一：分隔/轴线 primary 1–2px；强调下划线 accent 3px。

---

## VI. Icon Usage Specification

### Source
- 内置库 **tabler-outline**（描边线性），stroke-width = **2**，deck-wide。克制使用：仅区块小标/卡片角标点缀，正文不堆图标。图标统一描边色 primary `#00529B`（或区块语义色）。

### Recommended Icon List（库内已校验存在，已 icon_sync 入项目）
| 概念 | icon | 主要页 |
| ---- | ---- | ---- |
| 捕获目标 | `tabler-outline/target` | S1,S3,S12 |
| 翻滚卫星 | `tabler-outline/satellite` | S3,S4 |
| 多臂机器人 | `tabler-outline/robot` | S3,S7 |
| 瞄准/前馈 | `tabler-outline/crosshair` | S10,S13 |
| ω 双路径 | `tabler-outline/arrows-split` | S10,S13 |
| 技术路线 | `tabler-outline/route-2` | S5 |
| 难点/困难 | `tabler-outline/alert-triangle` | S4,S18 |
| 结构性鲁棒 | `tabler-outline/shield-check` | S12,S13 |
| ω 噪声 | `tabler-outline/bolt` | S4,S12 |
| 成功率/结果 | `tabler-outline/chart-bar` | S12,S15 |
| 收敛/交叉曲线 | `tabler-outline/chart-line` | S11,S12 |
| 进度 | `tabler-outline/timeline` | S6,S17 |
| 时间节点 | `tabler-outline/calendar-check` | S17 |
| 完成项/✓ | `tabler-outline/circle-check` | S6,S19 |
| 半物理验证 | `tabler-outline/microscope` | S16 |
| 实验 | `tabler-outline/flask-2` | S14,S16 |
| 算力 | `tabler-outline/cpu` | S18 |
| 创新 | `tabler-outline/bulb` | S5 |
| 三层架构 | `tabler-outline/stack-2` | S10 |
| 耦合/网络 | `tabler-outline/topology-complex` | S9 |
| 条件数/性能 | `tabler-outline/gauge` | S9 |
| 持续交会/锁定 | `tabler-outline/focus-centered` | S11 |
| 自下而上/依赖 | `tabler-outline/hierarchy-3` | S5 |
| 航天/OOS | `tabler-outline/rocket` | S3 |

---

## VII. Visualization Reference List

> 本册不使用 `templates/charts/` 图表模板（free design）。所有数据可视化分两类：
> 1. **嵌入真实期刊图**（已渲染 PNG，§VIII）：交叉曲线、训练曲线、扰动鲁棒、能力边界、偏置/速度/种子、轨迹/失败等 —— 由 Executor 以 `<image>` 嵌入并自绘图注。
> 2. **原生自绘 SVG**：现状对比表(T1)、三重校验表、五方法成功率小表、八类边界总览表、架构消融表、三层架构示意、臂-基座-臂耦合环、技术路线框图、进度甘特、半物理选型/迁移路线 —— 由 Executor 用 `<rect>/<line>/<text>/<path>` 直接绘制（不取图表模板）。
> 少于 3 个图表模板引用（实为 0）：本册以嵌入图 + 自绘为主，无 catalog 模板，故无 runners-up。

---

## VIII. Image Resource List

> 全部为既有真实资产（`Acquire Via: user`，`Status: Existing`）+ 已渲染公式（`formula`/`Rendered`）。无 AI、无联网。Layout pattern 取自 image-layout-patterns 主结构。

| Filename | Dimensions | Ratio | Purpose | Type | Layout pattern | Acquire Via | Status | text_policy | page_role |
| -------- | --------- | ----- | ------- | ---- | -------------- | ----------- | ------ | ----------- | --------- |
| cover_frame.png | 640×480 | 1.33 | 封面弱化背景（翻滚捕获帧） | Background | #1 full-bleed background + #29 two-stop scrim | user | Existing | | hero_page |
| fig1_system_schematic.png | 1260×644 | 1.96 | 四臂系统构型(图3) | Diagram | #3 asymmetric split (image-led) | user | Existing | | local |
| fig2_architecture.png | 1330×756 | 1.76 | 三层残差架构总图(图7) | Diagram | #44 full-width diagram block | user | Existing | | local |
| fig_training_curve.png | 2733×1937 | 1.41 | 收敛曲线(图9) | Diagram | #3 asymmetric split | user | Existing | | local |
| fig_crossover_gauss.png | 3144×2070 | 1.52 | ω 噪声鲁棒交叉 HERO(图10/12) | Diagram | #1 hero figure + floating caption | user | Existing | | hero_page |
| fig_perturbation_robustness.png | 2013×1284 | 1.57 | 八类扰动鲁棒条形(图·边界) | Diagram | #5 two-up figure | user | Existing | | local |
| fig_authority_boundary.png | 1851×818 | 2.26 | 数值同步/信息延迟能力边界轴 | Diagram | #6 full-width band | user | Existing | | local |
| fig_crossover_bias.png | 3144×2068 | 1.52 | 偏置噪声退化(图13) | Diagram | #2x2 montage cell | user | Existing | | local |
| fig_robustness_speed.png | 2584×2017 | 1.28 | 跨速度交叉(图14) | Diagram | #2x2 montage cell | user | Existing | | local |
| fig_seed_reproducibility.png | 2715×1939 | 1.40 | 多种子可复现(图15) | Diagram | #2x2 montage cell | user | Existing | | local |
| traj3d_noise.png | 2973×3036 | 0.98 | 含噪末端轨迹 | Diagram | #2x2 montage cell | user | Existing | | local |
| ts_dist.png | 5204×2322 | 2.24 | 距离时序 | Diagram | #6 full-width band | user | Existing | | local |
| ts_vmis.png | 5262×2322 | 2.27 | 速度失配时序 | Diagram | #6 full-width band | user | Existing | | local |
| failure_offpolicy.png | 5204×2449 | 2.12 | 失败模式(off-policy) | Diagram | #6 full-width band | user | Existing | | local |
| f_base_reaction.png | 378×60 | 6.30 | 基座反作用式(2-4) | Latex Formula | formula-block | formula | Rendered | | |
| f_true_gjm.png | 472×57 | 8.28 | 真 GJM 式(2-7) | Latex Formula | formula-block | formula | Rendered | | |
| f_projection.png | 272×54 | 5.04 | 投影式（降级近似） | Latex Formula | formula-block | formula | Rendered | | |
| f_vel.png | 215×25 | 8.60 | 站点线速度 v=ω×r | Latex Formula | formula-inline | formula | Rendered | | |
| f_aim.png | 500×50 | 10.00 | 前馈瞄准点 p_aim | Latex Formula | formula-block | formula | Rendered | | |
| f_deploy.png | 510×50 | 10.20 | 部署控制律 a=a_GJM(p_aim)+ρδ | Latex Formula | formula-block | formula | Rendered | | |
| f_residual_path.png | 507×50 | 10.14 | 残差路径律 a=a_GJM(p_site)+ρδ | Latex Formula | formula-block | formula | Rendered | | |
| f_amplify.png | 417×50 | 8.34 | 噪声线性放大 Δp_aim(2-26) | Latex Formula | formula-block | formula | Rendered | | |
| f_criterion.png | 631×52 | 12.13 | 持续交会判据(2-21) | Latex Formula | formula-block | formula | Rendered | | |

---

## IX. Content Outline

### 第一部分：研究背景、问题与研究内容（报告 第一章）

#### Slide 01 - 封面
- **Cover impact**: 以"测不准的翻滚目标"为钩子 —— 弱化的真实捕获帧作全幅背景 + 浮于其上的题目；高对比留白承托，不做居中装饰底。
- **Layout**: 全幅背景帧（two-stop scrim 压暗右下）+ 左下浮动标题块 + 底部信息条。
- **Title**: 自由漂浮多臂空间机器人翻滚非合作目标捕获的先验引导强化学习鲁棒控制研究
- **Subtitle**: 翻滚非合作目标捕获中，先验引导残差强化学习对目标自旋估计噪声的鲁棒性
- **Info**: 王旭 24S118204 · 航天学院/机械 · 导师 齐乃明 · 2026.06.30

#### Slide 02 - 汇报提纲
- **Layout**: 左侧竖排 5 个大号章节号（01–05）+ 右侧一句话注解；swiss 网格，accent 标当前。
- **Title**: 汇报提纲
- **Core message**: 按学位中期报告五章展开，核心在第二部分的"鲁棒性交叉"与"八类扰动边界"。
- **Content**:
  - 01 研究背景、问题与研究内容 · 02 已完成工作及结果（2.1–2.5，含三大创新）· 03 后期工作与进度 · 04 困难与问题 · 05 完成可能性

#### Slide 03 - 研究背景与意义
- **Layout**: 左概念图（地球+翻滚卫星+多臂追踪星，用 cover_frame + 图标语义）右三点文。breathing。
- **Title**: 研究背景与意义：为什么做
- **Core message**: 在轨服务/碎片清除必须先"抓住"无控持续翻滚的失效卫星，而自由漂浮多臂是主流构型。
- **Content**:
  - OOS / 碎片清除是国家级航天需求 —— 前提是先稳定抓捕失效目标
  - 退役 GEO 卫星普遍无控持续翻滚（Binz 2014），无合作标识、无法主动稳姿
  - 自由漂浮**多臂**：部分臂捕获、其余臂辅助稳基/协同
  - 难处一句话：既要够到随目标共转的抓取点、又要匹配其线速度，还要在"手一动身子就晃"下完成

#### Slide 04 - 三重难点 + 研究现状缺口
- **Layout**: 上三栏难点卡（第三栏 accent 高亮）；下现状对比表 T1 + 红框"缺口"。dense。
- **Title**: 难在哪 · 别人差什么
- **Core message**: 三方向共同盲点是"默认目标 ω 完美"，没人问"ω 只能带噪估计时谁退化得更优雅、边界在哪"。
- **Content**:
  - 难点① 自由漂浮：动量守恒，臂动基座退 `v_b=−H_b⁻¹H_bm θ̇` → 固定基座 IK 失效
  - 难点② 目标翻滚：站点走圆弧、有线速度 `v=ω×r` → 纯反馈系统性滞后
  - 难点③（切入口）**ω 测不准**：在轨视觉/激光在线估计必带噪声/偏置/丢帧
  - 现状表 T1（行=Cao2022 / Wei2025 / MASR-LAPP / 本文；列=先验类型·是否预判目标运动·是否考虑 ω 噪声·成功判据·比较口径）
  - 红框缺口：估计-控制分离、带噪估计当真值；先验引导 RL 仍在完美信息下比"谁更准"

#### Slide 05 - 研究内容与三大创新 + 技术路线
- **Layout**: 上技术路线框图（图1，自绘横向流程）；下三创新卡横排 + 一行"评测方法学"托底。dense。
- **Title**: 做什么：三大创新 + 一条技术路线
- **Core message**: 五项内容压成三创新 + 一方法学；创新按贡献编号（一→三），方法按依赖自下而上讲（三→一→二）。
- **Content**:
  - 创新一（核心）不确定性隔离的三层先验引导残差架构 → 支撑头条"结构性鲁棒"
  - 创新二 稀疏捕获可训练化训练范式（持续交会判据 + BC 暖启动 + 稳定化 PPO + ω 域随机化）
  - 创新三（地基）物理正确的动量 GJM 协调先验 + 动态奇异处理
  - 托底：问题重构 / 公平同噪对比 = 评测方法学（支撑头条，不单列）
  - 过渡句：下面自下而上汇报 —— 先打地基，再搭架构与训练，最后给仿真核心结果与半物理预研

#### Slide 06 - 总体进度与完成情况
- **Layout**: 横向时间轴/甘特，7 阶段；右侧叠一句"方向修正基于实测数据"。dense。
- **Title**: 总体进度与完成情况
- **Core message**: 关键一次"基于数据的方向自我修正"（静态区 RL 无增益 → 转翻滚 + 含噪），降方向性风险。
- **Content**:
  - 25.09–10 文献+方向修正 → 11–12 四臂 MuJoCo 平台 → 26.01–02 真 GJM+架构 → 03–04 训练范式流水线打通 → 04–05 鲁棒性核心实验+机理 → 05–06 八类扰动+稳健边界 → 06–07 中期报告

### 第二部分：已完成的研究工作及结果（报告 第二章；自下而上）

#### Slide 07 - 2.1 动力学建模与仿真平台（基础）
- **Layout**: 左动量守恒/基座反作用示意 + 公式 f_base_reaction；右平台构型图(fig1)+ 观测要点。dense。
- **Title**: 2.1 自由漂浮动力学建模与四臂仿真平台
- **Core message**: 站点线速度增广（109 维观测）是后面"速度匹配"与"ω 噪声进入路径"两件事的共同根。
- **Content**:
  - 自由漂浮 freejoint 基座（无推进/反作用轮），零重力、初始零动量
  - 动量守恒导出基座反作用 `v_b=−H_b⁻¹H_bm θ̇`（式2-4，f_base_reaction）：基座越轻退行越剧烈
  - MuJoCo 四臂平台，锁顶部、双侧臂 12 关节，控制周期 0.02s
  - 基座固定 **250 kg**（真实卫星量级 + 地面气浮台模拟器客观质量）
  - 观测 109 维，关键增广 = 四站点线速度

#### Slide 08 - 2.1.3 物理正确的动量 GJM 协调先验【创新三·地基】
- **Layout**: 左公式链（f_true_gjm / f_projection）；右三重校验表 + GJM vs 投影误差条。dense。
- **Title**: 物理正确的动量广义雅可比（GJM）协调先验
- **Core message**: 真 GJM 由动量守恒消元得到，**根本不含 ω** —— 这是结构性鲁棒最深的数学根。
- **Content**:
  - 真 GJM `J_g=J_m−J_b H_b⁻¹H_bm`（式2-7，f_true_gjm）
  - 投影式 `J_t(I−J_b⁺J_b)`（f_projection）= 基座冻结近似，重基座一阶近似，基座越轻越发散 → 降为消融对象
  - DLS 阻尼伪逆 + 条件自适应增益（CAG）解病态臂不同步
  - 三重校验表：代数 ~1e-18 / 动量守恒 ~1e-5 / MuJoCo 实测 ~1e-16；投影开环误差 **9%–29%**

#### Slide 09 - 2.2 基座耦合扰动机理 + arm3 动态奇异【创新三·续】
- **Layout**: 左臂-基座-臂耦合环示意；右 arm3 条件数曲线 + 修复前后成功率。dense。
- **Title**: 基座耦合扰动机理与 arm3 动态奇异的暴露/消除
- **Core message**: 把地基做对不仅算得准，还让被投影近似掩盖的真实工程问题（动态奇异）显现并消除。
- **Content**:
  - 多臂耦合分离：自耦合（各臂 GJM 精确补）+ 臂间耦合（CTDE 全局 Critic 隐式消化）→ "分臂 GJM + 集中价值"的数学依据
  - 换真 GJM 后暴露 arm3 固有动态奇异（6D 条件数 ~940，被投影式掩盖）
  - 绕 x 轴重装 90° → 条件数恢复 ~120，四臂对接保持 **12/12 vs 锁顶 0/12**
  - 诚实补注：四臂优势目前在**静态对接**验证；翻滚捕获核心结果由**两条侧臂**完成

#### Slide 10 - 2.3.1 三层残差架构 + 不确定性隔离准则【创新一·核心】
- **Layout**: 整页架构图(fig2_architecture)，顶部动机一行、底部控制律一行；标注 ω 双路径（红实=前馈/蓝虚=观测）。dense。
- **Title**: 三层先验引导残差架构与"不确定性隔离"准则
- **Core message**: 按 ω̂ 进入控制回路的**路径**区分脆弱/鲁棒 —— 主控制主干不依赖 ω̂，这把"成熟组件融合"升级为"有准则的架构创新"。
- **Content**:
  - 动机：纯位置反馈滞后 ~ 站点线速度量级，8°/s+5cm 窗口下纯先验 **0% 捕获** → 必须预判 + 速度匹配
  - 层1 动量 GJM 先验（ω-free，主干）+ 层2 解析前馈 `p_aim=p_site+T(ω̂×r)`（f_aim）+ 层3 每臂去中心化 PPO 残差（有界 tanh、权重 ρ、两段门控 d≤0.2m）
  - 部署式 `a=a_GJM(p_aim)+ρ·δ(o)`（f_deploy）
  - 核心准则：ω̂ 实线进前馈瞄准点（脆弱）/ 虚线仅进观测（鲁棒）

#### Slide 11 - 2.3.3 持续交会判据 + 三阶段可训练化训练范式【创新二】
- **Layout**: 左判据定义 + fly-through/hold 时间线；右三段流水线 + 收敛曲线(fig_training_curve)。dense。
- **Title**: 持续交会判据与三阶段可训练化训练范式
- **Core message**: 严判据逼出前馈的 fly-through 原形；三类训练故障的统一修复是方法学贡献而非调参琐事。
- **Content**:
  - 持续交会判据：两侧臂**连续 5 步**同时满足 `‖e_p‖<5cm ∧ ‖e_v‖<5cm/s`（式2-21，f_criterion），远严于"瞬时碰一下"
  - BC 暖启动（克隆前馈，开箱即捕获 ~8°/s）→ 稳定化 PPO（修三类故障：门控破坏重要性比 / 价值尺度失配 / 熵塌缩；pi_lr=2e-5、reward_scale=0.05、KL 早停）→ ω 域随机化（抬高噪声尾部）
  - 实测：从零训学不动；不稳定化会 KL 爆炸毁掉 BC

#### Slide 12 - 🏆 2.4.1 头条：ω 噪声鲁棒性交叉（+ 公平同噪协议）
- **Layout**: 整页 HERO 图(fig_crossover_gauss) + 右下五方法小结果表 + 顶部"公平同噪协议"一行。breathing（头条单概念，慢讲）。
- **Title**: 头条结果：ω 噪声鲁棒性交叉
- **Core message**: 一条统计意义上判然分离的交叉曲线 —— 模型崩、学习稳；零噪持平说明鲁棒是额外获得、不以精度换取。
- **Content**:
  - 公平协议：ff 与 RL 残差消费**同一份带噪 ω̂**；纯先验结构上不依赖 ω̂；250kg/8°/s，eps=50 蒙特卡洛 + Wilson 95%CI；门控须严格复现
  - 结果：零噪打平 → ff 单调崩溃（frac=0.3 归零）→ ff+LPF 仅 ~42% 平台 → RL-clean frac=0.4 仍 64% → RL-DR 全程 ~98–100%
  - frac=0.4：ff+LPF CI[29%,56%] 与 RL-DR CI[89.5%,99.6%] **不重叠**（统计显著）

#### Slide 13 - 2.4.2 机理：结构性鲁棒（最强论点）+ ISS
- **Layout**: 左 ω 双路径放大对照（公式 f_amplify / f_residual_path）；右"干净训练即鲁棒"+ 进入路径消融小图。dense。
- **Title**: 机理：结构性鲁棒为何成立（ISS 印证）
- **Core message**: 比"域随机化让它鲁棒"更本质 —— 先把控制结构设计对，鲁棒性自带；DR 只是再抬尾。
- **Content**:
  - 脆弱路径：`Δp_aim=T(δω×r)`（式2-26，f_amplify）—— ω 噪声经提前量与抓取半径**线性放大**为系统性瞄准偏置
  - 鲁棒路径：`a=a_GJM(p_site)+ρ·δ(o)`（f_residual_path）—— 先验不含 ω、ω 仅经观测进有界残差 → 不放大
  - 证据①干净训练即鲁棒（RL-clean 从未见噪声已在 frac=0.4 达 64%）= 鲁棒来自结构
  - 证据②进入路径消融（同一 ω 估计：进控制律 vs 仅进观测）走向截然不同
  - ISS：标称闭环指数稳定；前馈噪声=加性偏置抬升稳态误差界，残差噪声=观测扰动被负反馈抑制
  - 预告 S14：这不是"闭环显然更好"——E9 将给出闭环反输给开环的反例

#### Slide 14 - 2.4.5 不确定性隔离判据：预测力 + 能力边界【C1 护城河】
- **Layout**: 左上八类总览表（成立/边界分色）+ 右上"判据三问"框 + 底部能力边界轴(fig_authority_boundary)。dense（多讲 0.5min）。
- **Title**: 判据的预测力与能力边界（八类预分类 + E9 留出）
- **Core message**: 判据先于数据二分、8/8 命中，还框住了连我们都没料到的 E9 反转 —— **能预测意外的，就不是 trivial**。
- **Content**:
  - 同基准（250kg/8°/s/持续判据，扰动仅污染控制器输入、真值不变）
  - 成立侧（幅值类·可被末端反馈观测）：自旋噪声 ff0/dr98；位姿 E3 13/87（+74pp）；半径 +20% E8 0/100（+100pp）；丢帧 E6 90/100（+10pp 弱）
  - 边界侧（失效/无增益）：基座惯量 E2 ≈0；执行器 E5 100/80（−20pp）；控制时延 E4 0/0；轻基座 E7 90/0（250kg 专项 OOD）
  - 🎯 E9 留出（预注册，新数据）：感知时延 1 步 → ff100/dr0（CI 不交叠）→ 推翻原预测、收紧判据：残差对**延迟**更脆
  - 能力边界轴：对"数值同步误差（数值错时间对）"有效，对"信息延迟（数值对时间错）"失效 —— 反馈能压住同步数值误差、压不住延迟

#### Slide 15 - 2.4.3/2.4.4 稳健性 + 多方法过程 + 架构消融
- **Layout**: 2×2 拼版（偏置 fig_crossover_bias / 跨速度 fig_robustness_speed / 多种子 fig_seed_reproducibility / 过程 failure_offpolicy 或 traj3d_noise）+ 消融小表。dense。
- **Title**: 稳健性边界与架构消融：封住全部退路
- **Core message**: 四个角度封住"换噪声模型/换速度/幸运种子/加滤波器/把前馈也加上"的全部退路。
- **Content**:
  - 偏置噪声：ff/ff+LPF 随常偏退化，RL-DR 维持；LPF 滤不掉 DC → 堵"只滤波就行"
  - 跨速度 6.5/7.5/8°/s 交叉均成立，交叉点随速度移动（噪声∝|ω|），物理自洽
  - 双独立种子：重训 DR 头条曲线几乎一致（最强档 49/50）→ 非幸运种子
  - 架构消融（表2-7）：前馈+RL 残差直接叠加=分布外组合反而劣化（0%/20%），证明残差是前馈的**替代**而非叠加

#### Slide 16 - 2.5 半物理验证体系设计与预研【新增】
- **Layout**: 左微重力平台选型对照（气浮台 vs 吊丝随动）；右闭环架构 + 迁移路线图。dense。
- **Title**: 半物理验证体系设计与预研
- **Core message**: 已给出可执行的平台指标、测试项与误差预算接口契约，不是空谈。
- **Content**:
  - 选型：气浮台为主（平面 3-DOF，复现"受力即漂移"）+ 吊丝随动重力补偿为辅（臂级多自由度）；闭环=传感感知—解算控制—伺服执行
  - 五项递进测试：基座反作用补偿 / 多臂同步(CAG) / 持续交会 / ω 噪声鲁棒半物理复现 / 仿真-半物理同口径对齐
  - 迁移路线：仿真严格化 → 域随机化 → 半物理 → 实物；已有 ω 域随机化为 sim-to-real 天然桥梁

### 第三部分：后期拟完成的工作及进度（报告 第三章）

#### Slide 17 - 后期工作 + 时间节点
- **Layout**: 左 5 条工作清单；右甘特时间轴。dense。
- **Title**: 后期拟完成的工作与进度安排
- **Core message**: "目标惯量未知场景"是把头条故事再推一层的计划性增量，不夸大为已完成。
- **Content**:
  - 论文主体 + 投稿 Acta Astronautica
  - 鲁棒性补充实验（提高蒙特卡洛 + 目标惯量未知场景 → 模型法/依赖目标模型估计器全失效，构造更强对比）
  - 半物理平台搭建与初步闭环
  - 多轴翻滚 + 四臂（侧臂捕获+顶臂稳基）在合适基座质量区间扩展
  - 实物方案设计与初步开展
  - 时间轴：26.07–08 定稿投稿+补充实验 → 09–12 半物理+多轴/四臂 → 27.01–05 实物初步+论文修订 → 27.06 送审答辩

### 第四部分：存在的困难与问题（报告 第四章）

#### Slide 18 - 困难与问题（主动框定为"研究边界"）
- **Layout**: 两栏：左技术难点/不确定性，右应对方向。dense。
- **Title**: 困难与问题：主动框定为研究边界
- **Core message**: 每条都说成"研究的边界"而非"缺陷"—— 主动框定，免被动挨问。
- **Content**:
  - 稀疏捕获探索难 + 残差训练稳定性（已用 BC+稳定化 PPO 解，扩难工况需重调）
  - 策略工况特化（250kg 专项，基座质量为研究边界非自变量）
  - sim-to-real 差距（运动学代理，未建接触/摩擦/间隙/延迟）
  - ω 噪声模型真实性（当前两类极端，真实为有色/相关/随几何变）
  - 算力受限（单核 → 蒙特卡洛/多种子规模受限）
  - 半物理保真度 + 多臂工程实现风险

### 第五部分：如期完成的可能性（报告 第五章）

#### Slide 19 - 完成可能性：有利条件 + 风险应对 + 结论
- **Layout**: 上三点有利条件卡；中风险-应对小表；下一句结论条。dense。
- **Title**: 如期完成全部论文工作的可能性
- **Core message**: 核心内容与头条已完成且具统计可信度，剩余为论文化/工程验证/能力扩展，具备按期完成可行性。
- **Content**:
  - 有利①核心理论与算法已闭环（建模→真GJM→三层架构→训练范式全验证）
  - 有利②核心结果统计闭环可复现（eps=50、关键档 CI 不重叠、第二噪声/多速度/独立种子均成立）
  - 有利③论文与平台/脚本/流水线已工程化可复用，边际成本低；④一次基于数据的方向自我修正降风险
  - 风险应对：分级验证（仿真硬化→半物理→实物，后段受限不动摇核心）；算力分阶段；扩展实验定位为拓展性成果不做强承诺

#### Slide 20 - 致谢 / Q&A
- **Closing impact**: 把核心论点收成一句"模型崩、学习稳；先把结构设计对，鲁棒自带"，留作评委记忆点；致谢导师与课题组 + Q&A。
- **Layout**: 上一句核心论点大字（hero）；中致谢；下 Q&A + 题目缩写。anchor。
- **Content**: 致谢导师齐乃明与课题组；恳请批评指正。（预期提问应答卡见讲稿，不上屏）

### 备份页（B，放 S20 之后，问到再翻）

#### Slide 21 - B1 头条 gauss 全档完整表
- **Layout**: 整页表：5 方法 × frac 0–0.4 成功率（cap/50）。dense。
- **Title**: 备份 B1 · 头条全档成功率（纯GJM/ff/ff+LPF/RL-clean/RL-DR × frac）
- **Core message**: 头条曲线背后的逐档原始数（table1_headline.csv）。
- **Content**: prior 全 0/50；ff 50→0（frac0.3 归零）；ff_lpf ~21/50 平台；rl_clean 50→32/50；rl_dr 50→49/50

#### Slide 22 - B2 八类扰动逐档明细 + Wilson CI
- **Layout**: 整页表：八类 × 方法 × 成功率 + 95%CI。dense。
- **Title**: 备份 B2 · 八类扰动逐档明细与 Wilson 置信区间
- **Core message**: 边界辨析的逐类原始数（含 E9）。
- **Content**: E1 自旋 / E2 基座惯量 / E3 位姿 / E4 时延 / E5 执行器 / E6 丢帧 / E7 轻基座 / E8 半径 / E9 感知时延，逐档 cap 与 CI

#### Slide 23 - B4 GJM 三重校验 + 投影误差
- **Layout**: 整页表：三重校验数值 + 投影 9–29% 误差。dense。
- **Title**: 备份 B4 · GJM 三重校验数值与投影开环误差
- **Core message**: 回应"GJM 真有用"——三重校验 ~1e-16 vs 投影 9–29%。
- **Content**: 代数闭合 ~1e-18 / 动量守恒 ~1e-5 / MuJoCo 实测 ~1e-16；投影式各臂开环误差 9%–29%

#### Slide 24 - B6 评测纪律前后 + 架构消融
- **Layout**: 左评测纪律前后对比（假性判负→修正满分）；右架构消融表2-7。dense。
- **Title**: 备份 B6 · 评测纪律与架构消融
- **Core message**: 回应方法学教训：门控严格复现前后，强策略从假性判负到满分。
- **Content**: 两段门控复现前后成功率对比；消融：纯 RL 残差标准架构 100%/100% vs 前馈叠加 0%/20%

---

## X. Speaker Notes Requirements
- 每页一个讲稿文件至 `notes/`，文件名匹配 SVG（如 `01_cover.md`）。
- 内容：上屏要点的展开口播 + 时长配速（封面20s、背景45s、难点1.5min、头条2min慢讲、S14 2min 等，总 ~15min）+ 过渡句 + Q&A 应答卡（S20 讲稿承载全部预期提问的标准答法，尤其"control 101 / ω 算时序吗 / 残差对时延更脆还能上真机吗"三问的精确措辞）。

## XI. Technical Constraints Reminder
- viewBox `0 0 1280 720`；背景用 `<rect>`；换行用 `<tspan>`；透明用 `fill-opacity`/`stroke-opacity`（禁 rgba）。
- 禁 `mask`/`<style>`/`class`/`foreignObject`/`textPath`/`animate*`/`script`/`@font-face`/`<g opacity>`；HTML 命名实体禁用（用 Unicode：— → ✓ ✗ ≤ × ω ρ δ Δ ‖ ∧）；XML 保留字转义（`&amp; &lt; &gt;`）。
- 嵌入图用 `<image>` + `preserveAspectRatio="xMidYMid meet"`（数据图/公式 no-crop）。
- swiss-minimal：rx=0、无阴影、无渐变；accent 仅单点出现。
