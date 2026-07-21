# Acta Astronautica — Claim-Evidence Map (v2 · Path-2 repositioned)

> **用途**:动笔前的 gate 文档。把每个论点钉到具体证据文件,标出"已支撑 / 部分 / 未支撑 / 待跑",暴露承重墙缺口。在拍板前不写正文。
> **v2 重大改版(2026-06-05)**:主线从 v1 的"静态对接 · SAC 失败诊断 · 有界残差 SAC"**整体迁移**到 **Path 2 翻滚捕获**(对齐 [`path2_methods_deepdive.md`](path2_methods_deepdive.md) 与 [`path2_paper_draft.md`](path2_paper_draft.md))。
> **为什么迁**:静态对接方向已被实测关闭(prior 单独 100%、残差净有害、端到端 SAC 结构性崩溃,见记忆 `path2-rl-value-region`)。RL 的真实价值在**翻滚捕获**,已交付 +44% 能力边界结果。**v1 的 SAC 失败诊断不丢——降级为 Path 2 的"为什么不用 SAC"动机**(见 §6)。
> **数据核验基准**:`docs/results/*.out`、`utils/quad_arm_gjm_prior.py`、worktree `ppo_quad.py`、papers/Cao_2022。

---

## 0. 投稿就绪度判断(回答"加真机够不够一篇 Acta")

**一句话**:**方法新意已到 Acta 量级**(动量 GJM 纠正领域伪 GJM + 三层残差 + 模型/学习边界,强于/相当于 Cao 2022 这篇已在 Acta 的工作);**当前仿真证据偏薄的唯一硬伤是"捕获=零相对速度到达"的运动学代理(无接触/夹爪)**。**一台能验证"自由漂浮基座反作用 + GJM 协调"机制的气浮台实验,把它从"边缘/需强方法叙述"推到"稳妥接收"。**

| 维度 | 现状 | 加真机后 |
|---|---|---|
| 方法原创性 | ✅ 已够(GJM 纠错 + 三层 + 边界刻画,Cao/Wei 都没有) | ✅ 不变 |
| 理论 | 🟡 GJM 推导扎实;残差有界偏差保证待写(Gronwall) | 🟡 同 |
| 仿真验证 | ✅ 边界图 10 种子 + 基座质量扫描 + 诚实 limitation | ✅ 同 |
| **外部效度** | 🔴 **纯仿真 + 运动学代理抓取**(最大审稿靶) | ✅ **气浮台验证 GJM 机制 → 补上**(前提:验的是自由漂浮耦合,不是定基座臂跟踪) |
| 可比性 | ✅ 已改自相对提升 + cm/s 口径(免疫"目标不同") | ✅ 同 |

**真机实验的"有效性条件"(关键)**:必须验证**自由漂浮基座反作用 + GJM 协调**(气浮台 2–3D 微重力模拟 + 机械臂抓旋转目标),而**不是**固定基座臂跟转盘——后者验不到本文核心(动量 GJM)。**只要气浮台验的是"动臂→基座漂→GJM 补偿"这条链,就够 Acta。**

**即便加真机,仍须先关掉的硬伤**(见 §3):① exp1 "无 GJM 端到端 RL 学不动"干净复跑(证先验**很关键**——去掉就学不动;**不主张"逻辑必需"**);② exp2 "lead 扫描:任何 lead 都封不住 4.3 cm/s"(证 RL 是真·超越解析模型,不是赢一个没调好的基线);③ 把"运动学抓取代理 + 单轴 + 2 臂头条"如实写进 scope。

> 校准:Acta Astronautica ≈ 航天领域稳健期刊(非 Science/Nature),Cao 2022 同任务、同"零相对速度到达"抽象、基本纯仿真即被接收。所以**本工作即便不加真机也已是 Acta-borderline**;真机把 borderline→solid。

---

## 1. 重定位后的结构(Path-2 主线)

```
§1 Introduction
   - 在轨服务需先"抓住"翻滚失效卫星(国家级需求)
   - gap: 现有"先验+RL"抓翻滚 (a) 反应式、不预测目标运动 → 只能慢转;
          (b) "GJM 先验"实为固定基座 IK(伪 GJM),物理上错
   - 贡献 C1(物理正确动量 GJM + 动态奇异消除)
          C2(三层分层残差架构 + BC 暖启动 + 稳定化 PPO)
          C3(模型/学习能力边界:解析 4.3 → RL 6.2 cm/s,+44%)
          C4(诚实刻画:基座质量/多轴/cm-s 不变量/控制天花板)
          C5(气浮台验证 GJM 协调机制)

Part I — METHOD(最原创)
§2 Problem Formulation
   - 自由漂浮动力学 + 动量守恒 v_b = -H_b⁻¹ H_bm θ̇(承重推导)
   - 翻滚捕获任务 + 瞬时 clean 判据(d<5cm ∧ relvel<5cm/s)
§3 Momentum GJM Coordination Prior(创新一)
   3.1 GJM 推导 J_g = J_m - J_b H_b⁻¹ H_bm(由动量守恒)
   3.2 纠正伪 GJM J_t(I-J_b⁺J_b)(无惯量项=基座冻结)
   3.3 三重验证(代数 1e-18 / 动量 1e-5 / MuJoCo 速度 2e-16)
   3.4 arm3 固有动态奇异:发现(cond~940)→ 90°-x 重装 → 4 臂 12/12
   3.5 CAG 条件自适应增益
§4 Three-Layer Hierarchical Residual RL(创新二)
   4.1 三层主控制律 a = a_GJM(p_aim) + ρ·δ_RL
   4.2 层2 解析速度前馈 p_aim = p_site + T·(ω×r)
   4.3 层3 每臂去中心化 PPO 残差(CTDE)+ 压缩高斯 + 两段门控
   4.4 训练:BC 暖启动(克隆前馈)+ 稳定化 PPO(KL 早停,lr 2e-5)
   4.5 [动机子节] 为什么残差 PPO 而非端到端 SAC(并入 v1 的诊断)

Part II — RESULTS
§5 Model/Learning Capability Boundary(创新三 · 头条)
   5.1 边界图(主轴 cm/s,prior/ff/rl × 抓取点线速度,10 种子,单一通用策略)
   5.2 前馈为何封顶 4.3 cm/s(一阶 lead 曲率误差 ~O(ω²))
   5.3 RL 为何推到 6.2 cm/s(+44%,状态相关非线性预判)
   5.4 bulletproof:r 扫描(cm/s 不变量)+ v_EE_max(控制天花板非硬墙)
§6 Self-Relative Comparison(各方法 vs 自身基线,非跨平台绝对对标)
§7 Honest Characterization(基座质量扫描 / 多轴 limitation / 频率)
§8 Hardware Validation(气浮台;验 GJM 协调机制,明确 scope 不含 residual)
§9 Discussion & Limitations & Future Work
```

---

## 2. CLAIM-EVIDENCE 表

状态图例:✅ 已支撑 · 🟡 部分/需多种子CI · 🔴 未支撑/与数据冲突 · ⬜ 待跑/待提取

### Part I — Method:动量 GJM 协调先验(创新一)

| Claim | 证据文件 | 状态 | 备注 |
|---|---|---|---|
| C1-a 真动量 GJM `J_g=J_m−J_b H_b⁻¹ H_bm` 正确实现 | `utils/quad_arm_gjm_prior.py:103–121` | ✅ | 代码在,默认 gjm_mode="momentum" |
| C1-b 三重验证(代数 1e-18 / 动量守恒 1e-5 / MuJoCo 速度 2e-16) | `quad_arm_gjm_prior.py:92–95` + 验证脚本 | 🟡 | 数值在注释/记忆;**正文需把验证脚本与输出归档成图/表** |
| C1-c 伪 GJM=基座冻结;开环末端速度预测 GJM 1e-16 vs 投影错 9–29% | 开环预测对比脚本/数据 | 🟡 | 结论硬;**需把对比数据落成一张表**(随基座变轻误差增大) |
| C1-d arm3 动态奇异(cond~940)→ 90°-x 重装 → 4 臂真 GJM 12/12,锁顶 0/12 | 记忆 `gjm-is-projection-not-true`;`spacerobot_quadarm.xml` chasersat_base4 | ✅ | 两独立种子批;多臂必要性(静态)保留 |
| C1-e CAG 条件自适应增益 `scale_i=κ_i/κ_min` | `quad_arm_gjm_prior.py:235–254` | 🟡 | nominal 仅减步数;价值在扰动下,**消融待补** |

### Part I — Method:三层残差架构(创新二)

| Claim | 证据文件 | 状态 | 备注 |
|---|---|---|---|
| C2-a 三层主控制律 a=a_GJM+ρ·δ(残差参数化) | worktree `ppo_quad.py:385`;`eval_tumbling_boundary.py:60–70` | ✅ | 代码在 |
| C2-b 解析速度前馈 `p_aim=p_site+T·(ω×r)`,T=2.5 | `eval_tumbling_boundary.py:60–63` | ✅ | 闭式清楚 |
| C2-c 每臂 PPO 残差(31→6 压缩高斯)+ 全局 Critic(CTDE) | `ppo_quad.py:110–168` | ✅ | |
| C2-d BC 暖启动(克隆前馈 δ=(ff−prior)/ρ)很关键(去掉则从零学不动) | `train_bc_armactor.py:63–87`;记忆 `path2-tumbling-rl-result` | 🟡 | "开箱 8°/s,从零 PPO 平 ~−72 学不动"——措辞用"关键/学不动",非"必需"。**需把 from-scratch vs BC 收敛曲线归档** |
| C2-e 稳定化(pi_lr 2e-5 + reward_scale 0.05)防 KL 爆炸 | 记忆 `path2-tumbling-rl-result`(KL 14–29→0.1) | 🟡 | 有对照叙述;**需把两条 KL 曲线出图** |
| **C2-f GJM 先验很关键:去掉先验,端到端 RL 学不动(exp1)** | exp1 无先验 e2e run | 🟡 | 主张"去掉就学不动 + 样本高效",**不主张"逻辑必需"**(一个实验证不了)。当前无先验 e2e 退化(actFrac=0,ret 平 −109.3),还**不是干净演示**(记忆 `path2-boundary-metric-discipline`),须干净复跑 |

### Part II — Results:模型/学习能力边界(创新三 · 头条)

| Claim | 证据文件 | 状态 | 备注 |
|---|---|---|---|
| C3-a 边界图:prior 0/10 全程;ff 10/10 到 4.3 cm/s;RL 10/10 到 6.2 cm/s(10 种子,单一通用策略 `ppo_final_epoch30.pt`) | `docs/results/boundary3.out` | ✅ | **头条证据**,严格 clean 判据,已核验 |
| C3-b RL 平台内扩展 +44%(4.3→6.2 cm/s) | 同上 | ✅ | r 抵消的受控差值,免疫"目标大小" |
| C3-c cm/s 才是平台不变量(r 扫描:°/s 漂、cm/s 稳) | `bulletproof_envelope.py --mode r-sweep` | ⬜ | **已写脚本**,全量待跑(用户暂停烟雾测试) |
| C3-d 6.2 cm/s 是控制天花板非运动学硬墙(v_EE_max≈67 cm/s,占 9%) | `bulletproof_envelope.py --mode vmax` | 🟡 | 烟雾测试已得 67 cm/s;**需正式多种子跑确认** |
| C3-e "超越模型"=超越一阶 lead(调 lead 也封不住 4.3 cm/s) | exp2(lead 扫描) | ⬜ | **承重缺口**,使"RL beyond model"无懈可击 |
| C3-f RL 是快带专家(慢区 0/10,与前馈互补不重叠) | `boundary3.out` | ✅ | 训练带 ω∈[0.14,0.20];诚实写"互补" |

### Part II — Results:诚实刻画 + 对比 + 硬件(创新四 / 五)

| Claim | 证据文件 | 状态 | 备注 |
|---|---|---|---|
| C4-a 基座质量扫描:重基座扰动本就小(400kg~1.8°),轻基座升(25kg 3.5°、12kg 7.15° 且 GJM 0/6) | `docs/results/basemass.out` | ✅ | 把"降扰动弱"写成结果而非短板 |
| C4-b 多轴翻滚泛化失败(z→tilt/diag 全 0/8) | `docs/results/supp.out` B | ✅ | **明确 limitation**,不声称已解决 |
| C4-c base-disturbance:RL 不降扰动(prior 1.71°→RL 1.85°@8°/s) | `docs/results/supp.out` A | ✅ | 据此把"顶臂稳基座/4 臂翻滚"划为 future work |
| C5-a 自相对提升:Cao 先验 reaching 0%→100%;自承"不预测目标运动",3.44°/s 失稳 | `papers/Cao_2022...pdf` Table 1 + §6 | ✅ | 原文可引;机制对照(我们补预测+学习) |
| C5-b 自相对提升:Li&Chen(IFAC)2025 改进 PPO vs 基础 PPO | `papers/1-s2.0-S240589632502138X-main.pdf` | ⬜ | **待提取**具体数;注:draft 称"Wei",仓内实为 Li&Chen,命名待统一 |
| C5-c 硬件:气浮台验 GJM 补偿基座耦合 | 气浮平台(~20 天后) | ⬜ | 3 条件×5 试次,验 prior 机制,scope 不含 residual |

---

## 3. 承重墙缺口(按优先级 · 决定能否投稿)

1. **🟡→⬜ C2-f exp1 干净复跑(去掉 GJM 先验 → 端到端 RL 学不动)** — 创新二动机的地基:**主张"去掉就学不动 + 样本高效",不主张"逻辑必需"**。当前无先验 e2e 退化(actFrac=0)还不是干净演示。**最高优先,本机可跑**(worktree `launch_ppo_tumbling.py --prior-gain 0`,看回报曲线是否平、捕获是否 0)。
2. **⬜ C3-e exp2 = lead 扫描(给解析模型"最好的一枪")** — 头条说"前馈封顶 4.3 cm/s,RL 到 6.2"。审稿人会问:**会不会只是 lead=2.5 没调好?换个 lead 前馈也能到 6.2?** exp2 就是把前馈的预瞄时长 `T_lead` 扫一遍(如 1.0/1.5/2.0/2.5/3.0/4.0/5.0 s,甚至逐 ω 取最优),记录**所有 lead 里最好的前馈**能捕到多少 cm/s。
   - 若**最好的前馈仍封顶 ~4.3 cm/s** → "RL 超越的是模型本身,不是没调好的基线",头条无懈可击;
   - 若**某个 lead 也到 6.2** → 头条要改口("RL 免调参/在线达到解析最优"之类),**所以这个实验可能反转结论,必须诚实跑**。
   本机可跑(`eval_tumbling_boundary.py` 把 `--lead` 改成网格循环)。
3. **⬜ C3-c r 扫描** — 证 cm/s 不变量,把"目标大小依赖"从软肋转鲁棒性。`bulletproof_envelope.py --mode r-sweep`,已写,本机可跑。
4. **🟡 C3-d v_EE_max 正式跑** — 确认控制天花板(支撑"上墙探测"有空间)。`bulletproof_envelope.py --mode vmax`,烟雾已得 67 cm/s。
5. **🟡 C1-b/C1-c/C2-d/C2-e 归档成图表** — 三重验证、开环预测对比、BC 收敛、KL 对照,目前多在注释/记忆,**正文要落成图/表**。
6. **⬜ C5-b Li&Chen 自身基线数值** — 从该 IFAC 论文图/表提取。
7. **⬜ C5-c 硬件** — ~20 天后,气浮台 3 条件(验 GJM 机制)。

---

## 4. 由数据触发的事实修正(正文严禁出现的错误)

- ❌ "可捕获翻滚速度 3°/s→11.5°/s,3.5× vs Cao" → ✅ **平台内受控 +44%(抓取点线速度 4.3→6.2 cm/s,r=0.31m)**;跨论文改自相对提升(§6),不做跨平台绝对对标
- ❌ 以"转速 °/s"作跨论文 claim → ✅ **主指标 cm/s 并标 r**(°/s 平台相关,v=ω·r)
- ❌ "四臂翻滚捕获(必要性)" → ✅ **头条是 2 侧臂**;4 臂必要性目前**只在静态对接**成立(12/12 vs 锁顶 0/12);4 臂翻滚为 future work
- ❌ "纯先验在慢区可成功"(源自 band.out 较松指标) → ✅ **严格 clean 判据下纯先验全程 0/10**(记忆 `path2-boundary-metric-discipline`)
- ❌ "RL 降基座扰动" → ✅ **RL 不降扰动**(prior 1.71°→RL 1.85°);据此划界顶臂稳基座为 future work
- ⚠️ 控制频率:draft §7 写 2.5 Hz,代码 `timestep 0.001 × n_substeps 20 = 0.02s`(名义 50 Hz);**投稿前统一口径**
- ⚠️ "捕获"= 零相对速度到达的**运动学代理**(无接触/夹爪),与 Cao/Wei 一致——**须如实写进 scope**,勿暗示已含抓取物理

---

## 5. 标题候选(Path-2,前置"物理 GJM + 边界")

1. *A Momentum Generalized-Jacobian Coordination Prior and Hierarchical Residual Learning for Free-Floating Multi-Arm Capture of Tumbling Targets*
2. *Where the Model Suffices and Learning Must Take Over: A Capability Boundary for Free-Floating Tumbling-Target Capture*
3. *Correcting the Pseudo-Generalized-Jacobian: Physically-Consistent Coordination Prior plus Residual RL Extends the Tumbling-Capture Envelope*

> 共同点:物理正确 GJM / 能力边界在前,residual learning 作为"extends the envelope"跟随。

---

## 6. v1→v2 变更说明(旧工作去哪了,不丢)

| v1(静态对接 · SAC 诊断) | v2 去向 |
|---|---|
| F1/F2/F3 三 fork(SAC vs PPO 等) | **作废**——方向已定:Path 2 翻滚捕获 + on-policy 残差 PPO |
| §3 Why Off-Policy SAC Fails(Q-loss 1453、α→0.03、熵崩溃) | **降级为 §4.5 动机子节**"为什么残差 PPO 而非端到端 SAC";诊断数据仍可引为"端到端 RL 在自由漂浮下不可行"的佐证 |
| 有界残差 SAC(rl_weight 0.02–0.04 ramp) | **作废为头条**——静态对接残差净有害;Path 2 用 BC 暖启动 + 稳定化 PPO 残差 |
| §5 稳定性(Gronwall 有界偏差) | **保留**为 Path 2 §5 候选(残差 ‖δ‖≤ε 有界偏差,声明"RL 安全") |
| §7.1 GJM vs Fixed-IK(Fixed-IK 全 0%) | **保留并升级**为 C1-c(开环预测 GJM 1e-16 vs 投影 9–29%) |
| §8 硬件(气浮台) | **保留**为 C5-c |
| 事实修正(gain≤1.0 相变等) | 静态对接相关项**归档**;Path 2 用 §4 新表 |

> v1 全文由 git 历史保留;如需把"SAC 失败诊断"单独成第二篇(诊断向),其证据(κ=1748、Q-loss 1453、>10⁴ eval 0%)仍完整,可另起 claim-evidence。当前建议:**先集中出 Path-2 这一篇**。
