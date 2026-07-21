# 投稿前作战地图（Acta Astronautica）

> 来源：与审稿人视角的 Tier 1/2/3 缺口对照 + 战略决策。日期：2026-07-06。
> 用途：投稿前逐项攻坚的权威 check-list。每项标 [effort] / [risk if skipped] / 状态。

## 战略决策（已定）

- **ISS：走路 B（诚实降级）**，不做完整证明。理由：抵御 "control 101" 的主刀是 **E9**（predictive 而非 descriptive），比 Lyapunov 证书更 sharp；半严格 ISS 反而是弹药；同样时间投在 C1 叙事/Related Work 边际收益更高。
- **M1（Brandonsio head-to-head）：defer**，用极精细的 Related Work 正面区分 + 显式 future work 承认来防御。
- **保留 C1 "方法更强" 叙事**，但每句比较句都要通过 P4.1 审计。

---

## Phase 1 — 诚实性与措辞（0.5–1 天，纯写作，必做）

- [ ] **P1.1** 删所有"基座冻结混淆"指控性表述 → "we correctly implement momentum GJM and distinguish it from a base-frozen projection used in our earlier prototype, which we retain as an internal ablation." [30min] [risk: 学术诚信红线]
- [ ] **P1.2** 删所有无限定"首次" → "To the best of our knowledge, this is the first work to (i) enforce information-budget parity between analytical and RL baselines under isolated ω noise, and (ii) report a sustained-K robustness crossover with Wilson-CI non-overlap." [1h] [risk: novelty 红线]
- [ ] **P1.3** 全篇 "ISS" → "structural stability rationale" / "boundedness-based robustness argument" + "formal ISS proof left as future work." [30min] [risk: 声明不实]
- [ ] **P1.4** scope statement（Intro 末段 + Conclusion 首段）："single-axis principal-inertia tumbling target, mass ratio ≈ 0.63, kinematic-surrogate contact; multi-axis tumbling, inertia eccentricity, full contact dynamics = future work." [15min]
- [ ] **P1.5** 合成噪声 defensive statement（Method 噪声小节末）："amplitude-class perturbations at the structural level, not reproducing any specific sensor spectrum; anchoring to real telemetry = future work." [15min]
- [ ] **P1.6** 谓词形式化写法（Method）："deliberately keep the predicate at the qualitative-mechanism-plus-CI-significance level rather than a fixed numerical threshold; power demonstrated by 8/8 pre-registered hits + E9 self-refutation." [30min]

## Phase 2 — 最后一个便宜实验（0.5 天）

- [ ] **P2.1** m3：模型-clean / RL-noisy 对照。切 flag 复用 eval 代码。[0.5d] [payoff: C1 升级为数字化现象，量化"特权信息"价值——"even given clean ω (a privilege not available in practice), RL under noise matches/exceeds"]。**强烈建议做，全清单 ROI 最高。**
- 其他实验（m1/m2/M1/M2-A）全部 defer。

## Phase 3 — 主体写作（1–2 周）

- [ ] **P3.1** 重写 Intro 贡献段为三 bullet，顺序 **C2 → C1 → C3**（abstract 同）。C2 打头（最独特）。[1–2d]
- [ ] **P3.2** Related Work 写 Brandonsio 2023 正面区分（4 点差异 + 显式 future-work 承认 head-to-head 未做）。[0.5d]
- [ ] **P3.3** Method 单开一节 **Pre-Registered Falsification Protocol**：8 扰动分类规则 / 8/8 命中 / E9 时间戳(06-19 vs 06-22) / E9 docstring 原文(含 negative-result caveat) / E9 与 naive 预测不匹配 / 判据收紧。**全篇最强方法学贡献，要详尽。** [2–3d]
- [ ] **P3.4** Method 结构稳定性论证节（原 ISS 位置）：残差硬门控→输出有界；GJM 主干不依赖 ω→名义参考不变；观测通道吸收幅值扰动；时延不 isolable 因幅值→相位破坏因果假设。引 Khalil/Sontag 作思想家族引用。[1–2d]
- [ ] **P3.5** Results：每个数字的统计支持（Wilson CI、n、双噪声、跨速度、跨种子），杜绝 anecdotal。[2–3d]
- [ ] **P3.6** Problem Formulation：ω-noise / information-budget parity / sustained-K metric 作为被定义对象写清。[1d]
- [ ] **P3.7** Limitations 节（主动列 6 项）：head-to-head 未做 / ISS 未严证 / 噪声未 anchor / 单轴无偏心运动学代理 / PPO 三 fix 无独立 ablation / baseline 在 clean ω 上调。[0.5d]

## Phase 4 — 投稿前自检（1–2 天）

- [ ] **P4.1** C1 叙事审计：搜所有 "outperforms/beats/better than"，每句问"reviewer 说 why not Brandonsio 怎么回"，只能补实验的句子改弱。[0.5d]
- [ ] **P4.2** 3–4 页 self-review report（内部，模仿 major-revision response letter）。[0.5d]
- [ ] **P4.3** 最终 checklist：P1–P3 逐项打勾。[0.5d]

## 总工作量：约 2–3 周

---

## 事实弹药库（写作时直接引用，已核实）

- **E9 预注册铁证**：exp1–8 全 06-19，exp9 = 06-22（晚 3 天，文件系统时间戳）；`robustness_suite.py` L566 docstring 预写预测 + negative-result caveat。
- **E9 内容**：目标感知时延 sense_delay=3 步；naive 预测"感知侧→isolable，比 E4 更可隔离"；实测 ff 仍 100%、RL 残差崩 0%（n=15，与预测相反）。
- **公平协议**：单一 `env._w` 每步同时喂 ff-lead 与 obs-vpoint（eval_omega_noise.py 注释"A SINGLE noisy estimate feeds BOTH"）。
- **噪声**：$\hat\omega=\omega+\text{frac}\cdot|\omega|\mathcal N(0,1)$；双模型 = gauss(每步白噪) + bias(每回合常值)；frac 0→0.4；8°/s。
- **度量**：K=5，两臂同时 pos<5cm ∧ relvel<5cm/s，连续；Wilson 事件 = per-episode 是否出现≥连续 K 步 clean。
- **平台**：chaser 250kg(缩放自 400)、target 400kg、ratio≈0.63、box 半size 0.30、单轴 z、无偏心、无接触(contype=0)。
- **基线调优诚实点**：lead=2.0 在 **clean ω** 上扫(g1g2_leadsweep.out)；LPF alpha=0.8 **未调**(eval 注释"not tuned")。
- **BC 数据源**：脚本策略克隆解析 lead 前馈（train_bc_armactor.py）。
- **可复现**：seed=7000+k 固定；ckpt headline_s0/1/2；~7000s/30ep/~1.8e5 步/单核。

## 未决（需用户拍板）
- 开源代码/ckpt？
- m3 是否现在跑（建议：是）。
- LPF-alpha 扫描是否补（Tier2 建议，未进 Phase 1-4，可选）。
