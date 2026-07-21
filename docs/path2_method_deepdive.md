# Path 2 论文写作思路:先验引导残差 RL 的翻滚捕获 · 及其对 ω 估计噪声的鲁棒性

> 目的:把"我们到底在用什么方法、每个组件的数学原理、论文的核心贡献与故事线"一次讲透,作为论文写作的技术底稿。
> 所有公式都对应到本仓真实代码(标注文件:行),不是论文式的事后包装。
> 日期:2026-06-07(v2,按当前研究方向重写)。语言基调:**成熟组件 + 正确实现 + 诚实的受控对比结论**,不 overclaim。
>
> **⚠️ 头条已更新(必读)**:早期版本的头条是"把可捕获包络推到 11.5°/s(3.5×)"。该结论**已被推翻并废弃**——RL 不能稳定复现包络外推,且调好提前量的解析前馈本身就能到 11.5°/s(记忆 `path2-headline-overturned`)。**现在的头条 = ω 估计噪声下的鲁棒性交叉**(见 §9):完美信息下模型法与 RL 打平,信息带噪后模型法崩溃、RL 鲁棒。本文据此定位为**特定双臂捕获场景(固定 250 kg 基座)下的受控对比研究**,不卖跨论文绝对倍数、不把基座质量作为泛化变量(记忆 `basemass-framing-discipline`)。

## 论文三大创新点(写作主线)

| 创新 | 一句话 | 支撑 |
|---|---|---|
| **一·问题重构** | 把"RL 能否超越模型控制"重构为**有噪传感下的鲁棒性交叉**:拿掉模型法的"特权信息"(真实 ω),给两者**同一份带噪 ω**,在真实传感局限下公平比较 | §9.1 交叉曲线 |
| **二·结构性鲁棒(机理)** | RL 的鲁棒**源于控制结构**——动量 GJM 位置先验**不显式依赖 ω**,ω 仅经观测进入、残差不放大它;而解析前馈把 ω 烤进瞄准点,天生脆弱。故干净训练(没见过噪声)即鲁棒 | §2、§3、§9.2 |
| **三·持续抓取 + 域随机化** | 用严格的**持续抓取**判据(连续 5 步达标,把"擦一下"挡在门外)定义任务;在结构性鲁棒之上,**域随机化**训练把高噪声尾部进一步抬到满分 | §4、§9.3 |

> 写作顺序建议:§1(为什么自由漂浮难)→ §2(动量 GJM,创新二的结构地基)→ §3(三层残差架构)→ §4(持续抓取任务与奖励)→ §5–6(算法与暖启动)→ **§9(头条:鲁棒性交叉 + 三创新落地)** → §7(为什么适配)→ §8(诚实定位)。

---

## 0. 系统与符号

物理引擎 MuJoCo(`mujoco_py`),广义坐标 `qpos`、广义速度 `qvel`。自由度布局(`nv` 维 `qvel`):

| 段 | DOF | 说明 |
|---|---|---|
| 基座 `chasersat:joint` | 0–5 | 自由漂浮基座的 6-DOF freejoint(3 平移 + 3 转动) |
| 4 条臂 `arm{,1,2,3}` | 6–29 | 每臂 6 个转动关节,共 24 |
| 目标星 `targetsat:joint` | 30–35 | 被抓目标的 freejoint(翻滚) |

- **执行器是速度伺服**:动作 = 各关节期望角速度(rad/s),不是力矩。这点决定了"先验输出关节速度"是自然的。
- **重力关闭**(在轨自由漂浮);**基座无固定**(手一动,基座反作用就晃)——这是与固定基座机械臂的根本区别,也是 GJM 的全部意义所在。
- 关键符号:$\theta\in\mathbb R^{6}$ 单臂关节角,$\dot\theta$ 关节角速度;$v_b\in\mathbb R^6$ 基座空间速度(线+角);$x\in\mathbb R^6$ 末端位姿;$\dot x$ 末端空间速度(twist)。

---

## 1. 自由漂浮动力学与动量守恒(为什么不能用固定基座 IK)

固定基座机械臂:$\dot x = J(\theta)\,\dot\theta$,基座不动,Jacobian 只看关节。
自由漂浮:基座会因为臂的运动而反向平移/转动,所以末端速度是**臂 + 基座**两部分:

$$\dot x \;=\; J_b\,v_b \;+\; J_m\,\dot\theta \tag{1}$$

其中 $J_b=\partial x/\partial(\text{base dof})$ 是末端 Jacobian 的基座 6 列,$J_m$ 是该臂的 6 列([quad_arm_gjm_prior.py:118-120](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L118-L120))。问题:$v_b$ 未知。

**用动量守恒消掉 $v_b$。** 系统广义动量 $= M\dot q$,其中 $M$ 是系统质量矩阵。对 floating-base 系统,**基座那 6 行的广义动量恰好等于整个系统的空间动量(线动量+角动量)**。于是把 $M$ 按"基座 / 该臂"分块:

$$
\underbrace{M[\text{base},\text{base}]}_{H_b\,(6\times6)}\;v_b
\;+\;
\underbrace{M[\text{base},\text{arm}]}_{H_{bm}\,(6\times6)}\;\dot\theta
\;=\; p_{\text{base}} \tag{2}
$$

- $H_b$ = 锁定/复合刚体基座惯量(把整机当作绕基座的复合刚体);
- $H_{bm}$ = 基座–臂耦合惯量(臂动起来给基座多少动量);
- 取自 `mj_fullM` 的对应分块([quad_arm_gjm_prior.py:103-117](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L103-L117))。

**初始动量为零**($p_{\text{base}}=0$,在轨静止释放),解出基座反作用速度:

$$\boxed{\,v_b \;=\; -\,H_b^{-1}H_{bm}\,\dot\theta\,} \tag{3}$$

> 物理意义:臂往一个方向甩,基座往反方向退,退多少由两者的惯量比决定。基座越轻,$\|H_b^{-1}H_{bm}\|$ 越大,反作用越剧烈。

---

## 2. 广义雅可比 GJM(Umetani–Yoshida 1989)——推导 + 代码 + 诚实定位

### 2.1 主结果

把 (3) 代回 (1):

$$
\dot x = J_m\dot\theta + J_b\big(-H_b^{-1}H_{bm}\dot\theta\big)
= \underbrace{\big(J_m - J_b H_b^{-1}H_{bm}\big)}_{\textstyle J_g}\;\dot\theta
$$

$$\boxed{\,J_g \;=\; J_m \;-\; J_b\,H_b^{-1}H_{bm}\,}\qquad \dot x = J_g\,\dot\theta \tag{4}$$

这就是**自由漂浮广义雅可比(Generalized Jacobian Matrix)**,Umetani & Yoshida 1989 的标准结果。代码逐字对应([quad_arm_gjm_prior.py:121](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L121)):
```python
return J_m - J_b @ np.linalg.solve(H_b, H_bm)
```
它把"基座反作用"通过系统惯量折叠进了一个 $6\times6$ 矩阵:给定想要的末端速度 $\dot x_\text{des}$,解 $\dot\theta = J_g^{+}\dot x_\text{des}$ 就能在**承认基座会动**的前提下得到正确的关节速度。

**正确性**(本仓三重验证):代数恒等 1e-18、零动量守恒 1e-5、MuJoCo 实测末端速度 vs $J_g\dot\theta$ 2e-16。

### 2.2 投影式 $J_t(I-J_b^+J_b)$ 为什么是"基座冻结"近似(不是 GJM)

旧代码里还有一个 `compute_gjm`([:67-75](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L67-L75)):
$$J_G^{\text{proj}} = J_t\,(I - J_b^{+}J_b)$$
这里 $J_b$ 是**基座本体(chasersat)的 Jacobian**。基座本体的空间速度只由它自己的 freejoint 决定,所以 $J_b$ 只有基座那 6 列非零、臂列全零。于是 $J_b^+J_b$ 是投到"基座 DOF 子空间"的投影,$(I-J_b^+J_b)$ 把基座列清零 ⟹ $J_t(I-J_b^+J_b)$ 等价于**把基座焊死后的固定基座臂 Jacobian**。它**完全没有惯量项 $H$**,即默认基座不退。

- 重基座($400$ kg):反作用极小,投影 ≈ GJM(basemass.out:基座扰动 1.14° vs 1.16°);
- 轻基座:反作用变大,二者发散(开环末端速度预测误差 9–29%,随基座变轻增大)。

> **这是物理,不是 bug**:投影忽略反作用,GJM 包含反作用;只有基座无限重时二者才收敛。

### 2.3 ⚠️ 关于"真伪 GJM"的诚实定位(请确认)

**结论:不存在"领域用伪GJM、我们发明真GJM"这种事,应当从论文里去掉这个 overclaim。** 理由:
1. **GJM 是 35 年的成熟教科书方法**(Umetani–Yoshida 1989)。我们是"正确实现并使用"它,不是发明。
2. 项目早期把"投影式(基座冻结近似)"挂了"GJM"的名字,后来换成动量式 (4) —— 这是**我们自己代码内部的一次实现纠错/换实现**,不是对外部文献的纠正。
3. 因此:
   - ✅ 可保留:"自由漂浮下必须用含惯量耦合的 GJM(4),固定基座 IK 在轻基座/快动态下系统性偏差(投影 vs GJM 的 9–29% 是其量化)"——这是正确的方法论陈述。
   - ❌ 应删除:"Cao 等用的是伪GJM、物理上错了、我们把地基做对"这种把成熟方法包装成自研创新的话术。
   - 把投影式降级为**消融对照**(展示"基座冻结近似何时失效"),而不是"被我们纠正的错误方法"。

> 这与你对论文的手改方向一致(已剥掉"真/伪")。**真正的创新点应落在:三层残差架构 + BC暖启动稳定化 + 把可捕获包络推到 11.5°/s 的边界刻画**,而不是 GJM 本身。

### 2.4 GJM 逆解:阻尼伪逆 + 6D 姿态误差 + CAG

先验要的是"给定目标位姿 → 关节速度"。用**阻尼最小二乘伪逆**(避免奇异处爆炸)([:62-65](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L62-L65)):

$$J^{+}_\lambda = J^\top\!\big(JJ^\top + \lambda I\big)^{-1},\qquad \lambda=10^{-3}$$

期望末端速度 = 比例反馈($P$ 控制),位置项 + 姿态项([:193-211](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L193-L211)):

$$
v_\text{pos}=k\,(p_\text{goal}-p),\qquad
v_\text{ori}=k\cdot\tfrac12\!\begin{bmatrix}R_{21}-R_{12}\\ R_{02}-R_{20}\\ R_{10}-R_{01}\end{bmatrix}_{R=R_\text{goal}R^\top}
$$

其中姿态误差用 $R_\text{err}=R_\text{goal}R_\text{cur}^\top$ 的反对称部分(轴角近似)。然后 $\dot\theta = J_{g,\lambda}^{+}\,[v_\text{pos};v_\text{ori}]$,gain $k=2.0$。

**CAG(条件自适应增益,Condition-Adaptive Gain)**([:235-254](../.claude/worktrees/stage1-fixed-base-reach/utils/quad_arm_gjm_prior.py#L235-L254)):各臂 GJM 条件数 $\kappa_i$ 不同,病态臂收敛慢。令

$$k_i = k\cdot\frac{\kappa_i}{\min_j \kappa_j}$$

最良态臂增益为基准,病态臂按条件数比例提速,让四臂同步收敛。

---

## 3. 三层控制架构(模型打底 → 前馈衔接 → 学习突破)

最终下发动作(单臂 6D,逐臂拼成侧臂 12D / 全 24D):

$$\boxed{\;a \;=\; \underbrace{a_\text{prior}(o)}_{\text{层1: GJM反馈}} \;+\; \underbrace{w_\text{rl}}_{\le\,0.4}\cdot \underbrace{\delta(o)}_{\text{层3: RL残差}}\;},\qquad
\delta = \tanh(\mu_\phi(o))\cdot 2.0 \tag{5}$$

([ppo_quad.py:384-388](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L384-L388))。前馈(层2)不是一个独立加项,而是**改变层1的瞄准点**(见 3.2)。

### 3.1 层1 — GJM 反馈先验(管大局)

就是第 2 节:闭环把末端拉向当前抓取点。**纯反馈、无视界**——目标静止时够用,目标快速翻滚时必然滞后(末端追的是"现在"的点,等够到时点已经转走了)。这正是边界图里"纯先验严格抓取窗口全程 0/10"的原因。

### 3.2 层2 — 解析速度前馈(抵消跟踪滞后)

抓取点固定在翻滚目标表面,随目标走圆弧。其线速度(运动学):

$$v_\text{point} = \omega \times r,\qquad r = s - c\ (\text{抓取点相对目标质心}) \tag{6}$$

([tumbling_capture_wrapper.py:66](../.claude/worktrees/stage1-fixed-base-reach/tumbling_capture_wrapper.py#L66))。**前馈 = 不瞄准当前点,而瞄准"提前量点"**:

$$p_\text{lead} = s + \ell\cdot v_\text{point},\qquad \ell=2.5\ (\text{lead time}) \tag{7}$$

([train_bc_armactor.py:61](../.claude/worktrees/stage1-fixed-base-reach/train_bc_armactor.py#L61))。把 (7) 当作 GJM 先验的目标位置,就得到"预判式"动作 $a_\text{ff}=\text{prior}(p_\text{lead})$。物理直觉:打提前量,像接飞盘要跑到飞盘**将到**的位置。这是个**纯解析、无学习**的层,但它有上限——$\ell$ 固定、忽略动力学滞后与基座耦合的二阶效应,所以在 ~8°/s 以上失效(边界图 ff 在 9.2°/s 掉到 0/10)。

### 3.3 层3 — 每臂 RL 残差 + 两阶段门控

残差 $\delta$ 只学"前馈够不到的那一截":时机、速度精配。两个关键设计:

**(a) 残差有界**:$\delta=\tanh(\mu)\cdot2.0$,且 $w_\text{rl}=\min(1-w_\text{prior},\,0.4)$。所以 RL 最多贡献 $\pm0.8$ rad/joint,**先验永远是主干**,RL 不能把策略带飞([ppo_quad.py:336](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L336))。

**(b) 两阶段门控**:RL 只在末端已经接近目标($d\le0.2$ m)时才开启,远处纯先验接近([ppo_quad.py:357](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L357)):

$$
a=\begin{cases} a_\text{prior}+w_\text{rl}\,\delta(o), & d\le0.2\,\text{m (精配阶段)}\\[2pt] a_\text{prior}, & d>0.2\,\text{m (接近阶段)} \end{cases}
$$

理由:远处 RL 没有有用信号(动作空间太大、奖励太稀),让成熟的先验做粗接近;RL 把算力全花在"最后一掌"的同步上。
> 注:正是这个门控让"无先验端到端"退化——没先验则末端永远到不了 0.2 m,RL 永不开启(actFrac=0)。干净的端到端对照必须关掉门控(我们的 exp2 修正即此)。

---

## 4. 任务与奖励(翻滚目标 + Wei 2025 风格塑形)

**平台条件**:追踪星基座质量**固定 250 kg**(本研究的固定实验条件,非泛化变量)。每个 episode:目标星绕轴 $\hat n$ 翻滚;两侧臂(arm0→dock_left, arm1→dock_right)要在可达窗口内**位置 + 速度同时**对上随之旋转的抓取点。奖励([tumbling_capture_wrapper.py:116-124](../.claude/worktrees/stage1-fixed-base-reach/tumbling_capture_wrapper.py#L116-L124)):

$$
R = w_p R_\text{pos} + w_o R_\text{ori} + w_v R_\text{relvel} + w_b R_\text{base} + w_m R_\text{manip} + R_\text{bonus}
$$

| 项 | 公式 | 权重 | 作用 |
|---|---|---|---|
| $R_\text{pos}$ | $-\overline{\lVert p_\text{tip}-s\rVert}$ | 1.0 | 位置对准 |
| $R_\text{ori}$ | $-\overline{(1-\lvert \hat t\cdot\hat d\rvert)}$ | 0.3 | 工具轴指向 |
| $R_\text{relvel}$ | $-\overline{\lVert \dot p_\text{tip}-v_\text{point}\rVert\cdot\mathbb 1[d<0.15]}$ | 0.5 | **速度匹配**(只在贴近时触发,避免硬撞) |
| $R_\text{base}$ | $-(\text{att}^\circ/10 + \text{drift}/0.05)$ | 0.1 | **基座扰动抑制**(Wei R0) |
| $R_\text{manip}$ | $-\text{clip}(\kappa/50,0,2)$ | 0.05 | 远离动态奇异 |
| $R_\text{bonus}$ | $+10$ if `clean` | — | 抓取窗口事件奖励 |

**瞬时干净判据 `clean`**([:122](../.claude/worktrees/stage1-fixed-base-reach/tumbling_capture_wrapper.py#L122)):

$$\text{clean} = \big[\,(d_0,d_1)<0.05\,\text{m}\,\big]\ \wedge\ \big[\,(v_0,v_1)<0.05\,\text{m/s}\,\big]\quad(\text{两臂同时})$$

即"位置 5cm 且 相对速度 5cm/s 同时达标"。

**成功判据 = 持续抓取(sustained hold,本研究采用)**:要求 `clean` **连续 $K=5$ 步成立**才算捕获成功(`train_hold` 开启 `done=False`、奖励持续抓取;评测用 `--hold-k 5`)。这比"瞬时碰一下"严格得多,也是把解析前馈逼出原形的度量——**前馈能瞬时穿过抓取点却保持不住**(瞬时判据下 10/10、持续判据下 0/10 的"飞掠"现象,记忆 `rl-hold-training-setup`)。本文所有结果用持续判据。
> $R_\text{relvel}$ 的门控 $\mathbb 1[d<0.15]$ 很关键:远处不罚速度差(否则会教策略原地不动以"匹配零速"),只在贴近时要求零相对速度——这正是"软抓取"的物理。

---

## 5. RL 算法:MARL-PPO 残差(CTDE)

### 5.1 结构:每臂 actor + 中心 critic(MAPPO 式)

- **去中心化执行**:每条侧臂一个高斯策略 `ArmActor`(31D 局部 obs → 6D 残差),只看自己的 31 维(基座位姿 + 本臂关节/末端/目标/$v_\text{point}$)([ppo_quad.py:53-84,110-126](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L53-L84))。
- **集中训练**:单个 `ValueNet`(109D 全局 obs → 标量 $V(s)$)([:156-168](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L156-L168))。
- **为什么中心 critic**:自由漂浮下一臂动会通过基座扰动影响另一臂,各臂回报互相耦合 ⟹ 用全局状态估值才无偏(CTDE 的标准动机)。

### 5.2 tanh 压缩高斯 + log-prob 校正(推导)

策略 $\pi_\phi(\cdot|o)=\mathcal N(\mu_\phi(o),\sigma)$,采样 $u\sim\mathcal N$,经 $a=\tanh(u)\cdot c$($c=2$)压到有界。tanh 改变密度,log-prob 要加 Jacobian 校正([:128-143](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L128-L143)):

$$
\log\pi(a|o) = \sum_i\Big[\log\mathcal N(u_i;\mu_i,\sigma_i) - \log\big(1-\tanh^2 u_i\big)\Big]
$$

代码用数值稳定形式 $\log(1-\tanh^2u)=2\big(\log2 - u - \text{softplus}(-2u)\big)$(SAC 同款)。$\log\sigma$ 初始 $-1.5$($\sigma\approx0.22$),且 **$\log\sigma$ 用 10× 学习率**单独优化([:279-291](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L279-L291)),让熵能收敛。$\mu$ 末层权重/偏置**初始化为 0**([:117-118](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L117-L118)) ⟹ 训练开局 $\delta\approx0$,动作≈纯先验,平滑起步。

### 5.3 GAE + PPO-clip(公式)

优势用 GAE($\gamma=0.99,\lambda=0.95$)([:173-184](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L173-L184)):

$$
\delta_t = r_t + \gamma V(s_{t+1})(1-d_t) - V(s_t),\qquad
\hat A_t = \sum_{l\ge0}(\gamma\lambda)^l\,\delta_{t+l}
$$

策略用裁剪信赖域目标(优势按 batch 标准化),$\rho_t=\exp(\log\pi_\phi - \log\pi_{\phi_\text{old}})$:

$$
L^{\text{clip}} = \mathbb E\Big[\min\big(\rho_t\hat A_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big],\quad \epsilon=0.2
$$

总损失 $L=L^\text{clip}+0.5\,L^\text{VF}-\beta\,\mathcal H$,$L^\text{VF}=\text{MSE}(V,\text{return})$,熵系数 $\beta=5\!\times\!10^{-4}$([:533](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L533))。**KL 早停**:batch KL > 3×target 或 epoch 均值 > target(0.1)即停([:507-547](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L507-L547)),梯度裁剪 0.5。

### 5.4 三个让它真能训起来的工程修复(诚实记录)

这些是"组合成熟组件"里真正花功夫的地方,值得在方法里讲:

- **H2(门控破坏重要性比)**:两阶段门控使非激活步 $\delta=0$、$\log\pi_\text{old}=0$,若把这些步计入 PPO,$\rho=\exp(\text{new}-0)\approx30\times$,KL 爆表、每个 batch 触发早停 ⟹ 策略永不更新。**修复**:policy loss 与 KL 只在激活步(mask=1)上算;value 仍在所有步上学([:489-528](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L489-L528))。
- **H3(value 尺度失配)**:env 奖励含 +10 事件项,原始回报 ~$10^3$,vf_loss ~$10^5$,价值基线失效、GAE 退化为高方差 MC。**修复**:`reward_scale` 把奖励缩进 GAE 使 return ~O(10),只动价值目标尺度,优势归一化后策略不受影响([:404-447](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L404-L447))。
- **log_std 10× LR**:否则熵不动,探索塌缩。

---

## 6. BC 暖启动(克隆解析前馈)

从零 PPO 在这个稀疏任务上探索不到捕获(`clean` 是 5cm×5cm/s 的针眼)。所以**先用监督学习把 actor 克隆成解析前馈**,再 PPO 微调。

由部署式 (5) $a_i=a_{\text{prior},i}+w_\text{rl}\delta_i$,要让 $a_i=a_{\text{ff},i}$,反解监督目标([train_bc_armactor.py:64](../.claude/worktrees/stage1-fixed-base-reach/train_bc_armactor.py#L64)):

$$\boxed{\;\delta_i^{\text{target}} = \frac{a_{\text{ff},i}-a_{\text{prior},i}}{w_\text{rl}}\;}\quad(\text{clip 到 }[-1.95,1.95])$$

即"残差要补的,正是前馈相对先验多出来的提前量,除以 RL 权重"。监督损失 MSE([:88](../.claude/worktrees/stage1-fixed-base-reach/train_bc_armactor.py#L88)):

$$L_\text{BC}=\big\lVert \tanh(\mu_\phi(o_i))\cdot2.0 - \delta_i^\text{target}\big\rVert^2$$

结果:BC 后开局即可捕获到 ~8°/s(bc_arm.out:5.7/8.0°/s 8/8,10.3°/s 0/8),PPO 从这里再往快带突破。**两段式 = BC 暖启动 + 稳定化 PPO**。

---

## 7. 为什么这套组合恰好适配"自由漂浮 + 翻滚 + 多臂"

| 难点(本问题特有) | 对应设计 | 机理 |
|---|---|---|
| 手动基座晃(自由漂浮) | **GJM (4)** 折叠基座反作用 | 用系统惯量算出 $v_b=-H_b^{-1}H_{bm}\dot\theta$,先验不再把基座当焊死 |
| 目标在动(翻滚) | **解析前馈 (7)** 打提前量 | 纯反馈滞后,$v_\text{point}=\omega\times r$ 的 lead 抵消滞后 |
| **目标 ω 估计带噪(真实传感)** | **GJM 位置先验 + RL 残差** | 先验**不依赖 ω**、残差只经观测见 ω → ω 噪声不被放大;前馈把 ω 烤进瞄准点 → 噪声直接致命(**这是论文头条,§9**) |
| 探索不到稀疏捕获 | **BC 暖启动** | 把策略起点搬到"已会前馈",PPO 只需局部突破 |
| 远处 RL 无信号 | **两阶段门控** | 先验做粗接近,RL 专攻最后 0.2 m(**评测必须复现此门控,否则离分布远场残差使策略假性失效,§9.4 教训**) |
| 臂经基座互相耦合 | **中心 critic (CTDE)** | 全局状态估值,各臂回报耦合不致偏 |
| 残差可能带飞策略 | **有界残差 + KL早停 + 稳定化** | 先验永远主干,RL 受信赖域约束 |

一句话:**模型(GJM+前馈)在完美信息下已近最优;学习(残差 PPO)的价值在于——当目标 ω 估计带噪(真实传感必然如此)时,它因结构上不依赖 ω 而保持鲁棒,而模型法崩溃。**

---

## 8. 诚实定位:哪些成熟、哪些是本工作的功夫

- **成熟组件(不声称原创)**:GJM(Umetani–Yoshida 1989)、阻尼伪逆 IK、PPO/GAE、tanh 高斯压缩、MAPPO 式 CTDE、行为克隆。
- **本工作的贡献(论文主线,对应三创新)**:
  1. **问题重构(创新一)**:把 RL 的价值从"更准"重定位为"对有噪 ω 估计更鲁棒",并设计公平的同噪声受控对比(§9.1);
  2. **结构性鲁棒的机理归因(创新二)**:证明鲁棒源于"ω 不进入控制律、只进入观测"这一结构,而非靠训练——干净训练即鲁棒(§9.2);
  3. **持续抓取任务化 + 域随机化(创新三)**:严格的连续 $K$ 步判据 + DR 把高噪声尾部抬到满分(§9.3);
  4. 配套的工程贡献:正确实现并验证动量 GJM、面向翻滚捕获的三层残差架构、BC 暖启动 + 稳定化(H2/H3/log_std)让残差 PPO 在稀疏针眼任务上可训。
- **GJM 真伪话术**:按 §2.3 删除,降级为消融对照。**头条指向 §9 的鲁棒性交叉,不指向 GJM、也不再指向"11.5°/s 包络"(已废弃)。**
- **边界**(写进 Limitations,各一句):基座质量固定 250 kg、其影响留待后续(`basemass-framing-discipline`);"超越模型"特指超越此一阶 lead 前馈;sim-only、目标为运动学代理。

---

## 9. 头条:ω 估计噪声下的鲁棒性交叉(论文核心结果)

### 9.1 创新一·受控对比设计与交叉曲线

真实在轨任务无法精确测得目标自旋 ω。在**固定 250 kg 基座、目标 8°/s**的双臂捕获下,向"测得的 ω"注入逐步重采样噪声 $\hat\omega=\omega+\text{frac}\cdot|\omega|\cdot\mathcal N(0,1)$,**令解析前馈与 RL 残差消费同一份带噪 $\hat\omega$**(前馈的 lead 项与 RL 观测里的 $v_\text{point}$ 用同一个 $\hat\omega$),持续抓取判据下比较成功率([`eval_omega_noise.py`](../../eval_omega_noise.py))。

eps=50 蒙特卡洛(每格 cap/50),括号为关键档 Wilson 95% 置信区间:

| ω 噪声 frac | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 |
|---|---|---|---|---|---|---|---|---|---|
| 纯先验(不打 lead) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **解析前馈 ff(模型)** | 50 | 18 | 12 | 9 | 5 | 1 | **0** | 0 | **0** [0,7%] |
| **模型 + 低通滤波 ff+LPF** | 50 | 21 | 22 | 23 | 22 | 20 | 21 | 22 | **21** [29,56%] |
| **RL 残差(干净训练)** | 50 | 50 | 49 | 48 | 49 | 48 | 45 | 39 | **32** [50,76%] |
| **RL 残差(域随机化)** | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | **49** [89.5,99.6%] |

**读法**:零噪声四者打平(均满分);噪声升高——
1. **纯前馈 ff 单调崩溃**(frac=0.3 即归零),验证"模型把 ω 当命根子";
2. **加低通滤波 ff+LPF 把 ff 从 0 救到约 42% 的平台**,但**封顶远低于 RL**——滤波以"滞后"换"抗噪",在 8°/s 下无法两全(见 §9.4 对"只要滤波就行"的回应);
3. **干净训练的 RL 在 frac=0.4 仍 64%**,**域随机化 RL 全程 ~98–100%**。

**决定性的统计分离**:在最强噪声 frac=0.4,ff+LPF 的 Wilson 95% 区间 [29%,56%] 与域随机化 RL 的 [89.5%,99.6%] **完全不重叠**。这就是论文的核心交叉图。纯先验全程 0(无 lead、追不上旋转点)作为下界。

### 9.2 创新二·为什么 RL 鲁棒(结构性,非训练得来)

把 ω 噪声分别喂入两条路径看放大效应:
- **解析前馈**:瞄准点 $p_\text{aim}=p_\text{site}+T_\text{lead}\,(\hat\omega\times r)$,噪声 $\hat\omega$ **直接进入瞄准点**,误差 $\sim T_\text{lead}\,|\delta\omega|\,r$,被 lead 放大 → 结构性脆弱。
- **RL 残差**:动作 $a=a_\text{GJM}(p_\text{site})+\rho\,\delta_\text{RL}(o)$。GJM 位置先验 $a_\text{GJM}$ 瞄准**当前**站点位置 $p_\text{site}$、**不含 $\omega$**;$\omega$ 仅经观测 $v_\text{point}$ 进入残差,残差是位置伺服式修正、不把 $\omega$ 噪声放大成瞄准偏置。

因此鲁棒性是**结构决定的**:这解释了为何"干净训练"(训练时从未注入噪声)的策略在 9.1 表中已经鲁棒。这是比"域随机化让它鲁棒"更强、更本质的论点——**先把控制结构设计对,鲁棒性是自带的**。消融:可对比 ff(ω 入控制律)vs RL(ω 仅入观测),二者唯一差别即 ω 的进入路径。

### 9.3 创新三·持续抓取判据 + 域随机化

- **持续抓取(§4)**:连续 $K=5$ 步达标。它是把解析前馈逼出原形的度量(前馈瞬时穿过、保持不住),也是 RL 价值得以显现的前提。
- **域随机化(DR)**:训练时逐回合采样噪声水平 frac$\sim\mathcal U(0,\text{frac}_\text{max})$、逐步注入 $\hat\omega$(`tumbling_capture_wrapper.py` 的 `w_noise_frac`;`train_hold_lightbase.py --w-noise-frac`)。在结构性鲁棒之上,把高噪声尾部从干净训练的 64%(frac=0.4)抬到 **~98–100%**(9.1 表第 5 行)。
- **可复现性(独立种子)**:从干净 ckpt 用**独立随机种子(seed=1)**重训的 DR 策略,头条曲线 = 50,50,50,50,50,50,50,49,49(eps=50),与 DR1 几乎一致 → **两条独立训练 lineage 均 ~98–100%,不是幸运种子**。

### 9.4 稳健性与一处方法学教训

- **第二噪声模型(偏置/stale 估计,每回合常数偏移)eps=50**:ff 50→25→23→15→7、ff+LPF 50→26→21→12→6、RL-clean 50→49→43→44→31、RL-DR 50→50→50→50→49。**关键**:对偏置噪声,**低通滤波几乎无用**(甚至略差)——滤波只能压零均值抖动,**压不掉常数偏移(DC)**;而 RL-DR 仍全程满分。这进一步堵死"加个滤波器就行"——滤波对系统性误差无效。
- **跨速度 eps=30**:ff 随速度越快崩得越早;ff+LPF 在 6.5°/s 几乎全恢复(30,30,30,28,28)、到 8°/s 仅 ~40% 平台(30,14,11,12,11);RL-DR 在所有速度近满分(最差 29/30)。交叉点随速度移动(噪声 $\propto|\omega|$),物理自洽。
- **教训(两段门控必须复现)**:评测若不复现训练时的两段门控、在远场也施加残差,离分布的远场残差会把末端推离目标,使强策略**假性归零**(域随机化策略一度被误读为 0/20)。修正门控后恢复满分。已固化为评测纪律(记忆 `omega-noise-crossover-result`)。

### 9.5 与 Cao 2022 / Wei 2025 的差异(自相对口径)

不卖跨论文绝对倍数(可捕获 °/s 非平台不变量,$v=\omega r$)。差异在**视角**:Cao/Wei 在(隐含的)完美信息下比较,得"RL/先验把 reaching 0%→100%"之类自相对提升;**本文首次在有噪 ω 估计下做受控对比,给出模型法崩溃—RL 鲁棒的交叉,并把鲁棒性归因到控制结构**。这是前人没有的角度。

---

## 附:写作待办(回填项)

✅ 1–3 已完成(2026-06-07 10h 计算批次):9.1 表已升 eps=50 + Wilson CI;ff+LPF 第三条线已并入(结论:堵住"只要滤波就行"——滤波对零均值噪声只到 ~42% 平台、对偏置噪声无效);独立 DR 种子已并入 9.3(可复现)。日志 `runs/overnight/h50_*`、`b50_*`、`s30_*`、`seed1_headline`、`train_dr_seed1`。

剩余(投稿前):
1. 作图:把 9.1 表画成带 95% CI 误差带的交叉曲线(5 条线);bias、跨速度作附图。
2. 消融小表:ff vs RL(ω 进控制律 vs 仅进观测)直接支撑 §9.2 结构性归因。
3. 视投稿目标(Acta)补:目标惯量未知场景(模型法+滤波双双失效的更硬故事)、或更高重复次数。
