# Path 2 方法与原理深挖（报告 / PPT 技术底稿）

> 本文是 [`path2_paper_draft.md`](path2_paper_draft.md)（故事 + 三创新 + 实验主稿）的**技术配套**：
> 把"框架—结构—原理—为什么适配—算法—公式推导"一次讲透，供写报告或做 PPT 取材。
> 主线锁定 **Path 2:自由漂浮多臂在轨翻滚捕获**(GJM 协调先验 · 三层分层残差 RL · 捕获包络 3.5×)。
> **每条公式都标了代码出处** `file:line`，可逐条核验。日期:2026-06-05。

---

## 0. 一页总览:问题 → 框架 → 三层方法

**问题**:自由漂浮(base 无固定、手一动身子就晃)空间机器人,用多条机械臂去**抓一个正在翻滚的目标卫星**。抓"翻滚"= 末端必须**同时**满足"够到旋转把手的位置"+"匹配把手的瞬时速度"。

**总框架(一句话)**:用**物理正确的动量广义雅可比(GJM)**把"手臂动作 ↔ 基座反作用"这件事算对,作为协调先验打底;在它之上叠**三层递进控制**——模型管慢、学习管快;用**行为克隆暖启动 + 稳定化 PPO** 把残差训出来。

```
                  最终关节速度命令 (24D)
   a(o) =  a_GJM( p_grasp )      ←── 层1:动量GJM协调先验(物理打底,管全局协调)
        +  [前馈:把瞄准点换成 p_grasp + T·v_point]   ←── 层2:解析速度前馈(抵消跟踪滞后)
        +  ρ · δ_RL(o_arm)       ←── 层3:每臂去中心化RL残差(学时机/速度匹配,突破解析极限)
```

**三大创新 = 三层的"做对 / 想清 / 推远"**:

| 创新 | 技术内核 | 公式锚点 | 结果 |
|---|---|---|---|
| 一·把地基做对 | 动量守恒 GJM `J_g=J_m−J_b H_b⁻¹H_bm` 纠正伪 GJM | §3 | 开环预测 1e-16 vs 投影错 9–29%;四臂 12/12 |
| 二·想清学习用在哪 + 架构 | 三层残差 + 每臂 PPO + BC 暖启动 + 稳定化 | §4 | 残差突破解析前馈极限 |
| 三·把包络推远 + 刻画边界 | 模型/学习能力边界图 | §5 | 3°/s → **11.5°/s(3.5×)** |

> 阅读顺序建议:§1(问题与平台)→ §2(动量守恒,推导基础)→ §3(创新一)→ §4(创新二)→ §5(创新三)→ §6(为什么适配)→ §8(公式速查,可直接贴 PPT)。

---

## 1. 物理平台与问题形式化

### 1.1 仿真平台与"自由漂浮"的物理设定

引擎 MuJoCo(`mujoco_py`),模型 `spacerobot_quadarm.xml`(160 行)。关键设定:

- **零重力**:`<option ... gravity="0 0 0" .../>`([`spacerobot_quadarm.xml:4`](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L4))。在轨即微重力,这一步把问题钉死为**纯动量耦合**问题。
- **追踪星 chasersat = 自由漂浮基座**:`<freejoint name="chasersat:joint"/>`,几何质量 **400 kg**,边长 0.4726 m 的箱体([XML:41,43](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L41))。四个臂座 `chasersat_base1..4` 各 10 kg。
- **目标星 targetsat = 自由漂浮 + 可翻滚**:`<freejoint name="targetsat:joint"/>`,质量 **400 kg**,`contype=0 conaffinity=0`(运动学代理,无接触物理)([XML:75–77](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L75))。
- **四条 6-DoF 机械臂**(UR 类),通过 `arm_v3*.xml` 各自挂在一个臂座上([XML:49,54,59,64](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L49))。
- **执行器 = `general` 仿射偏置伺服**:`gainprm="100/50"`,`biastype="affine"`,`biasprm="0 0 -100/-50"`,`ctrlrange=±2.0942`(肩肘)/`±3.14`(腕),`forcerange=±150/±28`([XML:95–124](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L95))。即 PD 型关节伺服,命令是关节级目标。
- **自由度布局(qvel 索引)**:base `0–5`(6) → 4 臂 `6–29`(24) → targetsat freejoint `30–35`(6)。这一布局是 GJM 取惯量子块的依据([`quad_arm_gjm_prior.py:81–121`](../utils/quad_arm_gjm_prior.py#L81))。
- **时间**:`timestep=0.001 s`,`n_substeps=20` → 每个 env step = `0.02 s` 的仿真推进([`SpaceRobotQuadArm.py:615`](../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L615), [`SpaceRobotQuadArm.py:91–92`](../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L91))。
  > 注:主稿 §7 写"控制频率 2.5 Hz"是设计目标记述;按当前代码 `0.001×20=0.02 s` 实为名义 50 Hz。做 PPT 时统一口径即可,物理结论不受影响。

**"自由漂浮"为什么难(一句话给评委)**:地面机械臂的基座焊死,惯量无穷大,手怎么动基座不动;在轨基座质量有限,**手一动,动量守恒立刻把反作用甩给基座**——基座平移+姿态都会漂。把基座当焊死来算运动学,从地基上就错了(这正是创新一要纠的)。

### 1.2 状态、动作、观测

- **动作 `a ∈ ℝ²⁴`** = 四臂 × 6 关节的伺服命令。环境内部先 `ctrl = a × 0.2` 再写入 `sim.data.ctrl`,然后 `n_substeps` 步物理积分([`SpaceRobotQuadArm.py:392–403`](../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L392))。双臂任务把顶臂(2,3)的 `actuator_force` 清零([:396](../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L396))。
- **观测 `o ∈ ℝ¹⁰⁹`**(Path 2,worktree 版 env):

$$
o = \underbrace{[q_{\text{pos}}]_{31}}_{\text{base 7 + 4臂 24}} \,\Vert\, \underbrace{[q_{\text{vel}}]_{30}}_{\text{base 6 + 4臂 24}} \,\Vert\, \underbrace{[p_{\text{tip}}]_{12}}_{4×3} \,\Vert\, \underbrace{[\dot p_{\text{tip}}]_{12}}_{4×3} \,\Vert\, \underbrace{[p_{\text{goal}}]_{12}}_{4×3} \,\Vert\, \underbrace{[v_{\text{point}}]_{12}}_{4×3}
$$

最后 12 维 `v_point` 是 **Path 2 关键增广**——每个抓取点的瞬时速度 $v_{\text{point}}=\omega\times r$([worktree `SpaceRobotQuadArm.py:721,750–760`](../.claude/worktrees/stage1-fixed-base-reach/SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L750))。主仓静态版 env 是 97 维(无 `v_point`,[`SpaceRobotQuadArm.py:722–729`](../SpaceRobotEnv/envs/SpaceRobotQuadArm.py#L722))。**有了 $v_{\text{point}}$,策略才"看得见"目标在往哪飞,才有速度匹配的可能。**

### 1.3 翻滚目标与抓取点运动学

每 episode 给 targetsat 一个绕轴 $\hat n$ 的角速度 $\boldsymbol\omega=\omega\,\hat n$,$\omega\sim\mathcal U(\omega_{lo},\omega_{hi})$([`tumbling_capture_wrapper.py:72–82`](../tumbling_capture_wrapper.py#L72))。抓取站点(`dock_left/right` 等)固连在 targetsat 上随之**共转**,其位置与速度:

$$
p_{\text{site}}(t)=c+R(\boldsymbol\omega t)\big(p_{\text{site},0}-c\big),\qquad
\dot p_{\text{site}}=\boldsymbol\omega\times\big(p_{\text{site}}-c\big)\;\equiv\;v_{\text{point}}
$$

$c$=targetsat 质心。代码即 `vsite[a]=np.cross(self._w, sites[a]-tc)`([`tumbling_capture_wrapper.py:57`](../tumbling_capture_wrapper.py#L57))。站点位置 `dock_left=(0,0.31,0)`、`dock_right=(0,-0.31,0)`(目标星体侧面,半径 0.31 m)([XML:80–81](../SpaceRobotEnv/assets/spacerobot/spacerobot_quadarm.xml#L80))。

### 1.4 成功判据:瞬时"干净抓取窗口"(不是持续保持)

$$
\text{clean} \;=\; \Big[\;\forall a\in\text{臂}:\; \underbrace{\lVert p_{\text{tip},a}-p_{\text{site},a}\rVert < D_{\text{tol}}}_{\text{够到位置}} \;\wedge\; \underbrace{\lVert \dot p_{\text{tip},a}-v_{\text{point},a}\rVert < V_{\text{tol}}}_{\text{匹配速度}}\;\Big]
$$

$D_{\text{tol}}=V_{\text{tol}}=0.05$(5 cm / 5 cm·s⁻¹),**两条侧臂在同一步同时达标**才算成功([`tumbling_capture_wrapper.py:25,111`](../tumbling_capture_wrapper.py#L111))。这是"够位置 + 匹配速度"的**联合瞬时**判据——翻滚点会飞出工作空间,所以不要求持续保持,只要抓到那一瞬。**这条判据是整篇边界结论的度量基准**(见主稿指标纪律)。

### 1.5 MDP 形式化

$\langle \mathcal S,\mathcal A,P,r,\gamma\rangle$:$\mathcal S=ℝ^{109}$,$\mathcal A=ℝ^{24}$,$P$=MuJoCo 自由漂浮动力学(零重力、动量守恒),$\gamma=0.99$,$r$=§4.6 的稠密捕获奖励。episode 长 150 步。**目标**:学一个策略使 clean 窗口被命中。

---

## 2. 自由漂浮动力学与动量守恒(所有推导的基础)

这一节是创新一、创新二前馈的**共同地基**。零重力、无外力 ⇒ 系统动量守恒。

把系统广义速度分块为基座 $v_b\in ℝ^6$(线+角)与某条臂关节 $\dot\theta\in ℝ^6$。MuJoCo 的稠密质量矩阵 $M(q)$(`mj_fullM`)在浮动基座下,其**基座块行**给出系统空间动量。分块:

$$
M=\begin{bmatrix} H_b & H_{bm}\\ H_{bm}^\top & H_m\end{bmatrix},\qquad
\mathcal L \;=\; H_b\,v_b + H_{bm}\,\dot\theta \quad(\text{系统空间动量})
$$

- $H_b=M[\text{base},\text{base}]$:6×6 **基座复合惯量**(锁定其余 DoF 后基座的等效惯量);
- $H_{bm}=M[\text{base},\text{arm}]$:6×6 **基座–臂耦合惯量**。

代码逐字对应:`H_b=M[base,base]`、`H_bm=M[base,arm]`([`quad_arm_gjm_prior.py:116–117`](../utils/quad_arm_gjm_prior.py#L116))。

**零初始动量** $\mathcal L=0$(系统初始静止)给出**基座反作用律**:

$$
\boxed{\,v_b = -\,H_b^{-1} H_{bm}\,\dot\theta\,}
\tag{2.1}
$$

物理含义:**动臂 $\dot\theta$,基座必被甩出速度 $v_b$**。$H_{bm}$ 越大(臂相对基座越重、力臂越长),反作用越凶。地面固定基座 $\Rightarrow H_b\to\infty\Rightarrow v_b\to0$,(2.1) 退化为"基座不动"——这正是地基近似成立的条件,也是它在轻基座下失效的原因。

(2.1) 是后面**所有**东西的种子:创新一把它折进雅可比(§3),创新二的前馈用它理解"为什么手臂动作会扰动基座"(§4.6 的 $R_{\text{base}}$ 项)。

---

## 3. 创新一:物理正确的·动量 GJM 协调先验

### 3.1 广义雅可比(GJM)的完整推导

某条臂末端的世界系速度,由基座运动与臂关节运动共同决定(标准浮动基座运动学):

$$
\dot x = J_b\,v_b + J_m\,\dot\theta
\tag{3.1}
$$

$J_b\in ℝ^{6\times6}$=末端对基座 DoF 的雅可比列,$J_m\in ℝ^{6\times6}$=对本臂关节的雅可比列(都从 `mj_jacBody` 取,再按 DoF 索引切片,[`quad_arm_gjm_prior.py:118–120`](../utils/quad_arm_gjm_prior.py#L118))。把基座反作用 (2.1) 代入 (3.1),**消去 $v_b$**:

$$
\dot x = \big(J_m - J_b\,H_b^{-1} H_{bm}\big)\dot\theta \;\equiv\; J_g\,\dot\theta,\qquad
\boxed{\,J_g = J_m - J_b\,H_b^{-1} H_{bm}\,}
\tag{3.2}
$$

这就是 **Umetani–Yoshida 广义雅可比矩阵**。代码一行:`return J_m - J_b @ np.linalg.solve(H_b, H_bm)`([`quad_arm_gjm_prior.py:121`](../utils/quad_arm_gjm_prior.py#L121))。$J_g$ 把"基座会反作用"这件事**解析地折进了雅可比**——只给臂关节速度,就能预测末端在世界系的真实速度。

**逆运动学(IK)控制律**:给定期望末端速度 $v_{\text{des}}$,阻尼最小二乘解关节速度

$$
\dot\theta = J_g^{+}\,v_{\text{des}},\qquad
J_g^{+}=J_g^\top\big(J_g J_g^\top+\lambda I\big)^{-1},\;\;\lambda=10^{-3}
\tag{3.3}
$$

阻尼伪逆见 [`quad_arm_gjm_prior.py:62–65`](../utils/quad_arm_gjm_prior.py#L62);$\lambda$ 在奇异附近限幅,避免速度爆炸。

### 3.2 伪 GJM(领域通病)错在哪

Cao 等广泛使用的"GJM 先验"实为**基座雅可比零空间投影**:

$$
J_g^{\text{proj}} = J_t\,\big(I - J_b^{+} J_b\big)
\tag{3.4}
$$

代码见 `compute_gjm`([`quad_arm_gjm_prior.py:67–75`](../utils/quad_arm_gjm_prior.py#L67))。它**只用运动学雅可比 $J_b$,完全没有惯量 $H$**。因为自由基座是运动学根,$(I-J_b^+J_b)$ 只是把基座那几列置零 ⇒ 等价于**把基座焊死的固定基座臂 IK**(base-frozen)。对比 (3.2):**伪 GJM 缺了 $H_b^{-1}H_{bm}$ 这一惯量耦合项**,也就是缺了 (2.1) 的反作用——物理上把"会晃的身子"当成"焊死的墙"。地基歪了。

**判别式对照(可直接做一页 PPT)**:

| | 真·动量 GJM (3.2) | 伪 GJM / 投影 (3.4) |
|---|---|---|
| 用到惯量 $H$? | ✅ $H_b^{-1}H_{bm}$ | ❌ 只有 $J_b$ |
| 隐含基座? | 反作用耦合(对) | 焊死(错) |
| 开环末端速度预测 | **误差 1e-16** | **错 9–29%**,基座越轻越大 |

`gjm_mode` 默认已切 `"momentum"`(真 GJM),`"projection"` 仅留作消融([`quad_arm_gjm_prior.py:29–47`](../utils/quad_arm_gjm_prior.py#L29))。

### 3.3 朝向子任务(轴角误差 + Rodrigues)

6D IK 的姿态部分:期望姿态 $R_{\text{goal}}$ 与当前 $R_{\text{cur}}$ 的误差用旋转矩阵反对称部分(轴角近似)提取:

$$
R_{\text{err}}=R_{\text{goal}}R_{\text{cur}}^\top,\qquad
e_{\text{ori}}=\tfrac12\big[R_{\text{err}}^{(2,1)}-R_{\text{err}}^{(1,2)},\;R_{\text{err}}^{(0,2)}-R_{\text{err}}^{(2,0)},\;R_{\text{err}}^{(1,0)}-R_{\text{err}}^{(0,1)}\big]
\tag{3.5}
$$

即 $e_{\text{ori}}=\tfrac12\,\text{vee}(R_{\text{err}}-R_{\text{err}}^\top)$([`quad_arm_gjm_prior.py:199–205`](../utils/quad_arm_gjm_prior.py#L199))。期望姿态由"末端工具轴对准目标星中心"用 **Rodrigues 公式**构造([:338–347](../utils/quad_arm_gjm_prior.py#L338))。位置 + 姿态拼成 $v_{\text{des}}=g\cdot[e_{\text{pos}};\,e_{\text{ori}}]$,$g$=增益(默认 2.0),代入 (3.3)。

### 3.4 CAG:条件自适应增益(多臂协调的小but关键件)

不同臂构型的 $J_g$ 条件数 $\kappa_i$ 差异大;条件差的臂收敛慢,拖累"多臂同时达标"。CAG 给每臂增益乘一个尺度:

$$
\text{scale}_i = \kappa_i\big/\min_j \kappa_j,\qquad g_{\text{eff},i}=g\cdot\text{scale}_i
\tag{3.6}
$$

条件最好的臂尺度=1,差的臂按比例**提速**,让多臂同步收敛([`quad_arm_gjm_prior.py:235–254`](../utils/quad_arm_gjm_prior.py#L235);$\kappa$ 用位置块 SVD 比 $s_0/s_{-1}$,[:222–233](../utils/quad_arm_gjm_prior.py#L222))。

### 3.5 三重验证 + arm3 动态奇异的发现与消除

**真 GJM 正确性,三种独立验证**(主稿创新一支撑):① 代数恒等 1e-18 ② 自由漂浮动量守恒 1e-5 ③ MuJoCo 自带末端速度 vs $J_g\dot\theta$ 误差 2e-16([`quad_arm_gjm_prior.py:92–95` 注释](../utils/quad_arm_gjm_prior.py#L92))。

**意外收获——动态奇异**:换上真 GJM 后,四臂对接-保持从 12/12 掉到 0/12,根因隔离到 **arm3 单臂**:其真 GJM 在到达中心目标 + 加朝向子任务时落在**固有动态奇异轨迹**上(6D 条件数 ~940,最小奇异值 ~0.002),所有鲁棒 IK(阻尼扫描/任务优先级/零空间/弱朝向)都救不回。**根因**:四臂 include 文件运动学全同,两条顶臂是**同手性平移副本**且都 `euler=0`,使 arm3 落在奇异位而 arm2 没有。**修复**:把 arm3 按侧臂约定 `euler="1.5708 0 0"`(绕 x 转 90°)重装 ⇒ 单臂 5/5,四臂真 GJM 对接-保持 **12/12**,锁顶臂 0/12(多臂必要性保留)。详见记忆 `gjm-is-projection-not-true`。

**这一节给评委的钩子**:GJM 不只是"算得更准",它还**暴露了被伪 GJM 掩盖的真实奇异**——把地基做对,才看得见真问题。

---

## 4. 创新二:面向翻滚捕获的三层分层残差 RL 架构

### 4.1 主控制律(三层叠加)

最终关节速度命令是三层的叠加。训练/部署形态:

$$
\boxed{\,a(o) \;=\; \underbrace{a_{\text{GJM}}\big(p_{\text{aim}}\big)}_{\text{层1(+层2换瞄准点)}} \;+\; \underbrace{\rho\cdot\delta_{\text{RL}}(o_{\text{arm}})}_{\text{层3 残差}}\,}
\tag{4.1}
$$

代码即 `action = prior_a + (1−prior_weight)·delta`(残差参数化,`residual_action=True`,[`ppo_quad.py:385`](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L385))。三层各司其职:

| 层 | 角色 | 输入 | 输出 | 出处 |
|---|---|---|---|---|
| **层1 GJM 先验** | 管全局协调:把末端拉向抓取点,自动补基座反作用 | 抓取点 $p_{\text{aim}}$ | 24D 关节速度 $a_{\text{GJM}}$ | §3 |
| **层2 解析速度前馈** | 抵消闭环跟踪滞后:把瞄准点前移到 $p_{\text{site}}+T\,v_{\text{point}}$ | $\omega,r$ | 改写 $p_{\text{aim}}$ | §4.2 |
| **层3 每臂 RL 残差** | 学解析模型表达不了的非线性时机/速度匹配 | 31D 臂局部 obs | 6D 残差 $\delta_{\text{RL}}$ | §4.3 |

**为什么叠成残差(而非端到端)**:层1 已给出 90%+ 的正确结构(末端往哪走、基座怎么补),RL 只需学剩下"模型够不着"的一小块,**搜索空间小、样本高效、且天然带物理安全性**(残差被 $\rho$ 限幅)。$\rho=1-\text{prior\_weight}$ 且被 `max_rl_scale` 截断([:336–337](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L336))。

### 4.2 层2:解析速度前馈(lead)的推导

纯反馈先验只有位置误差、无预判,**速度永远滞后**:等手追到站点此刻的位置,站点已经转走了。解法是**瞄准未来**。站点未来位置一阶预测:

$$
p_{\text{site}}(t{+}T)\approx p_{\text{site}}(t)+T\,\dot p_{\text{site}}=p_{\text{site}}+T\big(\boldsymbol\omega\times(p_{\text{site}}-c)\big)
$$

于是把 GJM 的瞄准点从 $p_{\text{site}}$ 换成**前瞻点**:

$$
\boxed{\,p_{\text{aim}} = p_{\text{site}} + T_{\text{lead}}\cdot\big(\boldsymbol\omega\times(p_{\text{site}}-c)\big) = p_{\text{site}}+T_{\text{lead}}\,v_{\text{point}}\,},\qquad T_{\text{lead}}=2.5
\tag{4.2}
$$

代码逐字:`lg[a] = sites[a] + args.lead * vs[a]`,`vs=cross(w, site−center)`,`lead=2.5`([`eval_tumbling_boundary.py:60–63,26`](../eval_tumbling_boundary.py#L60))。直觉:让末端**带着正确的速度方向去赴约**,既补位置又补速度。这层把纯先验从 0/10 救到慢区 10/10(§5)。

### 4.3 层3:每臂去中心化 RL 残差(MAPPO 式 CTDE)

**为什么"每臂一个 Actor"**:四臂动作 24D,联合策略搜索空间大、信用分配难。把它**按臂解耦**——每臂一个局部策略,只看自己的 31D 局部观测,输出自己的 6D 残差;但用**一个全局 Critic** 评估联合状态。这就是 **CTDE(集中训练-分散执行)**,样本效率高、可扩展。

- **臂局部观测 $o_{\text{arm}}\in ℝ^{31}$**:`split_obs` 从 109D 全局观测切出每臂的 [base_qpos(7)+本臂 qpos(6)+本臂 qvel(6)+本臂 tip pos(3)+tip vel(3)+goal(3)+v_point(3)]([`ppo_quad.py:53–84`](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L53))。**注意末 3 维 $v_{\text{point}}$**——残差也看得见目标速度。
- **ArmActor(高斯残差策略)** $31\to(512,512)\to6$([:110–143](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L110)):

$$
\mu=\text{MLP}(o_{\text{arm}}),\;\;\sigma=e^{\log\sigma},\;\;u\sim\mathcal N(\mu,\sigma^2),\;\;
\boxed{\,\delta_{\text{RL}}=\tanh(u)\cdot\rho_{\text{scale}}\,},\;\;\rho_{\text{scale}}=2.0
\tag{4.3}
$$

`mu` 权重**零初始化**(开局残差≈0,从纯先验起步),`log_std=-1.5`(σ≈0.22,适度确定性)([:117–119](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L117))。$\tanh$ 把残差限幅在 $\pm\rho_{\text{scale}}$,叠加时再乘 $\rho$,双重保证不破坏先验。
- **全局 Critic $V(s)$** $109\to(512,512)\to1$([:156–168](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L156)):看完整 109D 状态给一个标量价值,做 GAE 基线。
- **两段门控(two-stage gating)**:远距离纯先验逼近,近距离 $d\le d_{\text{th}}$ 才开 RL 精修($d_{\text{th}}=0.15$ 训练 / 0.20 部署),`use_rl=(max_tip_distance ≤ threshold)`([:356–357](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L356))。让 RL 专注它真正有用的"最后一公里"。

### 4.4 PPO 算法结构(完整公式)

层3 用 **PPO**(on-policy actor-critic + GAE + 裁剪信赖域)训练。

**(a) 优势 GAE**([`ppo_quad.py:173–184`](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L173)):

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\,\delta_{t+l},\qquad \gamma=0.99,\;\lambda=0.95
\tag{4.4}
$$

优势随后做批归一化(仅优势,不归一化回报,见 H3 注释 [:441–447](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L441))。

**(b) 裁剪代理目标**([:518–521](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L518)):

$$
r_t(\phi)=\frac{\pi_\phi(\delta_t\mid o_t)}{\pi_{\phi_{\text{old}}}(\delta_t\mid o_t)},\qquad
L^{\text{clip}}=-\,\mathbb E\big[\min\big(r_t\hat A_t,\;\text{clip}(r_t,1{-}\epsilon,1{+}\epsilon)\hat A_t\big)\big],\;\;\epsilon=0.2
\tag{4.5}
$$

总损失 $L=L^{\text{clip}}+0.5\,L^{V}-c_{\text{ent}}\mathcal H$,$L^V=\text{MSE}(V,\hat R)$,$c_{\text{ent}}=5\times10^{-4}$([:533](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L533))。

**(c) 压缩高斯对数概率(tanh 雅可比修正)**([:139–141](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L139)):因 $\delta=\tanh(u)\rho$,变量替换需减 $\log\det\partial\delta/\partial u$:

$$
\log\pi(\delta)=\sum_i\Big[\log\mathcal N(u_i;\mu_i,\sigma_i)-\log\big(1-\tanh^2(u_i)\big)\Big]
=\log\mathcal N(u)-\sum_i 2\big(\log2-u_i-\text{softplus}(-2u_i)\big)
\tag{4.6}
$$

**(d) KL 早停(稳定化的核心阀门)**([:544–547](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L544)):每个 minibatch 估 $\widehat{\text{KL}}\approx\mathbb E[\log\pi_{\text{old}}-\log\pi]$,单批 > 3×target 立刻停,平均 > `target_kl=0.1` 退出本 epoch 的 PPO 内循环。**这是防止 PPO 把暖启动好的策略一把毁掉的保险丝**(见 §4.5)。
> 工程要点:门控让非激活步 $\delta=0$ 且 `old_logp=0`,必须**只在激活步(mask=1)上算策略损失与 KL**,否则重要性比 $\exp(\text{new}-0)$ 失真、KL 虚高、PPO 永不更新(H2 修复,[:489–521](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L489))。

### 4.5 训练流水线(两段:BC 暖启动 → 稳定化 PPO)

**为什么不能从零训**:成功是**瞬时联合窗口**(§1.4),奖励极稀疏;从零的 PPO 探不到任何成功样本,回报平在 ~−72,学不动(实测)。解法是先用解析模型把策略"点着火"。

**① 行为克隆暖启动(BC)**——把解析前馈"克隆"进 ArmActor。部署式 $a=\text{prior}+\rho\,\delta$,要让它 $\approx$ feedforward,于是监督目标:

$$
\boxed{\,\delta^{\text{target}}_i=\frac{a^{\text{ff}}_i-a^{\text{prior}}_i}{\rho}\,}\;\;(\text{裁剪到}\,[-1.95,1.95]),\qquad
\min_\theta\;\mathbb E\big\lVert \tanh(\mu_\theta(o))\rho_{\text{scale}}-\delta^{\text{target}}\big\rVert^2
\tag{4.7}
$$

数据由跑 feedforward 控制器采集($a^{\text{ff}}$=瞄准前瞻点 (4.2) 的 GJM 动作,$a^{\text{prior}}$=瞄准当前站点),MSE 回归 ArmActor 的压缩均值([`train_bc_armactor.py:58–87`](../train_bc_armactor.py#L58);50 episode、$\rho$=0.4、lr 1e-3、400 epoch)。**效果:开箱即捕获到 8°/s**(把解析模型的能力直接装进网络)。

**② 稳定化残差 PPO 微调**——从 BC 权重出发(`init_actors_ckpt` 钩子,[`ppo_quad.py:272–276`](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L272)),用 §4.4 的 PPO 把残差推过解析极限。**稳定化是成败手**:

| 配置 | 学习率 $\pi_{lr}$ | reward_scale | 结果 |
|---|---|---|---|
| 失稳(原始默认) | 1e-4 | 1.0 | **KL 爆炸 14–29**(目标 0.1)→ PPO 把 BC 策略**毁掉**,捕获→0/10 |
| **稳定(最终)** | **2e-5** | **0.05** | KL~0.1、vf_loss~0.05,稳定改善(return −60→−47) |

(数值见记忆 `path2-tumbling-rl-result`。)`reward_scale` 把 ~10³ 量级的事件奖励缩成 O(10),让价值基线良态;`pi_lr` 调小 + KL 早停共同把每步更新限在信赖域内。训练带 $\omega\in[0.14,0.20]$ rad/s(快带),30 epoch,`w_manip=0`(跳过每步 GJM 条件数计算,提速)。**两条都是实测教训,不是拍脑袋。**

> **log_std 单独 10× 学习率**:策略均值零初始、方差要能收敛,故 `log_std` 参数组用 $10\times\pi_{lr}$([:279–291](../.claude/worktrees/stage1-fixed-base-reach/RL_algorithms/Torch/MARL_SAC/ppo_quad.py#L279))。

### 4.6 奖励(翻滚捕获,Wei 2025 风格,稠密)

翻滚任务用 **wrapper 的奖励**(覆盖 env 自带的静态对接奖励)([`tumbling_capture_wrapper.py:107–113`](../tumbling_capture_wrapper.py#L107)):

$$
R = w_{\text{pos}}R_{\text{pos}}+w_{\text{ori}}R_{\text{ori}}+w_{\text{relvel}}R_{\text{relvel}}+w_{\text{base}}R_{\text{base}}+w_{\text{manip}}R_{\text{manip}}+\underbrace{10\cdot\mathbb 1[\text{clean}]}_{\text{捕获奖金}}
\tag{4.8}
$$

各项(权重 $w$=1.0 / 0.3 / 0.5 / 0.1 / 0.05):

$$
\begin{aligned}
R_{\text{pos}}&=-\overline{\lVert p_{\text{tip}}-p_{\text{site}}\rVert} & &\text{(位置误差)}\\
R_{\text{ori}}&=-\overline{(1-|\cos\angle(\text{工具轴},\,p_{\text{site}}-p_{\text{tip}})|)} & &\text{(工具轴对准)}\\
R_{\text{relvel}}&=-\overline{\lVert \dot p_{\text{tip}}-v_{\text{point}}\rVert\cdot\mathbb 1[d<0.15]} & &\textbf{(速度失配,仅近距离门控)}\\
R_{\text{base}}&=-(\,\theta_{\text{att}}/10+\text{drift}/0.05\,) & &\text{(基座姿态漂移惩罚)}\\
R_{\text{manip}}&=-\text{clip}(\bar\kappa/50,0,2) & &\text{(GJM 条件数,远离奇异)}
\end{aligned}
$$

代码 [`tumbling_capture_wrapper.py:107–111`](../tumbling_capture_wrapper.py#L107)。**$R_{\text{relvel}}$ 是翻滚任务的灵魂**——只有它驱动"匹配旋转速度",且用 `d<relvel_gate` 门控,避免远处就追速度。$R_{\text{base}}$ 用了 (2.1) 的物理:臂动会扰基座,惩罚它逼策略学协调。

---

## 5. 创新三:模型/学习能力边界(头条结果)

> **度量纪律(写报告前先读)**:头条**不卖跨论文的"3.5×"**。可捕获**转速 °/s 不是平台不变量**——要匹配的是抓取点**线速度** $v=\omega r$($r$=抓取半径≈目标大小,本平台 0.31 m)。故 (1) 主轴用 **cm/s** 并标 $r$;(2) 提升只在**同一平台、只换控制律**的受控对比内陈述;(3) 与 Cao/Wei 改用"各自跟自身基线"的自相对提升(见主稿 §2.1)。本节据此重写。

### 5.1 边界图:主轴 = 抓取点线速度(cm/s)

三控制器在**同一 clean 判据**(§1.4)、同 10 种子、同一个 `ppo_final_epoch30.pt`(非逐 $\omega$ 专门策略)下扫描([`eval_tumbling_boundary.py`](../eval_tumbling_boundary.py),数据 `boundary3.out`)。$v_{\text{point}}=\omega\cdot 0.31$:

| **抓取点线速度** | ($\omega$ °/s) | 纯先验(真GJM) | +前馈(解析模型极限) | +RL 残差 |
|---|---|---|---|---|
| 1.6 cm/s | (2.9) | 0/10 | **10/10** | 0/10 |
| 3.2 cm/s | (5.7) | 0/10 | **10/10** | 0/10 |
| **4.3 cm/s** | (8.0) | 0/10 | **10/10** | **10/10** |
| **5.0 cm/s** | (9.2) | 0/10 | 0/10 | **10/10** |
| **5.6 cm/s** | (10.3) | 0/10 | 0/10 | **10/10** |
| **6.2 cm/s** | (11.5) | 0/10 | 0/10 | **10/10** |

**读法**:解析前馈(模型)管到 **4.3 cm/s**,RL 残差接管 **4.3→6.2 cm/s(+44%)**;纯反馈先验在严格瞬时窗口下全程 0/10(只有位置反馈、无预判,速度永远滞后)。RL 训练于快带,故在慢区(≤3.2 cm/s)反而 0/10 ——**慢区由前馈覆盖,二者互补不重叠**。完整系统 = 前馈管慢、RL 管快。

**为什么这个结论免疫"目标大小不同"的质疑**:三列共用同一 $r$、机器人、判据、种子、策略,**只换控制律**;"+44%"是 $r$ 抵消后的受控差值,**不依赖任何跨论文绝对对标**。真正的贡献是"模型/学习边界"这一**方法论**,它按定义平台相对。跨论文比较见主稿 §2.1(自相对提升:Cao 先验把 reaching 0%→100%、但自承反应式不预测、3.44°/s 失稳;我们补上预测+学习)。

### 5.2 为什么前馈在 4.3 cm/s(8°/s)触顶(原理)

一阶 lead (4.2) 把站点轨迹**线性化**,但真实轨迹是圆弧。在逼近时间 $T$ 内,前瞻点与真实未来位置的**曲率误差**约

$$
\big\lVert p_{\text{site}}(t{+}T)-p_{\text{aim}}\big\rVert \approx \tfrac12\,\lVert\boldsymbol\omega\rVert^2\,r\,T^2 \;\sim\; O(\omega^2)
$$

随 $\omega$ **二次增长**;同时 clean 窗口要求末端**同时**匹配 $v_{\text{point}}$,而 $\lVert v_{\text{point}}\rVert=\omega r$ 随 $\omega$ **线性增长**——固定 lead 的解析模型既补不了二次位置偏差、又够不到越来越快的速度窗口,在 ~8°/s 同时失守。**这是解析模型的结构性天花板,不是调参问题。**

### 5.3 为什么 RL 能推到 6.2 cm/s(11.5°/s)

RL 残差 $\delta_{\text{RL}}(o)$ 是**状态相关的非线性函数**(看 31D 含 $v_{\text{point}}$ 的局部观测),能学到固定 lead 表达不了的**自适应预判与速度整形**:在不同相位/距离给出不同的提前量与速度修正,把"位置 + 速度"双窗口同时压进容差。这正是"学习从模型够不着处接管"的定量证据——**首次画出模型/学习的能力边界**(Cao/Wei 都没有这个视角)。

> 严格口径:这里"超越模型"是超越**这个一阶 lead 前馈**;更高阶的解析预测器原则上能再推一点。要堵这个口需补"调 lead 也封不住 4.3 cm/s 以上"的消融(主稿 exp2 待清跑)。

### 5.4 两条 bulletproof 检查(把"能力边界"钉死)

`bulletproof_envelope.py`(见仓库根)做两件事,直接回应"目标大小不同/这是不是硬墙"两个最常见质疑:

1. **抓取半径 r 扫描** —— 把 dock 站点半径设为 $r\in\{0.2,0.31,0.4,0.5\}$ m 重测边界。**预期**:用 °/s 表达的封顶随 $r$ 漂移(小 $r$ 假性更高),但用 **cm/s** 表达的解析模型封顶≈常数 ⇒ **证明 cm/s 才是正确不变量**,把"r 依赖"从软肋变成鲁棒性结果(同 basemass 扫描套路)。
2. **末端最大速度 $v_{EE}^{\max}$ 测量** —— 执行器是**速度伺服**(`force=100(ctrl−\dot q)`,见 §1.1),关节速度命令上限 $\dot q_{\max}=2.0942\times0.2\approx0.42$ rad/s。实测全速驱动下的末端线速度 $v_{EE}^{\max}$,看 6.2 cm/s 离它多远:
   - 若 $6.2 \ll v_{EE}^{\max}$ ⇒ 11.5°/s 是**控制天花板**(RL 还有空间,值得"上墙探测");
   - 若 $6.2 \approx v_{EE}^{\max}$ ⇒ 是**运动学硬墙**(再快需放开关节速度限,正是 Cao 不敢放的那一刀)。

---

## 6. 为什么这套方法**适配本问题**(给评委的"为什么"清单)

1. **为什么必须真·动量 GJM,而非固定基座 IK** —— 自由漂浮下动量守恒 (2.1) 让基座必随臂反作用而漂;只有把 $H_b^{-1}H_{bm}$ 折进雅可比 (3.2) 才能在世界系**准确**预测/控制末端。开环预测 1e-16 vs 投影 9–29% 就是直接证据;基座越轻,伪 GJM 越错。
2. **为什么 RL 投翻滚而非静态对接** —— 实测:静态/准静态对接,纯 GJM 先验已 100%(12/12),残差**无增益且净有害**,端到端 SAC 结构性崩溃 ⇒ **静态无价值空间**。先验跟踪随翻滚退化(5°/s→94%、40°/s→12%),贴近窗口的相对速度 ≥ 抓取点速度 ⇒ **动态有真实前馈/学习空间**。RL 的价值区被实测界定在翻滚捕获(记忆 `path2-rl-value-region`)。
3. **为什么残差(prior+δ)而非端到端** —— 先验给 90%+ 结构,残差只学"模型够不着"的一小块:搜索空间小、样本高效、带物理安全(δ 被 $\rho$、tanh 双重限幅);消融显示**无 GJM 的端到端 RL 失败**。
4. **为什么 PPO 残差而非 SAC** —— 同问题上 8-agent MARL-SAC(twin-Q 共享 critic、α 自调、replay 1M,[`config/training_config.yaml`](../config/training_config.yaml))在静态对接**结构性崩溃**(Q-loss 1453、α 0.99→0.03、成功率≤0)。残差任务是"在好初值附近做信赖域小步改进",**on-policy PPO + BC 暖启动 + KL 早停**的稳定性正好契合;off-policy 的 replay 分布漂移 + 熵自调在稀疏瞬时奖励下反而难稳。
5. **为什么每臂去中心化(CTDE)** —— 24D 联合策略信用分配难;按臂解耦 + 全局 critic 既降搜索维度又保留协调评估,可扩展到任意臂数。
6. **为什么 BC 暖启动很关键(去掉则学不动)** —— 成功是瞬时联合窗口、奖励极稀疏,从零 PPO 探不到正样本(回报平 ~−72);BC 把解析前馈"装进"网络,直接落在 8°/s 的成功流形上,PPO 才有梯度可走。措辞用"关键/学不动",**不用"必需"**(一个对照证不了逻辑必需)。

---

## 7. 与 Cao 2022 / Wei 2025 的方法学差异(对标超越)

| 维度 | Cao 2022(双臂) | Wei 2025(单臂) | **本文** | 公式锚点 |
|---|---|---|---|---|
| 先验 | 固定基座 IK(**伪 GJM**) | GJM(项目级) | **·动量 GJM(物理正确)** | (3.2) vs (3.4) |
| 臂数 | 双臂 | 单臂 | **四臂(捕获+维修)** | §1.1 |
| RL 架构 | 单一混合策略 | 单一 TD3 | **三层 + 每臂分层 + BC 暖启动** | (4.1) |
| 可捕获转速 | ≤3.44°/s(自承崩) | <3°/s | **11.5°/s(3.5×)** | §5.1 |
| 模型/学习边界 | 无 | 无 | **首次定量刻画** | §5 |
| 动态奇异 | 未涉及 | 未涉及 | **发现并消除(arm3)** | §3.5 |

**一句答辩**:"组件成熟,但**面向翻滚捕获的 GJM 协调 + 三层残差架构综合、3.5× 结果、模型/学习边界刻画是新的**;工程上能解决前人解决不了的快翻滚捕获,本身就有价值。"

---

## 8. 公式速查表(可直接贴 PPT)

| # | 名称 | 公式 | 出处 |
|---|---|---|---|
| (2.1) | 基座反作用(动量守恒) | $v_b=-H_b^{-1}H_{bm}\dot\theta$ | `quad_arm_gjm_prior.py:103–121` |
| (3.2) | **真·动量 GJM** | $J_g=J_m-J_bH_b^{-1}H_{bm}$ | `:121` |
| (3.3) | 阻尼伪逆 IK | $\dot\theta=J_g^\top(J_gJ_g^\top+\lambda I)^{-1}v_{\text{des}}$ | `:62–65` |
| (3.4) | 伪 GJM(对照) | $J_t(I-J_b^{+}J_b)$ | `:67–75` |
| (3.5) | 姿态轴角误差 | $e_{\text{ori}}=\tfrac12\text{vee}(R_{\text{err}}-R_{\text{err}}^\top)$ | `:199–205` |
| (3.6) | CAG 自适应增益 | $\text{scale}_i=\kappa_i/\min_j\kappa_j$ | `:235–254` |
| (4.1) | 三层主控制律 | $a=a_{\text{GJM}}(p_{\text{aim}})+\rho\,\delta_{\text{RL}}(o)$ | `ppo_quad.py:385` |
| (4.2) | **速度前馈 lead** | $p_{\text{aim}}=p_{\text{site}}+T_{\text{lead}}(\omega\times(p_{\text{site}}-c))$ | `eval_tumbling_boundary.py:60–63` |
| (4.3) | 压缩高斯残差 | $\delta=\tanh(u)\rho_{\text{scale}},\,u\sim\mathcal N(\mu,\sigma^2)$ | `ppo_quad.py:128–143` |
| (4.4) | GAE 优势 | $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$ | `:173–184` |
| (4.5) | PPO 裁剪目标 | $L^{\text{clip}}=-\mathbb E[\min(r_t\hat A,\text{clip}(r_t,1{\pm}\epsilon)\hat A)]$ | `:518–521` |
| (4.6) | tanh 对数概率修正 | $\log\pi=\log\mathcal N(u)-\sum 2(\log2-u-\text{softplus}(-2u))$ | `:139–141` |
| (4.7) | **BC 暖启动目标** | $\delta^{\text{tgt}}=(a^{\text{ff}}-a^{\text{prior}})/\rho$ | `train_bc_armactor.py:63–69` |
| (4.8) | 翻滚捕获奖励 | $R=\sum w_k R_k+10\cdot\mathbb 1[\text{clean}]$ | `tumbling_capture_wrapper.py:107–113` |
| (1.4) | clean 成功判据 | $d<0.05\,\wedge\,\lVert\dot p_{\text{tip}}-v_{\text{point}}\rVert<0.05$ | `tumbling_capture_wrapper.py:111` |

### 关键超参一览(写实验节用)

GAE $\gamma{=}0.99,\lambda{=}0.95$;PPO clip $\epsilon{=}0.2$,target_kl $0.1$,ppo_epochs $5$,batch $128$;残差 $\rho_{\text{scale}}{=}2.0$、$\rho{=}0.4$、$d_{\text{th}}{=}0.15/0.20$ m;**稳定化** $\pi_{lr}{=}2\times10^{-5}$、reward_scale $0.05$、log_std lr $10\times$;BC lr $10^{-3}$、$T_{\text{lead}}{=}2.5$、训练带 $\omega\in[0.14,0.20]$ rad/s、30 epoch;网络 ArmActor $31{\to}(512,512){\to}6$、Critic $109{\to}(512,512){\to}1$。

---

## 附:PPT 取材映射(对应主稿 §6 的 15 页)

- P3 难点 → §1.1(自由漂浮)+ §2(动量守恒示意,公式 2.1)
- P6 创新一·GJM → §3.1–3.2(公式 3.2 vs 3.4 对照表)+ §3.5 三重验证
- P7 创新一·arm3 奇异 → §3.5
- P8/P10 创新二·架构 → §4.1 三层框图 + §4.3 网络结构 + §4.4 PPO
- P11 BC + 稳定化 → §4.5(两段流水线 + KL 爆炸对照表)
- **P12 头条·边界图 → §5.1 表 + §5.2/5.3 原理**
- P13 消融 → §6 的"为什么"清单
- P14 对标 → §7 表
