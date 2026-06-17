# 多方法捕获过程对比 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 围绕头条方法构建"记一次、画多张"的多方法捕获过程对比：统一逐时刻轨迹记录器 + 一组绘图脚本，输出运动轨迹/基座姿态/接触质量/能耗等多维度对比图。

**Architecture:** 统一记录器 `log_episode.py` 把 (method, condition, seed) 一集的每个时间步物理量落盘为 npz，并向 `aggregate.csv` 追加该集的标量汇总。绘图脚本只消费落盘数据。方法经 `methods.py` 注册表统一为同一 `Controller` 接口。SAC/BC 走"加载→冒烟验证闸→主面板 or 失败图"。

**Tech Stack:** Python 3, gym + MuJoCo (SpaceRobotEnv), PyTorch (PPO/SAC/BC 权重), numpy, pandas, matplotlib。

**关键既有 API（已核实，来自 `eval_omega_noise.py` / `tumbling_capture_wrapper.py`）：**
- 环境：`env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True), omega_range=(om,om), w_manip=0.0)`；`env.u` = unwrapped。
- 工况固定：基座质量 250kg（覆盖 `chasersat` body_mass + inertia 等比缩放）；自旋 8°/s → `om=np.radians(8.0)`；lead=2.0；rl_scale=0.4；噪声模型 `bias`（每集一个常偏置 `env._w = w_true + frac*|w_true|*randn(3)`）。
- prior：`pr=QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')`；`action = normalized_prior_action(pr, env.u.sim, extract_goals(obs))`。
- ff/ff_lpf：把 goals 的前两项替换为 `site + lead*(w x r)`（`site_vels` 用 `env._w`），再过 `normalized_prior_action`；ff_lpf 先对 `env._w` 一阶低通(alpha=0.8)。
- rl：`actors=[ArmActor(31,6)]*4`，`actors[i].load_state_dict(ck['actors'][i])`；两段门 `max_tip_distance(obs)<=0.2` 才施加残差；`delta[i*6:i*6+6]=actors[i].get_action(split_obs(obs)[i], deterministic=True)`；`action = pa + rl_scale*delta`。
- 步进：`obs2, r, done, info = env.step(action)`，`action` 先 `np.clip` 到 action_space。
- **info 每步含**：`d`(2,), `vmis`(2,), `e_ori`(2,), `clean`(bool), `omega`, `base_att_deg`, `base_drift_m`, `gjm_cond`, `run_len`。
- 侧臂 tip body：`SIDE_TIPS=("tip_frame","tip_frame1")`，捕获点 site：`SIDE_SITES=("dock_left","dock_right")`，阈值 `D_TOL=V_TOL=0.05`（均在 `tumbling_capture_wrapper`）。
- EE 位置/速度：`env.u.sim.data.get_body_xpos(SIDE_TIPS[a])` / `get_body_xvelp(...)`；基座：`get_body_xpos/xquat("chasersat")`，角速度 `get_body_xvelr("chasersat")`。

所有路径相对 worktree：`_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'`（脚本须 `os.chdir(_WT)` 并把 `utils`、`RL_algorithms/Torch/MARL_SAC`、`_WT` 加入 `sys.path`，与既有 eval 脚本一致）。新代码与输出落在主树 `/workspace/backup/spacerobot/analysis/capture_compare/`。

---

## File Structure

```
analysis/capture_compare/
  env_setup.py        # build_env(base_mass, omega_deg) + 250kg 覆盖 + 常量；probe 结果写入 layout.py
  layout.py           # Task 1 探针产出：ARM_QPOS_IDX/ARM_QVEL_IDX 等索引常量
  methods.py          # Controller 接口 + 5 个已验证方法工厂（prior/ff/ff_lpf/rl_clean/rl_dr）
  sac_method.py       # SAC loader（Task 8）
  bc_method.py        # BC loader（Task 9）
  log_episode.py      # 统一记录器：run_episode -> npz + aggregate.csv 行
  metrics.py          # 从一集 npz 计算标量汇总（capture/peak/rms/energy/jerk）
  run_data.py         # 编排：methods × conditions × seeds -> data/
  plot_timeseries.py  # 时间序列图（spec 列表驱动，多图）
  plot_3d.py          # EE 三维轨迹
  plot_distributions.py # 分布 boxplot（spec 驱动，多图）
  plot_comparison.py  # 雷达/退化条形/成对热力/评分表
  plot_sweeps.py      # 扫描图（拔高档）
  run_all.sh          # 一键
  README.md
  data/  figures/
```

每个文件单一职责；记录器对绘图无知，绘图只读 `data/`。

---

## 约定：统一脚本头

所有可执行脚本以此开头（消除路径/import 重复）：

```python
import os, sys
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    if p not in sys.path:
        sys.path.insert(0, p)
_OUT = '/workspace/backup/spacerobot/analysis/capture_compare'
```

固定工况常量（放 `env_setup.py`）：`BASE_MASS=250.0`，`SPIN_DEG=8.0`，`LEAD=2.0`，`RL_SCALE=0.4`，`TWO_STAGE=0.2`，`MAX_EP_LEN=150`，`NOISE_MODE='bias'`，`COND_CLEAN=('clean',0.0)`，`COND_NOISE=('noise',0.4)`。

---

### Task 1: 环境探针 — 锁定 info/索引布局

**Files:**
- Create: `analysis/capture_compare/probe_env.py`
- Create (产出): `analysis/capture_compare/layout.py`

- [ ] **Step 1: 写探针脚本**

```python
# analysis/capture_compare/probe_env.py
import os, sys
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, gym
import SpaceRobotEnv  # noqa
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS, SIDE_SITES

env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                             omega_range=(0.14,0.14), w_manip=0.0)
od = env.reset(); obs = od['observation']
m = env.u.sim.model
print('nq=', env.u.sim.data.qpos.shape, 'nv=', env.u.sim.data.qvel.shape, 'obs=', obs.shape)
print('njoint=', m.njnt)
for j in range(m.njnt):
    print(' jnt', j, m.joint_id2name(j), 'qposadr=', m.jnt_qposadr[j], 'dofadr=', m.jnt_dofadr[j])
a = np.zeros(env.action_space.shape); _,_,_,info = env.step(a)
print('info keys:', sorted(info.keys()))
print('d', info['d'], 'vmis', info['vmis'], 'base_att_deg', info['base_att_deg'])
print('xvelr chasersat', env.u.sim.data.get_body_xvelr('chasersat'))
for t in SIDE_TIPS+SIDE_SITES:
    try: print(t, 'xpos ok')
    except Exception as e: print(t, 'ERR', e)
```

- [ ] **Step 2: 运行探针，记录关节布局**

Run: `python analysis/capture_compare/probe_env.py 2>&1 | grep -vi warn`
Expected: 打印 `nq/nv/obs` 形状、每个 joint 名+qposadr+dofadr、info keys（应含 d/vmis/clean/base_att_deg/base_drift_m）、`xvelr chasersat` 为 3 向量。

- [ ] **Step 3: 据输出写 layout.py（用真实索引）**

把 4 条手臂各 6 关节的 qpos/qvel 地址填入（依据 Step 2 的 joint 名，侧臂 0/1 通常对应 `arm`/`arm1` 前缀的 6 个 joint）：

```python
# analysis/capture_compare/layout.py  —  Task1 探针实测后填入真实索引
# 侧臂(0,1)各6关节的 qpos / qvel 地址；上臂(2,3)训练中锁定但仍记录
ARM_QPOS_IDX = {0: [...], 1: [...], 2: [...], 3: [...]}   # 每项 6 个 int
ARM_QVEL_IDX = {0: [...], 1: [...], 2: [...], 3: [...]}
NQ = ...   # qpos 长度
NV = ...   # qvel 长度
JOINT_LIMITS = {0: [(lo,hi)]*6, 1: [(lo,hi)]*6}  # 来自 m.jnt_range，画限位线用
```

- [ ] **Step 4: 提交**

```bash
git add analysis/capture_compare/probe_env.py analysis/capture_compare/layout.py
git commit -m "feat(compare): env probe + confirmed joint/index layout"
```

---

### Task 2: `env_setup.py` — 统一建环境

**Files:**
- Create: `analysis/capture_compare/env_setup.py`
- Test: `analysis/capture_compare/tests/test_env_setup.py`

- [ ] **Step 1: 写失败测试**

```python
# analysis/capture_compare/tests/test_env_setup.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env_setup import build_env, BASE_MASS, SPIN_DEG

def test_build_env_sets_base_mass_and_spin():
    env = build_env(base_mass=BASE_MASS, omega_deg=SPIN_DEG)
    m = env.u.sim.model
    bid = m.body_name2id('chasersat')
    assert abs(float(m.body_mass[bid]) - BASE_MASS) < 1e-6
    env.reset()
    import numpy as np
    assert abs(np.linalg.norm(env._w) - np.radians(SPIN_DEG)) < 1e-6
```

- [ ] **Step 2: 运行验证失败**

Run: `cd analysis/capture_compare && python -m pytest tests/test_env_setup.py -v`
Expected: FAIL（`ModuleNotFoundError: env_setup` 或 `build_env` 未定义）

- [ ] **Step 3: 实现 env_setup.py**

```python
# analysis/capture_compare/env_setup.py
import os, sys
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, gym
import SpaceRobotEnv  # noqa
from tumbling_capture_wrapper import TumblingCaptureWrapper

BASE_MASS = 250.0; SPIN_DEG = 8.0; LEAD = 2.0; RL_SCALE = 0.4
TWO_STAGE = 0.2; MAX_EP_LEN = 150; NOISE_MODE = 'bias'
COND_CLEAN = ('clean', 0.0); COND_NOISE = ('noise', 0.4)
OUT = '/workspace/backup/spacerobot/analysis/capture_compare'

def build_env(base_mass=BASE_MASS, omega_deg=SPIN_DEG):
    om = np.radians(omega_deg)
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(om, om), w_manip=0.0)
    if base_mass is not None:
        m = env.u.sim.model; bid = m.body_name2id('chasersat')
        nom = float(m.body_mass[bid])
        m.body_mass[bid] = base_mass
        m.body_inertia[bid] = m.body_inertia[bid] * (base_mass / nom)
    return env
```

- [ ] **Step 4: 运行验证通过**

Run: `cd analysis/capture_compare && python -m pytest tests/test_env_setup.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/env_setup.py analysis/capture_compare/tests/test_env_setup.py
git commit -m "feat(compare): unified env builder (250kg/8deg fixed condition)"
```

---

### Task 3: `methods.py` — 5 个已验证方法的统一 Controller 接口

**Files:**
- Create: `analysis/capture_compare/methods.py`
- Test: `analysis/capture_compare/tests/test_methods.py`

接口约定：每个方法是一个工厂，返回带 `reset(env)` 和 `act(env, obs) -> action(24,)` 的对象；噪声注入由记录器在 `env.step` 前设置 `env._w`（与 eval_omega_noise 一致），方法内部读取 `env._w`。

- [ ] **Step 1: 写失败测试**

```python
# analysis/capture_compare/tests/test_methods.py
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env_setup import build_env
from methods import make_controller, ANALYTIC_METHODS

def test_each_analytic_method_returns_24d_action():
    env = build_env(); od = env.reset(); obs = od['observation']
    for name in ANALYTIC_METHODS:   # prior, ff, ff_lpf, rl_clean, rl_dr
        ctrl = make_controller(name)
        ctrl.reset(env)
        a = ctrl.act(env, obs)
        assert a.shape == (24,), f'{name} -> {a.shape}'
        assert np.isfinite(a).all(), f'{name} non-finite'
```

- [ ] **Step 2: 运行验证失败**

Run: `cd analysis/capture_compare && python -m pytest tests/test_methods.py -v`
Expected: FAIL（`methods` 未定义）

- [ ] **Step 3: 实现 methods.py**

```python
# analysis/capture_compare/methods.py
import os, numpy as np, torch
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import (ArmActor, split_obs, extract_goals,
                      normalized_prior_action, max_tip_distance)
from tumbling_capture_wrapper import SIDE_SITES
from env_setup import LEAD, RL_SCALE, TWO_STAGE

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
PPO_CKPTS = {'rl_clean': 'runs/ppo_quad/ppo_final_epoch30.pt',
             'rl_dr':    'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'}
ANALYTIC_METHODS = ['prior', 'ff', 'ff_lpf', 'rl_clean', 'rl_dr']

def _site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]

class _PriorCtrl:
    def __init__(self, mode, lpf_alpha=0.8):
        self.mode = mode; self.lpf_alpha = lpf_alpha
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    def reset(self, env):
        self._wfilt = env._w.copy()
    def act(self, env, obs):
        if self.mode == 'ff_lpf':
            self._wfilt = self.lpf_alpha*self._wfilt + (1-self.lpf_alpha)*env._w
            env._w = self._wfilt.copy()
        cur = extract_goals(obs)
        if self.mode == 'prior':
            return normalized_prior_action(self.pr, env.u.sim, cur)
        sites, vs = _site_vels(env)
        lg = cur.copy(); lg[0] = sites[0] + LEAD*vs[0]; lg[1] = sites[1] + LEAD*vs[1]
        return normalized_prior_action(self.pr, env.u.sim, lg)

class _RLCtrl:
    def __init__(self, ckpt):
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
        ck = torch.load(os.path.join(_WT, ckpt), map_location='cpu')
        self.actors = [ArmActor(31, 6) for _ in range(4)]
        for i in range(4): self.actors[i].load_state_dict(ck['actors'][i])
    def reset(self, env): pass
    def act(self, env, obs):
        cur = extract_goals(obs); pa = normalized_prior_action(self.pr, env.u.sim, cur)
        delta = np.zeros(24)
        if max_tip_distance(obs) <= TWO_STAGE:
            ol = split_obs(obs)
            for i in (0, 1):
                with torch.no_grad():
                    a, _, _ = self.actors[i].get_action(
                        torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                delta[i*6:i*6+6] = a.numpy()
        return pa + RL_SCALE*delta

def make_controller(name):
    if name in ('prior', 'ff', 'ff_lpf'): return _PriorCtrl(name)
    if name in PPO_CKPTS: return _RLCtrl(PPO_CKPTS[name])
    raise KeyError(name)
```

- [ ] **Step 4: 运行验证通过**

Run: `cd analysis/capture_compare && python -m pytest tests/test_methods.py -v`
Expected: PASS（5 方法各产出 24 维有限动作）

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/methods.py analysis/capture_compare/tests/test_methods.py
git commit -m "feat(compare): unified Controller registry for 5 verified methods"
```

---

### Task 4: `log_episode.py` — 统一逐时刻记录器

**Files:**
- Create: `analysis/capture_compare/log_episode.py`
- Test: `analysis/capture_compare/tests/test_log_episode.py`

- [ ] **Step 1: 写失败测试**

```python
# analysis/capture_compare/tests/test_log_episode.py
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from log_episode import run_episode

def test_run_episode_writes_npz_with_expected_keys(tmp_path):
    rec = run_episode('prior', cond=('clean', 0.0), seed=7000,
                      max_ep_len=20, out_dir=str(tmp_path))
    f = rec['npz_path']; d = np.load(f)
    for k in ['t','ee0_pos','ee1_pos','site0_pos','dist','vmis',
              'base_pos','base_quat','base_omega','base_att_deg','action','clean']:
        assert k in d.files, f'missing {k}'
    T = d['t'].shape[0]
    assert d['ee0_pos'].shape == (T, 3)
    assert d['dist'].shape == (T, 2)
    assert d['action'].shape == (T, 24)
    assert 0 < T <= 20
```

- [ ] **Step 2: 运行验证失败**

Run: `cd analysis/capture_compare && python -m pytest tests/test_log_episode.py -v`
Expected: FAIL（`log_episode` 未定义）

- [ ] **Step 3: 实现 log_episode.py**

```python
# analysis/capture_compare/log_episode.py
import os, numpy as np
from env_setup import build_env, MAX_EP_LEN, NOISE_MODE, OUT
from methods import make_controller
from tumbling_capture_wrapper import SIDE_TIPS, SIDE_SITES
from layout import ARM_QPOS_IDX, ARM_QVEL_IDX

def _tag(method, cond, seed):
    return f"{method}__{cond[0]}__seed{seed}"

def run_episode(method, cond, seed, max_ep_len=MAX_EP_LEN, out_dir=None, ctrl=None):
    out_dir = out_dir or os.path.join(OUT, 'data', 'timeseries')
    os.makedirs(out_dir, exist_ok=True)
    cond_name, frac = cond
    env = build_env()
    ctrl = ctrl or make_controller(method)
    rng = np.random.RandomState(seed)
    np.random.seed(seed); env.u.seed(seed)
    od = env.reset(); obs = od['observation']
    w_true = env._w.copy(); wn = float(np.linalg.norm(w_true))
    bias = frac*wn*rng.randn(3) if frac > 0 else np.zeros(3)
    ctrl.reset(env)
    log = {k: [] for k in
           ['t','ee0_pos','ee1_pos','ee0_vel','ee1_vel','site0_pos','site1_pos',
            'dist','vmis','e_ori','base_pos','base_quat','base_omega',
            'base_att_deg','base_drift_m','action','reward','clean','qpos','qvel']}
    cap_step = -1
    for t in range(max_ep_len):
        env._w = (w_true + bias) if frac > 0 else w_true.copy()   # bias 噪声模型
        action = ctrl.act(env, obs)
        action = np.clip(action, env.action_space.low, env.action_space.high)
        sd = env.u.sim.data
        ee0 = sd.get_body_xpos(SIDE_TIPS[0]).copy(); ee1 = sd.get_body_xpos(SIDE_TIPS[1]).copy()
        v0 = sd.get_body_xvelp(SIDE_TIPS[0]).copy();  v1 = sd.get_body_xvelp(SIDE_TIPS[1]).copy()
        s0 = sd.get_site_xpos(SIDE_SITES[0]).copy();  s1 = sd.get_site_xpos(SIDE_SITES[1]).copy()
        bp = sd.get_body_xpos("chasersat").copy(); bq = sd.get_body_xquat("chasersat").copy()
        bw = sd.get_body_xvelr("chasersat").copy()
        qpos = sd.qpos.copy(); qvel = sd.qvel.copy()
        obs2, r, done, info = env.step(action)
        for key, val in [('t',t),('ee0_pos',ee0),('ee1_pos',ee1),('ee0_vel',v0),('ee1_vel',v1),
                         ('site0_pos',s0),('site1_pos',s1),('dist',info['d'].copy()),
                         ('vmis',info['vmis'].copy()),('e_ori',info['e_ori'].copy()),
                         ('base_pos',bp),('base_quat',bq),('base_omega',bw),
                         ('base_att_deg',info['base_att_deg']),('base_drift_m',info['base_drift_m']),
                         ('action',action.copy()),('reward',float(r)),('clean',bool(info['clean'])),
                         ('qpos',qpos),('qvel',qvel)]:
            log[key].append(val)
        if info['clean'] and cap_step < 0: cap_step = t
        obs = obs2['observation'] if isinstance(obs2, dict) else obs2
        if done: break
    arrs = {k: np.array(v) for k, v in log.items()}
    arrs['cap_step'] = np.array(cap_step)
    arrs['method'] = method; arrs['cond'] = cond_name; arrs['seed'] = seed
    npz_path = os.path.join(out_dir, _tag(method, cond, seed) + '.npz')
    np.savez_compressed(npz_path, **arrs)
    return {'npz_path': npz_path, 'cap_step': cap_step, 'T': len(arrs['t'])}
```

- [ ] **Step 4: 运行验证通过**

Run: `cd analysis/capture_compare && python -m pytest tests/test_log_episode.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/log_episode.py analysis/capture_compare/tests/test_log_episode.py
git commit -m "feat(compare): unified per-timestep episode logger -> npz"
```

---

### Task 5: `metrics.py` — 单集标量汇总

**Files:**
- Create: `analysis/capture_compare/metrics.py`
- Test: `analysis/capture_compare/tests/test_metrics.py`

- [ ] **Step 1: 写失败测试**

```python
# analysis/capture_compare/tests/test_metrics.py
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from log_episode import run_episode
from metrics import episode_metrics

def test_metrics_keys_and_ranges(tmp_path):
    rec = run_episode('prior', ('clean',0.0), 7000, max_ep_len=30, out_dir=str(tmp_path))
    d = np.load(rec['npz_path'])
    mrow = episode_metrics(d)
    for k in ['method','cond','seed','captured','time_to_capture','contact_speed',
              'base_att_peak','base_att_rms','base_drift_peak','energy','jerk_rms','final_dist']:
        assert k in mrow, f'missing {k}'
    assert mrow['base_att_peak'] >= 0
    assert mrow['energy'] >= 0
```

- [ ] **Step 2: 运行验证失败**

Run: `cd analysis/capture_compare && python -m pytest tests/test_metrics.py -v`
Expected: FAIL（`metrics` 未定义）

- [ ] **Step 3: 实现 metrics.py**

```python
# analysis/capture_compare/metrics.py
import numpy as np

def episode_metrics(d):
    cap = int(d['cap_step']); T = len(d['t'])
    captured = cap >= 0
    dist = d['dist']; vmis = d['vmis']; att = d['base_att_deg']
    act = d['action']
    contact_speed = float(np.mean(vmis[cap])) if captured else float('nan')
    jerk = np.diff(act, axis=0) if T > 1 else np.zeros((1, act.shape[1]))
    return {
        'method': str(d['method']), 'cond': str(d['cond']), 'seed': int(d['seed']),
        'captured': int(captured),
        'time_to_capture': int(cap) if captured else -1,
        'contact_speed': contact_speed,
        'base_att_peak': float(np.max(att)),
        'base_att_rms': float(np.sqrt(np.mean(att**2))),
        'base_drift_peak': float(np.max(d['base_drift_m'])) * 1000.0,  # mm
        'energy': float(np.sum(act**2)),
        'jerk_rms': float(np.sqrt(np.mean(jerk**2))),
        'final_dist': float(np.mean(dist[-1])) * 100.0,  # cm
    }
```

- [ ] **Step 4: 运行验证通过**

Run: `cd analysis/capture_compare && python -m pytest tests/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/metrics.py analysis/capture_compare/tests/test_metrics.py
git commit -m "feat(compare): per-episode scalar metrics"
```

---

### Task 6: `run_data.py` — 编排数据生成

**Files:**
- Create: `analysis/capture_compare/run_data.py`

- [ ] **Step 1: 实现编排脚本**

```python
# analysis/capture_compare/run_data.py
import os, sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import COND_CLEAN, COND_NOISE, OUT
from log_episode import run_episode
from metrics import episode_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+',
                    default=['prior','ff','ff_lpf','rl_clean','rl_dr'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[7000])  # 多种子: 7000..7009
    ap.add_argument('--repr-seed', type=int, default=7000)           # 过程曲线代表种子
    args = ap.parse_args()
    conds = [COND_CLEAN, COND_NOISE]
    rows = []
    for method in args.methods:
        for cond in conds:
            for seed in args.seeds:
                rec = run_episode(method, cond, seed)
                d = np.load(rec['npz_path'])
                rows.append(episode_metrics(d))
                print(f'[{method}/{cond[0]}/seed{seed}] cap_step={rec["cap_step"]} T={rec["T"]}',
                      flush=True)
    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'data', 'aggregate.csv'), index=False)
    print('[done] wrote data/aggregate.csv with', len(rows), 'rows')

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 冒烟 — 5 方法 × 2 工况 × 代表种子**

Run: `python analysis/capture_compare/run_data.py --seeds 7000 2>&1 | grep -vi warn | tail -20`
Expected: 10 行 `[method/cond/seedN] cap_step=… T=…`；干净工况下 prior/ff/rl_* 多为 `cap_step>=0`；写出 `data/aggregate.csv`（10 行）。

- [ ] **Step 3: 提交**

```bash
git add analysis/capture_compare/run_data.py
git commit -m "feat(compare): orchestrate data generation (methods x conditions x seeds)"
```

---

### Task 7: `plot_timeseries.py` — 时间序列对比图（spec 驱动，多图）

**Files:**
- Create: `analysis/capture_compare/plot_timeseries.py`

一个 spec 列表驱动多张图：每个 spec = (输出名, 取数函数, y 标签, 单位换算)。新增维度 = 往列表加一项（这是"记一次画多张"的兑现）。

- [ ] **Step 1: 实现绘图引擎**

```python
# analysis/capture_compare/plot_timeseries.py
import os, sys, glob, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT

DATA = os.path.join(OUT, 'data', 'timeseries'); FIG = os.path.join(OUT, 'figures')
METHOD_ORDER = ['prior','ff','ff_lpf','rl_clean','rl_dr','sac','bc']
COLORS = {'prior':'#7f7f7f','ff':'#1f77b4','ff_lpf':'#17becf','rl_clean':'#2ca02c',
          'rl_dr':'#d62728','sac':'#9467bd','bc':'#8c564b'}

def _load(method, cond, seed):
    f = os.path.join(DATA, f'{method}__{cond}__seed{seed}.npz')
    return np.load(f) if os.path.exists(f) else None

# spec: (name, fn(d)->1D series, ylabel, ylim_bottom0)
SPECS = [
    ('dist',      lambda d: d['dist'].mean(1)*100,        'mean tip→point dist (cm)', True),
    ('base_att',  lambda d: d['base_att_deg'],            'base attitude err (deg)',  True),
    ('vmis',      lambda d: d['vmis'].mean(1)*100,        'rel. contact speed (cm/s)',True),
    ('base_drift',lambda d: d['base_drift_m']*1000,       'base drift (mm)',          True),
    ('base_omega',lambda d: np.linalg.norm(d['base_omega'],axis=1), 'base |ω| (rad/s)', True),
    ('energy_cum',lambda d: np.cumsum((d['action']**2).sum(1)), 'cumulative effort (Σa²)', True),
]

def plot_all(seed=7000, conds=('clean','noise')):
    os.makedirs(FIG, exist_ok=True)
    methods = [m for m in METHOD_ORDER if _load(m, 'clean', seed) is not None]
    for name, fn, ylabel, b0 in SPECS:
        fig, axes = plt.subplots(1, len(conds), figsize=(5.2*len(conds), 4), sharey=True)
        if len(conds) == 1: axes = [axes]
        for ax, cond in zip(axes, conds):
            for m in methods:
                d = _load(m, cond, seed)
                if d is None: continue
                y = fn(d); ax.plot(np.arange(len(y)), y, color=COLORS.get(m), label=m, lw=1.6)
                cs = int(d['cap_step'])
                if cs >= 0: ax.scatter([cs], [y[cs]], color=COLORS.get(m), s=28, zorder=5)
            ax.set_title(f'{cond}'); ax.set_xlabel('timestep')
            if b0: ax.set_ylim(0, None)
        axes[0].set_ylabel(ylabel); axes[-1].legend(fontsize=8)
        for ext in ('png','pdf','svg'):
            fig.savefig(os.path.join(FIG, f'ts_{name}.{ext}'), bbox_inches='tight')
        plt.close(fig); print('[fig] ts_'+name)

if __name__ == '__main__':
    plot_all()
```

- [ ] **Step 2: 运行并核验输出**

Run: `python analysis/capture_compare/plot_timeseries.py 2>&1 | grep -vi warn`
Then: `ls -la analysis/capture_compare/figures/ts_*.png`
Expected: 打印 6 个 `[fig] ts_…`；生成 `ts_dist/ts_base_att/ts_vmis/ts_base_drift/ts_base_omega/ts_energy_cum` 各 png/pdf/svg。

- [ ] **Step 3: 提交**

```bash
git add analysis/capture_compare/plot_timeseries.py
git commit -m "feat(compare): spec-driven time-series comparison figures (6 panels)"
```

---

### Task 8: `plot_3d.py` — EE 三维轨迹

**Files:**
- Create: `analysis/capture_compare/plot_3d.py`

- [ ] **Step 1: 实现**

```python
# analysis/capture_compare/plot_3d.py
import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import _load, METHOD_ORDER, COLORS

FIG = os.path.join(OUT, 'figures')

def plot_3d(seed=7000, conds=('clean','noise')):
    os.makedirs(FIG, exist_ok=True)
    methods = [m for m in METHOD_ORDER if _load(m,'clean',seed) is not None]
    for cond in conds:
        fig = plt.figure(figsize=(7,6)); ax = fig.add_subplot(111, projection='3d')
        for m in methods:
            d = _load(m, cond, seed)
            if d is None: continue
            ee = d['ee0_pos']
            ax.plot(ee[:,0], ee[:,1], ee[:,2], color=COLORS.get(m), label=m, lw=1.5)
            ax.scatter(ee[0,0],ee[0,1],ee[0,2], color=COLORS.get(m), marker='o', s=20)
        site = _load(methods[0], cond, seed)['site0_pos']
        ax.plot(site[:,0],site[:,1],site[:,2], 'k--', lw=1, alpha=0.6, label='capture site')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        ax.set_title(f'arm0 tip 3D trajectory ({cond})'); ax.legend(fontsize=8)
        for ext in ('png','pdf','svg'):
            fig.savefig(os.path.join(FIG, f'traj3d_{cond}.{ext}'), bbox_inches='tight')
        plt.close(fig); print('[fig] traj3d_'+cond)

if __name__ == '__main__':
    plot_3d()
```

- [ ] **Step 2: 运行核验**

Run: `python analysis/capture_compare/plot_3d.py 2>&1 | grep -vi warn && ls analysis/capture_compare/figures/traj3d_*.png`
Expected: `[fig] traj3d_clean` / `traj3d_noise`；生成对应 png。

- [ ] **Step 3: 提交**

```bash
git add analysis/capture_compare/plot_3d.py
git commit -m "feat(compare): 3D end-effector trajectory figures"
```

---

### Task 9: `plot_distributions.py` — 多种子分布 boxplot（spec 驱动）

**Files:**
- Create: `analysis/capture_compare/plot_distributions.py`

- [ ] **Step 1: 先扩多种子数据**

Run: `python analysis/capture_compare/run_data.py --seeds 7000 7001 7002 7003 7004 7005 7006 7007 7008 7009 2>&1 | grep -vi warn | tail -5`
Expected: 100 行；`data/aggregate.csv` 含 100 行（5 方法×2 工况×10 种子）。

- [ ] **Step 2: 实现 boxplot 引擎**

```python
# analysis/capture_compare/plot_distributions.py
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS

FIG = os.path.join(OUT,'figures')
# (列名, 标题, 仅成功集?)
SPECS = [('contact_speed','contact speed at capture (m/s)', True),
         ('base_att_peak','base attitude peak (deg)', False),
         ('base_att_rms','base attitude RMS (deg)', False),
         ('base_drift_peak','base drift peak (mm)', False),
         ('time_to_capture','time-to-capture (steps)', True),
         ('energy','control effort (Σa²)', False),
         ('final_dist','final tip dist (cm)', False)]

def plot_all():
    df = pd.read_csv(os.path.join(OUT,'data','aggregate.csv'))
    methods = [m for m in METHOD_ORDER if m in set(df['method'])]
    os.makedirs(FIG, exist_ok=True)
    for col, title, succ_only in SPECS:
        fig, axes = plt.subplots(1, 2, figsize=(11,4), sharey=True)
        for ax, cond in zip(axes, ['clean','noise']):
            data = []
            for m in methods:
                sub = df[(df.method==m)&(df.cond==cond)]
                if succ_only: sub = sub[sub.captured==1]
                data.append(sub[col].dropna().values)
            bp = ax.boxplot(data, labels=methods, patch_artist=True)
            for patch, m in zip(bp['boxes'], methods): patch.set_facecolor(COLORS.get(m,'#ccc'))
            ax.set_title(f'{title} — {cond}'); ax.tick_params(axis='x', rotation=30)
        for ext in ('png','pdf','svg'):
            fig.savefig(os.path.join(FIG, f'box_{col}.{ext}'), bbox_inches='tight')
        plt.close(fig); print('[fig] box_'+col)

if __name__ == '__main__':
    plot_all()
```

- [ ] **Step 3: 运行核验**

Run: `python analysis/capture_compare/plot_distributions.py 2>&1 | grep -vi warn && ls analysis/capture_compare/figures/box_*.png | wc -l`
Expected: 7 个 `[fig] box_…`；7 个 box png。

- [ ] **Step 4: 提交**

```bash
git add analysis/capture_compare/plot_distributions.py
git commit -m "feat(compare): multi-seed distribution boxplots (7 metrics)"
```

---

### Task 10: `plot_comparison.py` — 雷达 / 退化条形 / 评分表

**Files:**
- Create: `analysis/capture_compare/plot_comparison.py`

- [ ] **Step 1: 实现综合对比图**

```python
# analysis/capture_compare/plot_comparison.py
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import METHOD_ORDER, COLORS

FIG = os.path.join(OUT,'figures')
# 五个雷达轴：越大越好。把原始指标归一到[0,1]（成功率↑、软捕获=1-接触速度、低扰动、低能耗、快收敛）
def _agg(df):
    g = df.groupby(['method','cond'])
    out = g.agg(capture_rate=('captured','mean'),
                contact=('contact_speed','mean'),
                att=('base_att_peak','mean'),
                energy=('energy','mean'),
                ttc=('time_to_capture', lambda s: np.mean(s[s>=0]) if (s>=0).any() else np.nan)).reset_index()
    return out

def _norm_good(s, invert):
    s = s.astype(float); lo, hi = np.nanmin(s), np.nanmax(s)
    if hi-lo < 1e-9: return np.ones_like(s)*0.5
    n = (s-lo)/(hi-lo)
    return 1-n if invert else n

def plot_all():
    df = pd.read_csv(os.path.join(OUT,'data','aggregate.csv'))
    a = _agg(df); os.makedirs(FIG, exist_ok=True)
    a['s_cap']=_norm_good(a['capture_rate'],False); a['s_soft']=_norm_good(a['contact'],True)
    a['s_base']=_norm_good(a['att'],True); a['s_energy']=_norm_good(a['energy'],True)
    a['s_fast']=_norm_good(a['ttc'],True)
    axes_lbl=['capture','soft-contact','low base dist.','low energy','fast']
    score_cols=['s_cap','s_soft','s_base','s_energy','s_fast']
    methods=[m for m in METHOD_ORDER if m in set(a['method'])]
    # --- 雷达（noise 工况）---
    sub=a[a.cond=='noise']; ang=np.linspace(0,2*np.pi,len(axes_lbl),endpoint=False)
    ang=np.r_[ang,ang[:1]]
    fig=plt.figure(figsize=(7,7)); ax=fig.add_subplot(111,polar=True)
    for m in methods:
        r=sub[sub.method==m][score_cols].values
        if not len(r): continue
        r=np.r_[r[0],r[0][:1]]; ax.plot(ang,r,color=COLORS.get(m),label=m); ax.fill(ang,r,color=COLORS.get(m),alpha=0.1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(axes_lbl); ax.set_title('multi-metric radar (noise)'); ax.legend(bbox_to_anchor=(1.2,1.0),fontsize=8)
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'radar_noise.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] radar_noise')
    # --- 干净→噪声 退化条形（捕获率掉多少）---
    piv=a.pivot(index='method',columns='cond',values='capture_rate').reindex(methods)
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(methods)); w=0.35
    ax.bar(x-w/2,piv['clean'],w,label='clean',color='#9ecae1')
    ax.bar(x+w/2,piv['noise'],w,label='noise',color='#fc9272')
    ax.set_xticks(x); ax.set_xticklabels(methods,rotation=30); ax.set_ylabel('capture rate')
    ax.set_title('clean→noise degradation (the crossover)'); ax.legend()
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'degradation_bar.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] degradation_bar')
    # --- 综合评分表 CSV（noise 工况均分）---
    sub2=sub.copy(); sub2['overall']=sub2[score_cols].mean(1)
    sub2[['method','overall']+score_cols].sort_values('overall',ascending=False)\
        .to_csv(os.path.join(OUT,'data','scoreboard_noise.csv'),index=False)
    print('[csv] scoreboard_noise.csv')

if __name__ == '__main__':
    plot_all()
```

- [ ] **Step 2: 运行核验**

Run: `python analysis/capture_compare/plot_comparison.py 2>&1 | grep -vi warn && cat analysis/capture_compare/data/scoreboard_noise.csv`
Expected: `[fig] radar_noise` / `[fig] degradation_bar` / `[csv] scoreboard_noise.csv`；评分表中 `rl_dr` 的 overall 应居前（noise 工况鲁棒）。

- [ ] **Step 3: 提交**

```bash
git add analysis/capture_compare/plot_comparison.py
git commit -m "feat(compare): radar + degradation-bar + scoreboard"
```

---

### Task 11: SAC 在翻滚任务上重训（off-policy 公平对照）

**判定（已核实）：老 SAC checkpoint 不可用——`sac_quad.py` 用 `configure_base_constrained_env`（基座受限静态任务，obs 97 维），而本对比是 `TumblingCaptureWrapper`（8°/s 翻滚，obs 109 维）。任务与观测维度均不同 → 必须在相同翻滚任务上重训，与 PPO 同口径（GJM prior + per-arm 残差）。**

本任务在核心基础设施（Task 1–6）跑通后执行，复用 `env_setup.py` / `methods.py` 的环境与 prior 残差接口。

**Files:**
- Create: `analysis/capture_compare/train_sac_tumbling.py`
- Create: `analysis/capture_compare/sac_method.py`
- Create: `analysis/capture_compare/gate_sac.py`

- [ ] **Step 1: 探针确认 SAC 核心 API（actor 输入维 + update 接口）**

Run: `python -c "import os,sys;_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach';[sys.path.insert(0,os.path.join(_WT,p)) for p in ['RL_algorithms/Torch/MARL_SAC','utils','']];import inspect,core_quad;print([n for n in dir(core_quad) if 'Actor' in n or 'AC' in n or 'Critic' in n]);import core_quad as C;cls=[getattr(C,n) for n in dir(C) if 'ActorCritic' in n][0];print(cls.__name__);print(inspect.signature(cls.__init__))"`
Expected: 打印 AC 类名与 `__init__` 签名（per-arm actor 输入维、动作维、hidden）。据此确认 SAC 的 per-arm 残差能否直接吃 `split_obs` 的 31 维（与 PPO 一致）。同时读 `sac_quad.py` 的 `update`/`ReplayBuffer` 用法，确定最小训练循环所需调用。

- [ ] **Step 2: 实现 train_sac_tumbling.py（翻滚任务 + GJM prior + per-arm SAC 残差）**

复用 ppo_quad 的残差接口（`split_obs`/`normalized_prior_action`/`max_tip_distance`/two-stage 门），把 on-policy 更新换成 sac_quad 的 SAC 更新（`core_quad` 的 AC + `memory.ReplayBuffer`）。环境用 `env_setup.build_env()`（250kg/8°/s）。训练循环骨架：

```python
# analysis/capture_compare/train_sac_tumbling.py  （SAC 残差在翻滚任务上重训）
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import build_env, RL_SCALE, TWO_STAGE, MAX_EP_LEN, OUT
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import split_obs, extract_goals, normalized_prior_action, max_tip_distance
import core_quad, memory   # Step1 确认的类/缓冲

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--steps-per-epoch', type=int, default=4000)
    ap.add_argument('--start-steps', type=int, default=10000)
    ap.add_argument('--w-noise-frac', type=float, default=0.0)  # clean SAC; >0 训 DR 版（可选）
    ap.add_argument('--out', default=os.path.join(OUT, 'runs', 'sac_tumbling'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    env = build_env()
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    # AC + replay 按 Step1 签名构造：per-arm actor 输入 31, 动作 6 (侧臂 0,1)。
    # 动作语义 = 残差 delta；环境施加 action = prior + RL_SCALE*delta（仅 two-stage 门内）。
    ac = core_quad.<ACClass>(obs_dim=31, act_dim=6, ...)        # Step1 填真实签名
    buf = memory.ReplayBuffer(obs_dim=31, act_dim=6, size=int(1e6))
    # ... 标准 SAC: rollout 收 (split-obs, delta, r, next, done) 到 buf；start_steps 内随机探索；
    #     之后每步 ac.act + buf.store；按 sac_quad 的 update(buf.sample_batch()) 更新；
    #     施加到环境的真实 action = prior + RL_SCALE*delta，two-stage 门外 delta=0。
    # 训练完保存（与 SACCtrl 加载格式对齐）：
    torch.save({'ac_state_dict': ac.state_dict(), 'residual_act_scale': RL_SCALE,
                'two_stage': TWO_STAGE, 'obs_dim': 31, 'act_dim': 6,
                'epoch': a.epochs}, os.path.join(a.out, 'sac_tumbling_final.pt'))
    print('[saved]', os.path.join(a.out, 'sac_tumbling_final.pt'))

if __name__ == '__main__':
    main()
```

> 执行说明：Step1 锁定真实 AC 类签名与 SAC update 调用后，把 `<ACClass>`/`...` 替换为实测值，并补全 SAC 更新循环（直接搬 `sac_quad.py` 中 `compute_loss_q`/`compute_loss_pi`/软更新那段，剥掉其 base-constrained 专用逻辑）。这是本计划唯一需要在执行期据探针补全的训练循环——审查时重点核对它确实在 `TumblingCaptureWrapper`、残差叠加在 prior 上、且只在 two-stage 门内施加残差。

- [ ] **Step 3: 短跑冒烟（确认能学、不崩）**

Run: `python analysis/capture_compare/train_sac_tumbling.py --epochs 5 --steps-per-epoch 1000 --start-steps 500 --out analysis/capture_compare/runs/sac_smoke 2>&1 | grep -vi warn | tail -10`
Expected: 跑完 5 epoch 无异常，保存 `sac_smoke/sac_tumbling_final.pt`；打印的 episode return 不应是 NaN/爆炸。

- [ ] **Step 4: 正式训练（clean SAC；时间富余再训 DR 版 `--w-noise-frac 0.4`）**

Run: `python analysis/capture_compare/train_sac_tumbling.py --epochs 200 --out analysis/capture_compare/runs/sac_tumbling 2>&1 | tee analysis/capture_compare/runs/sac_tumbling.log | grep -viE 'warn|Deprecat' | tail -20`
Expected: 训练完成，保存 `sac_tumbling/sac_tumbling_final.pt`。（后台长跑；可用 run_in_background）

- [ ] **Step 5: 实现 sac_method.py（加载重训权重）**

```python
# analysis/capture_compare/sac_method.py
import os, numpy as np, torch
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action, split_obs, max_tip_distance
import core_quad
SAC_CKPT = os.path.join('/workspace/backup/spacerobot/analysis/capture_compare',
                        'runs', 'sac_tumbling', 'sac_tumbling_final.pt')

class SACCtrl:
    def __init__(self, ckpt=SAC_CKPT):
        ck = torch.load(ckpt, map_location='cpu')
        self.scale = float(ck['residual_act_scale']); self.two = float(ck['two_stage'])
        self.ac = core_quad.<ACClass>(obs_dim=31, act_dim=6, ...)   # 同 Step1 签名
        self.ac.load_state_dict(ck['ac_state_dict']); 
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    def reset(self, env): pass
    def act(self, env, obs):
        cur = extract_goals(obs); pa = normalized_prior_action(self.pr, env.u.sim, cur)
        delta = np.zeros(24)
        if max_tip_distance(obs) <= self.two:
            ol = split_obs(obs)
            for i in (0,1):
                with torch.no_grad():
                    a = self.ac.act(torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)  # Step1 确认 act 接口
                delta[i*6:i*6+6] = np.asarray(a).reshape(-1)[:6]
        return pa + self.scale*delta
```

- [ ] **Step 6: 实现并运行验证闸**

```python
# analysis/capture_compare/gate_sac.py
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import COND_CLEAN
from log_episode import run_episode
from sac_method import SACCtrl

def main():
    rec = run_episode('sac', COND_CLEAN, 7000, ctrl=SACCtrl())
    d = np.load(rec['npz_path'])
    final = float(np.mean(d['dist'][-1]))*100
    print(f'[gate-sac] cap_step={rec["cap_step"]} final_dist={final:.1f}cm')
    print('[gate-sac] VERDICT:',
          'MEANINGFUL -> include in main panels' if (rec['cap_step']>=0 or final<30)
          else 'FLAILS -> off-policy failure figure only (fair-shot, same task)')

if __name__ == '__main__':
    main()
```

Run: `python analysis/capture_compare/gate_sac.py 2>&1 | grep -vi warn`
Expected: 打印 VERDICT。**MEANINGFUL** → Task 13 接入主面板；**FLAILS** → 作"off-policy 在同任务下公平一搏仍失败"的失败图（比老 checkpoint 更有说服力，因排除了任务不匹配的质疑）。

- [ ] **Step 7: 提交**

```bash
git add analysis/capture_compare/train_sac_tumbling.py analysis/capture_compare/sac_method.py analysis/capture_compare/gate_sac.py
git commit -m "feat(compare): retrain SAC on tumbling task (fair off-policy baseline) + loader + gate"
```

---

### Task 12: BC 方法 + 验证闸

**Files:**
- Create: `analysis/capture_compare/bc_method.py`
- Create: `analysis/capture_compare/gate_bc.py`

**判定：BC 用任务匹配的 `runs/tumbling_bc.pt`（`train_tumbling_bc.py` 在 `TumblingCaptureWrapper` 上训，`ResidualPolicy` + GJM prior 残差形式），不用 stage1 静态的 `residual_bc_seed42.pt`。**

- [ ] **Step 1: 探针确认 tumbling_bc 结构 + ResidualPolicy 接口**

Run: `python -c "import os,sys;_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach';[sys.path.insert(0,os.path.join(_WT,p)) for p in ['RL_algorithms/Torch/MARL_SAC','utils','']];import torch,inspect;import residual_policy as R;print('ACTIVE_ACTION_DIM',R.ACTIVE_ACTION_DIM);print(inspect.signature(R.ResidualPolicy.__init__));ck=torch.load('/workspace/backup/spacerobot/runs/tumbling_bc.pt',map_location='cpu');print('ckpt keys',list(ck.keys()));print('residual_scale',ck.get('residual_scale'))"`
Expected: 打印 `ACTIVE_ACTION_DIM`(应为 12=两侧臂)、`ResidualPolicy.__init__` 签名、ckpt 键(`policy`,`residual_scale`)。据此确定如何重建并加载。

- [ ] **Step 2: 实现 bc_method.py（ResidualPolicy + tumbling_bc.pt）**

```python
# analysis/capture_compare/bc_method.py
import os, numpy as np, torch
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action, max_tip_distance, split_obs
from residual_policy import ResidualPolicy, ACTIVE_ACTION_DIM, combine_prior_residual  # Step1 确认
from env_setup import TWO_STAGE
BC_CKPT = '/workspace/backup/spacerobot/runs/tumbling_bc.pt'

class BCCtrl:
    """翻滚任务 BC 残差策略：ResidualPolicy 输出 12 维(两侧臂)残差，叠加在 GJM prior 上。
    具体的 obs 切分/combine 调用按 Step1 探针的 ResidualPolicy 接口对齐。"""
    def __init__(self, ckpt=BC_CKPT):
        ck = torch.load(ckpt, map_location='cpu')
        self.scale = float(ck.get('residual_scale', 0.3))
        self.policy = ResidualPolicy(...)            # Step1 填真实签名(obs_dim, act=ACTIVE_ACTION_DIM)
        self.policy.load_state_dict(ck['policy']); self.policy.eval()
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    def reset(self, env): pass
    def act(self, env, obs):
        cur = extract_goals(obs); pa = normalized_prior_action(self.pr, env.u.sim, cur)
        delta = np.zeros(24)
        if max_tip_distance(obs) <= TWO_STAGE:
            with torch.no_grad():
                r = self.policy(torch.as_tensor(obs, dtype=torch.float32))   # Step1 确认前向签名
            delta[:ACTIVE_ACTION_DIM] = np.asarray(r).reshape(-1)[:ACTIVE_ACTION_DIM]
        return pa + self.scale*delta
```

> 执行说明：`train_tumbling_bc.py` 已有完整的"加载 ResidualPolicy + 在 TumblingCaptureWrapper rollout"代码——Step2 直接照搬其加载与前向调用方式，确保 obs 预处理一致。

- [ ] **Step 3: 实现 gate_bc.py（同 gate_sac 结构）**

```python
# analysis/capture_compare/gate_bc.py
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import COND_CLEAN
from log_episode import run_episode
from bc_method import BCCtrl

def main():
    rec = run_episode('bc', COND_CLEAN, 7000, ctrl=BCCtrl())
    d = np.load(rec['npz_path'])
    final = float(np.mean(d['dist'][-1]))*100
    print(f'[gate-bc] cap_step={rec["cap_step"]} final_dist={final:.1f}cm')
    print('[gate-bc] VERDICT:',
          'MEANINGFUL -> include' if (rec['cap_step']>=0 or final<30)
          else 'FLAILS -> failure figure only')

if __name__ == '__main__':
    main()
```

- [ ] **Step 4: 过闸**

Run: `python analysis/capture_compare/gate_bc.py 2>&1 | grep -vi warn`
Expected: 打印 VERDICT。若结构不符（obs_dim≠观测维），改用 `runs/tumbling_bc.pt`（`{policy, residual_scale}`），据其键名调整 `_mlp` 形状。MEANINGFUL → 接入 `run_data.py`；否则留失败图。

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/bc_method.py analysis/capture_compare/gate_bc.py
git commit -m "feat(compare): BC loader + verification gate"
```

---

### Task 13: 接入 SAC/BC 重跑全量 + 失败图（按闸门结果）

**Files:**
- Modify: `analysis/capture_compare/methods.py`（在 `make_controller` 接入通过闸门的方法）
- Modify: `analysis/capture_compare/run_data.py`（默认 methods 增列）
- Create (条件): `analysis/capture_compare/plot_failure.py`

- [ ] **Step 1: 把通过闸门的方法接入 make_controller**

```python
# methods.py 末尾追加（仅接入 VERDICT=MEANINGFUL 的方法）
def make_controller(name):
    if name in ('prior','ff','ff_lpf'): return _PriorCtrl(name)
    if name in PPO_CKPTS: return _RLCtrl(PPO_CKPTS[name])
    if name == 'sac':
        from sac_method import SACCtrl; return SACCtrl()
    if name == 'bc':
        from bc_method import BCCtrl; return BCCtrl()
    raise KeyError(name)
```

- [ ] **Step 2: 重跑全量数据（含通过闸门者）**

Run: `python analysis/capture_compare/run_data.py --methods prior ff ff_lpf rl_clean rl_dr <过闸方法> --seeds 7000 7001 7002 7003 7004 7005 7006 7007 7008 7009 2>&1 | grep -vi warn | tail -5`
Expected: 7 方法（或按通过数）× 2 × 10 行；aggregate.csv 刷新。

- [ ] **Step 3:（条件）失败图 — 仅对 FLAILS 的方法**

```python
# analysis/capture_compare/plot_failure.py — 单独呈现 off-policy/纯模仿失败，不混主面板
import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT
from plot_timeseries import _load, COLORS

def plot_failure(fail_methods, ref='rl_dr', seed=7000, cond='clean'):
    FIG=os.path.join(OUT,'figures'); os.makedirs(FIG,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6.5,4))
    for m in fail_methods+[ref]:
        d=_load(m,cond,seed)
        if d is None: continue
        y=d['dist'].mean(1)*100
        ax.plot(np.arange(len(y)),y,color=COLORS.get(m),label=m,lw=1.8,
                ls=('--' if m in fail_methods else '-'))
    ax.axhline(5,color='k',ls=':',lw=1,label='5cm capture window')
    ax.set_xlabel('timestep'); ax.set_ylabel('mean tip→point dist (cm)')
    ax.set_title('off-policy / imitation fails to converge'); ax.legend(fontsize=8); ax.set_ylim(0,None)
    for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'failure_offpolicy.{ext}'),bbox_inches='tight')
    plt.close(fig); print('[fig] failure_offpolicy')

if __name__ == '__main__':
    import sys as s; plot_failure(s.argv[1:] or ['sac'])
```

Run（仅当有 FLAILS 方法）: `python analysis/capture_compare/plot_failure.py sac 2>&1 | grep -vi warn`

- [ ] **Step 4: 重出所有依赖数据的图**

Run: `for s in plot_timeseries plot_3d plot_distributions plot_comparison; do python analysis/capture_compare/$s.py 2>&1 | grep -vi warn | tail -2; done`
Expected: 各脚本重新出图，方法线含通过闸门者。

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/methods.py analysis/capture_compare/run_data.py analysis/capture_compare/plot_failure.py
git commit -m "feat(compare): integrate gated SAC/BC + conditional failure figure"
```

---

### Task 14: `plot_sweeps.py`（拔高档）+ `run_all.sh` + README

**Files:**
- Create: `analysis/capture_compare/plot_sweeps.py`
- Create: `analysis/capture_compare/run_all.sh`
- Create: `analysis/capture_compare/README.md`

- [ ] **Step 1: 实现扫描图（成功率/扰动 vs 自旋、vs 基座质量）**

```python
# analysis/capture_compare/plot_sweeps.py
import os, sys, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from env_setup import OUT, COND_NOISE
from log_episode import run_episode
from metrics import episode_metrics
from env_setup import build_env  # noqa
from plot_timeseries import COLORS, METHOD_ORDER

FIG=os.path.join(OUT,'figures')

def sweep(methods, var, values, seeds, cond=COND_NOISE):
    """var in {'spin','mass'}. 复用 run_episode；spin/mass 通过临时改 env_setup 常量或直接重建。"""
    import env_setup as E
    rows=[]
    for v in values:
        if var=='spin': E.SPIN_DEG=v
        for m in methods:
            for sd in seeds:
                # mass 扫描：在 build_env 里改 base_mass —— 用 monkeypatch
                rec=run_episode(m,(cond[0],cond[1]),sd)
                d=np.load(rec['npz_path']); mr=episode_metrics(d); mr[var]=v; rows.append(mr)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--spins',type=float,nargs='+',default=[6,8,10,11.5])
    ap.add_argument('--methods',nargs='+',default=['prior','ff','ff_lpf','rl_clean','rl_dr'])
    ap.add_argument('--seeds',type=int,nargs='+',default=[7000,7001,7002]); a=ap.parse_args()
    df=sweep(a.methods,'spin',a.spins,a.seeds)
    os.makedirs(FIG,exist_ok=True)
    g=df.groupby(['method','spin']).agg(cr=('captured','mean'),att=('base_att_peak','mean')).reset_index()
    for col,lbl,fn in [('cr','capture rate','sweep_spin_capture'),('att','base att peak (deg)','sweep_spin_baseatt')]:
        fig,ax=plt.subplots(figsize=(6.5,4))
        for m in [x for x in METHOD_ORDER if x in set(g['method'])]:
            s=g[g.method==m]; ax.plot(s['spin'],s[col],'-o',color=COLORS.get(m),label=m)
        ax.set_xlabel('target spin (deg/s)'); ax.set_ylabel(lbl); ax.legend(fontsize=8); ax.set_title(lbl+' vs spin')
        for ext in ('png','pdf','svg'): fig.savefig(os.path.join(FIG,f'{fn}.{ext}'),bbox_inches='tight')
        plt.close(fig); print('[fig]',fn)

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 运行核验**

Run: `python analysis/capture_compare/plot_sweeps.py --spins 6 8 10 --seeds 7000 7001 2>&1 | grep -vi warn`
Expected: `[fig] sweep_spin_capture` / `sweep_spin_baseatt`。

- [ ] **Step 3: 写 run_all.sh + README**

```bash
# analysis/capture_compare/run_all.sh
#!/usr/bin/env bash
set -e
cd /workspace/backup/spacerobot
SEEDS="7000 7001 7002 7003 7004 7005 7006 7007 7008 7009"
python analysis/capture_compare/run_data.py --seeds $SEEDS
python analysis/capture_compare/plot_timeseries.py
python analysis/capture_compare/plot_3d.py
python analysis/capture_compare/plot_distributions.py
python analysis/capture_compare/plot_comparison.py
python analysis/capture_compare/plot_sweeps.py --spins 6 8 10 11.5 --seeds 7000 7001 7002
echo "[run_all] done -> analysis/capture_compare/figures/"
```

README.md 写明：工况(250kg/8°/s/bias)、方法集与各自权重、数据 schema、每个 plot 脚本产出哪些图、SAC/BC 闸门结论、如何加新维度（往 SPECS 列表加一项）。

- [ ] **Step 4: 一键冒烟**

Run: `bash analysis/capture_compare/run_all.sh 2>&1 | grep -viE 'warn|Deprecat' | tail -15`
Expected: 全链路跑通，`figures/` 下 ts_*/traj3d_*/box_*/radar_*/degradation_*/sweep_* 齐备。

- [ ] **Step 5: 提交**

```bash
git add analysis/capture_compare/plot_sweeps.py analysis/capture_compare/run_all.sh analysis/capture_compare/README.md
git commit -m "feat(compare): sweep figures + run_all orchestration + README"
```

---

## Self-Review 备注（已对照 spec §3/§6 核验）

- §3 方法集 7 个：prior/ff/ff_lpf/rl_clean/rl_dr 在 Task 3 实现；sac/bc 在 Task 11/12（带闸门）；td3 为可选拔高，不在本计划任务内（spec 已声明）。
- §5 schema：Task 4 npz 字段覆盖基座 pos/quat/ω/att/drift、每侧臂 EE pos/vel/dist/vmis/e_ori、site、action、qpos/qvel；聚合 CSV 由 Task 5+6 产出。
- §6 图表：核心档(1距离/2基座姿态/3接触速度→Task7；4三维→Task8；5成功率 vs 噪声/退化→Task10) ；扩展档(6-11→Task7 时间序列 + Task9 boxplot)；综合档(17-20→Task10)；拔高档(21-24→Task14)。关节角/速度(图8/9)与力矩(图10/11)：当前 Task7 含 energy_cum，关节角/速度图通过往 `plot_timeseries.SPECS` 增项实现（layout.py 已备索引）——执行时按需补 spec 项，不需新脚本。
- 关节/力矩细分图未单列任务：因"加维度=往 SPECS 加一项"是本架构刻意设计；README 说明加图方式，避免任务爆炸。
- 索引/类签名依赖（layout.py、SAC/BC 网络结构）均以探针任务先锁定真实值，无猜测占位。
