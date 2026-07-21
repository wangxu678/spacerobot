#!/usr/bin/env python3
"""robustness_suite.py — unified 8-experiment bounded-disturbance robustness suite.

Extends the validated `eval_omega_noise.py` crossover protocol (fixed 250kg base,
8 deg/s tumbling capture, strict instantaneous clean-window metric d<5cm & vmis<5cm/s
on BOTH side arms simultaneously) from a single omega-noise axis to EIGHT disturbance
classes, all reported with the SAME 6-method header and Wilson-95% CI three-line tables
so every new result composes directly with the existing omega-noise conclusion.

Methods (unified header): prior, ff, ff_lpf, rl_clean, rl_dr, bc
  prior   = momentum-GJM position prior (omega-free)
  ff      = prior + analytic velocity feedforward  (aim = site + LEAD*(w x r))
  ff_lpf  = ff with a 1st-order low-pass on the noisy omega estimate
  rl_clean= prior + clean-trained PPO residual (BC warm-start), two-stage gated
  rl_dr   = prior + domain-randomized PPO residual (omega-noise frac~0.4)
  bc      = prior + behavior-cloning residual (tumbling_bc)
  (ff_rl  = ff + RL residual; E1 ablation only, OFF-DISTRIBUTION — residual was
            trained on the no-lead prior, flagged in conclusions)

Unified metric definitions (identical across all 8 experiments):
  - capture success : strict clean-window first-touch (instantaneous), Wilson 95% CI
  - convergence step : first step entering the clean window
  - base attitude disturbance : full-run PEAK base tilt (deg, rel. reset)
  - end steady-state error : mean tip-site distance inside the capture window (cm)
  - velocity mismatch : mean tip-vs-site speed mismatch at capture (cm/s)
  - joint velocity fluctuation : RMS of active-arm joint velocity over the run (E5)

Disturbance injection points (each experiment opens ONLY its own hook, physics stays
true for E2/E3/E8 — only the CONTROLLER's reading/model is corrupted):
  ω noise   : env._w = w_true + bias/jitter            (existing crossover protocol)
  E2 base I : MismatchedGJMPrior scales H_b by (1+err)  (controller GJM only)
  E3 pose   : rotate+translate measured dock sites in the obs goal block (sensor)
  E4 delay  : ring-buffer the action, apply n-steps-old command
  E5 actuator: multiplicative command noise + dof_frictionloss/damping (Coulomb+visc)
  E6 dropout/outlier : hold-last-frame + heavy-tailed spikes on the pose channel
  E7 base mass: m.body_mass/body_inertia sweep @ frac0.2 (TRUE physics; mechanism-only)
  E8 target r: scale the feedforward lever arm (s - tc) by (1+err)  (ff aim only)
  E9 sensing latency (HELD-OUT): controller reads stale target state (obs site
     pos+vel [85:109]) from n steps ago; true sites re-fetched in metric -> physics true

Run:  python robustness_suite.py --exp 2 --seeds 20
"""
import os, sys, argparse, csv, math
from collections import deque
import numpy as np

# ---- worktree bootstrap (identical to eval_omega_noise.py) ----
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
_REPO = '/workspace/backup/spacerobot'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym, torch
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import (ArmActor, split_obs, extract_goals,
                      normalized_prior_action, max_tip_distance)
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS  # noqa
if _REPO not in sys.path:
    sys.path.append(_REPO)
from residual_policy import ResidualPolicy, ACTIVE_ACTION_DIM, combine_prior_residual

# ---- constants (match env_setup.py / methods.py) ----
LEAD = 2.0
RL_SCALE = 0.4
TWO_STAGE = 0.20
LPF_ALPHA = 0.8
BASE_MASS = 250.0          # FIXED experimental condition for E1-E6, E8 (memory: not a generalization var)
SPIN_DEG = 8.0
SIDE_SITES = ("dock_left", "dock_right")
PPO_CKPTS = {'rl_clean': 'runs/ppo_quad/ppo_final_epoch30.pt',
             'rl_dr':    'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'}
BC_CKPT = os.path.join(_REPO, 'runs/tumbling_bc.pt')
ALL_METHODS = ['prior', 'ff', 'ff_lpf', 'rl_clean', 'rl_dr', 'bc']
# E5 nominal friction (env default = frictionless). Reference: space-robot harmonic-drive
# typical values; nominal scale=1.0 -> (frictionloss=0.05, damping=0.1), perturbed 1.5x.
FRIC_NOMINAL = dict(frictionloss=0.05, damping=0.10)
OUT = os.path.join(_REPO, 'runs', 'robustness')


# ====================================================================== stats
def wilson(k, n, z=1.96):
    """Wilson 95% score interval for a binomial proportion. Returns (lo%, hi%)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h) / d, 100 * (c + h) / d)


def _rot(axis, theta):
    """Rodrigues rotation matrix (axis need not be unit)."""
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    x, y, z = a
    c, s = math.cos(theta), math.sin(theta)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


# ====================================================================== E2 model mismatch
class MismatchedGJMPrior(QuadArmGJMPrior):
    """GJM prior whose internal base composite inertia H_b is mis-scaled by (1+err).

    Mirrors QuadArmGJMPrior.compute_gjm_true EXACTLY except for the H_b scaling, so
    err=0.0 is bit-identical to the parent (verified by a unit check). Physics (the
    sim's true body_inertia) is untouched — only the controller's MODEL is wrong.
    """
    def __init__(self, *a, base_inertia_err=0.0, **k):
        super().__init__(*a, **k)
        self.base_inertia_err = float(base_inertia_err)

    def compute_gjm_true(self, sim, arm_idx):
        if self.base_inertia_err == 0.0:
            return super().compute_gjm_true(sim, arm_idx)
        tip = self.TIP_NAMES[arm_idx]
        base_dofs = self.get_base_dof_ids(sim)
        arm_dofs = self.get_arm_joint_ids(sim, self.ARM_SUFFIXES[arm_idx])
        M = self._full_mass_matrix(sim)
        H_b = M[np.ix_(base_dofs, base_dofs)] * (1.0 + self.base_inertia_err)
        H_bm = M[np.ix_(base_dofs, arm_dofs)]
        J = self._get_jacobian(sim, tip)
        J_b = J[:, base_dofs]
        J_m = J[:, arm_dofs]
        return J_m - J_b @ np.linalg.solve(H_b, H_bm)


# ====================================================================== controllers
class Ctrl:
    """Unified controller. `prior` is injected so E2 can swap in MismatchedGJMPrior."""
    def __init__(self, kind, prior, actors=None, bc_policy=None, bc_scale=0.3,
                 ff_radius_scale=1.0):
        self.kind = kind
        self.prior = prior
        self.actors = actors
        self.bc_policy = bc_policy
        self.bc_scale = bc_scale
        self.ff_radius_scale = ff_radius_scale

    def reset(self, env):
        self._wfilt = env._w.copy()

    # ff aim point from the (possibly corrupted) obs goal block; physics read only for J/M
    def _ff_action(self, env, obs):
        cur = extract_goals(obs)                      # [s0, s1, s0, s1] (measured)
        tc = env.u.sim.data.get_body_xpos("targetsat").copy()
        s0, s1 = cur[0], cur[1]
        v0 = np.cross(env._w, (s0 - tc) * self.ff_radius_scale)
        v1 = np.cross(env._w, (s1 - tc) * self.ff_radius_scale)
        lg = cur.copy()
        lg[0] = s0 + LEAD * v0
        lg[1] = s1 + LEAD * v1
        return normalized_prior_action(self.prior, env.u.sim, lg)

    def _residual(self, obs):
        delta = np.zeros(24)
        if max_tip_distance(obs) <= TWO_STAGE:
            ol = split_obs(obs)
            for i in (0, 1):
                with torch.no_grad():
                    a, _, _ = self.actors[i].get_action(
                        torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                delta[i * 6:i * 6 + 6] = a.numpy()
        return delta

    def act(self, env, obs):
        k = self.kind
        if k == 'prior':
            return normalized_prior_action(self.prior, env.u.sim, extract_goals(obs))
        if k == 'ff':
            return self._ff_action(env, obs)
        if k == 'ff_lpf':
            self._wfilt = LPF_ALPHA * self._wfilt + (1 - LPF_ALPHA) * env._w
            env._w = self._wfilt.copy()              # filtered estimate rides into env.step (matches eval_omega_noise)
            return self._ff_action(env, obs)
        if k in ('rl_clean', 'rl_dr'):
            pa = normalized_prior_action(self.prior, env.u.sim, extract_goals(obs))
            return pa + RL_SCALE * self._residual(obs)
        if k == 'ff_rl':                              # E1 full architecture (off-distribution)
            return self._ff_action(env, obs) + RL_SCALE * self._residual(obs)
        if k == 'bc':
            pa = normalized_prior_action(self.prior, env.u.sim, extract_goals(obs))
            if max_tip_distance(obs) <= TWO_STAGE:
                with torch.no_grad():
                    res = self.bc_policy(
                        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
                return combine_prior_residual(pa, res, self.bc_scale,
                                              env.action_space.low, env.action_space.high)
            return pa
        raise KeyError(k)


# ====================================================================== net loading (once)
class Nets:
    def __init__(self):
        self._actors = {}
        self._bc = None
        self._bc_scale = 0.3

    def actors(self, which):
        if which not in self._actors:
            ck = torch.load(os.path.join(_WT, PPO_CKPTS[which]), map_location='cpu')
            a = [ArmActor(31, 6) for _ in range(4)]
            for i in range(4):
                a[i].load_state_dict(ck['actors'][i])
            self._actors[which] = a
        return self._actors[which]

    def bc(self):
        if self._bc is None:
            ck = torch.load(BC_CKPT, map_location='cpu')
            self._bc_scale = float(ck.get('residual_scale', 0.3))
            pol = ResidualPolicy(obs_dim=109, action_dim=ACTIVE_ACTION_DIM)
            pol.load_state_dict(ck['policy'])
            pol.eval()
            self._bc = pol
        return self._bc


def build_ctrl(method, nets, prior, ff_radius_scale=1.0):
    if method in ('prior', 'ff', 'ff_lpf'):
        return Ctrl(method, prior, ff_radius_scale=ff_radius_scale)
    if method == 'ff_rl':
        return Ctrl('ff_rl', prior, actors=nets.actors('rl_clean'), ff_radius_scale=ff_radius_scale)
    if method in ('rl_clean', 'rl_dr'):
        return Ctrl(method, prior, actors=nets.actors(method))
    if method == 'bc':
        return Ctrl('bc', prior, bc_policy=nets.bc(), bc_scale=nets._bc_scale)
    raise KeyError(method)


# ====================================================================== env + model params
def build_env():
    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    env = TumblingCaptureWrapper(base, omega_range=(0.1, 0.1), w_manip=0.0)
    m = env.u.sim.model
    bid = m.body_name2id('chasersat')
    env._nom_mass = float(m.body_mass[bid])
    env._nom_inertia = m.body_inertia[bid].copy()
    env._bid = bid
    # arm dof ids for friction (all 4 arms)
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    dof = []
    for suf in pr.ARM_SUFFIXES:
        dof.extend(list(pr.get_arm_joint_ids(env.u.sim, suf)))
    env._arm_dofs = np.array(dof, dtype=int)
    return env


def apply_model_params(env, base_mass=BASE_MASS, friction_scale=0.0):
    """Set per-episode model params (true physics). Call BEFORE env.reset()."""
    m = env.u.sim.model
    m.body_mass[env._bid] = base_mass
    m.body_inertia[env._bid] = env._nom_inertia * (base_mass / env._nom_mass)
    fl = FRIC_NOMINAL['frictionloss'] * friction_scale
    dp = FRIC_NOMINAL['damping'] * friction_scale
    m.dof_frictionloss[env._arm_dofs] = fl
    m.dof_damping[env._arm_dofs] = dp
    env.u.sim.forward()


# ====================================================================== sensor corruption (E3/E6)
class Sensor:
    """Target-pose measurement corruption on the obs goal block (controller-side only)."""
    def __init__(self, pos_sigma=0.0, ori_sigma_deg=0.0, dropout_p=0.0,
                 outlier_p=0.0, outlier_scale=3.0):
        self.pos_sigma = pos_sigma
        self.ori_sigma = math.radians(ori_sigma_deg)
        self.dropout_p = dropout_p
        self.outlier_p = outlier_p
        self.outlier_scale = outlier_scale
        self.active = (pos_sigma > 0 or ori_sigma_deg > 0 or dropout_p > 0 or outlier_p > 0)

    def reset(self):
        self._last = [None, None]

    def corrupt(self, obs, env, rng):
        if not self.active:
            return obs
        obs = obs.copy()
        tc = env.u.sim.data.get_body_xpos("targetsat").copy()
        cur = extract_goals(obs)
        meas = [cur[0].copy(), cur[1].copy()]
        for k in (0, 1):
            s_true = cur[k]
            if self.dropout_p > 0 and self._last[k] is not None and rng.rand() < self.dropout_p:
                m = self._last[k]                      # hold last frame
            else:
                m = s_true.copy()
                if self.ori_sigma > 0:                 # attitude meas error: rotate site about target center
                    R = _rot(rng.randn(3), self.ori_sigma * rng.randn())
                    m = tc + R @ (s_true - tc)
                if self.pos_sigma > 0:
                    m = m + self.pos_sigma * rng.randn(3)
                if self.outlier_p > 0 and rng.rand() < self.outlier_p:
                    m = m + self.outlier_scale * max(self.pos_sigma, 0.01) * rng.randn(3)
                self._last[k] = m.copy()
            meas[k] = m
        # write measured s0->goal0,goal2 ; s1->goal1,goal3
        obs[85:88] = meas[0]; obs[91:94] = meas[0]
        obs[88:91] = meas[1]; obs[94:97] = meas[1]
        return obs


# ====================================================================== episode
def run_episode(env, ctrl, sensor, omega, seed, perturb, max_ep_len=150):
    """One capture episode. Returns a metrics dict. Physics is always TRUE."""
    omega_frac = perturb.get('omega_frac', 0.0)
    omega_mode = perturb.get('omega_mode', 'bias')
    delay = int(perturb.get('delay_steps', 0))
    act_noise = perturb.get('act_noise', 0.0)
    sense_delay = int(perturb.get('sense_delay', 0))   # E9: target-state SENSING latency
    # independent RNG streams so pose noise / omega noise / actuator noise are decoupled
    rng_w = np.random.RandomState(seed)
    rng_pose = np.random.RandomState(seed + 90001)
    rng_act = np.random.RandomState(seed + 70007)

    np.random.seed(seed)
    env.u.seed(seed)
    env.omega_range = (omega, omega)
    env.reset()
    w_true = env._w.copy()
    wn = float(np.linalg.norm(w_true))
    bias = omega_frac * wn * rng_w.randn(3) if (omega_frac > 0 and omega_mode == 'bias') else None
    ctrl.reset(env)
    sensor.reset()
    obs = env.u._get_obs()['observation']

    buf = deque(maxlen=delay + 1)
    sbuf = deque(maxlen=sense_delay + 1)        # E9: stale target-state (obs goal+vpoint) buffer
    captured = False
    cap_step = -1
    att_peak = 0.0
    att_sq = 0.0
    clean_d = []
    vmis_cap = None
    jvel_sq = 0.0
    min_d = float('inf')                       # min mean tip-site distance reached (diagnostic)
    n = 0
    for t in range(max_ep_len):
        # omega estimate (shared by ff lead AND obs v_point via env.step)
        if omega_frac > 0:
            env._w = (w_true + bias) if omega_mode == 'bias' else (w_true + omega_frac * wn * rng_w.randn(3))
        else:
            env._w = w_true.copy()
        obs_meas = sensor.corrupt(obs, env, rng_pose)
        # E9 target-sensing latency: the controller perceives the target STATE
        # (site positions [85:97] + site velocities [97:109]) as of `sense_delay`
        # steps ago. Physics & the success metric (re-fetched true sites in
        # wrapper.step) stay TRUE — only the controller's reading is stale. omega is
        # constant per episode so its perception delay is a no-op; position carries it.
        if sense_delay > 0:
            sbuf.append(obs_meas[85:109].copy())
            obs_meas = obs_meas.copy()
            obs_meas[85:109] = sbuf[0]          # oldest available = sense_delay steps ago (else initial)
        raw = ctrl.act(env, obs_meas)
        # control-loop delay (E4): apply the command from `delay` steps ago
        if delay > 0:
            buf.append(np.asarray(raw, float))
            action = buf[0] if len(buf) > delay else np.zeros(24)
        else:
            action = raw
        # actuator command noise (E5a): multiplicative gaussian
        if act_noise > 0:
            action = action * (1.0 + act_noise * rng_act.randn(*np.shape(action)))
        action = np.clip(action, env.action_space.low, env.action_space.high)
        obs2, _, done, info = env.step(action)
        obs = obs2['observation'] if isinstance(obs2, dict) else obs2
        # metrics
        att = info['base_att_deg']
        att_peak = max(att_peak, att)
        att_sq += att * att
        jv = obs[37:49]                                # active-arm (0,1) joint velocities
        jvel_sq += float(np.mean(jv * jv))
        min_d = min(min_d, info['d_mean'])
        n += 1
        if info['clean']:
            clean_d.append(info['d_mean'])
            if not captured:
                captured = True
                cap_step = t
                vmis_cap = info['vmis_mean']
    final_dist_cm = 100.0 * (np.mean(clean_d) if clean_d else info['d_mean'])
    return dict(
        captured=captured,
        cap_step=cap_step,
        base_att_peak=att_peak,
        base_att_rms=math.sqrt(att_sq / n),
        final_dist_cm=final_dist_cm,
        vmis_cap_cms=(100.0 * vmis_cap) if vmis_cap is not None else float('nan'),
        jvel_rms=math.sqrt(jvel_sq / n),
        min_d_cm=100.0 * min_d,
    )


def aggregate(rows):
    n = len(rows)
    k = sum(r['captured'] for r in rows)
    lo, hi = wilson(k, n)
    capd = [r for r in rows if r['captured']]
    def mean(key, src):
        vals = [r[key] for r in src]
        return float(np.mean(vals)) if vals else float('nan')
    return dict(
        n=n, k=k, succ=100.0 * k / n, ci_lo=lo, ci_hi=hi,
        base_att_peak=mean('base_att_peak', rows),
        conv_step=mean('cap_step', capd),
        final_dist_cm=mean('final_dist_cm', capd) if capd else mean('final_dist_cm', rows),
        vmis_cap_cms=mean('vmis_cap_cms', capd),
        jvel_rms=mean('jvel_rms', rows),
    )


# ====================================================================== grid runner
def run_grid(env, nets, methods, conditions, omega_deg, seeds, csv_path, title):
    """conditions: list of (label, perturb, model_params, ctrl_kw).
    ctrl_kw may carry base_inertia_err (E2) or ff_radius_scale (E8)."""
    omega = math.radians(omega_deg)
    print(f"\n=== {title}  (omega={omega_deg}deg/s, seeds={len(seeds)}, base={BASE_MASS}kg) ===")
    print("metric: strict clean window (d<5cm AND vmis<5cm/s, both arms, same step)\n")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fout = open(csv_path, 'w', newline='')
    w = csv.writer(fout)
    w.writerow(['method', 'condition', 'n', 'k', 'succ_pct', 'wilson_lo', 'wilson_hi',
                'base_att_peak_deg', 'conv_step', 'final_dist_cm', 'vmis_cap_cms', 'jvel_rms'])
    results = {}
    for (label, perturb, model_params, ctrl_kw) in conditions:
        err = ctrl_kw.get('base_inertia_err', 0.0)
        frs = ctrl_kw.get('ff_radius_scale', 1.0)
        print(f"--- condition: {label} ---")
        print(f"{'method':>9s} {'succ%':>20s} {'attpk°':>8s} {'conv':>6s} {'dist㎝':>7s} {'vmis㎝/s':>9s}")
        for method in methods:
            prior = (MismatchedGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum', base_inertia_err=err)
                     if err != 0.0 else QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum'))
            ctrl = build_ctrl(method, nets, prior, ff_radius_scale=frs)
            rows = []
            for s in seeds:
                apply_model_params(env, base_mass=model_params.get('base_mass', BASE_MASS),
                                   friction_scale=model_params.get('friction_scale', 0.0))
                rows.append(run_episode(env, ctrl, sensorof(perturb), omega, s, perturb))
            ag = aggregate(rows)
            results[(method, label)] = ag
            w.writerow([method, label, ag['n'], ag['k'], f"{ag['succ']:.1f}",
                        f"{ag['ci_lo']:.1f}", f"{ag['ci_hi']:.1f}",
                        f"{ag['base_att_peak']:.3f}", f"{ag['conv_step']:.1f}",
                        f"{ag['final_dist_cm']:.2f}", f"{ag['vmis_cap_cms']:.2f}",
                        f"{ag['jvel_rms']:.4f}"])
            fout.flush()
            ci = f"{ag['succ']:.0f}% [{ag['ci_lo']:.0f},{ag['ci_hi']:.0f}]"
            print(f"{method:>9s} {ci:>20s} {ag['base_att_peak']:>8.2f} "
                  f"{ag['conv_step']:>6.0f} {ag['final_dist_cm']:>7.2f} {ag['vmis_cap_cms']:>9.2f}",
                  flush=True)
        print()
    fout.close()
    print(f"[csv] {csv_path}")
    return results


def sensorof(perturb):
    return Sensor(pos_sigma=perturb.get('pos_sigma', 0.0),
                  ori_sigma_deg=perturb.get('ori_sigma_deg', 0.0),
                  dropout_p=perturb.get('dropout_p', 0.0),
                  outlier_p=perturb.get('outlier_p', 0.0),
                  outlier_scale=perturb.get('outlier_scale', 3.0))


# ====================================================================== experiments
def C(label, perturb=None, model=None, ctrl=None):
    return (label, perturb or {}, model or {}, ctrl or {})


def exp1(env, nets, seeds, boundary):
    # 3-layer ablation: 4 configs x 3 noise levels. (configs are the METHODS here)
    methods = ['prior', 'ff', 'rl_clean', 'ff_rl']
    fracs = [0.0, 0.3] if boundary else [0.0, 0.15, 0.3]
    conds = [C(f"frac={f}", {'omega_frac': f, 'omega_mode': 'bias'}) for f in fracs]
    return run_grid(env, nets, methods, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp1.csv'), "E1 three-layer ablation")


def exp2(env, nets, seeds, boundary):
    errs = [-0.30, 0.30] if boundary else [-0.30, -0.20, -0.10, 0.10, 0.20, 0.30]
    conds = [C("clean,err=0", {'omega_frac': 0.0}, ctrl={'base_inertia_err': 0.0})]
    for e in errs:
        conds.append(C(f"clean,err={e:+.0%}", {'omega_frac': 0.0}, ctrl={'base_inertia_err': e}))
    conds.append(C("noise0.2,err=0", {'omega_frac': 0.2, 'omega_mode': 'bias'}, ctrl={'base_inertia_err': 0.0}))
    for e in errs:
        conds.append(C(f"noise0.2,err={e:+.0%}", {'omega_frac': 0.2, 'omega_mode': 'bias'},
                       ctrl={'base_inertia_err': e}))
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp2.csv'), "E2 base-inertia GJM mismatch")


def exp3(env, nets, seeds, boundary):
    levels = [('lo', 0.01, 0.5), ('hi', 0.05, 2.0)] if boundary else \
             [('lo', 0.01, 0.5), ('mid', 0.02, 1.0), ('hi', 0.05, 2.0)]
    conds = []
    for name, ps, os_ in levels:
        conds.append(C(f"pose-{name}", {'pos_sigma': ps, 'ori_sigma_deg': os_}))
    for name, ps, os_ in levels:                       # pose + omega noise (decoupled streams)
        conds.append(C(f"pose-{name}+w0.2", {'pos_sigma': ps, 'ori_sigma_deg': os_,
                                             'omega_frac': 0.2, 'omega_mode': 'bias'}))
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp3.csv'), "E3 target-pose measurement noise")


def exp4(env, nets, seeds, boundary):
    steps = [0, 3] if boundary else [0, 1, 2, 3]
    conds = [C(f"delay={d}step", {'delay_steps': d}) for d in steps]
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp4.csv'), "E4 control-loop delay")


def exp5(env, nets, seeds, boundary):
    conds = [C("nominal", {})]
    anoise = [0.15] if boundary else [0.05, 0.10, 0.15]
    for a in anoise:
        conds.append(C(f"cmd-noise={a:.0%}", {'act_noise': a}))
    fr = [1.5] if boundary else [1.0, 1.5]
    for f in fr:
        conds.append(C(f"friction x{f}", {}, model={'friction_scale': f}))
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp5.csv'), "E5 actuator uncertainty")


def exp6(env, nets, seeds, boundary):
    conds = []
    drops = [0.20] if boundary else [0.10, 0.20]
    for d in drops:
        conds.append(C(f"dropout={d:.0%}", {'pos_sigma': 0.02, 'dropout_p': d}))
    conds.append(C("outlier5%@3sig", {'pos_sigma': 0.02, 'outlier_p': 0.05, 'outlier_scale': 3.0}))
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp6.csv'), "E6 dropout / outlier robustness")


def exp7(env, nets, seeds, boundary):
    masses = [12, 400] if boundary else [12, 25, 50, 100, 250, 400]
    conds = [C(f"base={mm}kg", {'omega_frac': 0.2, 'omega_mode': 'bias'},
               model={'base_mass': float(mm)}) for mm in masses]
    res = run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                   os.path.join(OUT, 'exp7.csv'), "E7 base-mass sweep @ frac0.2")
    print("注：本实验仅用于机理解释与规律佐证，本文核心结论均基于 250kg 固定基座条件，"
          "不构成跨基座质量的泛化性主张。")
    return res


def exp8(env, nets, seeds, boundary):
    errs = [-0.20, 0.20] if boundary else [-0.20, -0.10, 0.10, 0.20]
    conds = [C("r-err=0", {'omega_frac': 0.0}, ctrl={'ff_radius_scale': 1.0})]
    for e in errs:
        conds.append(C(f"r-err={e:+.0%}", {'omega_frac': 0.0}, ctrl={'ff_radius_scale': 1.0 + e}))
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp8.csv'), "E8 target-radius feedforward mismatch")


def exp9(env, nets, seeds, boundary):
    """E9 (HELD-OUT predictive test): target-state SENSING latency.

    NOT one of the original 8 disturbances. Pre-registered prediction (written
    BEFORE the run): sensing latency is a sensing-side, terminally-observable error
    that enters through the same observation channel as E3 pose noise — so the
    uncertainty-isolation criterion predicts rl_dr keeps a substantial advantage
    over ff, AND that sensing latency is MORE isolable than E4 control-loop delay
    (E4 hits the shared high-gain backbone and collapses ALL methods to 0). This
    discriminates two kinds of delay: on the backbone (E4) vs on the sensing channel
    (E9). Honest caveat: if E9 also collapses all methods, that is a negative result
    refining the criterion, reported as-is.
    """
    steps = [0, 3] if boundary else [0, 1, 2, 3]
    conds = [C(f"sense_delay={d}step", {'sense_delay': d}) for d in steps]
    return run_grid(env, nets, ALL_METHODS, conds, SPIN_DEG, seeds,
                    os.path.join(OUT, 'exp9.csv'), "E9 target-sensing latency (held-out)")


EXPS = {1: exp1, 2: exp2, 3: exp3, 4: exp4, 5: exp5, 6: exp6, 7: exp7, 8: exp8, 9: exp9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=int, nargs='+', default=[1], choices=list(EXPS))
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=7000)
    ap.add_argument('--boundary', action='store_true',
                    help="boundary-first: only run extreme + zero-perturbation cells")
    args = ap.parse_args()
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    env = build_env()
    nets = Nets()
    for e in args.exp:
        EXPS[e](env, nets, seeds, args.boundary)


if __name__ == '__main__':
    main()
