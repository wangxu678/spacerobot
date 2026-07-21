#!/usr/bin/env python3
"""
eval_omega_noise.py — does the RL residual degrade more gracefully than the
analytic velocity-feedforward under PER-STEP omega-estimate noise?

Hypothesis (from Q4b): step-wise omega noise crushes ff (its aim point = site +
lead*(w x r) jumps every step), but RL is built on an OMEGA-FREE position prior
(pa) with omega entering only via the obs v_point channel -> should be robust.

Noise model (per step, resampled independently):
    w_hat = w_true + frac * |w_true| * randn(3)
A SINGLE noisy estimate w_hat is written to env._w each step, so it feeds BOTH:
  - the ff lead term (site_vels reads env._w), AND
  - the obs v_point (env.step -> _update_goals builds _goal_vpoints from env._w)
=> ff and RL consume the IDENTICAL noisy omega. prior ignores omega entirely.

Self-validation: the `ff` column should reproduce the Q4b table
(9/10@8deg/20%, collapse@40%). If it does, the `rl` column is trustworthy.
"""
import os, sys, argparse
import numpy as np

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym, torch
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper

SIDE_SITES = ("dock_left", "dock_right")


def site_vels(env):
    """grasp-point positions (dock sites offset outward by env.grasp_standoff) and
    velocities from env._w (the ESTIMATE). Mirrors the wrapper so ff aims at the
    SAME grasp target as the RL/metric path (fair comparison)."""
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env._grasp_point(env.u.sim.data.get_site_xpos(s).copy(), tc) for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]


def run_capture(env, pr, actors, mode, omega, frac, eps, max_ep_len, lead, rl_scale, seed0=7000,
                act_dither=0.0, hold_k=1, noise_mode='gauss', two_stage_threshold=0.20,
                lpf_alpha=0.8):
    cap = 0
    for k in range(eps):
        rng = np.random.RandomState(seed0 + k)
        np.random.seed(seed0 + k); env.u.seed(seed0 + k)
        env.omega_range = (omega, omega)
        env.reset()
        w_true = env._w.copy()
        wn = float(np.linalg.norm(w_true))
        # 'bias': a single constant offset per EPISODE (stale/biased estimate);
        # 'gauss': fresh zero-mean jitter every step (noisy sensor). ff degrades
        # under both; bias is the more realistic systematic-error model.
        bias = frac * wn * rng.randn(3) if (frac > 0 and noise_mode == 'bias') else None
        w_filt = w_true.copy()   # first-order LPF state for the ff_lpf baseline
        obs = env.u._get_obs()['observation']
        ep = False; run = 0
        for _ in range(max_ep_len):
            # ---- per-step omega estimate (shared by ff lead AND obs v_point) ----
            if frac > 0:
                if noise_mode == 'bias':
                    env._w = w_true + bias
                else:
                    env._w = w_true + frac * wn * rng.randn(3)
            else:
                env._w = w_true.copy()
            # ff_lpf: the model controller smooths its NOISY omega with a 1st-order
            # low-pass (w_filt = a*w_filt + (1-a)*w_hat) BEFORE using it. Engineering-
            # reasonable a (not tuned). This is the "just filter omega" reviewer rebuttal.
            if mode == 'ff_lpf':
                w_filt = lpf_alpha * w_filt + (1.0 - lpf_alpha) * env._w
                env._w = w_filt.copy()
            cur = extract_goals(obs)
            pa = normalized_prior_action(pr, env.u.sim, cur)
            if mode == 'prior':
                action = pa                                      # omega-free, immune
            elif mode in ('ff', 'ff_lpf'):
                sites, vs = site_vels(env)                       # uses (filtered) env._w
                lg = cur.copy()
                lg[0] = sites[0] + lead * vs[0]
                lg[1] = sites[1] + lead * vs[1]
                action = normalized_prior_action(pr, env.u.sim, lg)
            else:  # rl: pa (omega-free) + learned residual(obs with noisy v_point)
                # TWO-STAGE GATE (must match training ppo_quad: use_rl = d<=threshold).
                # Far from the target the residual is off-distribution; training only
                # applied it once both tips are within threshold, else prior-only.
                delta = np.zeros(24)
                if max_tip_distance(obs) <= two_stage_threshold:
                    ol = split_obs(obs)
                    for i in (0, 1):
                        with torch.no_grad():
                            a, _, _ = actors[i].get_action(
                                torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                        delta[i * 6:i * 6 + 6] = a.numpy()
                action = pa + rl_scale * delta
            # CONTROL: plain action dither (decoupled from omega) to test the
            # "instantaneous-metric + jitter = free random search" artifact.
            if act_dither > 0:
                action = action + act_dither * rng.randn(*np.shape(action))
            action = np.clip(action, env.action_space.low, env.action_space.high)
            od2, _, done, info = env.step(action)               # _update_goals uses noisy env._w
            obs = od2['observation'] if isinstance(od2, dict) else od2
            run = run + 1 if info['clean'] else 0               # consecutive clean steps
            if run >= hold_k:
                ep = True
        cap += int(ep)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=int, default=10)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--speeds', type=float, nargs='+', default=[8.0, 9.2, 10.3, 11.5],
                    help="target spin in deg/s")
    ap.add_argument('--fracs', type=float, nargs='+', default=[0.0, 0.2, 0.4])
    ap.add_argument('--modes', nargs='+', default=['prior', 'ff', 'rl'])
    ap.add_argument('--lead', type=float, default=2.0)
    ap.add_argument('--rl-scale', type=float, default=0.4)
    ap.add_argument('--ckpt', default='runs/ppo_quad/ppo_final_epoch30.pt')
    ap.add_argument('--gjm-mode', default='momentum')
    ap.add_argument('--act-dither', type=float, default=0.0,
                    help="CONTROL: add N(0,sigma) to action each step, decoupled from omega")
    ap.add_argument('--hold-k', type=int, default=1,
                    help="require k consecutive clean steps for success (1 = instantaneous)")
    ap.add_argument('--base-mass', type=float, default=None,
                    help="override chasersat base mass in kg (inertia scaled proportionally); default = XML nominal")
    ap.add_argument('--noise-mode', default='gauss', choices=['gauss', 'bias'],
                    help="gauss=per-step zero-mean jitter; bias=constant per-episode offset (stale estimate)")
    ap.add_argument('--two-stage-threshold', type=float, default=0.20,
                    help="apply RL residual only when max tip-distance <= this (match training gate)")
    ap.add_argument('--lpf-alpha', type=float, default=0.8,
                    help="ff_lpf 1st-order low-pass coefficient on the noisy omega (0=no smoothing, ->1=heavy)")
    args = ap.parse_args()

    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    env = TumblingCaptureWrapper(base, omega_range=(0.1, 0.1), w_manip=0.0)
    if args.base_mass is not None:
        m = env.u.sim.model
        bid = m.body_name2id('chasersat')
        nom = float(m.body_mass[bid])
        m.body_mass[bid] = args.base_mass
        m.body_inertia[bid] = m.body_inertia[bid] * (args.base_mass / nom)
        print(f"[base-mass] chasersat {nom:.0f}kg -> {args.base_mass:.0f}kg (inertia scaled x{args.base_mass/nom:.3f})")
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode=args.gjm_mode)
    actors = None
    if 'rl' in args.modes:
        ckpath = os.path.join(_WT, args.ckpt)
        ck = torch.load(ckpath, map_location='cpu')
        actors = [ArmActor(31, 6) for _ in range(4)]
        for i in range(4):
            actors[i].load_state_dict(ck['actors'][i])
        print(f"[loaded] {ckpath}")

    print(f"\n=== omega-noise robustness  (eps={args.eps}, lead={args.lead}, rl_scale={args.rl_scale}, noise_mode={args.noise_mode}) ===")
    print("noise model: w_hat = w_true + frac*|w_true|*randn(3), resampled every step")
    print("metric: strict clean window (d<5cm AND vmis<5cm/s, both arms, same step)\n")
    for mode in args.modes:
        print(f"--- mode={mode} : rows=spin(deg/s), cols=noise frac; cell=cap/{args.eps} ---")
        header = f"{'deg/s':>7s}" + "".join(f"{('f='+str(f)):>10s}" for f in args.fracs)
        print(header)
        for sp in args.speeds:
            omega = np.radians(sp)
            row = f"{sp:>7.1f}"
            for frac in args.fracs:
                cap = run_capture(env, pr, actors, mode, omega, frac,
                                  args.eps, args.max_ep_len, args.lead, args.rl_scale,
                                  act_dither=args.act_dither, hold_k=args.hold_k,
                                  noise_mode=args.noise_mode,
                                  two_stage_threshold=args.two_stage_threshold,
                                  lpf_alpha=args.lpf_alpha)
                row += f"{cap:>7d}/{args.eps:<2d}"
            print(row, flush=True)
        print()


if __name__ == '__main__':
    main()
