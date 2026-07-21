#!/usr/bin/env python3
"""
eval_g1g2.py — strip the analytic baseline's privileged information and see where
it breaks (= where a model-free policy could earn its keep).

CONTROLLERS (all share the same GJM solver; differ only in the goal they aim at):
  prior : aim at current site                         (omega-free, lags)
  ff    : aim at site + lead*(omega_hat x r)          (open-loop MODEL; omega_hat
          = initial estimate + per-step noise -> brittle to omega-estimate error)
  fb    : aim at site + lead*v_measured               (FEEDBACK; v_measured = true
          measured site velocity, get_site_xvelp -> NO omega estimate at all)

GATES:
  G1 (symmetric target, sweep omega-noise frac): does a FEEDBACK servo (fb) own the
     omega-noise robustness that open-loop ff lacks?  fb never reads omega -> immune
     by construction; the question is whether it still CAPTURES (sustained hold).

  G2 (asymmetric inertia + off-principal spin -> nutation; sweep speed): does target
     MODEL uncertainty break even the best measured-feedback?  Under nutation the
     site-velocity DIRECTION changes every step; a constant-velocity lead (ff and fb
     both) mispredicts over the lead horizon. At high speed you must ANTICIPATE the
     nutation to intercept -> needs the unknown target inertia. If fb also collapses
     under nutation@speed, that gap is the RL/inertia-aware arena. If fb holds, even
     target uncertainty is analytic -> control paper, RL = negative ablation.

Metric: sustained hold = hold_k consecutive clean steps (d<5cm AND vmis<5cm/s, both
arms). NOT a single-step fly-through (ff was proven a fly-through: 10/10 instant,
0/10 hold=5).
"""
import os, sys, argparse
import numpy as np

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper

SIDE_SITES = ("dock_left", "dock_right")


def make_env():
    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    return TumblingCaptureWrapper(base, omega_range=(0.1, 0.1), w_manip=0.0)


def run(env, pr, mode, omega, frac, lead, hold_k, eps, max_ep_len,
        spin_axis=(0.0, 0.0, 1.0), seed0=7000):
    """captures (hold_k consecutive clean steps) over eps episodes."""
    spin_axis = np.asarray(spin_axis, float); spin_axis /= np.linalg.norm(spin_axis)
    cap = 0
    for k in range(eps):
        rng = np.random.RandomState(seed0 + k)
        np.random.seed(seed0 + k); env.u.seed(seed0 + k)
        env.omega_range = (omega, omega)
        env.axis = spin_axis.copy()
        env.reset()
        w_true = env._w.copy(); wn = float(np.linalg.norm(w_true))
        obs = env.u._get_obs()['observation']
        run_len = 0; ep = False
        for _ in range(max_ep_len):
            if frac > 0:
                env._w = w_true + frac * wn * rng.randn(3)   # omega ESTIMATE (ff only)
            else:
                env._w = w_true.copy()
            cur = extract_goals(obs)
            if mode == 'prior':
                action = normalized_prior_action(pr, env.u.sim, cur)
            elif mode == 'ff':                                # open-loop model, noisy omega
                tc = env.u.sim.data.get_body_xpos("targetsat").copy()
                sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
                vs = [np.cross(env._w, s - tc) for s in sites]
                lg = cur.copy(); lg[0] = sites[0] + lead * vs[0]; lg[1] = sites[1] + lead * vs[1]
                action = normalized_prior_action(pr, env.u.sim, lg)
            elif mode == 'fb':                                # feedback: measured site velocity
                sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
                vm = [env.u.sim.data.get_site_xvelp(s).copy() for s in SIDE_SITES]
                lg = cur.copy(); lg[0] = sites[0] + lead * vm[0]; lg[1] = sites[1] + lead * vm[1]
                action = normalized_prior_action(pr, env.u.sim, lg)
            else:
                raise ValueError(mode)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            od2, _, done, info = env.step(action)
            obs = od2['observation'] if isinstance(od2, dict) else od2
            run_len = run_len + 1 if info['clean'] else 0
            if run_len >= hold_k:
                ep = True
        cap += int(ep)
    return cap


def set_inertia(env, inertia):
    m = env.u.sim.model; bid = m.body_name2id('targetsat')
    m.body_inertia[bid] = np.asarray(inertia, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', choices=['G1', 'G2', 'leadsweep'], required=True)
    ap.add_argument('--eps', type=int, default=10)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--lead', type=float, default=0.5)
    ap.add_argument('--hold-k', type=int, default=5)
    ap.add_argument('--modes', nargs='+', default=['ff', 'fb'])
    ap.add_argument('--speeds', type=float, nargs='+', default=None)
    ap.add_argument('--fracs', type=float, nargs='+', default=None)
    ap.add_argument('--leads', type=float, nargs='+', default=[0.0, 0.3, 0.5, 1.0, 2.0])
    args = ap.parse_args()

    env = make_env()
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')

    if args.gate == 'leadsweep':
        # find a lead where a controller DWELLS (sustained hold), clean, symmetric
        speeds = args.speeds or [9.2]
        print(f"\n=== LEAD-SWEEP (clean omega, symmetric, hold={args.hold_k}) — find dwelling lead ===")
        for mode in args.modes:
            print(f"--- {mode}: rows=spin, cols=lead; cell=cap/{args.eps} ---")
            print(f"{'deg/s':>7s}" + "".join(f"{('L='+str(L)):>9s}" for L in args.leads))
            for sp in speeds:
                row = f"{sp:>7.1f}"
                for L in args.leads:
                    c = run(env, pr, mode, np.radians(sp), 0.0, L, args.hold_k, args.eps, args.max_ep_len)
                    row += f"{c:>6d}/{args.eps:<2d}"
                print(row, flush=True)
        return

    if args.gate == 'G1':
        speeds = args.speeds or [9.2, 11.5]
        fracs = args.fracs or [0.0, 0.2, 0.4]
        print(f"\n=== G1: feedback vs open-loop under omega-noise "
              f"(symmetric, lead={args.lead}, hold={args.hold_k}) ===")
        print("question: does fb (measured-velocity feedback, omega-free) stay robust where ff collapses?\n")
        for mode in args.modes:
            print(f"--- {mode}: rows=spin, cols=omega-noise frac; cell=cap/{args.eps} ---")
            print(f"{'deg/s':>7s}" + "".join(f"{('f='+str(f)):>9s}" for f in fracs))
            for sp in speeds:
                row = f"{sp:>7.1f}"
                for fr in fracs:
                    c = run(env, pr, mode, np.radians(sp), fr, args.lead, args.hold_k, args.eps, args.max_ep_len)
                    row += f"{c:>6d}/{args.eps:<2d}"
                print(row, flush=True)
            print()

    if args.gate == 'G2':
        speeds = args.speeds or [6.0, 9.2, 13.0, 18.0]
        tilt = (0.45, 0.0, 0.893)
        print(f"\n=== G2: nutation (asymmetric inertia) breaks constant-velocity lead? "
              f"(lead={args.lead}, hold={args.hold_k}, clean omega) ===")
        print("compare SYMMETRIC [24,24,24] (omega const) vs ASYM [10,24,40]+off-principal spin (nutates)\n")
        for inertia, tag, axis in [([24, 24, 24], 'SYM(no nutation)', (0, 0, 1)),
                                   ([10, 24, 40], 'ASYM(nutation)', tilt)]:
            set_inertia(env, inertia)
            print(f"--- inertia={tag} spin_axis={np.round(axis,2)} ---")
            for mode in args.modes:
                print(f"  {mode}: rows=spin, single col=cap/{args.eps}")
                for sp in speeds:
                    c = run(env, pr, mode, np.radians(sp), 0.0, args.lead, args.hold_k,
                            args.eps, args.max_ep_len, spin_axis=axis)
                    print(f"    {sp:>6.1f} deg/s : {c:>3d}/{args.eps}", flush=True)
            print()


if __name__ == '__main__':
    main()
