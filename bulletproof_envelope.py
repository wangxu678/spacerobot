#!/usr/bin/env python3
"""
bulletproof_envelope.py — make the Path-2 capture-envelope claim robust to the
"capturable rate (deg/s) is not a platform-invariant" critique.

Two checks (pick with --mode):

  --mode r-sweep   Sweep grasp radius r in {0.2,0.31,0.4,0.5} m AND the grasp-point
                   LINEAR speed v_point (cm/s, the true invariant since v=omega*r).
                   For each (r, v_point) we set omega = (v/100)/r so the *linear*
                   speed is held fixed across r. Expected result: the analytic-model
                   (feedforward) capture ceiling is ~CONSTANT in cm/s but drifts in
                   deg/s  ->  proves cm/s is the right axis and turns the r-dependence
                   from a weakness into a robustness result.

  --mode vmax      Measure the arm's maximum end-effector LINEAR speed v_EE_max under
                   the REAL pipeline (velocity servo: force=100*(ctrl-qdot); action
                   scaled x0.2 into ctrl; action-clip). Tells whether the 6.2 cm/s
                   capture ceiling is a CONTROL ceiling (6.2 << v_EE_max -> RL has room,
                   worth "上墙探测") or a KINEMATIC wall (6.2 ~ v_EE_max -> need to relax
                   joint-speed limits, exactly the knob Cao declined to turn).

Reuses the project eval infra (TumblingCaptureWrapper, QuadArmGJMPrior, ppo_quad).
Sim is CPU-bound (~seconds/episode); defaults are modest. Raise --eps for final numbers.

Examples:
  python bulletproof_envelope.py --mode vmax
  python bulletproof_envelope.py --mode r-sweep --eps 8 --modes prior ff
  python bulletproof_envelope.py --mode r-sweep --eps 10 --modes prior ff rl \
        --ckpt runs/ppo_quad/ppo_final_epoch30.pt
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
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper

SIDE_SITES = ("dock_left", "dock_right")


# ── helpers ───────────────────────────────────────────────────────────

def set_grasp_radius(env, r):
    """Override dock_left/right LOCAL site_pos to radius r on the targetsat y-axis.
    site_pos is a MODEL parameter -> persists across env.reset() (which only resets
    qpos/qvel). We still re-apply + refresh goals defensively after each reset."""
    m = env.u.sim.model
    m.site_pos[m.site_name2id("dock_left")] = np.array([0.0,  r, 0.0])
    m.site_pos[m.site_name2id("dock_right")] = np.array([0.0, -r, 0.0])
    env.u.sim.forward()


def site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]


def reset_at_radius(env, omega, r, seed):
    """Reset, set grasp radius, refresh goals/v_point, return fresh obs."""
    np.random.seed(seed); env.u.seed(seed); env.omega_range = (omega, omega)
    env.reset()
    set_grasp_radius(env, r)
    env._update_goals()                       # refresh goals + _goal_vpoints at new r
    return env.u._get_obs()['observation']


def run_capture(env, pr, actors, mode, r, omega, eps, max_ep_len, lead, rl_scale):
    """#captures over `eps` episodes at grasp radius r and target spin omega."""
    cap = 0
    for k in range(eps):
        obs = reset_at_radius(env, omega, r, 7000 + k)
        ep = False
        for _ in range(max_ep_len):
            cur = extract_goals(obs); pa = normalized_prior_action(pr, env.u.sim, cur)
            if mode == 'prior':
                action = pa
            elif mode == 'ff':
                sites, vs = site_vels(env); lg = cur.copy()
                lg[0] = sites[0] + lead * vs[0]; lg[1] = sites[1] + lead * vs[1]
                action = normalized_prior_action(pr, env.u.sim, lg)
            else:  # rl
                ol = split_obs(obs); delta = np.zeros(24)
                for i in (0, 1):
                    with torch.no_grad():
                        a, _, _ = actors[i].get_action(
                            torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                    delta[i * 6:i * 6 + 6] = a.numpy()
                action = pa + rl_scale * delta
            action = np.clip(action, env.action_space.low, env.action_space.high)
            od2, _, done, info = env.step(action)
            obs = od2['observation'] if isinstance(od2, dict) else od2
            if info['clean']:
                ep = True
        cap += int(ep)
    return cap


# ── mode: r-sweep (invariance of the cm/s boundary) ───────────────────

def mode_r_sweep(args):
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(0.1, 0.1), w_manip=0.0)
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode=args.gjm_mode)
    actors = None
    if 'rl' in args.modes and args.ckpt and os.path.exists(os.path.join('/workspace/backup/spacerobot', args.ckpt)):
        ck = torch.load(os.path.join('/workspace/backup/spacerobot', args.ckpt), map_location='cpu')
        actors = [ArmActor(31, 6) for _ in range(4)]
        for i in range(4):
            actors[i].load_state_dict(ck['actors'][i])
        print(f"[loaded] {args.ckpt}")
    elif 'rl' in args.modes:
        print("[warn] --ckpt missing; dropping 'rl' mode"); args.modes = [m for m in args.modes if m != 'rl']

    radii = args.radii
    vgrid = args.vgrid  # cm/s, the held-fixed invariant
    print("\n=== r-SWEEP: capture vs grasp-point LINEAR speed (cm/s), at several grasp radii r ===")
    print(f"radii(m)={radii}  v_point grid(cm/s)={vgrid}  eps={args.eps}  modes={args.modes}")
    print("(omega is set per cell so v_point=omega*r is held fixed across r; "
          "if the ceiling is ~constant down each column -> cm/s is the invariant)\n")
    for mode in args.modes:
        print(f"--- mode={mode} : rows=v_point(cm/s), cols=r(m); cell=cap/{args.eps} (omega deg/s) ---")
        header = f"{'v(cm/s)':>9s}" + "".join(f"{('r='+str(r)):>16s}" for r in radii)
        print(header)
        for v in vgrid:
            row = f"{v:>9.1f}"
            for r in radii:
                omega = (v / 100.0) / r                      # rad/s so that omega*r = v
                cap = run_capture(env, pr, actors, mode, r, omega,
                                  args.eps, args.max_ep_len, args.lead, args.rl_scale)
                row += f"{cap:>4d}/{args.eps:<2d}({np.degrees(omega):>5.1f})"
            print(row, flush=True)
        print()
    print("READ: a ~constant cap ceiling DOWN each cm/s row (despite very different deg/s) "
          "is the evidence that cm/s — not deg/s — is the platform-invariant difficulty axis.")


# ── mode: vmax (control ceiling vs kinematic wall) ─────────────────────

def mode_vmax(args):
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(0.0, 0.0), w_manip=0.0)
    lo, hi = env.action_space.low, env.action_space.high
    print("\n=== vmax: max end-effector linear speed under the real velocity-servo pipeline ===")
    print(f"action_limit arm0 (rad/s cmd) = {np.round(hi[0:6],3)}  (ctrl = action*0.2; force=100*(ctrl-qdot))")
    best = 0.0; best_pat = None
    for t in range(args.trials):
        np.random.seed(1000 + t)
        env.omega_range = (0.0, 0.0); env.u.seed(1000 + t); env.reset()
        sign = np.random.choice([-1.0, 1.0], size=6)
        a = np.zeros(24); a[0:6] = sign * hi[0:6]            # full-scale joint-vel cmd on arm0
        peak = 0.0
        for s in range(args.settle):
            env.step(a)
            v = float(np.linalg.norm(env.u.sim.data.get_body_xvelp("tip_frame")))
            peak = max(peak, v)
        if peak > best:
            best, best_pat = peak, sign
    v_ee_max_cms = best * 100.0
    print(f"\nv_EE_max ≈ {v_ee_max_cms:6.2f} cm/s   (best joint-sign pattern {best_pat})")
    print(f"RL capture ceiling (boundary3.out) = 6.2 cm/s  ->  ratio 6.2/v_EE_max = "
          f"{6.2 / max(v_ee_max_cms, 1e-9):.2f}")
    if v_ee_max_cms > 6.2 * 1.6:
        print("VERDICT: 6.2 cm/s << v_EE_max  ->  the 11.5°/s ceiling is a CONTROL ceiling; "
              "RL/curriculum likely has headroom (worth '上墙探测').")
    elif v_ee_max_cms < 6.2 * 1.15:
        print("VERDICT: 6.2 cm/s ≈ v_EE_max  ->  near a KINEMATIC wall; going faster needs "
              "relaxing the joint-speed limit (the knob Cao declined to turn).")
    else:
        print("VERDICT: 6.2 cm/s is a sizeable fraction of v_EE_max  ->  mixed; report the ratio.")


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['r-sweep', 'vmax'], required=True)
    ap.add_argument('--eps', type=int, default=8)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--modes', nargs='+', default=['prior', 'ff'],
                    help="controllers to test in r-sweep: prior ff rl")
    ap.add_argument('--radii', type=float, nargs='+', default=[0.20, 0.31, 0.40, 0.50])
    ap.add_argument('--vgrid', type=float, nargs='+', default=[2.0, 3.0, 4.0, 4.3, 5.0, 6.0],
                    help="grasp-point linear speeds (cm/s) to test")
    ap.add_argument('--lead', type=float, default=2.5)
    ap.add_argument('--rl-scale', type=float, default=0.4)
    ap.add_argument('--ckpt', default='runs/ppo_quad/ppo_final_epoch30.pt')
    ap.add_argument('--gjm-mode', default='momentum')
    ap.add_argument('--trials', type=int, default=40, help="vmax: random joint-sign trials")
    ap.add_argument('--settle', type=int, default=25, help="vmax: steps per trial to reach peak speed")
    args = ap.parse_args()
    if args.mode == 'r-sweep':
        mode_r_sweep(args)
    else:
        mode_vmax(args)


if __name__ == '__main__':
    main()
