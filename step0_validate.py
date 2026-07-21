#!/usr/bin/env python3
"""
step0_validate.py — Step 0 acceptance: evaluate the EXISTING DR ckpt at ZERO noise
on the OUTWARD-OFFSET grasp target, reporting:
  (1) success rate under OLD metric (d<0.05) vs NEW metric (d<0.02), eps_v=0.05, hold_k=5
  (2) per-arm d / dv distribution P50/P95/P99 (over clean-eligible approach steps)
  (3) penetration check: min tip-to-target-surface signed distance (should stay > 0)

Does NOT touch controller / reward / prior / training. Pure evaluation of the shipped
policy on the relocated grasp point. Physics collision still OFF (contype/conaffinity=0).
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
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS, SIDE_SITES

TARGET_HALF = 0.30   # target box half-size (m), from spacerobot_quadarm.xml


def rollout(env, pr, actors, omega, eps, max_ep_len, rl_scale, two_stage_threshold, seed0=7000):
    # per-(episode,step,arm) records
    D, DV = [], []            # raw distances / vel-mismatch, only counted this episode
    min_surface_gap = np.inf  # min signed tip-to-surface gap across all steps/arms
    old_caps = new_caps = 0
    for k in range(eps):
        rng = np.random.RandomState(seed0 + k)
        np.random.seed(seed0 + k); env.u.seed(seed0 + k)
        env.omega_range = (omega, omega)
        env.reset()
        obs = env.u._get_obs()['observation']
        run_old = run_new = 0
        ep_old = ep_new = False
        for _ in range(max_ep_len):
            env._w = env._w_true.copy()          # ZERO noise
            cur = extract_goals(obs)
            pa = normalized_prior_action(pr, env.u.sim, cur)
            delta = np.zeros(24)
            if max_tip_distance(obs) <= two_stage_threshold:
                ol = split_obs(obs)
                for i in (0, 1):
                    with torch.no_grad():
                        a, _, _ = actors[i].get_action(
                            torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                    delta[i * 6:i * 6 + 6] = a.numpy()
            action = np.clip(pa + rl_scale * delta, env.action_space.low, env.action_space.high)
            od2, _, done, info = env.step(action)
            obs = od2['observation'] if isinstance(od2, dict) else od2
            d = np.asarray(info['d']); dv = np.asarray(info['vmis'])
            D.append(d); DV.append(dv)
            # penetration proxy: tip distance from target centroid minus box half-size
            tc = env.u.sim.data.get_body_xpos("targetsat")
            for a in (0, 1):
                tip = env.u.sim.data.get_body_xpos(SIDE_TIPS[a])
                gap = float(np.max(np.abs(tip - tc))) - TARGET_HALF   # >0 => outside box
                min_surface_gap = min(min_surface_gap, gap)
            clean_old = bool((d < 0.05).all() and (dv < 0.05).all())
            clean_new = bool((d < 0.02).all() and (dv < 0.05).all())
            run_old = run_old + 1 if clean_old else 0
            run_new = run_new + 1 if clean_new else 0
            if run_old >= 5: ep_old = True
            if run_new >= 5: ep_new = True
        old_caps += int(ep_old); new_caps += int(ep_new)
    D = np.array(D); DV = np.array(DV)   # shape (steps, 2)
    return dict(old_caps=old_caps, new_caps=new_caps, eps=eps,
                D=D, DV=DV, min_surface_gap=min_surface_gap)


def pct(x, ps=(50, 95, 99)):
    return {f'P{p}': float(np.percentile(x, p)) for p in ps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=int, default=100)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--speed', type=float, default=8.0)
    ap.add_argument('--rl-scale', type=float, default=0.4)
    ap.add_argument('--ckpt', default='runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt')
    ap.add_argument('--base-mass', type=float, default=250.0)
    ap.add_argument('--two-stage-threshold', type=float, default=0.20)
    ap.add_argument('--standoff', type=float, default=None,
                    help="override grasp_standoff (m); default = wrapper default 0.15. "
                         "Set 0.0 as a control to reproduce the legacy dock-point headline.")
    args = ap.parse_args()

    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    env = TumblingCaptureWrapper(base, omega_range=(0.1, 0.1), w_manip=0.0)
    if args.standoff is not None:
        env.grasp_standoff = float(args.standoff)
    print(f"[grasp_standoff] {env.grasp_standoff:.3f} m (D_TOL now 0.02)")
    if args.base_mass is not None:
        m = env.u.sim.model; bid = m.body_name2id('chasersat')
        nom = float(m.body_mass[bid]); m.body_mass[bid] = args.base_mass
        m.body_inertia[bid] = m.body_inertia[bid] * (args.base_mass / nom)
        print(f"[base-mass] chasersat {nom:.0f}kg -> {args.base_mass:.0f}kg")
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    ck = torch.load(os.path.join(_WT, args.ckpt), map_location='cpu')
    actors = [ArmActor(31, 6) for _ in range(4)]
    for i in range(4):
        actors[i].load_state_dict(ck['actors'][i])
    print(f"[loaded] {args.ckpt}")

    omega = np.radians(args.speed)
    r = rollout(env, pr, actors, omega, args.eps, args.max_ep_len,
                args.rl_scale, args.two_stage_threshold)

    print("\n================ STEP 0 ACCEPTANCE (zero noise) ================")
    print(f"episodes={r['eps']}, spin={args.speed} deg/s, hold_k=5")
    print(f"  OLD metric (d<0.05, dv<0.05): {r['old_caps']}/{r['eps']} = {100*r['old_caps']/r['eps']:.0f}%")
    print(f"  NEW metric (d<0.02, dv<0.05): {r['new_caps']}/{r['eps']} = {100*r['new_caps']/r['eps']:.0f}%")
    print(f"\nPer-arm distance d (m) distribution over all steps:")
    for a, name in enumerate(('arm0/+y', 'arm1/-y')):
        print(f"  {name}: {pct(r['D'][:, a])}")
    print(f"Per-arm vel-mismatch dv (m/s) distribution over all steps:")
    for a, name in enumerate(('arm0/+y', 'arm1/-y')):
        print(f"  {name}: {pct(r['DV'][:, a])}")
    print(f"\nPenetration check: min tip-to-target-surface gap = {r['min_surface_gap']:.4f} m "
          f"({'OK >0 (no penetration)' if r['min_surface_gap'] > 0 else 'WARNING <=0 (tip inside box)'})")
    print("================================================================")


if __name__ == '__main__':
    main()
