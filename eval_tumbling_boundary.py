#!/usr/bin/env python3
"""
Phase D: boundary figure data — capture rate vs target tumble rate for three
controllers, all on the SAME dual-arm tumbling-capture task:
  - prior      : true GJM prior alone
  - feedforward: prior + analytic velocity lead (model-based)
  - RL         : prior + ppo_quad ArmActor residual (from a checkpoint)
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


def site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/ppo_quad/ppo_final_epoch30.pt')
    ap.add_argument('--rl-scale', type=float, default=0.4)
    ap.add_argument('--lead', type=float, default=2.5)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--eps', type=int, default=10)
    ap.add_argument('--omegas', type=float, nargs='+', default=[0.05, 0.10, 0.14, 0.16, 0.18, 0.20])
    ap.add_argument('--gjm-mode', default='momentum')
    ap.add_argument('--axis', type=float, nargs=3, default=[0.0, 0.0, 1.0])
    args = ap.parse_args()
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(0.1, 0.1), w_manip=0.0, axis=tuple(args.axis))
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode=args.gjm_mode)
    actors = None
    if args.ckpt and os.path.exists(os.path.join('/workspace/backup/spacerobot', args.ckpt)):
        ck = torch.load(os.path.join('/workspace/backup/spacerobot', args.ckpt), map_location='cpu')
        actors = [ArmActor(31, 6) for _ in range(4)]
        for i in range(4):
            actors[i].load_state_dict(ck['actors'][i])
        print(f"[loaded] {args.ckpt}")

    def run(mode, om):
        cap = 0
        for k in range(args.eps):
            np.random.seed(9000 + k); env.u.seed(9000 + k); env.omega_range = (om, om)
            od = env.reset(); obs = od['observation']; ep = False
            for _ in range(args.max_ep_len):
                cur = extract_goals(obs); pa = normalized_prior_action(pr, env.u.sim, cur)
                if mode == 'prior':
                    action = pa
                elif mode == 'ff':
                    sites, vs = site_vels(env); lg = cur.copy()
                    lg[0] = sites[0] + args.lead * vs[0]; lg[1] = sites[1] + args.lead * vs[1]
                    action = normalized_prior_action(pr, env.u.sim, lg)
                else:  # rl
                    ol = split_obs(obs); delta = np.zeros(24)
                    for i in (0, 1):
                        with torch.no_grad():
                            a, _, _ = actors[i].get_action(torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                        delta[i * 6:i * 6 + 6] = a.numpy()
                    action = pa + args.rl_scale * delta
                action = np.clip(action, env.action_space.low, env.action_space.high)
                od2, r, done, info = env.step(action); obs = od2['observation'] if isinstance(od2, dict) else od2
                if info['clean']: ep = True
            cap += int(ep)
        return cap

    modes = ['prior', 'ff'] + (['rl'] if actors is not None else [])
    print(f"{'omega':>7s}{'deg/s':>7s}" + "".join(f"{m:>12s}" for m in modes))
    for om in args.omegas:
        row = f"{om:>7.2f}{np.degrees(om):>7.1f}"
        for m in modes:
            row += f"{run(m, om):>9d}/{args.eps:<2d}"
        print(row, flush=True)


if __name__ == '__main__':
    main()
