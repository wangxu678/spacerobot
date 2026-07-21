#!/usr/bin/env python3
"""
BC warm-start for ppo_quad's per-arm ArmActor from the velocity feedforward.
Deploys action_i = prior_i + rl_scale*delta_i; we want it = feedforward_i, so
  target_delta_i = (ff_i - prior_i)/rl_scale   (clipped to actor's [-2,2] range).
Supports dual-arm (arms 0,1 -> dock) and --four-arm (also 2,3 -> repair points).
Saves all 4 ArmActor state_dicts in ppo_quad checkpoint format.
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
from tumbling_capture_wrapper import TumblingCaptureWrapper, ALL_SITES


def site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in ALL_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demo-eps', type=int, default=50)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--omega-lo', type=float, default=0.10)
    ap.add_argument('--omega-hi', type=float, default=0.16)
    ap.add_argument('--lead', type=float, default=2.5)
    ap.add_argument('--rl-scale', type=float, default=0.4)
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eval-eps', type=int, default=8)
    ap.add_argument('--checkpoint', default='runs/bc_armactor.pt')
    ap.add_argument('--gjm-mode', default='momentum')
    ap.add_argument('--axis-random', action='store_true')
    ap.add_argument('--four-arm', action='store_true')
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device('cpu')
    ARMS = (0, 1, 2, 3) if args.four_arm else (0, 1)
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(args.omega_lo, args.omega_hi), w_manip=0.0,
                                 axis_random=args.axis_random, four_arm=args.four_arm)
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode=args.gjm_mode)

    print(f"[collect] {len(ARMS)}-arm feedforward demos {args.demo_eps} eps, lead={args.lead}, rl_scale={args.rl_scale}")
    Xs = {a: [] for a in ARMS}; Ys = {a: [] for a in ARMS}; ff_cap = 0
    for ep in range(args.demo_eps):
        np.random.seed(3000 + ep); env.u.seed(3000 + ep)
        od = env.reset(); obs = od['observation']; clean = False
        for _ in range(args.max_ep_len):
            sites, vs = site_vels(env)
            cur = extract_goals(obs)
            lead_goals = cur.copy()
            for a in ARMS:
                lead_goals[a] = sites[a] + args.lead * vs[a]
            ff = normalized_prior_action(pr, env.u.sim, lead_goals)
            pa = normalized_prior_action(pr, env.u.sim, cur)
            tgt = (ff - pa) / args.rl_scale
            ol = split_obs(obs)
            for a in ARMS:
                Xs[a].append(ol[a].astype(np.float32))
                Ys[a].append(np.clip(tgt[a * 6:a * 6 + 6], -1.95, 1.95).astype(np.float32))
            od2, r, done, info = env.step(ff)
            obs = od2['observation'] if isinstance(od2, dict) else od2
            if info['clean']: clean = True
        ff_cap += int(clean)
    print(f"[collect] feedforward capture {ff_cap}/{args.demo_eps} | demos/arm={len(Xs[ARMS[0]])}")

    actors = [ArmActor(31, 6).to(dev) for _ in range(4)]
    for a in ARMS:
        X = torch.tensor(np.array(Xs[a])); Y = torch.tensor(np.array(Ys[a]))
        opt = torch.optim.Adam(actors[a].parameters(), lr=args.lr); n = len(X); bs = 512
        for ep in range(args.epochs):
            perm = torch.randperm(n); tl = 0.0
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                pred = torch.tanh(actors[a].mu(actors[a].net(X[idx]))) * actors[a].residual_scale
                loss = torch.mean((pred - Y[idx]) ** 2)
                opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(idx)
        print(f"  actor{a} BC mse={tl/n:.4f}")

    def eval_om(om):
        cap = 0
        for k in range(args.eval_eps):
            np.random.seed(9000 + k); env.u.seed(9000 + k); env.omega_range = (om, om)
            od = env.reset(); obs = od['observation']; ep = False
            for _ in range(args.max_ep_len):
                pa = normalized_prior_action(pr, env.u.sim, extract_goals(obs))
                ol = split_obs(obs); delta = np.zeros(24)
                for a in ARMS:
                    with torch.no_grad():
                        act, _, _ = actors[a].get_action(torch.as_tensor(ol[a], dtype=torch.float32), deterministic=True)
                    delta[a * 6:a * 6 + 6] = act.numpy()
                action = np.clip(pa + args.rl_scale * delta, env.action_space.low, env.action_space.high)
                od2, r, done, info = env.step(action); obs = od2['observation'] if isinstance(od2, dict) else od2
                if info['clean']: ep = True
            cap += int(ep)
        return cap
    print(f"[EVAL BC {len(ARMS)}-arm capture per omega]")
    for om in [0.10, 0.14, 0.18, 0.20]:
        print(f"   omega={om:.2f} ({np.degrees(om):.1f} deg/s): {eval_om(om)}/{args.eval_eps}")

    torch.save({'actors': {i: actors[i].state_dict() for i in range(4)}, 'rl_scale': args.rl_scale},
               os.path.join('/workspace/backup/spacerobot', args.checkpoint))
    print("saved", args.checkpoint)


if __name__ == '__main__':
    main()
