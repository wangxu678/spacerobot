#!/usr/bin/env python3
"""
Phase C': behavior-clone the residual policy from the (model-based) velocity
feedforward, which provably captures at the band edge. The deployed mixed policy
is  action = prior(sites) + scale * residual ; we want it to equal the feedforward
 action = prior(sites + lead*v_site). So the BC target residual is
    target = (prior(ff_goals) - prior(sites))[:12] / scale   (clipped to [-1,1]).
After BC the policy should capture out-of-the-box; RL can then fine-tune higher omega.
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym, torch
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from residual_policy import ACTIVE_ACTION_DIM, ResidualPolicy, combine_prior_residual
from tumbling_capture_wrapper import TumblingCaptureWrapper
POS, ORI = 2.0942, 3.14
SIDE_SITES = ("dock_left", "dock_right")


def prior_action(pr, sim, goals):
    raw = pr.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in (0, 1):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    w = env._w
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
    vs = [np.cross(w, s - tc) for s in sites]
    return sites, vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demo-eps', type=int, default=40)
    ap.add_argument('--max-ep-len', type=int, default=200)
    ap.add_argument('--omega-lo', type=float, default=0.10)
    ap.add_argument('--omega-hi', type=float, default=0.12)
    ap.add_argument('--lead', type=float, default=2.5)
    ap.add_argument('--residual-scale', type=float, default=0.3)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eval-eps', type=int, default=8)
    ap.add_argument('--checkpoint', default='runs/tumbling_bc.pt')
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cpu')
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(args.omega_lo, args.omega_hi))
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')

    # ---- collect demos: roll out feedforward, record (obs, target_residual) ----
    print(f"[collect] feedforward demos: {args.demo_eps} eps, lead={args.lead}, scale={args.residual_scale}")
    X, Y = [], []; ff_cap = 0
    for ep in range(args.demo_eps):
        np.random.seed(2000 + ep); env.u.seed(2000 + ep)
        obs = env.reset(); ep_clean = False
        for _ in range(args.max_ep_len):
            sites, vs = site_vels(env)
            ff_goals = np.array([sites[0] + args.lead * vs[0], sites[1] + args.lead * vs[1], sites[0], sites[1]])
            cur_goals = np.array([sites[0], sites[1], sites[0], sites[1]])
            a_ff = prior_action(pr, env.u.sim, ff_goals)
            a_pr = prior_action(pr, env.u.sim, cur_goals)
            target_res = np.clip(((a_ff - a_pr)[:ACTIVE_ACTION_DIM]) / args.residual_scale, -1.0, 1.0)
            X.append(np.asarray(obs, np.float32)); Y.append(target_res.astype(np.float32))
            obs, r, done, info = env.step(a_ff)        # follow the expert (feedforward) trajectory
            if info['clean']: ep_clean = True
        ff_cap += int(ep_clean)
    X = torch.tensor(np.array(X)); Y = torch.tensor(np.array(Y))
    print(f"[collect] feedforward capture {ff_cap}/{args.demo_eps}  | demos={len(X)}  target_res range [{Y.min():.2f},{Y.max():.2f}] |abs|mean={Y.abs().mean():.3f}")

    # ---- BC train ----
    policy = ResidualPolicy(obs_dim=109, action_dim=ACTIVE_ACTION_DIM).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    n = len(X); bs = 256
    for epoch in range(args.epochs):
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = policy(X[idx])
            loss = torch.mean((pred - Y[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        if (epoch + 1) % 50 == 0:
            print(f"  bc epoch {epoch+1}: mse={tot/n:.4f}")

    # ---- eval the BC policy (prior + scale*policy) ----
    log_std = torch.zeros(ACTIVE_ACTION_DIM)
    def eval_cap():
        cap = 0; ds = []
        for k in range(args.eval_eps):
            np.random.seed(7000 + k); env.u.seed(7000 + k)
            obs = env.reset(); ep = False; bd = 9.9
            for _ in range(args.max_ep_len):
                pa = prior_action(pr, env.u.sim, env.current_goals())
                with torch.no_grad():
                    res = policy(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
                action = combine_prior_residual(pa, res, args.residual_scale, env.action_space.low, env.action_space.high)
                obs, r, done, info = env.step(action); bd = min(bd, info['d_mean'])
                if info['clean']: ep = True
            cap += int(ep); ds.append(bd)
        return cap, float(np.mean(ds))
    cap, dd = eval_cap()
    print(f"[EVAL BC policy] capture {cap}/{args.eval_eps}  best_d={dd:.3f}  (prior-only was 0/8 d~0.055)")
    os.makedirs('/workspace/backup/spacerobot/runs', exist_ok=True)
    torch.save(dict(policy=policy.state_dict(), residual_scale=args.residual_scale),
               os.path.join('/workspace/backup/spacerobot', args.checkpoint))
    print("saved", args.checkpoint)


if __name__ == '__main__':
    main()
