#!/usr/bin/env python3
"""
Phase C: on-policy residual RL (PPO-style policy gradient) on top of the frozen
true-GJM prior, for dual-arm tumbling-target capture in the prior-failure band.

Mixed policy:  action = clip( prior(obs) + residual_scale * pi_theta(obs) )
The prior (true momentum GJM) does the gross tracking; the residual learns the
nonlinear lead/timing the prior lacks at fast tumble. Reward = the wrapper's
Wei-style multi-term reward. Reports capture rate vs prior-only baseline.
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


def prior_action(pr, sim, goals):
    raw = pr.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in (0, 1):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


def returns_to_go(rewards, gamma):
    out = []; run = 0.0
    for r in reversed(rewards):
        run = r + gamma * run; out.append(run)
    out.reverse()
    t = torch.as_tensor(out, dtype=torch.float32)
    if t.numel() > 1:
        t = (t - t.mean()) / (t.std(unbiased=False) + 1e-6)
    return t


def rollout(env, pr, policy, log_std, device, scale, max_len, train=True):
    obs = env.reset()
    lp, ent, rews = [], [], []
    captured = False; best_d = 9.9; base_atts = []
    for _ in range(max_len):
        pa = prior_action(pr, env.u.sim, env.current_goals())
        ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        mean = policy(ot).squeeze(0)
        if train:
            std = torch.exp(torch.clamp(log_std, -5.0, 1.0))
            dist = torch.distributions.Normal(mean, std)
            raw = dist.rsample(); res = torch.tanh(raw)
            lp.append(dist.log_prob(raw).sum()); ent.append(dist.entropy().sum())
            res_np = res.detach().cpu().numpy()
        else:
            res_np = torch.tanh(mean).detach().cpu().numpy()
        action = combine_prior_residual(pa, res_np, scale, env.action_space.low, env.action_space.high)
        obs, r, done, info = env.step(action)
        rews.append(r); best_d = min(best_d, info['d_mean']); base_atts.append(info['base_att_deg'])
        if info['clean']:
            captured = True
    return lp, ent, rews, dict(captured=captured, best_d=best_d, base_att=float(np.mean(base_atts)), ret=float(np.sum(rews)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=60)
    ap.add_argument('--max-ep-len', type=int, default=200)
    ap.add_argument('--omega-lo', type=float, default=0.10)
    ap.add_argument('--omega-hi', type=float, default=0.14)
    ap.add_argument('--residual-scale', type=float, default=0.15)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--entropy-coef', type=float, default=1e-3)
    ap.add_argument('--initial-log-std', type=float, default=-1.5)
    ap.add_argument('--eval-every', type=int, default=15)
    ap.add_argument('--eval-eps', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--init-bc', default=None, help='BC checkpoint to warm-start the residual policy')
    ap.add_argument('--eval-omegas', type=float, nargs='+', default=None, help='eval capture at these omegas')
    ap.add_argument('--checkpoint', default='runs/tumbling_residual.pt')
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cpu')

    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(args.omega_lo, args.omega_hi))
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    policy = ResidualPolicy(obs_dim=109, action_dim=ACTIVE_ACTION_DIM).to(device)
    if args.init_bc:
        ck = torch.load(os.path.join('/workspace/backup/spacerobot', args.init_bc), map_location=device)
        policy.load_state_dict(ck['policy'])
        print(f"[init] warm-started residual from {args.init_bc}")
    log_std = torch.nn.Parameter(torch.full((ACTIVE_ACTION_DIM,), args.initial_log_std))
    opt = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=args.lr)

    def eval_capture():
        cap = 0; ds = []
        for k in range(args.eval_eps):
            np.random.seed(7000 + k); env.u.seed(7000 + k)
            _, _, _, m = rollout(env, pr, policy, log_std, device, args.residual_scale, args.max_ep_len, train=False)
            cap += int(m['captured']); ds.append(m['best_d'])
        return cap, float(np.mean(ds))

    # baseline: policy at init (zero-init output -> ~zero residual -> prior-only)
    print(f"[setup] band omega={args.omega_lo}-{args.omega_hi} (~{np.degrees(args.omega_lo):.1f}-{np.degrees(args.omega_hi):.1f} deg/s), scale={args.residual_scale}")
    base_cap, base_d = eval_capture()
    print(f"[baseline prior+init-policy] capture {base_cap}/{args.eval_eps}  best_d={base_d:.3f}")

    for ep in range(args.episodes):
        np.random.seed(1000 + ep); env.u.seed(1000 + ep)
        lp, ent, rews, m = rollout(env, pr, policy, log_std, device, args.residual_scale, args.max_ep_len, train=True)
        rtg = returns_to_go(rews, args.gamma).to(device)
        lp_t = torch.stack(lp); ent_t = torch.stack(ent)
        loss = -(lp_t * rtg[:lp_t.numel()]).mean() - args.entropy_coef * ent_t.mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + [log_std], 5.0); opt.step()
        if (ep + 1) % args.eval_every == 0 or ep == 0:
            cap, dd = eval_capture()
            print(f"ep={ep+1:3d} ret={m['ret']:7.1f} captured={int(m['captured'])} best_d={m['best_d']:.3f} "
                  f"base°={m['base_att']:.2f} loss={float(loss):.3f} || EVAL capture={cap}/{args.eval_eps} best_d={dd:.3f}")
    # final eval
    cap, dd = eval_capture()
    print(f"[FINAL] RL capture={cap}/{args.eval_eps} best_d={dd:.3f}  (baseline was {base_cap}/{args.eval_eps} d={base_d:.3f})")
    if args.eval_omegas:
        saved_range = env.omega_range
        print("[FINAL per-omega capture]")
        for om in args.eval_omegas:
            env.omega_range = (om, om)
            cw, ddo = eval_capture()
            print(f"   omega={om:.2f} ({np.degrees(om):.1f} deg/s): capture {cw}/{args.eval_eps}  best_d={ddo:.3f}")
        env.omega_range = saved_range
    os.makedirs(os.path.dirname(args.checkpoint) or '.', exist_ok=True)
    torch.save(dict(policy=policy.state_dict(), log_std=log_std.detach()), os.path.join('/workspace/backup/spacerobot', args.checkpoint))
    print("saved", args.checkpoint)


if __name__ == '__main__':
    main()
