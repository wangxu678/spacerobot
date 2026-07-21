#!/usr/bin/env python3
"""
Phase C (proper): PPO residual on top of the frozen true-GJM prior, warm-started
from the BC (feedforward-clone) policy, to push capture into the band where the
model-based feedforward FAILS (>~8 deg/s). Real PPO: separate critic, GAE,
clipped surrogate, minibatch epochs, larger batches.

Mixed policy: action = clip( prior(obs) + scale * residual ),  residual ~ N(mu,std)
with mu = actor(obs) in [-1,1] (BC-initialised). Critic V(obs) for GAE.
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym, torch
import torch.nn as nn
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from residual_policy import ACTIVE_ACTION_DIM, ResidualPolicy, combine_prior_residual
from tumbling_capture_wrapper import TumblingCaptureWrapper
POS, ORI = 2.0942, 3.14
OBS_DIM = 109


def prior_action(pr, sim, goals):
    raw = pr.compute_prior_action_per_agent(sim, goals, grasp_state=None)
    out = np.zeros(24); th = np.sqrt(POS ** 2 + ORI ** 2)
    for a in (0, 1):
        pp = raw[a * 6:a * 6 + 3]; op = raw[a * 6 + 3:a * 6 + 6]
        c = np.concatenate([pp, op]); n = np.linalg.norm(c) + 1e-6
        s = (th / n) if n > th else 1.0
        out[a * 6:a * 6 + 3] = pp * s; out[a * 6 + 3:a * 6 + 6] = op * s
    return out


class Critic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=(128, 128)):
        super().__init__()
        layers = []; last = obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]; last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def gae(rewards, values, gamma, lam):
    T = len(rewards); adv = np.zeros(T, np.float32); last = 0.0
    values = np.append(values, 0.0)
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + values[:-1]
    return adv, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=80)
    ap.add_argument('--eps-per-iter', type=int, default=12)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--omega-lo', type=float, default=0.14)
    ap.add_argument('--omega-hi', type=float, default=0.20)
    ap.add_argument('--residual-scale', type=float, default=0.3)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.98)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--minibatch', type=int, default=512)
    ap.add_argument('--entropy-coef', type=float, default=5e-3)
    ap.add_argument('--init-log-std', type=float, default=-1.0)
    ap.add_argument('--init-bc', default='runs/tumbling_bc.pt')
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--eval-eps', type=int, default=8)
    ap.add_argument('--eval-omegas', type=float, nargs='+', default=[0.14, 0.18, 0.20])
    ap.add_argument('--checkpoint', default='runs/tumbling_ppo.pt')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device('cpu')

    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(args.omega_lo, args.omega_hi))
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    actor = ResidualPolicy(obs_dim=OBS_DIM, action_dim=ACTIVE_ACTION_DIM).to(dev)
    if args.init_bc and os.path.exists(os.path.join('/workspace/backup/spacerobot', args.init_bc)):
        ck = torch.load(os.path.join('/workspace/backup/spacerobot', args.init_bc), map_location=dev)
        actor.load_state_dict(ck['policy']); print(f"[init] actor warm-started from {args.init_bc}")
    log_std = torch.nn.Parameter(torch.full((ACTIVE_ACTION_DIM,), args.init_log_std))
    critic = Critic().to(dev)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()) + [log_std], lr=args.lr)

    def policy_eval_capture(om, n):
        cap = 0; ds = []
        for k in range(n):
            np.random.seed(9000 + k); env.u.seed(9000 + k); env.omega_range = (om, om)
            obs = env.reset(); ep = False; bd = 9.9
            for _ in range(args.max_ep_len):
                pa = prior_action(pr, env.u.sim, env.current_goals())
                with torch.no_grad():
                    mu = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
                action = combine_prior_residual(pa, mu, args.residual_scale, env.action_space.low, env.action_space.high)
                obs, r, done, info = env.step(action); bd = min(bd, info['d_mean'])
                if info['clean']: ep = True
            cap += int(ep); ds.append(bd)
        return cap, float(np.mean(ds))

    env.omega_range = (args.omega_lo, args.omega_hi)
    print(f"[setup] PPO band omega={args.omega_lo}-{args.omega_hi} (~{np.degrees(args.omega_lo):.1f}-{np.degrees(args.omega_hi):.1f} deg/s)")
    for om in args.eval_omegas:
        c, d = policy_eval_capture(om, args.eval_eps); print(f"  [BC baseline] omega={om:.2f}: capture {c}/{args.eval_eps} d={d:.3f}")
    env.omega_range = (args.omega_lo, args.omega_hi)

    for it in range(args.iters):
        O, A, LP, R, V, capt = [], [], [], [], [], 0
        for _ in range(args.eps_per_iter):
            obs = env.reset()
            for _ in range(args.max_ep_len):
                pa = prior_action(pr, env.u.sim, env.current_goals())
                ot = torch.as_tensor(obs, dtype=torch.float32, device=dev)
                with torch.no_grad():
                    mu = actor(ot.unsqueeze(0)).squeeze(0)
                    std = torch.exp(torch.clamp(log_std, -5, 1))
                    dist = torch.distributions.Normal(mu, std)
                    a = dist.sample()
                    lp = dist.log_prob(a).sum()
                    v = critic(ot.unsqueeze(0)).squeeze(0)
                res = np.clip(a.cpu().numpy(), -1, 1)
                action = combine_prior_residual(pa, res, args.residual_scale, env.action_space.low, env.action_space.high)
                nobs, r, done, info = env.step(action)
                O.append(obs); A.append(a.cpu().numpy()); LP.append(float(lp)); R.append(r); V.append(float(v))
                if info['clean']: capt += 1
                obs = nobs
        # GAE per the concatenated buffer (episodes are fixed length, treat as one long stream w/ resets every max_ep_len)
        Rn = np.array(R, np.float32); Vn = np.array(V, np.float32)
        adv = np.zeros_like(Rn); ret = np.zeros_like(Rn)
        L = args.max_ep_len
        for e in range(args.eps_per_iter):
            sl = slice(e * L, (e + 1) * L)
            a_, r_ = gae(Rn[sl], Vn[sl], args.gamma, args.lam); adv[sl] = a_; ret[sl] = r_
        O = torch.tensor(np.array(O), dtype=torch.float32)
        A = torch.tensor(np.array(A), dtype=torch.float32)
        LP = torch.tensor(np.array(LP), dtype=torch.float32)
        ADV = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-6), dtype=torch.float32)
        RET = torch.tensor(ret, dtype=torch.float32)
        N = len(O)
        for _ in range(args.epochs):
            idx = torch.randperm(N)
            for i in range(0, N, args.minibatch):
                b = idx[i:i + args.minibatch]
                mu = actor(O[b]); std = torch.exp(torch.clamp(log_std, -5, 1))
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(A[b]).sum(-1)
                ratio = torch.exp(lp - LP[b])
                s1 = ratio * ADV[b]; s2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * ADV[b]
                a_loss = -torch.min(s1, s2).mean()
                v_loss = torch.mean((critic(O[b]) - RET[b]) ** 2)
                ent = dist.entropy().sum(-1).mean()
                loss = a_loss + 0.5 * v_loss - args.entropy_coef * ent
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()) + [log_std], 1.0)
                opt.step()
        if (it + 1) % args.eval_every == 0 or it == 0:
            msg = f"iter={it+1:3d} train_cap={capt}/{N} aloss={float(a_loss):.3f} vloss={float(v_loss):.2f} ||"
            env.omega_range = (args.omega_lo, args.omega_hi); saved = env.omega_range
            for om in args.eval_omegas:
                c, d = policy_eval_capture(om, args.eval_eps); msg += f" w{np.degrees(om):.0f}:{c}/{args.eval_eps}(d{d:.2f})"
            env.omega_range = saved
            print(msg, flush=True)
    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.detach(),
                    residual_scale=args.residual_scale), os.path.join('/workspace/backup/spacerobot', args.checkpoint))
    print("saved", args.checkpoint)


if __name__ == '__main__':
    main()
