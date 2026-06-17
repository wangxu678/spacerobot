"""
SAC residual trainer for the dual-arm TUMBLING-target capture task.

WHY THIS FILE EXISTS
--------------------
The capture-method comparison (analysis/capture_compare/) pits analytic priors
(prior / ff / ff_lpf) against RESIDUAL RL policies trained on a GJM analytic
prior. The RL methods rl_clean / rl_dr are *on-policy PPO* residuals. To get a
FAIR *off-policy* baseline we need a SAC residual trained on the SAME task with
the SAME residual-on-prior formulation, differing ONLY in the RL algorithm
(off-policy SAC vs on-policy PPO).

The existing SAC checkpoint (runs/4agent_v200_seed42) is UNUSABLE here: it was
trained on configure_base_constrained_env (a different, base-constrained task,
obs dim 97) and its split_obs ignores the v_point tail. This trainer retrains
SAC on env_setup.build_env() (the 250kg/8 deg/s tumbling task, obs dim 109),
mirroring methods._RLCtrl exactly.

FAITHFULNESS TO THE PPO METHODS (must match for a fair comparison)
------------------------------------------------------------------
  * action applied to env = prior + RL_SCALE * delta   (RL_SCALE from env_setup)
  * delta is non-zero ONLY when max_tip_distance(obs) <= TWO_STAGE (two-stage gate)
  * delta only on arms 0,1 (side arms); arms 2,3 stay 0 (wrapper also zeros 12:24)
  * the residual policy observes the SAME per-arm 31-D obs = split_obs(obs)[i]
    and outputs a 6-D residual delta, exactly like ppo_quad.ArmActor.
  * the residual is squashed to +-residual_scale=2.0 (same as ArmActor) so the
    delta magnitude range matches the PPO residual.

DESIGN DECISIONS (documented per task requirements)
---------------------------------------------------
  1. SHARED per-arm actor. A single SquashedGaussianMLPActor(31 -> 6) is applied
     to BOTH side arms. The two side arms are symmetric (mirror dock points), the
     per-arm obs is self-contained, and PPO itself trains identical-architecture
     per-arm actors. One shared actor is the simplest faithful design and is what
     the checkpoint stores (a single actor_state_dict).
  2. PER-ARM twin-Q critic Q(obs_arm[31], delta[6]). The residual problem is
     decentralized per arm (each arm sees only its 31-D local obs), so the SAC
     critic is per-arm too. This is the standard single-agent SAC applied to the
     per-arm residual MDP, sharing parameters across the two symmetric arms.
  3. TRANSITION STORAGE: 2 transitions per env step (one per active side arm),
     each (per_arm_obs_31, delta_6, reward, next_per_arm_obs_31, done). Both
     side arms SHARE the scalar step reward (the env reward is a joint reward over
     both arms; we credit it to each arm's transition). This doubles replay data
     and lets the shared actor/critic learn from both arms' experience.

SAC UPDATE MATH reused from RL_algorithms/Torch/MARL_SAC/sac_quad.py:
  * twin-Q TD target with min(Q1,Q2) - alpha*logp(next), polyak target soft-update
  * auto-tuned temperature alpha via target_entropy
  * Q-value/backup clipping for stability (same as sac_quad compute_loss_q)

CHECKPOINT FORMAT (kept in sync with sac_method.SACCtrl):
  torch.save({'actor_state_dict', 'residual_act_scale', 'two_stage',
              'obs_dim'=31, 'act_dim'=6, 'epoch'}, ...)
"""

import os
import sys
import argparse
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from torch.optim import Adam

# env_setup does os.chdir(_WT) + sets sys.path so worktree modules import.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env_setup import build_env, RL_SCALE, TWO_STAGE, MAX_EP_LEN  # noqa: E402
from quad_arm_gjm_prior import QuadArmGJMPrior  # noqa: E402
from ppo_quad import (  # noqa: E402
    split_obs, extract_goals, normalized_prior_action, max_tip_distance,
)

OBS_DIM = 31
ACT_DIM = 6
RESIDUAL_SCALE = 2.0          # matches ppo_quad.ArmActor.residual_scale
ACTIVE_ARMS = (0, 1)
LOG_STD_MIN, LOG_STD_MAX = -20, 2


# ----------------------------------------------------------------------------
# Networks (squashed-Gaussian actor 31->6, twin-Q critic) -- SAC standard.
# ----------------------------------------------------------------------------

def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Per-arm SAC actor: 31D obs -> 6D residual delta, tanh-squashed to +-scale."""

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=(256, 256),
                 act_scale=RESIDUAL_SCALE):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden), nn.ReLU, nn.ReLU)
        self.mu_layer = nn.Linear(hidden[-1], act_dim)
        self.log_std_layer = nn.Linear(hidden[-1], act_dim)
        self.act_scale = act_scale

    def forward(self, obs, deterministic=False, with_logprob=True):
        net_out = self.net(obs)
        mu = self.mu_layer(net_out)
        log_std = torch.clamp(self.log_std_layer(net_out), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        dist = Normal(mu, std)
        pi = mu if deterministic else dist.rsample()
        if with_logprob:
            logp = dist.log_prob(pi).sum(axis=-1)
            logp -= (2 * (np.log(2) - pi - F.softplus(-2 * pi))).sum(axis=-1)
        else:
            logp = None
        action = torch.tanh(pi) * self.act_scale
        return action, logp


class TwinQ(nn.Module):
    """Per-arm twin-Q critic Q(obs_arm[31], delta[6])."""

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=(256, 256)):
        super().__init__()
        self.q1 = mlp([obs_dim + act_dim] + list(hidden) + [1], nn.ReLU)
        self.q2 = mlp([obs_dim + act_dim] + list(hidden) + [1], nn.ReLU)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return torch.squeeze(self.q1(x), -1), torch.squeeze(self.q2(x), -1)


class ReplayBuffer:
    """FIFO replay over per-arm transitions (obs 31, delta 6, r, obs2 31, done)."""

    def __init__(self, obs_dim, act_dim, size):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.obs2 = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, obs, act, rew, obs2, done):
        self.obs[self.ptr] = obs
        self.obs2[self.ptr] = obs2
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)
        out = dict(obs=self.obs[idx], obs2=self.obs2[idx], act=self.act[idx],
                   rew=self.rew[idx], done=self.done[idx])
        return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in out.items()}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def train(epochs, steps_per_epoch, start_steps, out, w_noise_frac=0.0,
          seed=0, hidden=(256, 256), gamma=0.99, polyak=0.995,
          pi_lr=3e-4, q_lr=3e-4, alpha_lr=3e-4, batch_size=256,
          update_after=1000, update_every=1, replay_size=int(1e6),
          target_entropy=-float(ACT_DIM), reward_scale=0.05,
          max_ep_len=MAX_EP_LEN):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SAC-Tumbling] device={device} epochs={epochs} steps/epoch={steps_per_epoch} "
          f"start_steps={start_steps} w_noise_frac={w_noise_frac} reward_scale={reward_scale}")

    os.makedirs(out, exist_ok=True)

    # Env (DR via wrapper's w_noise_frac when >0; clean SAC keeps 0.0).
    env = build_env()
    if w_noise_frac > 0:
        env.w_noise_frac = float(w_noise_frac)
        print(f"[SAC-Tumbling] DOMAIN RAND: env.w_noise_frac set to {env.w_noise_frac}")
    env.u.seed(seed)

    prior = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')

    actor = SquashedGaussianActor(OBS_DIM, ACT_DIM, hidden, RESIDUAL_SCALE).to(device)
    critic = TwinQ(OBS_DIM, ACT_DIM, hidden).to(device)
    critic_targ = deepcopy(critic)
    for p in critic_targ.parameters():
        p.requires_grad = False

    pi_opt = Adam(actor.parameters(), lr=pi_lr)
    q_opt = Adam(critic.parameters(), lr=q_lr)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    alpha_opt = Adam([log_alpha], lr=alpha_lr)

    buf = ReplayBuffer(OBS_DIM, ACT_DIM, replay_size)

    def compute_loss_q(data):
        o, a, r, o2, d = data['obs'], data['act'], data['rew'], data['obs2'], data['done']
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = actor(o2)
            q1t, q2t = critic_targ(o2, a2)
            qt = torch.clamp(torch.min(q1t, q2t), -100.0, 100.0)
            backup = torch.clamp(r + gamma * (1 - d) * (qt - alpha * logp2), -100.0, 100.0)
        q1, q2 = critic(o, a)
        return ((q1 - backup) ** 2).mean() + ((q2 - backup) ** 2).mean()

    def compute_loss_pi(data):
        o = data['obs']
        alpha = log_alpha.exp().detach()
        a, logp = actor(o)
        q1, q2 = critic(o, a)
        q = torch.min(q1, q2)
        loss_pi = (alpha * logp - q).mean()
        return loss_pi, logp

    def update(data):
        # Q update
        q_opt.zero_grad()
        loss_q = compute_loss_q(data)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        q_opt.step()
        # Pi update
        for p in critic.parameters():
            p.requires_grad = False
        pi_opt.zero_grad()
        loss_pi, logp = compute_loss_pi(data)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        pi_opt.step()
        for p in critic.parameters():
            p.requires_grad = True
        # Alpha update
        alpha_opt.zero_grad()
        alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(-5.0, 5.0)
        # Polyak target update
        with torch.no_grad():
            for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                pt.data.mul_(polyak)
                pt.data.add_((1 - polyak) * p.data)
        return loss_q.item(), loss_pi.item()

    def reset_env():
        od = env.reset()
        return od['observation'] if isinstance(od, dict) else od

    # -------------------- main loop --------------------
    obs = reset_env()
    ep_ret, ep_len = 0.0, 0
    ep_returns = []  # raw (unscaled) env returns per finished episode
    total_steps = epochs * steps_per_epoch
    t0 = time.time()

    for t in range(total_steps):
        ol = split_obs(obs)
        goals = extract_goals(obs)
        prior_a = normalized_prior_action(prior, env.u.sim, goals)
        gate_open = max_tip_distance(obs) <= TWO_STAGE

        # Per-arm deltas. Outside the gate, delta=0 (no residual, no transition).
        deltas = [np.zeros(ACT_DIM, dtype=np.float32) for _ in range(4)]
        if gate_open:
            for i in ACTIVE_ARMS:
                oi = torch.as_tensor(ol[i], dtype=torch.float32, device=device)
                if t < start_steps:
                    # uniform random residual in [-scale, scale] (exploration warmup)
                    a_i = np.random.uniform(-RESIDUAL_SCALE, RESIDUAL_SCALE, ACT_DIM).astype(np.float32)
                else:
                    with torch.no_grad():
                        a_t, _ = actor(oi, deterministic=False)
                    a_i = a_t.cpu().numpy().astype(np.float32)
                deltas[i] = a_i
        delta = np.concatenate(deltas)  # 24D

        action = prior_a + RL_SCALE * delta
        action = np.clip(action, env.action_space.low, env.action_space.high)

        next_obs, reward, done, info = env.step(action)
        if isinstance(next_obs, dict):
            next_obs = next_obs['observation']
        ep_ret += reward
        ep_len += 1

        # Ignore the artificial done from time-limit for bootstrapping.
        timeout = (ep_len == max_ep_len)
        store_done = False if timeout else bool(done)

        # Store one transition per active arm (shared step reward), only when the
        # gate was open this step (i.e. a residual was actually applied).
        if gate_open:
            next_ol = split_obs(next_obs)
            for i in ACTIVE_ARMS:
                buf.store(ol[i], deltas[i], reward * reward_scale, next_ol[i], store_done)

        obs = next_obs

        if done or timeout:
            ep_returns.append(ep_ret)
            obs = reset_env()
            ep_ret, ep_len = 0.0, 0

        # SAC updates
        if t >= update_after and buf.size >= batch_size and t % update_every == 0:
            for _ in range(update_every):
                update(buf.sample_batch(batch_size, device))

        # Epoch boundary logging
        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch
            recent = ep_returns[-10:] if ep_returns else [ep_ret]
            mean_ret = float(np.mean(recent))
            finite = np.all(np.isfinite(recent))
            print(f"[SAC-Tumbling] epoch {epoch}/{epochs} | buf={buf.size} | "
                  f"ep_done={len(ep_returns)} | recent_ret_mean={mean_ret:.3f} | "
                  f"finite={finite} | alpha={log_alpha.exp().item():.4f} | "
                  f"{time.time()-t0:.0f}s")

    # -------------------- save --------------------
    ckpt_path = os.path.join(out, 'sac_tumbling_final.pt')
    torch.save({
        'actor_state_dict': actor.state_dict(),
        'residual_act_scale': RL_SCALE,
        'two_stage': TWO_STAGE,
        'obs_dim': OBS_DIM,
        'act_dim': ACT_DIM,
        'residual_scale': RESIDUAL_SCALE,
        'hidden': list(hidden),
        'epoch': epochs,
    }, ckpt_path)
    print(f"[SAC-Tumbling] saved checkpoint -> {ckpt_path}")
    all_finite = bool(np.all(np.isfinite(ep_returns))) if ep_returns else True
    print(f"[SAC-Tumbling] DONE. episodes={len(ep_returns)} all_finite={all_finite} "
          f"last_returns={[round(float(x),3) for x in ep_returns[-5:]]}")
    return ckpt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--steps-per-epoch', type=int, default=4000)
    ap.add_argument('--start-steps', type=int, default=5000)
    ap.add_argument('--w-noise-frac', type=float, default=0.0,
                    help='>0 enables domain randomization via TumblingCaptureWrapper.w_noise_frac')
    ap.add_argument('--out', type=str, default=os.path.join(HERE, 'runs', 'sac_tumbling'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reward-scale', type=float, default=0.05)
    args = ap.parse_args()
    train(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
          start_steps=args.start_steps, out=args.out, w_noise_frac=args.w_noise_frac,
          seed=args.seed, reward_scale=args.reward_scale)


if __name__ == '__main__':
    main()
