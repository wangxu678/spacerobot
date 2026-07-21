#!/usr/bin/env python3
"""
train_hold_lightbase.py — RL for SUSTAINED co-rotating capture on a LIGHT base.

What makes this different from the 3 failed RL attempts:
  1. train_hold=True  -> episode does NOT end on first touch; reward rewards
     SUSTAINED capture (hold_k consecutive clean steps). Previous runs ended the
     episode at first touch (done=clean), so the policy could only learn to GRAZE.
  2. LIGHT base (--base-mass) -> the base actually reacts to arm motion, so the
     base-disturbance reward term finally has something to learn, AND the analytic
     controller starts to fail (its arena).
  3. LOW omega band straddling the analytic hold-boundary -> there is a learning
     gradient (some success at the low end, room to improve at the high end).
  4. zero-init residual on the GJM prior -> training STARTS at the analytic
     baseline and improves from there (no BC needed to see signal).

Compare at eval vs the fb feedback servo (eval_g1g2.py) on the SAME light base.
"""
import os, sys, argparse
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym
import SpaceRobotEnv  # noqa
from ppo_quad import marl_ppo_quad
from tumbling_capture_wrapper import TumblingCaptureWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--omega-lo', type=float, default=0.017)   # ~1 deg/s
    ap.add_argument('--omega-hi', type=float, default=0.045)   # ~2.6 deg/s
    ap.add_argument('--base-mass', type=float, default=40.0)   # light base (nominal 400)
    ap.add_argument('--hold-k', type=int, default=5)
    ap.add_argument('--w-noise-frac', type=float, default=0.0,
                    help="domain-randomize per-step omega-estimate noise; per-episode frac~U(0,this)")
    ap.add_argument('--w-base', type=float, default=0.3)       # base-disturbance weight (active on light base)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--num-rollout-envs', type=int, default=4)
    ap.add_argument('--steps-per-env', type=int, default=1500)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--max-rl-scale', type=float, default=0.40)
    ap.add_argument('--prior-weight', type=float, default=0.60)
    ap.add_argument('--two-stage-threshold', type=float, default=0.20)
    ap.add_argument('--prior-lead', type=float, default=0.0,
                    help="analytic feedforward lead time on prior aim point (0=pure feedback; "
                         "use >0 e.g. 2.0 so prior can reach a fast-rotating offset grasp point)")
    ap.add_argument('--pi-lr', type=float, default=2e-4)
    ap.add_argument('--reward-scale', type=float, default=0.05)
    ap.add_argument('--prior-gain', type=float, default=2.0)
    ap.add_argument('--gjm-mode', default='momentum')
    ap.add_argument('--init-actors', default=None)
    ap.add_argument('--log-dir', default='runs/ppo_hold_lightbase')
    ap.add_argument('--save-freq', type=int, default=25)
    ap.add_argument('--test-freq', type=int, default=10)
    ap.add_argument('--num-test-episodes', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    def env_fn():
        try:
            g = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
        except TypeError:
            g = gym.make('SpaceRobotQuadArm-v0')
        e = TumblingCaptureWrapper(
            g, omega_range=(args.omega_lo, args.omega_hi), w_manip=0.0, w_base=args.w_base,
            hold_k=args.hold_k, train_hold=True, w_noise_frac=args.w_noise_frac)
        m = e.u.sim.model; bid = m.body_name2id('chasersat')
        nom = float(m.body_mass[bid]); nomI = m.body_inertia[bid].copy()
        m.body_mass[bid] = args.base_mass
        m.body_inertia[bid] = nomI * (args.base_mass / nom)
        e.u.sim.forward()
        return e

    print(f"[train-hold] light base={args.base_mass}kg, omega={args.omega_lo}-{args.omega_hi} rad/s "
          f"(~{args.omega_lo*57.3:.1f}-{args.omega_hi*57.3:.1f} deg/s), hold_k={args.hold_k}, w_base={args.w_base}")
    marl_ppo_quad(
        env_fn=env_fn,
        seed=args.seed,
        epochs=args.epochs,
        max_ep_len=args.max_ep_len,
        num_rollout_envs=args.num_rollout_envs,
        steps_per_env=args.steps_per_env,
        prior_gain=args.prior_gain,
        prior_weight=args.prior_weight,
        prior_weight_final=args.prior_weight,
        max_rl_scale=args.max_rl_scale,
        two_stage_threshold=args.two_stage_threshold,
        prior_lead=args.prior_lead,
        pi_lr=args.pi_lr,
        reward_scale=args.reward_scale,
        active_residual_arms=(0, 1),
        gjm_mode=args.gjm_mode,
        log_dir=args.log_dir,
        save_freq=args.save_freq,
        test_freq=args.test_freq,
        num_test_episodes=args.num_test_episodes,
        init_actors_ckpt=(os.path.join('/workspace/backup/spacerobot', args.init_actors) if args.init_actors else None),
    )


if __name__ == '__main__':
    main()
