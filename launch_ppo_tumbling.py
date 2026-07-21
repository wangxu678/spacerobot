#!/usr/bin/env python3
"""
Run the PROJECT's tuned residual PPO (ppo_quad.marl_ppo_quad) on the dual-arm
tumbling-capture task, via the TumblingCaptureWrapper as env_fn. ppo_quad is
already Path-2-designed (109-D obs with v_point, residual on side arms 0/1), so
the wrapper feeds it exactly the right observation + capture reward. We raise
max_rl_scale because the >8 deg/s band is the prior-at-0% regime (ppo_quad's
default 0.15 cap was tuned for mild ~40% prior degradation).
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
    ap.add_argument('--omega-lo', type=float, default=0.10)
    ap.add_argument('--omega-hi', type=float, default=0.16)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--num-rollout-envs', type=int, default=4)
    ap.add_argument('--steps-per-env', type=int, default=1500)
    ap.add_argument('--max-ep-len', type=int, default=150)
    ap.add_argument('--max-rl-scale', type=float, default=0.40)
    ap.add_argument('--prior-weight', type=float, default=0.60)   # rl_scale = min(1-0.6, 0.4) = 0.4 (match BC)
    ap.add_argument('--two-stage-threshold', type=float, default=0.20)
    ap.add_argument('--pi-lr', type=float, default=2e-4)
    ap.add_argument('--reward-scale', type=float, default=1.0)
    ap.add_argument('--init-actors', default=None)
    ap.add_argument('--prior-gain', type=float, default=2.0)        # 0 -> end-to-end (no prior)
    ap.add_argument('--w-base', type=float, default=0.1)            # base-disturbance reward weight (0 to ablate)
    ap.add_argument('--gjm-mode', default='momentum')              # momentum(true) | projection(legacy)
    ap.add_argument('--axis-random', action='store_true')          # multi-axis tumbling
    ap.add_argument('--four-arm', action='store_true')             # 4-arm capture (top arms join)
    ap.add_argument('--log-dir', default='runs/ppo_quad')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    def env_fn():
        return TumblingCaptureWrapper(
            gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
            omega_range=(args.omega_lo, args.omega_hi), w_manip=0.0, w_base=args.w_base,
            axis_random=args.axis_random, four_arm=args.four_arm)
    active_arms = (0, 1, 2, 3) if args.four_arm else (0, 1)

    print(f"[launch] ppo_quad on tumbling band omega={args.omega_lo}-{args.omega_hi}, "
          f"max_rl_scale={args.max_rl_scale}, prior_weight={args.prior_weight}")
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
        pi_lr=args.pi_lr,
        reward_scale=args.reward_scale,
        active_residual_arms=active_arms,
        gjm_mode=args.gjm_mode,
        log_dir=args.log_dir,
        init_actors_ckpt=(os.path.join('/workspace/backup/spacerobot', args.init_actors) if args.init_actors else None),
    )


if __name__ == '__main__':
    main()
