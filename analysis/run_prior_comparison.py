#!/usr/bin/env python3
"""
Experiment 1: GJM vs Fixed-IK prior comparison
Experiment 2: CAG on/off ablation

Runs prior-only evaluation with:
  - GJM prior (base-aware Jacobian)
  - Fixed-IK prior (plain Jacobian, ignores base coupling)
  - CAG enabled vs disabled

Each condition: 5 seeds × 500 steps × gain sweep
Output: CSV + compact summary table
"""
import csv, os, sys, time
import numpy as np

_PROJECT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
sys.path.insert(0, _PROJECT)
sys.path.insert(0, os.path.join(_PROJECT, 'RL_algorithms', 'Torch', 'MARL_SAC'))
sys.path.insert(0, os.path.join(_PROJECT, 'utils'))

import gym
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior

# ── Fixed-IK prior: uses plain Jacobian without GJM base projection ──
class FixedIKPrior(QuadArmGJMPrior):
    """Standard IK prior that ignores free-floating base coupling."""

    def compute_gjm(self, sim, tip_body, base_body="chasersat"):
        """Override: return plain Jacobian J_t instead of GJM."""
        J_t = self._get_jacobian(sim, tip_body)
        return J_t  # NO base projection — this is fixed-base IK


def evaluate_prior(prior, env, max_steps=500, gain=2.0, use_cag=True):
    """Run one prior-only episode, return terminal metrics."""
    prior.gain = gain
    if hasattr(prior, '_use_cag'):
        prior._use_cag = use_cag

    obs_dict = env.reset()
    obs = obs_dict['observation']

    for step in range(max_steps):
        goals = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
        action = prior.compute_prior_action(env.unwrapped.sim, goals)
        action = np.clip(action, env.action_space.low, env.action_space.high)

        result = env.step(action)
        if len(result) == 5:
            obs_next, _, term, trunc, info = result
            done = term or trunc
        else:
            obs_next, _, done, info = result

        obs = obs_next['observation'] if isinstance(obs_next, dict) else obs_next

        if done:
            break

    # Extract terminal metrics
    d0 = float(info.get('tip_distance_0', 999))
    d1 = float(info.get('tip_distance_1', 999))
    e0 = float(info.get('tip_orientation_error_0', 999))
    e1 = float(info.get('tip_orientation_error_1', 999))
    base_drift = float(info.get('base_drift', 999))
    is_success = float(info.get('is_success', False))

    return {
        'd0': d0, 'd1': d1, 'd_mean': (d0+d1)/2,
        'e0': e0, 'e1': e1,
        'base_drift': base_drift,
        'success': is_success,
        'steps': step + 1,
    }


def run_sweep(prior_cls, name, gains, seeds, use_cag=True, out_csv=None):
    """Run gain sweep for a given prior class."""
    results = []
    env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')

    for gain in gains:
        for seed in seeds:
            env.seed(seed)
            prior = prior_cls(gain=gain, damping=1e-3, use_cag=use_cag)
            metrics = evaluate_prior(prior, env, max_steps=500, gain=gain, use_cag=use_cag)
            metrics['prior_type'] = name
            metrics['gain'] = gain
            metrics['seed'] = seed
            metrics['use_cag'] = use_cag
            results.append(metrics)

            status = '✓' if metrics['success'] else '✗'
            print(f"  {name} gain={gain:.1f} seed={seed} "
                  f"d={metrics['d_mean']:.3f} e1={metrics['e1']:.3f} "
                  f"drift={metrics['base_drift']:.3f} succ={status}")

    env.close()

    if out_csv:
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader()
            w.writerows(results)
        print(f"Saved {out_csv}")

    return results


def print_table(results):
    """Print compact comparison table."""
    print("\n" + "=" * 95)
    print("PRIOR COMPARISON TABLE")
    print("=" * 95)
    print(f"{'Prior':<18} {'CAG':<6} {'Gain':<6} {'d_mean':<10} {'e1':<10} "
          f"{'base_drift':<12} {'success':<10} {'steps':<8}")
    print("-" * 95)

    for r in sorted(results, key=lambda x: (x['prior_type'], x['gain'], x['seed'])):
        print(f"{r['prior_type']:<18} {str(r['use_cag']):<6} {r['gain']:<6.1f} "
              f"{r['d_mean']:<10.4f} {r['e1']:<10.4f} {r['base_drift']:<12.4f} "
              f"{r['success']:<10.0f} {r['steps']:<8d}")


if __name__ == '__main__':
    OUTDIR = '/workspace/backup/spacerobot/analysis/figures'
    os.makedirs(OUTDIR, exist_ok=True)

    gains = [0.5, 1.0, 1.5, 2.0]
    seeds = [42, 123, 2026]

    print("=" * 60)
    print("Experiment 1: GJM vs Fixed-IK prior comparison")
    print("=" * 60)

    # GJM prior (with CAG)
    gjm_results = run_sweep(
        QuadArmGJMPrior, 'GJM+CAG',
        gains, seeds, use_cag=True,
        out_csv=f'{OUTDIR}/exp1_gjm_cag_prior.csv')

    # Fixed-IK prior (no CAG — CAG is a GJM concept)
    fik_results = run_sweep(
        FixedIKPrior, 'Fixed-IK',
        gains, seeds, use_cag=False,
        out_csv=f'{OUTDIR}/exp1_fixed_ik_prior.csv')

    print("\n" + "=" * 60)
    print("Experiment 2: CAG on/off ablation (GJM prior only)")
    print("=" * 60)

    # GJM without CAG
    gjm_nocag_results = run_sweep(
        QuadArmGJMPrior, 'GJM-CAG',
        gains, seeds, use_cag=False,
        out_csv=f'{OUTDIR}/exp2_gjm_nocag_prior.csv')

    # Combine and print
    all_results = gjm_results + fik_results + gjm_nocag_results
    print_table(all_results)

    print("\nDone. CSV files saved to", OUTDIR)
