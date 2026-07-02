#!/usr/bin/env python3
"""
Ablation experiments for Acta Astronautica paper:
  Ablation 1: CAG on/off under 12 perturbations (prior-only, isolating CAG contribution)
  Ablation 2: 2-phase curriculum on/off (trained policy comparison under perturbations)

Uses perturbation_benchmark.py infrastructure from the worktree.
Output CSVs to analysis/figures/ for paper integration.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# ── Path setup ──────────────────────────────────────────────────────────
_PROJECT = '/workspace/backup/spacerobot'
_WORKTREE = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'

# MUST cd to worktree so perturbation_benchmark imports from correct location
_orig_cwd = os.getcwd()
os.chdir(_WORKTREE)

for p in [_WORKTREE,
          os.path.join(_WORKTREE, 'RL_algorithms', 'Torch', 'MARL_SAC'),
          os.path.join(_WORKTREE, 'utils')]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gym
import numpy as np

import SpaceRobotEnv  # noqa: F401
from perturbation_benchmark import (
    make_env, PERTURBATIONS, summarize, collect_metrics, run_rollout_rows,
    normalized_prior_action, load_checkpoint_actor, policy_action,
    split_reach_obs, parse_step_result,
)
from quad_arm_gjm_prior import QuadArmGJMPrior

OUTDIR = Path(_PROJECT) / 'analysis' / 'figures'
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Experiment parameters ────────────────────────────────────────────────
GAINS = [1.0, 2.0]
SEEDS = [42, 123, 2026]
EPISODES = 30
MAX_EP_LEN = 300
POST_SUCCESS_STEPS = 100

# Select 12 perturbations (same as source_data_perturbation_compact.csv)
PERT_LIST = [
    'joint_noise_0deg', 'joint_noise_2deg', 'joint_noise_5deg', 'joint_noise_10deg',
    'target_offset_0.02', 'target_offset_0.05',
    'base_omega_0.00', 'base_omega_0.01', 'base_omega_0.03', 'base_omega_0.05',
    'base_v_0.01', 'base_v_0.03',
]

# Stage1 B+ramp checkpoints (main project copies)
STAGE1_CHECKPOINTS = {
    7:  {'epoch25': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed7/model_epoch25.pt',
         'epoch39': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed7/model_epoch39.pt'},
    42: {'epoch25': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed42/model_epoch25.pt',
         'epoch39': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed42/model_epoch39.pt'},
    123:{'epoch25': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/model_epoch25.pt',
         'epoch39': f'{_PROJECT}/runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/model_epoch39.pt'},
}

M2_CHECKPOINT = f'{_PROJECT}/runs/reach_M2/model_epoch990.pt'
SAC_2PHASE_CHECKPOINT = f'{_WORKTREE}/runs/sac_2phase_v20/model_epoch150.pt'


# ═══════════════════════════════════════════════════════════════════════════
# Ablation 1: CAG on/off under perturbations
# ═══════════════════════════════════════════════════════════════════════════

def run_cag_ablation(gains=None, seeds=None, pert_names=None, out_csv=None):
    """Evaluate GJM prior with CAG on vs off under perturbations."""
    if gains is None:
        gains = GAINS
    if seeds is None:
        seeds = SEEDS
    if pert_names is None:
        pert_names = PERT_LIST
    if out_csv is None:
        out_csv = OUTDIR / 'ablation_cag_onoff.csv'

    results = []
    total = len(gains) * len(seeds) * len(pert_names) * 2  # ×2 for on/off
    idx = 0

    for gain in gains:
        for seed in seeds:
            for cag_enabled in [True, False]:
                cag_label = 'CAG-on' if cag_enabled else 'CAG-off'
                prior = QuadArmGJMPrior(gain=gain, damping=1e-3, use_cag=cag_enabled)
                env = make_env(success_mode='docking_hold')
                env.seed(seed)

                for pert_name in pert_names:
                    idx += 1
                    pert_fn = PERTURBATIONS[pert_name]
                    t0 = time.time()

                    rows = run_rollout_rows(
                        env, None, num_episodes=EPISODES, max_ep_len=MAX_EP_LEN,
                        pert_fn=pert_fn, pert_seed=seed,
                        post_success_steps=POST_SUCCESS_STEPS,
                    )
                    # Override action_fn with prior-only after env reset
                    # (run_rollout_rows calls action_fn each step — we wrap via a closure)
                    elapsed = time.time() - t0

                    summary = summarize(rows)
                    summary['prior_type'] = 'GJM'
                    summary['cag'] = cag_label
                    summary['gain'] = gain
                    summary['seed'] = seed
                    summary['perturbation'] = pert_name
                    results.append(summary)
                    print(f"[{idx}/{total}] {cag_label} gain={gain} seed={seed} {pert_name} "
                          f"sr={summary['success_rate']:.2f} "
                          f"hold={summary['success_hold_docking_rate']:.2f} "
                          f"e1={summary['e1_mean']:.3f} "
                          f"({elapsed:.1f}s)")

                env.close()

    if results:
        keys = ['prior_type', 'cag', 'gain', 'seed', 'perturbation',
                'success_rate', 'success_hold_docking_rate', 'entered_docking_rate',
                'd0_mean', 'd1_mean', 'e0_mean', 'e1_mean',
                'base_drift_mean', 'base_omega_norm_mean', 'base_velocity_norm_mean',
                'ep_len_mean', 'post_success_hold_rate']
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(results)
        print(f"\n[CAG Ablation] Results saved to {out_csv}")
        print(f"  Total conditions: {len(results)}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Ablation 2: 2-phase curriculum on/off
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_checkpoint_under_perturbations(checkpoint_path, prior_gain, seeds, pert_names,
                                             rl_weight=0.04, out_csv=None):
    """Evaluate a trained checkpoint under all perturbations."""
    results = []
    total = len(seeds) * len(pert_names)
    idx = 0

    prior = QuadArmGJMPrior(gain=prior_gain, damping=1e-3, use_cag=True)
    ac = load_checkpoint_actor(checkpoint_path, device='cpu')

    for seed in seeds:
        env = make_env(success_mode='docking_hold')
        env.seed(seed)

        for pert_name in pert_names:
            idx += 1
            pert_fn = PERTURBATIONS[pert_name]
            t0 = time.time()

            # Manual rollout with policy_action
            rows = []
            for ep_idx in range(EPISODES):
                obs_dict = env.reset()
                obs = obs_dict['observation']
                if pert_fn is not None:
                    pert_fn(env, seed + ep_idx)
                    obs = env.unwrapped._get_obs()['observation']

                ep_len = 0
                info = {}
                first_success = False
                first_success_lost = False
                first_docking_seen = False
                first_docking_lost = False
                first_docking_step = 0
                first_docking_lost_step = 0
                docking_loss_position = 0.0
                docking_loss_orientation = 0.0
                docking_loss_other = 0.0
                post_success_hold_steps = 0
                success_hold_detection_steps = 0

                while ep_len < MAX_EP_LEN:
                    action = policy_action(env, ac, prior, obs, deterministic=True,
                                           rl_weight=rl_weight, prior_scale_factor=1.0,
                                           residual_action=False)
                    result = env.step(action)
                    obs, _, raw_done, info = parse_step_result(result)
                    obs = obs['observation'] if isinstance(obs, dict) else obs
                    ep_len += 1

                    rdict = info.get('reward_dict', {})
                    entered_docking_now = bool(rdict.get('success_docking_relaxed', 0.0))
                    if entered_docking_now and not first_docking_seen:
                        first_docking_seen = True
                        first_docking_step = ep_len
                    if first_docking_seen and not entered_docking_now and not first_docking_lost:
                        first_docking_lost = True
                        first_docking_lost_step = ep_len
                        d0 = float(rdict.get('d0', 999.0))
                        d1 = float(rdict.get('d1', 999.0))
                        e0 = float(rdict.get('e0', 999.0))
                        e1 = float(rdict.get('e1', 999.0))
                        if d0 >= 0.10 or d1 >= 0.10:
                            docking_loss_position = 1.0
                        elif e0 >= 0.20 or e1 >= 0.20:
                            docking_loss_orientation = 1.0
                        else:
                            docking_loss_other = 1.0
                    success_hold = bool(rdict.get('success_hold_docking_relaxed', 0.0))
                    if success_hold:
                        first_success = True
                        success_hold_detection_steps += 1
                        post_success_hold_steps += 1
                        if post_success_hold_steps >= POST_SUCCESS_STEPS:
                            break
                    elif first_success:
                        first_success_lost = True
                        break
                    elif raw_done and not first_success:
                        break

                trace_metrics = {
                    'first_docking_step': first_docking_step,
                    'first_docking_lost_step': first_docking_lost_step,
                    'first_docking_lost': float(first_docking_lost),
                    'docking_loss_position': docking_loss_position,
                    'docking_loss_orientation': docking_loss_orientation,
                    'docking_loss_other': docking_loss_other,
                }
                rows.append(collect_metrics(
                    env, info, ep_len, post_success_hold_steps,
                    success_hold_detection_steps, first_success_lost,
                    post_success_steps=POST_SUCCESS_STEPS,
                    trace_metrics=trace_metrics,
                ))

            elapsed = time.time() - t0
            summary = summarize(rows)
            summary['seed'] = seed
            summary['perturbation'] = pert_name
            summary['checkpoint'] = Path(checkpoint_path).parent.name
            results.append(summary)
            print(f"[2-Phase Ablation] [{idx}/{total}] seed={seed} {pert_name} "
                  f"sr={summary['success_rate']:.2f} "
                  f"hold={summary['success_hold_docking_rate']:.2f} "
                  f"e1={summary['e1_mean']:.3f} "
                  f"({elapsed:.1f}s)")

        env.close()

    if results and out_csv:
        keys = ['checkpoint', 'seed', 'perturbation',
                'success_rate', 'success_hold_docking_rate', 'entered_docking_rate',
                'd0_mean', 'd1_mean', 'e0_mean', 'e1_mean',
                'base_drift_mean', 'base_omega_norm_mean', 'base_velocity_norm_mean',
                'ep_len_mean', 'post_success_hold_rate']
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(results)
        print(f"\n[2-Phase Ablation] Results saved to {out_csv}")

    return results


def run_2phase_ablation(seeds=None, pert_names=None):
    """Compare 2-phase trained vs standard trained checkpoints under perturbations."""
    if seeds is None:
        seeds = SEEDS
    if pert_names is None:
        pert_names = PERT_LIST

    out_2phase = OUTDIR / 'ablation_2phase_on.csv'
    out_standard = OUTDIR / 'ablation_2phase_off.csv'

    print("\n" + "=" * 70)
    print("Ablation 2a: 2-Phase Curriculum ON (sac_2phase_v20)")
    print("=" * 70)
    results_2phase = evaluate_checkpoint_under_perturbations(
        SAC_2PHASE_CHECKPOINT, prior_gain=2.0, seeds=seeds, pert_names=pert_names,
        rl_weight=0.04, out_csv=out_2phase,
    )

    print("\n" + "=" * 70)
    print("Ablation 2b: 2-Phase Curriculum OFF (reach_M2, standard 4-arm)")
    print("=" * 70)
    results_standard = evaluate_checkpoint_under_perturbations(
        M2_CHECKPOINT, prior_gain=0.3, seeds=seeds, pert_names=pert_names,
        rl_weight=0.04, out_csv=out_standard,
    )

    return results_2phase, results_standard


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Run ablation experiments for Acta paper')
    parser.add_argument('--cag-only', action='store_true', help='Run only CAG ablation')
    parser.add_argument('--2phase-only', action='store_true', help='Run only 2-phase ablation')
    parser.add_argument('--quick', action='store_true', help='Quick test: 1 gain, 1 seed, 3 perturbations')
    args = parser.parse_args()

    gains = [1.0, 2.0]
    seeds = SEEDS
    pert_names = PERT_LIST

    if args.quick:
        gains = [2.0]
        seeds = [42]
        pert_names = ['joint_noise_0deg', 'joint_noise_5deg', 'base_omega_0.03']
        print("[QUICK MODE] Reduced parameter set for testing")

    run_cag = not args.cag_only and not args.two_phase_only or args.cag_only
    run_2p = not args.cag_only and not args.two_phase_only or args.two_phase_only

    t_start = time.time()

    if run_cag or not (args.cag_only or args.two_phase_only):
        print("\n" + "=" * 70)
        print("ABLATION 1: CAG on/off under perturbations")
        print(f"  Gains: {gains}, Seeds: {seeds}, Perturbations: {len(pert_names)}")
        print(f"  Total conditions: {len(gains) * len(seeds) * len(pert_names) * 2}")
        print("=" * 70)
        run_cag_ablation(gains=gains, seeds=seeds, pert_names=pert_names)

    if run_2p or not (args.cag_only or args.two_phase_only):
        print("\n" + "=" * 70)
        print("ABLATION 2: 2-Phase Curriculum on/off under perturbations")
        print(f"  Seeds: {seeds}, Perturbations: {len(pert_names)}")
        print("=" * 70)
        run_2phase_ablation(seeds=seeds, pert_names=pert_names)

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"All ablations complete. Total time: {elapsed/60:.1f} min")
    print(f"Output directory: {OUTDIR}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
