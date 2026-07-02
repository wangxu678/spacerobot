#!/usr/bin/env python3
"""
Perturbation evaluation for PPO residual checkpoints (the decisive prior-vs-RL comparison).

For each of the 12 perturbations, run N paired episodes on identical goal+perturbation:
  (a) prior-only (delta=0)   (b) prior + PPO residual
and report hold-based success rate (success_hold_docking_relaxed), so we can see whether
the H2-fixed PPO residual ADDS robustness over the GJM prior, perturbation by perturbation.

Mirrors source_data_perturbation_compact.csv layout so results drop straight into the paper.
READ-ONLY w.r.t. training code; uses existing checkpoints + perturbation_benchmark infra.
"""
from __future__ import annotations
import argparse, os, sys, csv
from pathlib import Path
import numpy as np

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [_WT, os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), os.path.join(_WT, 'utils')]:
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import gym
import SpaceRobotEnv  # noqa: F401
from quad_arm_gjm_prior import QuadArmGJMPrior
import ppo_quad as P

# ── Perturbations (inlined from perturbation_benchmark.py to avoid its broken
#    `controllers` import; definitions verbatim, operate on the unwrapped env) ──
def _joint_noise(env, seed, degrees):
    rng = np.random.default_rng(seed); qpos = env.sim.data.qpos.copy()
    qpos[7:19] += rng.normal(0.0, np.deg2rad(degrees), size=12)
    env.sim.data.qpos[:] = qpos; env.sim.forward()

def _target_offset(env, seed, offset):
    rng = np.random.default_rng(seed); delta = rng.normal(0.0, offset, size=3)
    env.goal = env.goal + delta; env.goal1 = env.goal1 + delta
    env.goal2 = env.goal2 + delta; env.goal3 = env.goal3 + delta; env.sim.forward()

def _base_omega(env, seed, omega_norm):
    rng = np.random.default_rng(seed); qvel = env.sim.data.qvel.copy()
    d = rng.normal(size=3); d /= np.linalg.norm(d) + 1e-12
    qvel[3:6] += omega_norm * d; env.sim.data.qvel[:] = qvel; env.sim.forward()

def _base_velocity(env, seed, velocity_norm):
    rng = np.random.default_rng(seed); qvel = env.sim.data.qvel.copy()
    d = rng.normal(size=3); d /= np.linalg.norm(d) + 1e-12
    qvel[0:3] += velocity_norm * d; env.sim.data.qvel[:] = qvel; env.sim.forward()

PERTURBATIONS = {
    'joint_noise_0deg': None,
    'joint_noise_2deg': lambda e, s: _joint_noise(e, s, 2.0),
    'joint_noise_5deg': lambda e, s: _joint_noise(e, s, 5.0),
    'joint_noise_10deg': lambda e, s: _joint_noise(e, s, 10.0),
    'target_offset_0.02': lambda e, s: _target_offset(e, s, 0.02),
    'target_offset_0.05': lambda e, s: _target_offset(e, s, 0.05),
    'base_omega_0.00': None,
    'base_omega_0.01': lambda e, s: _base_omega(e, s, 0.01),
    'base_omega_0.03': lambda e, s: _base_omega(e, s, 0.03),
    'base_omega_0.05': lambda e, s: _base_omega(e, s, 0.05),
    'base_v_0.01': lambda e, s: _base_velocity(e, s, 0.01),
    'base_v_0.03': lambda e, s: _base_velocity(e, s, 0.03),
}

DEFAULT_PERTS = [
    'joint_noise_0deg', 'joint_noise_2deg', 'joint_noise_5deg', 'joint_noise_10deg',
    'target_offset_0.02', 'target_offset_0.05',
    'base_omega_0.00', 'base_omega_0.01', 'base_omega_0.03', 'base_omega_0.05',
    'base_v_0.01', 'base_v_0.03',
]


def load_actors(ckpt_path, device='cpu'):
    ck = torch.load(ckpt_path, map_location=device)
    actors = []
    for i in range(4):
        a = P.ArmActor(28, 6).to(device); a.load_state_dict(ck['actors'][i]); a.eval()
        actors.append(a)
    return actors, ck.get('epoch', -1)


def run_episode(env, actors, prior, pert_fn, pert_seed, *, use_rl, rl_scale, threshold,
                prior_scale_factor, max_ep_len, device):
    env.reset()
    if pert_fn is not None:
        pert_fn(env, pert_seed)
    o = env._get_obs()['observation']
    done = False; steps = 0; entered = False; max_hold = 0; hold_ok = False
    last = {}
    while not (done or steps == max_ep_len):
        ol = P.split_obs(o); g = P.extract_goals(o)
        p_a = P.normalized_prior_action(prior, env.sim, g, prior_scale_factor)
        d_eval = P.max_tip_distance(o)
        if use_rl and (d_eval <= threshold):
            deltas = []
            for i in range(4):  # 4-ARM residual
                a_i, _, _ = actors[i].get_action(
                    torch.as_tensor(ol[i], dtype=torch.float32).to(device), deterministic=True)
                deltas.append(a_i.cpu().detach().numpy())
            delta_det = np.concatenate(deltas)
        else:
            delta_det = np.zeros(24)
        a = np.clip(p_a + rl_scale * delta_det, env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        steps += 1
        rd = info.get('reward_dict', {})
        if rd:
            last = rd
            entered = entered or bool(rd.get('entered_docking_relaxed', 0.0))
            max_hold = max(max_hold, int(rd.get('max_hold_docking_relaxed_steps', 0)))
            if bool(rd.get('success_hold_docking_relaxed', 0.0)):
                hold_ok = True
    return {
        'hold_ok': hold_ok, 'entered': entered, 'max_hold': max_hold, 'steps': steps,
        'e_mean': float((last.get('e0', 999) + last.get('e1', 999)) / 2),
        'd_mean': float((last.get('d0', 999) + last.get('d1', 999)) / 2),
        'base_drift': float(last.get('base_drift_metric', last.get('base_drift', np.nan))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--rl-scale', type=float, default=0.15)
    ap.add_argument('--threshold', type=float, default=0.15)
    ap.add_argument('--prior-scale-factor', type=float, default=1.0)
    ap.add_argument('--max-ep-len', type=int, default=200)
    ap.add_argument('--seed', type=int, default=2000)
    ap.add_argument('--perturbations', nargs='+', default=DEFAULT_PERTS)
    ap.add_argument('--out', default='/workspace/backup/spacerobot/analysis/ppo_perturbation_eval.csv')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    actors, epoch = load_actors(args.ckpt, device)
    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3)
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped

    rows = []
    print(f"\n=== PPO perturbation eval | {Path(args.ckpt).parent.name} (epoch {epoch}) | "
          f"{args.episodes} eps | rl_scale={args.rl_scale} ===")
    print(f"{'perturbation':>20} | {'prior holdSR':>12} | {'PPO holdSR':>11} | {'Δpp':>6} | "
          f"{'prior e':>8} | {'PPO e':>8}")
    for pname in args.perturbations:
        pert_fn = PERTURBATIONS[pname]
        res = {'prior-only': [], 'prior+RL': []}
        for ep in range(args.episodes):
            ps = args.seed + ep
            for tag, use_rl in (('prior-only', False), ('prior+RL', True)):
                np.random.seed(ps); env.seed(ps)
                res[tag].append(run_episode(env, actors, prior, pert_fn, ps, use_rl=use_rl,
                                            rl_scale=args.rl_scale, threshold=args.threshold,
                                            prior_scale_factor=args.prior_scale_factor,
                                            max_ep_len=args.max_ep_len, device=device))
        def agg(tag, k):
            return float(np.mean([r[k] for r in res[tag]]))
        sr_p = agg('prior-only', 'hold_ok'); sr_r = agg('prior+RL', 'hold_ok')
        e_p = agg('prior-only', 'e_mean'); e_r = agg('prior+RL', 'e_mean')
        delta_pp = (sr_r - sr_p) * 100
        print(f"{pname:>20} | {sr_p:>12.2f} | {sr_r:>11.2f} | {delta_pp:>+6.0f} | {e_p:>8.3f} | {e_r:>8.3f}")
        for tag in ('prior-only', 'prior+RL'):
            rows.append({
                'checkpoint': Path(args.ckpt).parent.name, 'epoch': epoch, 'perturbation': pname,
                'method': tag, 'hold_sr': agg(tag, 'hold_ok'), 'entered_rate': agg(tag, 'entered'),
                'mean_max_hold': agg(tag, 'max_hold'), 'e_mean': agg(tag, 'e_mean'),
                'd_mean': agg(tag, 'd_mean'), 'base_drift': agg(tag, 'base_drift'),
                'n': args.episodes,
            })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nSaved -> {args.out}")
    # headline
    perts = args.perturbations
    win = sum(1 for pn in perts
              if next(r for r in rows if r['perturbation'] == pn and r['method'] == 'prior+RL')['hold_sr']
                 > next(r for r in rows if r['perturbation'] == pn and r['method'] == 'prior-only')['hold_sr'] + 1e-9)
    print(f"PPO residual beats prior on {win}/{len(perts)} perturbations.")
    env.close()


if __name__ == '__main__':
    main()
