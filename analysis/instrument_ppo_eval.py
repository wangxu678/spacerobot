#!/usr/bin/env python3
"""
Instrumented PPO evaluation (READ-ONLY diagnostic).

Purpose: give the eval signal that TEST_EPISODES=1 + final-step snapshot destroyed.
For each checkpoint, run N randomized-goal episodes and report a REAL distribution:
  - hold-based SR (success_hold_docking_relaxed) -- the true task metric
  - instantaneous-final SR (success_docking_relaxed) -- what training logged (blind)
  - entered-docking rate, mean/median max_hold_steps
  - failure breakdown: position vs orientation vs base-drift vs hold-retention
  - delta (RL residual) magnitude over active steps

Paired design: each goal evaluated TWICE on identical init --
  (a) prior-only (delta forced 0)   (b) prior + RL residual
so we can isolate what the learned policy actually changes.

Does NOT modify ppo_quad.py or the env. Uses existing checkpoints.
"""
from __future__ import annotations
import argparse, os, sys, json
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
import ppo_quad as P  # split_obs, extract_goals, normalized_prior_action, max_tip_distance, ArmActor


def load_actors(ckpt_path, device='cpu'):
    ck = torch.load(ckpt_path, map_location=device)
    actors = []
    for i in range(4):
        a = P.ArmActor(28, 6).to(device)
        a.load_state_dict(ck['actors'][i])
        a.eval()
        actors.append(a)
    return actors, ck.get('epoch', -1)


def run_episode(env, actors, prior, *, use_rl_policy, rl_scale, threshold,
                prior_scale_factor, max_ep_len, device):
    """One episode. Returns per-episode diagnostic dict."""
    o = env.reset()['observation']
    done = False
    steps = 0
    entered = False
    max_hold = 0
    hold_success = False
    active_steps = 0
    delta_abs_sum = 0.0
    last = {}
    while not (done or steps == max_ep_len):
        ol = P.split_obs(o)
        g = P.extract_goals(o)
        p_a = P.normalized_prior_action(prior, env.unwrapped.sim, g, prior_scale_factor)
        d_eval = P.max_tip_distance(o)
        use_rl = use_rl_policy and (d_eval <= threshold)
        if use_rl:
            deltas = []
            for i in range(2):
                a_i, _, _ = actors[i].get_action(
                    torch.as_tensor(ol[i], dtype=torch.float32).to(device), deterministic=True)
                deltas.append(a_i.cpu().detach().numpy())
            delta_det = np.concatenate(deltas + [np.zeros(12)])
            active_steps += 1
            delta_abs_sum += float(np.mean(np.abs(np.concatenate(deltas))))
        else:
            delta_det = np.zeros(24)
        a = p_a + rl_scale * delta_det
        a = np.clip(a, env.action_space.low, env.action_space.high)
        o2, _, done, info = P.parse_step_result(env.step(a))
        o = o2['observation'] if isinstance(o2, dict) else o2
        steps += 1
        rd = info.get('reward_dict', {})
        if rd:
            last = rd
            entered = entered or bool(rd.get('entered_docking_relaxed', 0.0))
            max_hold = max(max_hold, int(rd.get('max_hold_docking_relaxed_steps', 0)))
            if bool(rd.get('success_hold_docking_relaxed', 0.0)):
                hold_success = True
    # classify failure at final state
    d0 = float(last.get('d0', 999)); d1 = float(last.get('d1', 999))
    e0 = float(last.get('e0', 999)); e1 = float(last.get('e1', 999))
    pos_ok = (d0 < 0.10) and (d1 < 0.10)
    ori_ok = (e0 < float(getattr(env.unwrapped, 'ORI_RELAXED_THRESHOLD', 0.20))) and \
             (e1 < float(getattr(env.unwrapped, 'ORI_RELAXED_THRESHOLD', 0.20)))
    return {
        'hold_success': hold_success,
        'inst_success_final': bool(last.get('success_docking_relaxed', 0.0)),
        'entered': entered,
        'max_hold_steps': max_hold,
        'steps': steps,
        'd0': d0, 'd1': d1, 'e0': e0, 'e1': e1,
        'base_drift': float(last.get('base_drift_metric', last.get('base_drift', np.nan))),
        'pos_ok_final': pos_ok, 'ori_ok_final': ori_ok,
        'mean_delta_abs': (delta_abs_sum / active_steps) if active_steps else 0.0,
        'active_steps': active_steps,
    }


def summarize(rows, tag):
    n = len(rows)
    def frac(k): return float(np.mean([r[k] for r in rows]))
    fails = [r for r in rows if not r['hold_success']]
    # failure attribution among non-hold episodes
    fb = {'never_entered': 0, 'pos_fail': 0, 'ori_fail': 0, 'hold_retention': 0}
    for r in fails:
        if not r['entered']:
            fb['never_entered'] += 1
        elif not r['pos_ok_final']:
            fb['pos_fail'] += 1
        elif not r['ori_ok_final']:
            fb['ori_fail'] += 1
        else:
            fb['hold_retention'] += 1  # entered & pos/ori ok at end but never held DOCKING_HOLD_WINDOW
    return {
        'tag': tag, 'n': n,
        'hold_SR': frac('hold_success'),
        'inst_final_SR': frac('inst_success_final'),
        'entered_rate': frac('entered'),
        'mean_max_hold_steps': float(np.mean([r['max_hold_steps'] for r in rows])),
        'median_max_hold_steps': float(np.median([r['max_hold_steps'] for r in rows])),
        'mean_delta_abs': float(np.mean([r['mean_delta_abs'] for r in rows])),
        'mean_d': float(np.mean([(r['d0'] + r['d1']) / 2 for r in rows])),
        'mean_e': float(np.mean([(r['e0'] + r['e1']) / 2 for r in rows])),
        'failure_breakdown': fb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--rl-scale', type=float, default=0.30,
                    help='RL residual weight at eval (= 1-prior_weight, capped by max_rl_scale)')
    ap.add_argument('--threshold', type=float, default=0.15)
    ap.add_argument('--prior-scale-factor', type=float, default=1.0)
    ap.add_argument('--max-ep-len', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--out', type=str, default='/workspace/backup/spacerobot/analysis/ppo_instrumented_eval.json')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    prior = QuadArmGJMPrior(gain=args.gain, damping=1e-3)
    try:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold')
    env = env.unwrapped  # raw 4-tuple step / dict reset (bypass gym 5-tuple wrappers)

    all_results = {}
    for ckpt in args.ckpts:
        actors, epoch = load_actors(ckpt, device)
        rows_rl, rows_prior = [], []
        for ep in range(args.episodes):
            # paired identical goal: seed global RNG (env goal uses np.random.uniform)
            np.random.seed(args.seed + ep); env.seed(args.seed + ep)
            rows_prior.append(run_episode(env, actors, prior, use_rl_policy=False,
                                          rl_scale=args.rl_scale, threshold=args.threshold,
                                          prior_scale_factor=args.prior_scale_factor,
                                          max_ep_len=args.max_ep_len, device=device))
            np.random.seed(args.seed + ep); env.seed(args.seed + ep)
            rows_rl.append(run_episode(env, actors, prior, use_rl_policy=True,
                                       rl_scale=args.rl_scale, threshold=args.threshold,
                                       prior_scale_factor=args.prior_scale_factor,
                                       max_ep_len=args.max_ep_len, device=device))
        s_prior = summarize(rows_prior, 'prior-only')
        s_rl = summarize(rows_rl, 'prior+RL')
        name = Path(ckpt).parent.name + '/' + Path(ckpt).stem
        all_results[name] = {'epoch': epoch, 'prior_only': s_prior, 'prior_rl': s_rl}
        print(f"\n===== {name} (epoch {epoch}) | {args.episodes} eps | rl_scale={args.rl_scale} =====")
        for s in (s_prior, s_rl):
            fb = s['failure_breakdown']
            print(f"  [{s['tag']:>10}] holdSR={s['hold_SR']:.2f}  instFinalSR={s['inst_final_SR']:.2f}  "
                  f"entered={s['entered_rate']:.2f}  maxHold(mean/med)={s['mean_max_hold_steps']:.0f}/{s['median_max_hold_steps']:.0f}  "
                  f"|delta|={s['mean_delta_abs']:.3f}  d={s['mean_d']:.3f} e={s['mean_e']:.3f}")
            print(f"               fail: never_entered={fb['never_entered']} pos={fb['pos_fail']} "
                  f"ori={fb['ori_fail']} hold_retention={fb['hold_retention']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved -> {args.out}")
    env.close()


if __name__ == '__main__':
    main()
