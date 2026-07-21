#!/usr/bin/env python
"""
Seed=7 vs seed=123 actor drift diagnostic.
Compares actor behavior at E25 (pre-collapse) and E39 (post-collapse for seed=123).

Records per-step: ||mu_j|| (pre-squash mean norm per orientation agent),
||a_rl_j|| (squashed RL action norm), d0, d1, e0, e1.
"""
import os, sys, csv, argparse
import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.join(_SCRIPT_DIR, 'RL_algorithms/Torch/MARL_SAC'))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, 'utils'))

import gym
import SpaceRobotEnv
from core_quad import DualAgentActorCriticQuad, POS_ACT_LIMIT, ORI_ACT_LIMIT
from quad_arm_gjm_prior import QuadArmGJMPrior

# ---- reuse from perturbation_benchmark ----
def split_obs(obs):
    base_qpos = obs[0:7]
    arm_qpos_offsets = [(7, 13), (13, 19), (19, 25), (25, 31)]
    arm_qvel_offsets = [(37, 43), (43, 49), (49, 55), (55, 61)]
    tip_pos_offsets = [(61, 64), (64, 67), (67, 70), (70, 73)]
    tip_vel_offsets = [(73, 76), (76, 79), (79, 82), (82, 85)]
    goal_offsets = [(85, 88), (88, 91), (91, 94), (94, 97)]
    obs_list = []
    for i in range(4):
        arm_obs = np.concatenate([
            base_qpos,
            obs[arm_qpos_offsets[i][0]:arm_qpos_offsets[i][1]],
            obs[arm_qvel_offsets[i][0]:arm_qvel_offsets[i][1]],
            obs[tip_pos_offsets[i][0]:tip_pos_offsets[i][1]],
            obs[tip_vel_offsets[i][0]:tip_vel_offsets[i][1]],
            obs[goal_offsets[i][0]:goal_offsets[i][1]],
        ])
        obs_list.append(arm_obs); obs_list.append(arm_obs)
    return obs_list

def normalized_prior_action(env, prior, goals, prior_scale_factor=1.0):
    raw = prior.compute_prior_action_per_agent(env.sim, goals, grasp_state=None)
    raw[12:24] = 0.0
    out = np.zeros(24)
    thresh = np.sqrt(POS_ACT_LIMIT**2 + ORI_ACT_LIMIT**2)
    for arm in range(4):
        pp = raw[arm*6:arm*6+3]; op = raw[arm*6+3:arm*6+6]
        c = np.concatenate([pp, op])
        n = np.linalg.norm(c) + 1e-6
        s = (thresh/n)*prior_scale_factor if n > thresh else prior_scale_factor
        out[arm*6:arm*6+3] = pp*s; out[arm*6+3:arm*6+6] = op*s
    return out


def run_diagnostic(checkpoint_path, prior, num_episodes=10, max_ep_len=200,
                   rl_weight=0.04, deterministic=True, seed_offset=0):
    """Load checkpoint, run rollouts, return per-step metrics."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    ac = DualAgentActorCriticQuad(
        arm_obs_dim=28, act_dim_per_agent=3,
        hidden_sizes=[256, 256], activation=torch.nn.ReLU)
    ac.load_state_dict(ckpt['ac_state_dict'])
    ac.eval()

    env = gym.make('SpaceRobotQuadArm-v0', ori_weight_scale=1.0, event_reward_scale=1.0)

    all_steps = []
    for ep in range(num_episodes):
        np.random.seed(seed_offset + ep)
        torch.manual_seed(seed_offset + ep)
        obs_dict = env.reset()
        obs = obs_dict['observation']

        for step in range(max_ep_len):
            obs_list = split_obs(obs)
            goals = np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]])
            prior_a = normalized_prior_action(env, prior, goals)

            rl_actions = []; mu_norms = []
            with torch.no_grad():
                for j in range(8):
                    if j >= 4:
                        rl_actions.append(np.zeros(3)); mu_norms.append(0.0); continue
                    obs_j = torch.as_tensor(obs_list[j], dtype=torch.float32).unsqueeze(0)
                    net_out = ac.actors[j].net(obs_j)
                    mu = ac.actors[j].mu_layer(net_out)
                    a_j, _ = ac.actors[j](obs_j, deterministic=deterministic, with_logprob=False)
                    rl_actions.append(a_j.detach().cpu().numpy().flatten())
                    mu_norms.append(float(torch.norm(mu, p=2).item()))  # pre-squash mu norm

            rl_a = np.concatenate(rl_actions)
            action = rl_weight * rl_a + (1.0 - rl_weight) * prior_a
            action = np.clip(action, env.action_space.low, env.action_space.high)

            step_result = env.step(action)
            if len(step_result) == 5:
                o, r, terminated, truncated, info = step_result
                d = terminated or truncated
            else:
                o, r, d, info = step_result
            obs = o['observation'] if isinstance(o, dict) else o

            rdict = info.get('reward_dict', {})
            try:
                e0 = env.unwrapped._compute_orientation_error(0)
                e1 = env.unwrapped._compute_orientation_error(1)
            except:
                e0 = 999; e1 = 999

            # Record: mu norms for ori agents (1, 3), rl action norms, state
            all_steps.append({
                'ep': ep, 'step': step,
                'mu_norm_ori1': mu_norms[1],  # arm0 orientation agent
                'mu_norm_ori3': mu_norms[3],  # arm1 orientation agent
                'rl_action_norm': float(np.linalg.norm(rl_a)),
                'rl_pos0_norm': float(np.linalg.norm(rl_a[0:3])),
                'rl_ori1_norm': float(np.linalg.norm(rl_a[3:6])),
                'rl_pos1_norm': float(np.linalg.norm(rl_a[6:9])),
                'rl_ori3_norm': float(np.linalg.norm(rl_a[9:12])),
                'd0': rdict.get('d0', 999), 'd1': rdict.get('d1', 999),
                'e0': e0, 'e1': e1,
                'success': float(info.get('is_success', False)),
                'entered_pos': float(rdict.get('entered_pos_10cm', 0)),
            })
            if d:
                break
    env.close()
    return all_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt7-e25', default='runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed7/model_epoch25.pt')
    parser.add_argument('--ckpt7-e39', default='runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed7/model_epoch39.pt')
    parser.add_argument('--ckpt123-e25', default='runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/model_epoch25.pt')
    parser.add_argument('--ckpt123-e39', default='runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/model_epoch39.pt')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--output', default='actor_drift_diagnosis.csv')
    args = parser.parse_args()

    prior = QuadArmGJMPrior(gain=2.0, damping=1e-3)

    all_rows = []
    for label, ckpt in [('seed7_E25', args.ckpt7_e25), ('seed7_E39', args.ckpt7_e39),
                         ('seed123_E25', args.ckpt123_e25), ('seed123_E39', args.ckpt123_e39)]:
        if not os.path.exists(ckpt):
            print(f"SKIP {label}: {ckpt} not found")
            continue
        print(f"Running {label}...")
        steps = run_diagnostic(ckpt, prior, num_episodes=args.episodes,
                               rl_weight=0.04, deterministic=True, seed_offset=hash(label)%10000)
        for s in steps:
            s['run'] = label
        all_rows.extend(steps)

    if all_rows:
        keys = ['run','ep','step','mu_norm_ori1','mu_norm_ori3','rl_action_norm',
                'rl_pos0_norm','rl_ori1_norm','rl_pos1_norm','rl_ori3_norm',
                'd0','d1','e0','e1','success','entered_pos']
        with open(args.output, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} steps to {args.output}")

        # Summary
        from collections import defaultdict
        agg = defaultdict(list)
        for row in all_rows:
            agg[row['run']].append(row)
        print("\n=== SUMMARY ===")
        print(f"{'Run':<16} {'ep':>4} {'avg_mu_ori1':>12} {'avg_mu_ori3':>12} {'avg_rl_norm':>12} {'avg_d0':>8} {'avg_e1':>8} {'succ_rate':>10}")
        for run in ['seed7_E25','seed7_E39','seed123_E25','seed123_E39']:
            rows = agg.get(run, [])
            if not rows: continue
            n = len(rows)
            succ = sum(r['success'] for r in rows if r['step'] == max(
                [r2['step'] for r2 in rows if r2['ep']==r['ep'] and r2['run']==run], default=0
            )) / max(1, len(set(r['ep'] for r in rows)))
            print(f"{run:<16} {len(set(r['ep'] for r in rows)):>4} "
                  f"{np.mean([r['mu_norm_ori1'] for r in rows]):>12.4f} "
                  f"{np.mean([r['mu_norm_ori3'] for r in rows]):>12.4f} "
                  f"{np.mean([r['rl_action_norm'] for r in rows]):>12.4f} "
                  f"{np.mean([r['d0'] for r in rows]):>8.4f} "
                  f"{np.mean([r['e1'] for r in rows]):>8.4f} "
                  f"{np.mean([r['success'] for r in rows]):>10.1%}")


if __name__ == '__main__':
    main()
