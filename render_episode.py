"""
从训练好的模型或随机策略渲染 MuJoCo 仿真视频
用法:
    python render_episode.py --log-dir runs/reach_M2_v2 --epoch 10 --output video.mp4
    python render_episode.py --random --output random_demo.mp4
"""

import sys
import os
sys.path.insert(0, '/workspace/backup/spacerobot')

import argparse
import numpy as np
import gym
import SpaceRobotEnv

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


def render_one_episode(env, policy_fn=None, max_steps=50):
    """渲染一个 episode，返回帧列表"""
    obs_dict = env.reset()
    obs = obs_dict['observation']
    frames = []
    total_reward = 0

    for step in range(max_steps):
        if policy_fn is not None:
            action = policy_fn(obs)
        else:
            action = env.action_space.sample()

        obs_dict, reward, terminated, truncated, info = env.step(action)
        obs = obs_dict['observation']

        r_val = reward.get('dense', 0.0) if isinstance(reward, dict) else reward
        total_reward += r_val

        # 渲染
        try:
            rgb = env.render(mode='rgb_array', width=640, height=480)
            if rgb is not None:
                if isinstance(rgb, tuple):
                    rgb = rgb[0]
                frames.append(rgb)
        except Exception as e:
            if step == 0:
                print(f"Render failed: {e}")
            break

        if terminated or truncated:
            break

    # 提取末端距离
    tip_pos = obs[61:73].reshape(4, 3)
    goals = obs[85:97].reshape(4, 3)
    dists = np.linalg.norm(tip_pos - goals, axis=1)

    return frames, total_reward, dists


def load_policy(log_dir, epoch):
    """加载训练好的模型，返回 policy 函数"""
    import torch
    from RL_algorithms.Torch.MARL_SAC.core_quad import DualAgentActorCriticQuad

    checkpoint_path = os.path.join(log_dir, f"model_epoch{epoch}.pt")
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        available = [f for f in os.listdir(log_dir) if f.endswith('.pt')]
        if available:
            print(f"Available: {sorted(available)}")
        return None

    checkpoint = torch.load(checkpoint_path)
    ac = DualAgentActorCriticQuad(arm_obs_dim=28, num_agents=8, act_dim_per_agent=3)
    ac.load_state_dict(checkpoint['ac_state_dict'])
    ac.eval()

    def policy_fn(obs):
        from RL_algorithms.Torch.MARL_SAC.sac_quad import split_obs
        obs_list = split_obs(obs, "reach")
        actions = []
        for i in range(8):
            obs_i = torch.as_tensor(obs_list[i], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a_i, _ = ac.actors[i](obs_i, deterministic=True, with_logprob=False)
                actions.append(a_i.numpy().flatten())
        return np.concatenate(actions)

    return policy_fn


def main():
    parser = argparse.ArgumentParser(description='渲染仿真视频')
    parser.add_argument('--log-dir', type=str, default=None, help='训练目录')
    parser.add_argument('--epoch', type=int, default=10, help='模型 epoch')
    parser.add_argument('--random', action='store_true', help='用随机策略')
    parser.add_argument('--output', type=str, default='demo.mp4', help='输出文件')
    parser.add_argument('--episodes', type=int, default=3, help='渲染几个 episode')
    parser.add_argument('--fps', type=int, default=20, help='视频帧率')
    args = parser.parse_args()

    env = gym.make('SpaceRobotQuadArm-v0')

    policy_fn = None
    if not args.random and args.log_dir:
        policy_fn = load_policy(args.log_dir, args.epoch)
        if policy_fn is None:
            print("Falling back to random policy")

    all_frames = []
    for ep in range(args.episodes):
        frames, reward, dists = render_one_episode(env, policy_fn)
        all_frames.extend(frames)
        print(f"Episode {ep+1}: reward={reward:.1f}, final_dist={[f'{d:.3f}' for d in dists]}")

    env.close()

    if all_frames and HAS_IMAGEIO:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join('/workspace/backup/spacerobot', output_path)
        imageio.mimsave(output_path, all_frames, fps=args.fps)
        print(f"\nVideo saved: {output_path} ({len(all_frames)} frames)")
    elif not HAS_IMAGEIO:
        print("imageio not installed, cannot save video. Install: pip install imageio imageio-ffmpeg")
    else:
        print("No frames captured")


if __name__ == '__main__':
    main()
