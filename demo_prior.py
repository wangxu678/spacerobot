"""
录制GJM先验策略演示视频
用human模式弹窗 + 帧截图保存
"""
import sys
import os
sys.path.insert(0, '/home/wangxu/school/SpaceRobotEnv')

import gym
import numpy as np
import SpaceRobotEnv
from utils.inverse_kinematics import DualArmGJMPrior


def run_prior_demo(num_episodes=3, steps_per_ep=300):
    env = gym.make('SpaceRobotDualArm-v0')
    prior = DualArmGJMPrior(gain=0.3, damping=1e-4)
    sim = env.sim
    arm1_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="")
    arm2_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="1")

    log_path = 'videos/prior_demo_log.txt'
    os.makedirs('videos', exist_ok=True)

    with open(log_path, 'w') as f:
        for ep in range(num_episodes):
            obs_dict = env.reset()
            obs = obs_dict['observation']
            ep_ret = 0

            for step in range(steps_per_ep):
                # human模式弹窗
                env.render(mode='human')

                prior_action = prior.compute_prior_from_obs(obs, sim, arm1_ids, arm2_ids)
                obs_dict, reward, done, info = env.step(prior_action)
                obs = obs_dict['observation']
                if isinstance(reward, dict):
                    reward = reward.get('dense', reward.get('sparse', 0.0))
                ep_ret += reward

                if done:
                    break

            tip1 = sim.data.get_body_xpos('tip_frame')
            tip2 = sim.data.get_body_xpos('tip_frame1')
            goal1, goal2 = obs[49:52], obs[52:55]
            d1, d2 = np.linalg.norm(tip1 - goal1), np.linalg.norm(tip2 - goal2)
            line = f"Episode {ep+1}: ret={ep_ret:.1f}, final d1={d1:.4f}, d2={d2:.4f}"
            print(line)
            f.write(line + '\n')

    env.close()
    print(f"\nLog saved to {log_path}")


if __name__ == '__main__':
    run_prior_demo()
