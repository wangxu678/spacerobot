import gym
import SpaceRobotEnv
import numpy as np

# 创建基础环境
env = gym.make("SpaceRobotState-v0")
print("环境创建成功！")

# 重置环境
observation = env.reset()

# 获取动作空间维度
dim_u = env.action_space.shape[0]
max_action = env.action_space.high

print("开始渲染演示...")
try:
    for i in range(100):
        env.render()  # 这一步应该会弹出一个仿真窗口
        # 随机动作
        action = np.random.uniform(low=-1.0, high=1.0, size=(dim_u,))
        # 执行一步
        observation, reward, done, info = env.step(max_action * action)

        if done:
            env.reset()
    print("演示运行完毕！")
except Exception as e:
    print(f"运行出错: {e}")
finally:
    env.close()
