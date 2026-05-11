import gym
import SpaceRobotEnv
import numpy as np
import time

# 1. 创建环境
env = gym.make("SpaceRobotState-v0")
env.reset()

print("🚀 正在启动 MuJoCo 实时窗口...")
print("⚠️  操作指南：")
print("   - 按住 左键 拖动：旋转视角")
print("   - 按住 右键 拖动：缩放视角")
print("   - 按 ESC 键：退出")

try:
    obs = env.reset()
    for i in range(1000):
        # 核心：不带参数的 render() 会尝试弹出窗口
        env.render() 
        
        # 动作：随机乱动
        action = np.random.uniform(-0.5, 0.5, size=env.action_space.shape)
        obs, reward, done, info = env.step(action)
        
        # 加一点延时，否则动得太快看不清
        time.sleep(0.01)

    print("演示结束")
except Exception as e:
    print(f"❌ 弹窗失败: {e}")
finally:
    env.close()
