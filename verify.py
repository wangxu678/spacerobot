import gym
import SpaceRobotEnv
import numpy as np
import cv2  # 用于保存视频
import os

# 1. 创建环境 (带渲染模式)
env = gym.make("SpaceRobotState-v0")
env.reset()

# 2. 准备视频录制
width, height = 500, 500
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
os.makedirs("videos", exist_ok=True)
video = cv2.VideoWriter('videos/physics_test.mp4', fourcc, 30.0, (width, height))

print("🎥 开始录制物理演示视频...")
print("⚠️ 观察重点：注意看机械臂动的时候，基座(方块)是不是在反向旋转？")

obs = env.reset()
for i in range(150): # 录制 5 秒
    # 渲染画面到数组
    frame = env.render(mode='rgb_array')
    # Gym 返回的是 RGB，OpenCV 需要 BGR
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    video.write(frame)
    
    # 动作：让机械臂疯狂乱动 (模拟失控)
    # 你的论文就是要用 AI 把这种“乱动”变成“平稳抓取”
    action = np.random.uniform(-0.5, 0.5, size=env.action_space.shape)
    
    obs, reward, done, info = env.step(action)

video.release()
env.close()
print("✅ 视频已保存到 videos/physics_test.mp4")
