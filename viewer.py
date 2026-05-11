"""
=============================================================================
MuJoCo Viewer 实际可用操作大全（mujoco_py.MjViewer）
=============================================================================

【鼠标操作】
  左键拖拽      — 旋转视角
  右键拖拽      — 平移视角
  滚轮          — 缩放距离

【键盘操作 - 已验证】
  Tab           — 切换相机（固定相机 → 自由相机循环）
  H             — 显示/隐藏叠加信息（overlay）
  空格          — 暂停/继续仿真
  →（右箭头）   — 单步前进（自动暂停）

  S             — 减速（速度 ÷ 2）
  F             — 加速（速度 × 2）

  C             — 显示/隐藏接触力
  D             — 开启/关闭每帧渲染
  E             — 切换坐标系显示
  R             — 透明模式（所有物体半透明）
  M             — 显示/隐藏 mocap 物体

  T             — 截图（保存到当前目录）
  V             — 开始/停止录制视频
  I             — 进入调试器（ipdb）

  0/1/2/3/4     — 切换几何体组显示

【注意事项】
  - 所有按键需要在 MuJoCo 窗口激活时按下
  - 按键松开时触发（RELEASE 事件）
  - ESC 在录制视频时会停止录制，否则无效

=============================================================================
"""

import gym
import SpaceRobotEnv
import time
import numpy as np

ENV_NAME = "SpaceRobotCaptureRepair-v0"  # 或 "SpaceRobotQuadArm-v0"

env = gym.make(ENV_NAME)
obs_dict = env.reset()
env.render(mode="human")

print(__doc__)
print(f"当前环境: {ENV_NAME}")
print("=" * 77)
print("提示：")
print("  - 按 空格 暂停，再按 → 可以单步执行")
print("  - 按 C 可以看到接触力（红色箭头）")
print("  - 按 R 可以让物体半透明，方便观察内部")
print("  - 按 Tab 切换不同相机视角")
print("=" * 77)
print("\n开始演示... 按 Ctrl+C 退出\n")

step = 0
try:
    while True:
        action = env.action_space.sample() * 0.3
        obs_dict, r, d, info = env.step(action)
        env.render(mode="human")
        step += 1

        if step % 200 == 0:
            reward_val = r.get('dense', r) if isinstance(r, dict) else r
            grasp = info.get('grasp_state', 'N/A')
            print(f"  step={step:4d} | reward={reward_val:7.3f} | grasp={grasp}")

        if d:
            print("  → Episode 结束，重置环境")
            obs_dict = env.reset()
            step = 0

        time.sleep(0.02)

except KeyboardInterrupt:
    print("\n\n已退出")
finally:
    env.close()
