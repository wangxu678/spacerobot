"""
测试 MjViewer 实际支持的操作
"""
import gym
import SpaceRobotEnv
import time

env = gym.make("SpaceRobotCaptureRepair-v0")
obs_dict = env.reset()
env.render(mode="human")

print("=" * 60)
print("MuJoCo Viewer 实际操作测试")
print("=" * 60)
print()
print("请在打开的窗口中尝试以下操作：")
print()
print("【鼠标操作】")
print("  左键拖拽    — 旋转视角")
print("  右键拖拽    — 平移视角")
print("  滚轮        — 缩放")
print()
print("【键盘操作 - 请逐个测试】")
print("  空格        — 测试暂停")
print("  Backspace   — 测试重置")
print("  方向键      — 测试移动")
print("  数字键1-9   — 测试功能")
print("  字母键      — 测试显示选项")
print()
print("按 Ctrl+C 退出测试")
print("=" * 60)

# 打印 viewer 的属性
print("\nViewer 对象属性：")
print(f"  类型: {type(env.viewer)}")
print(f"  相机距离: {env.viewer.cam.distance}")
print(f"  相机方位角: {env.viewer.cam.azimuth}")
print(f"  相机仰角: {env.viewer.cam.elevation}")
print(f"  焦点位置: {env.viewer.cam.lookat}")
print()

step = 0
try:
    while True:
        action = env.action_space.sample() * 0.2
        obs_dict, r, d, info = env.step(action)
        env.render(mode="human")
        step += 1

        if d:
            obs_dict = env.reset()
            step = 0

        time.sleep(0.02)

except KeyboardInterrupt:
    print("\n测试结束")
finally:
    env.close()
