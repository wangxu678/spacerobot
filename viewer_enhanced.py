"""
增强版交互式场景查看器
支持键盘控制、预设视角、信息显示等功能
"""

import gym
import SpaceRobotEnv
import time
import numpy as np
from pynput import keyboard
from threading import Thread, Lock
import sys

class EnhancedViewer:
    def __init__(self, env_name="SpaceRobotCaptureRepair-v0"):
        self.env_name = env_name
        self.env = gym.make(env_name)
        self.obs_dict = self.env.reset()
        self.env.render(mode="human")

        # 状态控制
        self.paused = False
        self.speed = 1.0
        self.step_count = 0
        self.episode_count = 0
        self.show_info = True
        self.running = True
        self.lock = Lock()

        # 相机预设
        self.camera_presets = {
            '1': {"name": "正面视角", "lookat": [0.6, 0, 4], "distance": 2.5, "azimuth": 0, "elevation": -20},
            '2': {"name": "侧面视角", "lookat": [0.6, 0, 4], "distance": 2.5, "azimuth": 90, "elevation": -20},
            '3': {"name": "俯视视角", "lookat": [0.6, 0, 4], "distance": 3.5, "azimuth": 0, "elevation": -70},
            '4': {"name": "斜视视角", "lookat": [0.6, 0, 4], "distance": 3.0, "azimuth": -45, "elevation": -25},
            '5': {"name": "后视视角", "lookat": [0.6, 0, 4], "distance": 2.5, "azimuth": 180, "elevation": -20},
        }

        # 启动键盘监听
        self.listener = keyboard.Listener(on_press=self.on_key_press)
        self.listener.start()

        self.print_help()

    def print_help(self):
        print("\n" + "=" * 80)
        print("增强版 MuJoCo 场景查看器".center(80))
        print("=" * 80)
        print(f"\n当前环境: {self.env_name}\n")

        print("【鼠标操作】")
        print("  左键拖拽        — 旋转视角")
        print("  右键拖拽        — 平移视角")
        print("  滚轮            — 缩放距离")

        print("\n【键盘操作 - 自定义增强】")
        print("  空格 (Space)    — 暂停/继续")
        print("  R               — 重置环境")
        print("  Q / ESC         — 退出程序")
        print("  + / =           — 加速（速度 × 1.5）")
        print("  - / _           — 减速（速度 ÷ 1.5）")
        print("  I               — 显示/隐藏信息面板")
        print("  1/2/3/4/5       — 切换预设相机视角")
        print("    1: 正面  2: 侧面  3: 俯视  4: 斜视  5: 后视")

        print("\n【MuJoCo 原生快捷键】")
        print("  Tab             — 切换相机模式")
        print("  H               — 显示/隐藏叠加信息")
        print("  C               — 显示/隐藏接触力")
        print("  E               — 切换坐标系显示")
        print("  T               — 截图")
        print("  V               — 录制视频")

        print("\n【提示】")
        print("  - 按空格暂停后，可以用鼠标仔细观察场景")
        print("  - 按 C 可以看到接触力（红色/绿色箭头）")
        print("  - 按 1-5 快速切换到不同视角")
        print("  - 信息面板显示在终端，不在窗口中")
        print("=" * 80)
        print("\n开始演示... 按 Q 或 ESC 退出\n")

    def on_key_press(self, key):
        with self.lock:
            try:
                # 字符键
                if hasattr(key, 'char') and key.char:
                    if key.char == ' ':
                        self.paused = not self.paused
                        status = "暂停" if self.paused else "继续"
                        print(f"\n>>> {status}")

                    elif key.char.lower() == 'r':
                        print("\n>>> 重置环境...")
                        self.obs_dict = self.env.reset()
                        self.step_count = 0
                        self.episode_count += 1
                        print(f">>> 已重置 (Episode {self.episode_count})")

                    elif key.char.lower() == 'q':
                        print("\n>>> 退出程序")
                        self.running = False

                    elif key.char in ['+', '=']:
                        self.speed *= 1.5
                        print(f"\n>>> 加速: {self.speed:.2f}x")

                    elif key.char in ['-', '_']:
                        self.speed /= 1.5
                        print(f"\n>>> 减速: {self.speed:.2f}x")

                    elif key.char.lower() == 'i':
                        self.show_info = not self.show_info
                        status = "显示" if self.show_info else "隐藏"
                        print(f"\n>>> 信息面板: {status}")

                    elif key.char in self.camera_presets:
                        self.set_camera(key.char)

                # 特殊键
                elif key == keyboard.Key.esc:
                    print("\n>>> 退出程序")
                    self.running = False

            except AttributeError:
                pass

    def set_camera(self, preset_key):
        """设置相机到预设位置"""
        if preset_key in self.camera_presets:
            cam = self.camera_presets[preset_key]
            for i, val in enumerate(cam["lookat"]):
                self.env.viewer.cam.lookat[i] = val
            self.env.viewer.cam.distance = cam["distance"]
            self.env.viewer.cam.azimuth = cam["azimuth"]
            self.env.viewer.cam.elevation = cam["elevation"]
            print(f"\n>>> 切换到: {cam['name']}")

    def print_status(self):
        """打印状态信息"""
        if not self.show_info:
            return

        obs = self.obs_dict['observation']

        # 提取信息
        if len(obs) == 119:  # CaptureRepair
            grasp_state = [bool(obs[117]), bool(obs[118])]
            target_pos = obs[110:113]
            info_str = f"grasp={grasp_state}"
        else:  # QuadArm
            grasp_state = None
            info_str = "reach mode"

        # 基座位置
        base_pos = obs[0:3]

        print(f"  Step={self.step_count:5d} | "
              f"Speed={self.speed:.2f}x | "
              f"Base=[{base_pos[0]:.3f}, {base_pos[1]:.3f}, {base_pos[2]:.3f}] | "
              f"{info_str}")

    def run(self):
        """主循环"""
        last_info_time = time.time()

        try:
            while self.running:
                with self.lock:
                    if not self.paused:
                        # 执行动作
                        action = self.env.action_space.sample() * 0.3
                        self.obs_dict, r, d, info = self.env.step(action)
                        self.step_count += 1

                        # Episode 结束
                        if d:
                            print(f"\n>>> Episode {self.episode_count} 结束 (step={self.step_count})")
                            self.obs_dict = self.env.reset()
                            self.step_count = 0
                            self.episode_count += 1

                    # 渲染
                    self.env.render(mode="human")

                    # 定期打印信息（每2秒）
                    if time.time() - last_info_time > 2.0:
                        self.print_status()
                        last_info_time = time.time()

                # 控制帧率
                time.sleep(0.02 / self.speed)

        except KeyboardInterrupt:
            print("\n\n>>> 收到中断信号")

        finally:
            self.cleanup()

    def cleanup(self):
        """清理资源"""
        print("\n>>> 清理资源...")
        self.listener.stop()
        self.env.close()
        print(">>> 已退出")


if __name__ == "__main__":
    # 可以通过命令行参数选择环境
    if len(sys.argv) > 1:
        env_name = sys.argv[1]
    else:
        env_name = "SpaceRobotCaptureRepair-v0"

    viewer = EnhancedViewer(env_name)
    viewer.run()
