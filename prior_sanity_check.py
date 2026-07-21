#!/usr/bin/env python3
"""
GJM Prior 专项诊断：朝向问题根因分析
"""
import os
os.environ['LD_LIBRARY_PATH'] = '/root/.mujoco/mujoco210/bin:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['MUJOCO_GL'] = 'disable'

import sys
PROJECT_ROOT = '/workspace/backup/spacerobot'
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT + '/RL_algorithms/Torch/MARL_SAC')
sys.path.insert(0, PROJECT_ROOT + '/RL_algorithms/Torch/SAC/SAC_ENV')

import numpy as np
from SpaceRobotEnv.envs.SpaceRobotQuadArm import SpaceRobotQuadArm
from utils.quad_arm_gjm_prior import QuadArmGJMPrior


def diagnose_ori_error_definitions():
    """
    诊断评估指标和 Prior 的朝向定义是否一致
    """
    print("=" * 70)
    print("诊断1：评估 metric vs Prior 朝向定义对比")
    print("=" * 70)

    env = SpaceRobotQuadArm()
    sim = env.sim
    env.reset()
    sim.forward()

    prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)

    # ---- 评估 metric：_compute_orientation_error ----
    # 工具轴 vs (target_center - tip_pos) 夹角
    target_center = sim.data.get_body_xpos("targetsat").copy()
    tip_pos = sim.data.get_body_xpos("tip_frame").copy()
    wrist_mat = sim.data.get_body_xmat("wrist_3_link").reshape(3, 3).copy()

    # 判断用的是哪个轴
    TOOL_AXIS_INDEX = 2  # z 轴
    tool_axis = wrist_mat[:, TOOL_AXIS_INDEX]
    direction = target_center - tip_pos
    direction = direction / np.linalg.norm(direction)

    metric_angle = np.arccos(np.clip(np.abs(np.dot(tool_axis, direction)), 0, 1))
    print(f"\n评估 metric (environment):")
    print(f"  工具轴方向 (wrist): {tool_axis}")
    print(f"  期望方向 (tip→target): {direction}")
    print(f"  轴间夹角: {metric_angle*57.3:.1f}°")

    # ---- Prior：goal_ori 计算 ----
    # compute_prior_action_per_agent 用 Rodrigues 把 tool_axis 转到 direction
    cur_mat = sim.data.get_body_xmat("tip_frame").reshape(3, 3).copy()
    cur_tool_axis = cur_mat[:, TOOL_AXIS_INDEX]

    cross = np.cross(cur_tool_axis, direction)
    cross_norm = np.linalg.norm(cross)

    if cross_norm > 1e-6:
        axis = cross / cross_norm
        cos_theta = np.dot(cur_tool_axis, direction)
        theta = np.arccos(np.clip(cos_theta, -1, 1))
        print(f"\nPrior 计算的 Rodrigues 参数:")
        print(f"  旋转角度 θ: {theta*57.3:.1f}°")
        print(f"  旋转轴: {axis}")

    # ---- 关键问题：Prior 在控制哪个轴？ ----
    print("\n" + "=" * 70)
    print("关键发现：评估 vs Prior 的工具轴是否一致？")
    print("=" * 70)

    # 检查 prior.py 里用的是哪个 body 和哪个轴
    print(f"\n评估 metric 用的 body/轴:")
    print(f"  body: 'wrist_3_link' (TOOL_AXIS = z-axis = index 2)")
    print(f"  夹角定义: wrist_z_axis 与 (target_center - tip_pos) 的夹角")

    print(f"\nPrior 用的 body/轴:")
    print(f"  body: 'tip_frame' (应该也是某个 body)")
    print(f"  旋转定义: tip 的某轴 → direction")

    # 读取 prior.py 的 body/轴定义
    import inspect
    src = inspect.getsource(prior.compute_prior_action_per_agent)
    print(f"\nPrior 代码片段:")
    lines = src.split('\n')
    for i, line in enumerate(lines):
        if 'body_xmat' in line or 'xmat' in line or 'direction' in line or 'tool_axis' in line:
            print(f"  {line}")


def diagnose_rodrigues_convergence():
    """
    测试 Rodrigues 公式 + GJM 在 200 步内能否把朝向误差压到 <5.7°
    """
    print("\n" + "=" * 70)
    print("诊断2：Rodrigues + GJM 朝向收敛性测试")
    print("=" * 70)

    env = SpaceRobotQuadArm()
    sim = env.sim
    env.reset()
    sim.forward()

    prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)
    desired_goals = np.array([env.goal, env.goal1, env.goal2, env.goal3])

    # 初始状态
    achieved_init = np.concatenate([
        env._get_obs()["achieved_goal"],
        env._get_obs()["achieved_goal1"],
        env._get_obs()["achieved_goal2"],
        env._get_obs()["achieved_goal3"],
    ])

    base_quat_init = sim.data.get_body_xquat("chasersat").copy()

    d_hist = {i: [] for i in range(4)}
    e_hist = {i: [] for i in range(4)}
    base_hist = []

    for step in range(200):
        goal_positions = np.array([env.goal, env.goal1, env.goal2, env.goal3])
        prior_action = prior.compute_prior_action_per_agent(sim, goal_positions)

        # 锁 arm2/3
        full_action = np.zeros(24)
        full_action[0:12] = prior_action[0:12]

        env.step(full_action)
        env._last_actions = full_action.copy()

        obs = env._get_obs()
        achieved = np.concatenate([
            obs["achieved_goal"], obs["achieved_goal1"],
            obs["achieved_goal2"], obs["achieved_goal3"],
        ])

        for i in range(4):
            d_hist[i].append(np.linalg.norm(achieved[i*3:(i+1)*3] - desired_goals[i]))
            e_hist[i].append(env._compute_orientation_error(i))

        quat_now = sim.data.get_body_xquat("chasersat")
        dot = np.clip(np.abs(np.dot(base_quat_init, quat_now)), 0, 1)
        base_hist.append(2 * np.arccos(dot))

        if (step + 1) % 20 == 0:
            e0 = e_hist[0][-1] * 57.3
            e1 = e_hist[1][-1] * 57.3
            d0 = d_hist[0][-1]
            bd = base_hist[-1] * 57.3
            print(f"  Step {step+1:3d}: d0={d0:.4f}m, e0={e0:.1f}°, "
                  f"e1={e1:.1f}°, base={bd:.1f}°")

    # 趋势判断
    print("\n朝向收敛趋势:")
    for i in range(4):
        early = np.mean(e_hist[i][:10])
        late = np.mean(e_hist[i][-10:])
        final = e_hist[i][-1]
        status = "✅" if final < 0.1 else ("⚠️" if final < 0.3 else "❌")
        print(f"  arm{i}: 初期={early*57.3:.1f}° → 末期={final*57.3:.1f}° {status}")

    print(f"\n基座漂移: {base_hist[0]*57.3:.1f}° → {base_hist[-1]*57.3:.1f}°")


def diagnose_prior_body_definitions():
    """
    检查 prior.py 里 tool_axis 用的 body 和索引
    """
    print("\n" + "=" * 70)
    print("诊断3：Prior 的 body/轴定义 vs 环境的 body/轴定义")
    print("=" * 70)

    with open('/workspace/backup/spacerobot/utils/quad_arm_gjm_prior.py', 'r') as f:
        content = f.read()

    lines = content.split('\n')
    print("\nQuadArmGJMPrior 中涉及 body/xmat/direction 的行:")
    for i, line in enumerate(lines, 1):
        if ('body_xmat' in line or 'xpos' in line or 'direction' in line or
            'tool_axis' in line or 'goal_ori' in line or 'TIP_NAMES' in line or
            'TOOL_AXIS' in line):
            print(f"  L{i}: {line.strip()}")


def diagnose_why_prior_doesnt_fix_orientation():
    """
    根因分析：为什么 Prior 位置收敛但朝向不收敛
    """
    print("\n" + "=" * 70)
    print("诊断4：根因分析 — Rodrigues + GJM 朝向不收敛")
    print("=" * 70)

    env = SpaceRobotQuadArm()
    sim = env.sim
    env.reset()
    sim.forward()

    target_center = sim.data.get_body_xpos("targetsat").copy()
    tip_pos = sim.data.get_body_xpos("tip_frame").copy()

    # 计算期望方向
    direction = target_center - tip_pos
    dist = np.linalg.norm(direction)
    direction = direction / dist

    print(f"\n当前几何配置:")
    print(f"  targetsat 中心: {target_center}")
    print(f"  tip_frame 位置: {tip_pos}")
    print(f"  期望方向 (tip→target): {direction}")

    # wrist 姿态
    wrist_mat = sim.data.get_body_xmat("wrist_3_link").reshape(3, 3).copy()
    tip_mat = sim.data.get_body_xmat("tip_frame").reshape(3, 3).copy()

    print(f"\nwrist_3_link 旋转矩阵:\n{wrist_mat}")
    print(f"\ntip_frame 旋转矩阵:\n{tip_mat}")

    print(f"\n工具轴方向:")
    for i, name in enumerate(["x", "y", "z"]):
        print(f"  wrist_{name}: {wrist_mat[:, i]}")
        print(f"  tip_{name}: {tip_mat[:, i]}")

    # 关键：看 wrist_z_axis 和 tip_z_axis 是否一样
    print(f"\n关键检查:")
    print(f"  wrist_z = {wrist_mat[:, 2]}")
    print(f"  tip_z   = {tip_mat[:, 2]}")
    print(f"  是否相同？ {np.allclose(wrist_mat[:, 2], tip_mat[:, 2])}")

    # 如果 wrist_z 和 tip_z 不同，则 prior 控制的轴和评估的轴是错的
    if not np.allclose(wrist_mat[:, 2], tip_mat[:, 2]):
        print("\n⚠️  警告：wrist_z_axis 和 tip_z_axis 不同！")
        print("   → 评估 metric 用 wrist_z，Prior 可能控制的是 tip_z")
        print("   → 这是 写法A bug！")


if __name__ == '__main__':
    diagnose_ori_error_definitions()
    diagnose_rodrigues_convergence()
    diagnose_prior_body_definitions()
    diagnose_why_prior_doesnt_fix_orientation()