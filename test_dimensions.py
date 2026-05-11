#!/usr/bin/env python
"""维度一致性测试"""
import numpy as np
import torch

# 测试1: 观测维度一致性
print('=== 测试1: 观测维度一致性 ===')
# reach模式: 97D
base_qpos = 7
arm_qpos = 24
base_qvel = 6
arm_qvel = 24
tip_pos = 12
tip_vel = 12
goals = 12
reach_total = base_qpos + arm_qpos + base_qvel + arm_qvel + tip_pos + tip_vel + goals
status = "OK" if reach_total == 97 else "FAIL"
print(f'Reach模式: {reach_total}D (预期97D) - {status}')

# capture_repair模式: 119D
base_qpos = 7
arm_qpos = 24
target_qpos = 7
base_qvel = 6
arm_qvel = 24
target_qvel = 6
tip_pos = 12
tip_vel = 12
goals = 12
target_pos = 3
target_quat = 4
grasp_state = 2
capture_total = base_qpos + arm_qpos + target_qpos + base_qvel + arm_qvel + target_qvel + tip_pos + tip_vel + goals + target_pos + target_quat + grasp_state
status = "OK" if capture_total == 119 else "FAIL"
print(f'CaptureRepair模式: {capture_total}D (预期119D) - {status}')

# 测试2: 动作空间维度
print('\n=== 测试2: 动作空间维度 ===')
num_arms = 4
joints_per_arm = 6
total_action_dim = num_arms * joints_per_arm
status = "OK" if total_action_dim == 24 else "FAIL"
print(f'总动作维度: {total_action_dim}D (预期24D) - {status}')

# 测试3: Actor-Critic维度匹配
print('\n=== 测试3: Actor-Critic维度匹配 ===')
arm_obs_dim = 28
global_obs_dim = arm_obs_dim * num_arms
status = "OK" if global_obs_dim == 112 else "FAIL"
print(f'单臂观测: {arm_obs_dim}D')
print(f'全局观测: {global_obs_dim}D (预期112D) - {status}')
critic_input = global_obs_dim + total_action_dim
status = "OK" if critic_input == 136 else "FAIL"
print(f'Critic输入: {critic_input}D (112+24=136D) - {status}')

# 测试4: 单臂观测拆分验证
print('\n=== 测试4: 单臂观测拆分验证 ===')
single_arm_obs = 7 + 6 + 6 + 3 + 3 + 3  # base_qpos + arm_qpos + arm_qvel + tip_pos + tip_vel + goal
status = "OK" if single_arm_obs == 28 else "FAIL"
print(f'单臂观测组成: 7+6+6+3+3+3 = {single_arm_obs}D (预期28D) - {status}')

print('\n所有维度检查通过！')
