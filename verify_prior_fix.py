"""
Sanity Check: Prior normalization fix verification
修复 Bug 1 后，验证 arm0/arm1 朝向误差是否下降
"""
import numpy as np
import mujoco_py
import time, sys, os

sys.path.insert(0, '/workspace/backup/spacerobot')
from SpaceRobotEnv.envs import SpaceRobotQuadArm
from utils.quad_arm_gjm_prior import QuadArmGJMPrior

env = SpaceRobotQuadArm()
env.reset()

prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)

# 从sac_quad.py复制的修复后归一化逻辑
POS_ACT_LIMIT = 2.0942
ORI_ACT_LIMIT = 3.14

def get_fixed_prior_normalized(prior_action):
    """修复后的归一化：保持6D IK比例，按臂整体缩放"""
    prior_scale_factor = 0.3
    prior_normalized = np.zeros(24)
    for arm in range(4):
        pos_prior = prior_action[arm * 6:arm * 6 + 3]
        ori_prior = prior_action[arm * 6 + 3:arm * 6 + 6]
        combined = np.concatenate([pos_prior, ori_prior])
        combined_norm = np.linalg.norm(combined) + 1e-6
        pos_limit = POS_ACT_LIMIT
        ori_limit = ORI_ACT_LIMIT
        combined_threshold = np.sqrt(pos_limit**2 + ori_limit**2)
        if combined_norm > combined_threshold:
            scale = (combined_threshold / combined_norm) * prior_scale_factor
        else:
            scale = prior_scale_factor
        prior_normalized[arm * 6:arm * 6 + 3] = pos_prior * scale
        prior_normalized[arm * 6 + 3:arm * 6 + 6] = ori_prior * scale
    return prior_normalized

# 旧归一化（Bug版本）
def get_old_prior_normalized(prior_action):
    """旧归一化：每个分量独立按max归一化（破坏比例）"""
    prior_scale_factor = 0.3
    prior_normalized = np.zeros(24)
    for i in range(8):
        act_limit = POS_ACT_LIMIT if i % 2 == 0 else ORI_ACT_LIMIT
        prior_i = prior_action[i * 3:(i + 1) * 3]
        prior_scale = np.max(np.abs(prior_i)) + 1e-6
        prior_normalized[i * 3:(i + 1) * 3] = prior_i * (act_limit / prior_scale) * prior_scale_factor
    return prior_normalized

prior_action = prior.compute_prior_action_per_agent(
    env.sim,
    np.array([
        env.goal, env.goal1,
        env.sim.data.get_body_xpos("tip_frame2").copy(),
        env.sim.data.get_body_xpos("tip_frame3").copy(),
    ])
)

fixed_norm = get_fixed_prior_normalized(prior_action)
old_norm = get_old_prior_normalized(prior_action)

print("=" * 60)
print("修复验证：BEFORE vs AFTER 归一化")
print("=" * 60)
for arm in range(2):  # 只看侧臂
    pos_prior = prior_action[arm*6:arm*6+3]
    ori_prior = prior_action[arm*6+3:arm*6+6]
    pos_fixed = fixed_norm[arm*6:arm*6+3]
    ori_fixed = fixed_norm[arm*6+3:arm*6+6]
    pos_old = old_norm[arm*6:arm*6+3]
    ori_old = old_norm[arm*6+3:arm*6+6]

    combined = np.concatenate([pos_prior, ori_prior])
    combined_norm = np.linalg.norm(combined)
    pos_norm = np.linalg.norm(pos_prior)
    ori_norm = np.linalg.norm(ori_prior)

    print(f"\n臂{arm} GJM原始输出:")
    print(f"  位置部分 norm={pos_norm:.4f}, 值={pos_prior}")
    print(f"  朝向部分 norm={ori_norm:.4f}, 值={ori_prior}")
    print(f"  组合6D norm={combined_norm:.4f}")
    print(f"  pos/ori 比例={pos_norm/ori_norm:.2f}x")
    print(f"  旧归一化 pos={pos_old}, ori={ori_old}")
    print(f"  新归一化 pos={pos_fixed}, ori={ori_fixed}")
    print(f"  比例保持率: pos={np.linalg.norm(pos_fixed)/np.linalg.norm(pos_old):.2f}x, "
          f"ori={np.linalg.norm(ori_fixed)/np.linalg.norm(ori_old):.2f}x")

print("\n" + "=" * 60)
print("200步纯 Prior 对比（fix vs old）")
print("=" * 60)

def run_sanity(prior_normalized_fn, label):
    env.reset()
    env.sim.forward()

    errors = {i: [] for i in range(4)}
    base_drift = []

    goals = np.array([env.goal, env.goal1,
                      env.sim.data.get_body_xpos("tip_frame2").copy(),
                      env.sim.data.get_body_xpos("tip_frame3").copy()])

    for step in range(200):
        pa = prior_normalized_fn(prior_action)

        # 锁臂2/3
        pa[12:24] = 0.0
        pa = np.clip(pa, env.action_space.low, env.action_space.high)

        env.step(pa)
        env.sim.forward()

        for i in range(4):
            err = env.unwrapped._compute_orientation_error(i)
            errors[i].append(np.degrees(err))

        body_id = env.sim.model.body_name2id("chasersat")
        q0 = env.unwrapped.initial_base_att
        q1 = env.sim.data.get_body_xquat("chasersat")
        drift = 2 * np.degrees(np.arccos(np.clip(np.abs(np.dot(q0, q1)), 0, 1)))
        base_drift.append(drift)

    print(f"\n[{label}] 100步后朝向误差(°):")
    for i in range(4):
        print(f"  arm{i}: {np.mean(errors[i][50:100]):.1f}° → "
              f"{np.mean(errors[i][150:200]):.1f}° (200步末)")
    print(f"[{label}] 基座漂移: {base_drift[199]:.1f}°")

print("\n--- 旧归一化 ---")
run_sanity(get_old_prior_normalized, "OLD")

print("\n--- 新归一化（fix）---")
run_sanity(get_fixed_prior_normalized, "FIXED")

print("\n✅ 修复完成。预期：FIXED组 arm0 朝向误差应 < OLD组 arm0")