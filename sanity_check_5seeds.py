"""
5-seed Sanity Check: 验证 Prior + PD修后的可重复性
每次 reset() 用不同 seed，跑 200 步纯 Prior，记录朝向误差分布

诊断：单 seed 不可重复问题（arm1: 6.2° vs 61.8°）
"""
import numpy as np
import mujoco_py
import time, sys, os, math

sys.path.insert(0, '/workspace/backup/spacerobot')
from SpaceRobotEnv.envs import SpaceRobotQuadArm
from utils.quad_arm_gjm_prior import QuadArmGJMPrior

POS_ACT_LIMIT = 2.0942
ORI_ACT_LIMIT = 3.14

def get_fixed_prior_normalized(prior_action):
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

def run_one_sanity(seed, n_steps=200):
    np.random.seed(seed)

    env = SpaceRobotQuadArm()
    env.reset()

    # 手动覆盖关节初始位置（每 seed 不同，测试可重复性）
    # 用 seed 初始化随机状态，生成±15°范围内的随机关节偏移
    rng = np.random.RandomState(seed)
    jitter = rng.uniform(-0.26, 0.26, size=12)  # 12 个关节的随机偏移（rad）
    arm_initial_qpos = {
        # Arm0 (侧臂-左): ±15° 随机抖动
        "arm:shoulder_pan_joint": math.radians(-45) + jitter[0],
        "arm:shoulder_lift_joint": math.radians(-35) + jitter[1],
        "arm:elbow_joint": math.radians(80) + jitter[2],
        "arm:wrist_1_joint": math.radians(10) + jitter[3],
        "arm:wrist_2_joint": math.radians(-10) + jitter[4],
        "arm:wrist_3_joint": 0.0 + jitter[5],
        # Arm1 (侧臂-右): ±15° 随机抖动
        "arm:shoulder_pan_joint1": math.radians(45) + jitter[6],
        "arm:shoulder_lift_joint1": math.radians(-40) + jitter[7],
        "arm:elbow_joint1": math.radians(50) + jitter[8],
        "arm:wrist_1_joint1": math.radians(-10) + jitter[9],
        "arm:wrist_2_joint1": math.radians(10) + jitter[10],
        "arm:wrist_3_joint1": 0.0 + jitter[11],
        # Arm2 & Arm3：关节置零（不施力）
        "arm:shoulder_pan_joint2": 0.0, "arm:shoulder_lift_joint2": 0.0,
        "arm:elbow_joint2": 0.0, "arm:wrist_1_joint2": 0.0,
        "arm:wrist_2_joint2": 0.0, "arm:wrist_3_joint2": 0.0,
        "arm:shoulder_pan_joint3": 0.0, "arm:shoulder_lift_joint3": 0.0,
        "arm:elbow_joint3": 0.0, "arm:wrist_1_joint3": 0.0,
        "arm:wrist_2_joint3": 0.0, "arm:wrist_3_joint3": 0.0,
    }
    for name, val in arm_initial_qpos.items():
        joint_id = env.sim.model.joint_name2id(name)
        qpos_adr = env.sim.model.jnt_qposadr[joint_id]
        env.sim.data.qpos[qpos_adr] = val
    env.sim.forward()

    prior = QuadArmGJMPrior(gain=0.6, damping=1e-3)

    # 记录数据
    errors = {i: [] for i in range(4)}
    base_drifts = []
    base_vels = []
    arm_qpos = {i: [] for i in range(4)}

    goals = np.array([
        env.goal, env.goal1,
        env.sim.data.get_body_xpos("tip_frame2").copy(),
        env.sim.data.get_body_xpos("tip_frame3").copy(),
    ])

        # 记录初始基座姿态
    init_quat = env.sim.data.get_body_xquat("chasersat").copy()

    prior_action = prior.compute_prior_action_per_agent(env.sim, goals)
    pa = get_fixed_prior_normalized(prior_action)
    pa[12:24] = 0.0  # arm2/3 禁用力矩
    pa = np.clip(pa, env.action_space.low, env.action_space.high)

    for step in range(n_steps):
        # 每 10 步重新计算 prior（基座位置/姿态变化了）
        prior_action = prior.compute_prior_action_per_agent(env.sim, goals)
        pa = get_fixed_prior_normalized(prior_action)
        pa[12:24] = 0.0
        pa = np.clip(pa, env.action_space.low, env.action_space.high)

        env.step(pa)
        env.sim.forward()

        # 朝向误差
        for i in range(4):
            err = env.unwrapped._compute_orientation_error(i)
            errors[i].append(np.degrees(err))

        # 基座漂移
        cur_quat = env.sim.data.get_body_xquat("chasersat")
        quat_diff = np.dot(init_quat, cur_quat)
        drift = 2 * np.degrees(np.arccos(np.clip(np.abs(quat_diff), 0, 1)))
        base_drifts.append(drift)

        # 基座角速度
        angvel_world = env.sim.data.cvel[env.sim.model.body_name2id("chasersat")][3:6]
        base_vels.append(np.linalg.norm(angvel_world))

        # 关节位置记录
        for i in range(4):
            arm_qpos[i].append(env.sim.data.qpos[7+i*6:7+i*6+6].copy())

    return {
        'seed': seed,
        'errors': errors,
        'base_drifts': base_drifts,
        'base_vels': base_vels,
        'arm_qpos': arm_qpos,
        'final_errors': {i: np.mean(errors[i][150:]) for i in range(4)},
        'final_drift': base_drifts[-1],
        'avg_base_vel': np.mean(base_vels[50:]),
    }

# 跑 5 个 seed
seeds = [0, 42, 123, 456, 789]
print(f"跑 {len(seeds)} 次 sanity check（每次 200 步纯 Prior）...")
print("=" * 70)

results = []
for s in seeds:
    print(f"\n[Seed {s}] 运行中...")
    r = run_one_sanity(s)
    results.append(r)
    print(f"  arm0: {r['final_errors'][0]:.1f}° | arm1: {r['final_errors'][1]:.1f}° | "
          f"arm2: {r['final_errors'][2]:.1f}° | arm3: {r['final_errors'][3]:.1f}° | "
          f"基座漂移: {r['final_drift']:.1f}° | 基座角速度: {r['avg_base_vel']:.3f} rad/s")

print("\n" + "=" * 70)
print("汇总统计（100-200步平均）")
print("=" * 70)
for arm in range(4):
    vals = [r['final_errors'][arm] for r in results]
    print(f"arm{arm}: mean={np.mean(vals):.1f}° ± std={np.std(vals):.1f}°  "
          f"min={np.min(vals):.1f}° max={np.max(vals):.1f}°  "
          f"range={np.max(vals)-np.min(vals):.1f}°")

drift_vals = [r['final_drift'] for r in results]
vel_vals = [r['avg_base_vel'] for r in results]
print(f"\n基座漂移: mean={np.mean(drift_vals):.1f}° ± std={np.std(drift_vals):.1f}°  "
      f"range={np.max(drift_vals)-np.min(drift_vals):.1f}°")
print(f"基座角速度: mean={np.mean(vel_vals):.4f} rad/s ± std={np.std(vel_vals):.4f}")

# 关键判断：单 seed 重复性
all_errors = []
for arm in range(4):
    vals = [r['final_errors'][arm] for r in results]
    all_errors.extend(vals)

max_range = max([np.max([r['final_errors'][arm] for r in results]) -
                 np.min([r['final_errors'][arm] for r in results]) for arm in range(4)])

print(f"\n最大跨seed误差范围: {max_range:.1f}°")
if max_range > 20:
    print("⚠️  单seed不可重复：跨seed误差范围 > 20°")
    print("   可能原因：基座漂移 + prior跟不上 + 非凸收敛域")
else:
    print("✅  单seed基本可重复：跨seed误差范围 < 20°")
