# analysis/capture_compare/layout.py  —  filled from probe_env.py actual output
# 侧臂(0,1)各6关节的 qpos / qvel 地址；上臂(2,3)训练中锁定但仍记录
#
# 关节映射依据 (probe_env.py 实测，无歧义):
#   jnt 0  : chasersat:joint   (base free joint, qposadr 0-6, dofadr 0-5)
#   jnt 1-6: arm:*_joint   (无后缀)        -> ARM 0  qpos 7-12   dof 6-11
#   jnt 7-12: arm:*_joint1                  -> ARM 1  qpos 13-18  dof 12-17
#   jnt 13-18: arm:*_joint2                 -> ARM 2  qpos 19-24  dof 18-23
#   jnt 19-24: arm:*_joint3                 -> ARM 3  qpos 25-30  dof 24-29
#   jnt 25 : targetsat:joint  (target free joint, qposadr 31-37, dofadr 30-35)
# 每条臂为连续 6 关节块，顺序 0,1,2,3，由关节名后缀 (无/1/2/3) 唯一确定。
# 每臂 6 关节顺序: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3.

ARM_QPOS_IDX = {
    0: [7, 8, 9, 10, 11, 12],      # jnt_qposadr for jnts 1-6  (arm:*_joint)
    1: [13, 14, 15, 16, 17, 18],   # jnt_qposadr for jnts 7-12 (arm:*_joint1)
    2: [19, 20, 21, 22, 23, 24],   # jnt_qposadr for jnts 13-18(arm:*_joint2)
    3: [25, 26, 27, 28, 29, 30],   # jnt_qposadr for jnts 19-24(arm:*_joint3)
}

ARM_QVEL_IDX = {
    0: [6, 7, 8, 9, 10, 11],       # jnt_dofadr for jnts 1-6
    1: [12, 13, 14, 15, 16, 17],   # jnt_dofadr for jnts 7-12
    2: [18, 19, 20, 21, 22, 23],   # jnt_dofadr for jnts 13-18
    3: [24, 25, 26, 27, 28, 29],   # jnt_dofadr for jnts 19-24
}

NQ = 38   # qpos length (env.u.sim.data.qpos.shape == (38,))
NV = 36   # qvel length (env.u.sim.data.qvel.shape == (36,))

# m.jnt_range[j] for the side-arm joints is [0.0, 0.0] for ALL joints in this
# model (joints are limited=false / free-rotation; range is unset).
# The EFFECTIVE actuated limit comes from the actuator ctrlrange in
# spacerobot_quadarm.xml, NOT jnt_range:
#   shoulder_pan / shoulder_lift / elbow : ctrlrange = (-2.0942, 2.0942) rad
#   wrist_1 / wrist_2 / wrist_3          : ctrlrange = (-3.14,  3.14)  rad
# JOINT_LIMITS below records the ACTUAL m.jnt_range values observed (all 0.0);
# use ACT_CTRLRANGE for meaningful limit lines on joint-angle plots.
JOINT_LIMITS = {
    0: [(0.0, 0.0)] * 6,   # m.jnt_range for arm 0 side-arm joints (all unset)
    1: [(0.0, 0.0)] * 6,   # m.jnt_range for arm 1 side-arm joints (all unset)
}

# Effective per-joint actuator command range (rad), from XML <general> ctrlrange.
# Order matches ARM_*_IDX: pan, lift, elbow, wrist_1, wrist_2, wrist_3.
ACT_CTRLRANGE = {
    0: [(-2.0942, 2.0942), (-2.0942, 2.0942), (-2.0942, 2.0942),
        (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)],
    1: [(-2.0942, 2.0942), (-2.0942, 2.0942), (-2.0942, 2.0942),
        (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)],
}

# info dict keys confirmed present after env.step (sorted):
#   base_att_deg, base_drift_m, clean, d, d_mean, e_ori, e_ori_mean,
#   gjm_cond, hold_ok, omega, r_terms, reward_dict, run_len, vmis, vmis_mean
INFO_KEYS = [
    'base_att_deg', 'base_drift_m', 'clean', 'd', 'd_mean', 'e_ori',
    'e_ori_mean', 'gjm_cond', 'hold_ok', 'omega', 'r_terms', 'reward_dict',
    'run_len', 'vmis', 'vmis_mean',
]
