#!/usr/bin/env python3
"""
masr_lapp.py — reproduction of Zhang/Cai/Zhao (IFAC 2025) "Deep RL-Based Joint
Control System for Multi-Arm Space Robots" (MASR-LAPP), adapted to our 6-DOF/arm
SpaceRobotQuadArm (paper uses 7-DOF/arm). Graduation-thesis reproduction.

Architecture (paper Fig.2):
  centralized PPO -> desired joint angular velocities qdot_d
       -> integrate -> target joint angles q_d
       -> decentralized PD + nonlinear feedforward:  tau = kp(q_d-q) + kd(qdot_d-qdot) + C*qdot
       -> torque on the 24 arm joints.

This module = the LOW-LEVEL control layer (torque + PD + Cqdot) and its
verification (paper Fig.3a step response). The arm actuators are overridden to
PURE TORQUE at runtime (no shared-XML edit) so we can apply our own PD law.

Reproducibility note: the paper gives NO numerical masses/inertias, PD gains,
target trajectories, or steady-state thresholds. We use our robot's existing
masses and tune PD ourselves (documented as our assumptions).
"""
import os, sys
import numpy as np

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'

ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']
ARM_SUFFIX = ['', '1', '2', '3']     # arm0..arm3


def _arm_joint_names():
    names = []
    for s in ARM_SUFFIX:
        for j in ARM_JOINTS:
            names.append(f'arm:{j}_joint{s}')
    return names                      # 24 joint names, arm-major order


def _arm_actuator_names():
    # actuators are named arm:<joint>_T, _T1, _T2, _T3
    short = {'shoulder_pan': 'shoulder_pan', 'shoulder_lift': 'shoulder_lift',
             'elbow': 'elbow', 'wrist_1': 'wrist_1', 'wrist_2': 'wrist_2', 'wrist_3': 'wrist_3'}
    names = []
    for s in ARM_SUFFIX:
        for j in ARM_JOINTS:
            names.append(f'arm:{short[j]}_T{s}')
    return names


class MASRControl:
    """Torque + PD + nonlinear-feedforward low-level controller for the 24 arm joints."""

    def __init__(self, sim, kp=None, kd=None):
        self.sim = sim
        m = sim.model
        jn = _arm_joint_names()
        an = _arm_actuator_names()
        self.qadr = np.array([m.jnt_qposadr[m.joint_name2id(n)] for n in jn])   # 24 qpos addrs
        self.vadr = np.array([m.jnt_dofadr[m.joint_name2id(n)] for n in jn])    # 24 qvel/dof addrs
        self.act_ids = np.array([m.actuator_name2id(n) for n in an])           # 24 actuator ids
        self.forcerange = m.actuator_forcerange[self.act_ids].copy()           # (24,2) torque limits
        # per-joint PD gains (shoulder/elbow stiffer than wrist), tuned for a soft,
        # well-damped response (~0.34s 90% rise, <0.5% overshoot, sse≈0). The paper's
        # 1.5s rise is NOT reproducible (it gives no masses; our links are lighter) —
        # we match its QUALITATIVE behavior (critically damped, near-zero sse) instead.
        if kp is None:
            kp = np.array([0.75, 0.75, 0.5, 0.2, 0.2, 0.2] * 4, float)
        if kd is None:
            kd = np.array([2.4, 2.4, 1.7, 0.85, 0.85, 0.85] * 4, float)
        self.kp = np.asarray(kp, float); self.kd = np.asarray(kd, float)
        self._set_torque_mode()

    def _set_torque_mode(self):
        """Override the 24 arm actuators to pure torque: force = ctrl (gain=1, bias=0)."""
        m = self.sim.model
        for aid in self.act_ids:
            m.actuator_gainprm[aid][:] = 0.0; m.actuator_gainprm[aid][0] = 1.0
            m.actuator_biasprm[aid][:] = 0.0
            m.actuator_ctrllimited[aid] = 0          # control limit off; we clip to forcerange
        self.sim.forward()

    def q(self):
        return self.sim.data.qpos[self.qadr].copy()

    def qd(self):
        return self.sim.data.qvel[self.vadr].copy()

    def pd_torque(self, q_des, qdot_des=None):
        """tau = kp(q_des-q) + kd(qdot_des-qdot) + C*qdot   (C*qdot = MuJoCo qfrc_bias, no gravity)."""
        if qdot_des is None:
            qdot_des = np.zeros(24)
        q = self.q(); qdot = self.qd()
        cbias = self.sim.data.qfrc_bias[self.vadr]            # Coriolis+centrifugal(+gravity if any)
        tau = self.kp * (q_des - q) + self.kd * (qdot_des - qdot) + cbias
        return np.clip(tau, self.forcerange[:, 0], self.forcerange[:, 1])

    def apply(self, q_des, qdot_des=None):
        """Compute PD torque and write it into the 24 arm actuator ctrl slots."""
        tau = self.pd_torque(q_des, qdot_des)
        self.sim.data.ctrl[self.act_ids] = tau
        return tau


# ── verification: reproduce paper Fig.3(a) step response ──────────────────
def _verify_step_response():
    os.chdir(_WT)
    for p in [os.path.join(_WT, 'utils'), os.path.join(_WT, 'RL_algorithms', 'Torch', 'MARL_SAC'), _WT]:
        sys.path.insert(0, p)
    import gym
    import SpaceRobotEnv  # noqa
    try:
        env = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        env = gym.make('SpaceRobotQuadArm-v0')
    u = env.unwrapped
    u.reset()
    ctrl = MASRControl(u.sim)
    dt = u.sim.model.opt.timestep * u.sim.model.nsubsteps if hasattr(u.sim.model, 'nsubsteps') else u.sim.model.opt.timestep
    q0 = ctrl.q()
    # step target: arm0 elbow (joint idx 2) +0.5 rad, hold all others
    q_des = q0.copy(); ji = 2; q_des[ji] += 0.5
    traj = []
    nsteps = 400
    for k in range(nsteps):
        ctrl.apply(q_des)
        u.sim.step()
        traj.append(ctrl.q()[ji])
    traj = np.array(traj); target = q_des[ji]; start = q0[ji]
    rise = target - start
    # time to 90% rise
    thr = start + 0.9 * rise
    idx90 = np.argmax(traj >= thr) if (traj >= thr).any() else -1
    t90 = idx90 * (u.sim.model.opt.timestep) if idx90 >= 0 else float('nan')
    sse = abs(traj[-1] - target)
    overshoot = (traj.max() - target) / abs(rise) if rise != 0 else 0.0
    print(f"step-response (arm0 elbow, +0.5 rad):")
    print(f"  sim dt(step)={u.sim.model.opt.timestep}s  steps={nsteps}")
    print(f"  90% rise time ~ {t90:.3f}s   steady-state err = {sse:.4f} rad   overshoot = {overshoot*100:.1f}%")
    print(f"  paper Fig.3a targets: 90% rise ~1.5s, sse<0.02 rad")
    print(f"  final q={traj[-1]:.4f}  target={target:.4f}")


if __name__ == '__main__':
    _verify_step_response()
