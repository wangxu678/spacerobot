#!/usr/bin/env python3
"""
TumblingCaptureWrapper — rotating-target capture on top of SpaceRobotQuadArm,
WITHOUT editing the 1100-line env. Supports DUAL-arm (side arms 0,1 -> dock
points) and FOUR-arm (also top arms 2,3 -> repair points) capture.

Each episode: reset base env, give targetsat an initial angular velocity (omega
from omega_range about `axis`), track the capture sites (attached to the target
body -> co-rotate) as goals, keep env.goal* and env._goal_vpoints updated so the
109-D obs exposes goal pose + goal velocity.

Reward (Wei 2025 style): R = w_pos*Rpos + w_ori*Rori + w_relvel*Rrelvel
                              + w_base*Rbase + w_manip*Rmanip  (+ capture bonus)
Success = instantaneous clean window: ALL active arms within D_TOL position AND
V_TOL relative speed at the same step (NOT a sustained hold).
"""
from __future__ import annotations
import numpy as np
import gym

ALL_TIPS = ("tip_frame", "tip_frame1", "tip_frame2", "tip_frame3")
ALL_WRIST = ("wrist_3_link", "wrist_3_link1", "wrist_3_link2", "wrist_3_link3")
ALL_TOOLAX = (1, 1, 2, 2)                                          # env TOOL_AXIS_INDICES
ALL_SITES = ("dock_left", "dock_right", "repair_point1", "repair_point2")  # arm0,1,2,3
D_TOL, V_TOL = 0.05, 0.05
CAPTURE_BONUS = 10.0


class TumblingCaptureWrapper(gym.Wrapper):
    def __init__(self, env, omega_range=(0.10, 0.20), axis=(0.0, 0.0, 1.0),
                 w_pos=1.0, w_ori=0.3, w_relvel=0.5, w_base=0.1, w_manip=0.05,
                 relvel_gate=0.15, axis_random=False, four_arm=False):
        super().__init__(env)
        self.u = env.unwrapped
        self.omega_range = omega_range
        self.axis_random = axis_random
        self.axis = np.asarray(axis, float); self.axis /= (np.linalg.norm(self.axis) + 1e-9)
        self.w = dict(pos=w_pos, ori=w_ori, relvel=w_relvel, base=w_base, manip=w_manip)
        self.relvel_gate = relvel_gate
        self.four_arm = four_arm
        self.arms = (0, 1, 2, 3) if four_arm else (0, 1)           # active arms
        self._w = np.zeros(3)
        tj = self.u.sim.model.joint_name2id("targetsat:joint")
        self._t_dofadr = self.u.sim.model.jnt_dofadr[tj]
        try:
            from quad_arm_gjm_prior import QuadArmGJMPrior
            self._prior = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode="momentum")
        except Exception:
            self._prior = None

    def _site(self, name):
        return self.u.sim.data.get_site_xpos(name).copy()

    def _update_goals(self):
        tc = self.u.sim.data.get_body_xpos("targetsat").copy()
        sites = [self._site(ALL_SITES[a]) for a in range(4)]
        vsite = [np.cross(self._w, sites[a] - tc) for a in range(4)]
        self.u.goal, self.u.goal1, self.u.goal2, self.u.goal3 = sites[0], sites[1], sites[2], sites[3]
        vp = np.zeros((4, 3))
        for a in range(4):
            vp[a] = vsite[a]
        self.u._goal_vpoints = vp
        return sites, vsite

    def _ori_err(self, arm, site):
        tip = self.u.sim.data.get_body_xpos(ALL_TIPS[arm])
        wm = self.u.sim.data.get_body_xmat(ALL_WRIST[arm]).reshape(3, 3)
        ta = wm[:, ALL_TOOLAX[arm]]
        dvec = site - tip; n = np.linalg.norm(dvec)
        return 0.0 if n < 1e-6 else 1.0 - abs(float(np.clip(np.dot(ta, dvec / n), -1, 1)))

    def reset(self, omega=None, **kw):
        self.u.reset()
        self.u._ori_consecutive_steps = {i: 0 for i in range(4)}
        om = float(np.random.uniform(*self.omega_range)) if omega is None else float(omega)
        if self.axis_random:
            v = np.random.randn(3); self.axis = v / (np.linalg.norm(v) + 1e-9)
        self._w = om * self.axis
        self.u.sim.data.qvel[self._t_dofadr + 3:self._t_dofadr + 6] = self._w
        self.u.sim.forward()
        self._update_goals()
        self._omega = om
        self._base_att0 = self.u.sim.data.get_body_xquat("chasersat").copy()
        self._base_pos0 = self.u.sim.data.get_body_xpos("chasersat").copy()
        return self.u._get_obs()

    def step(self, action):
        action = np.asarray(action, float).copy()
        for a in range(4):                                   # lock arms not in self.arms
            if a not in self.arms:
                action[a * 6:a * 6 + 6] = 0.0
        self.u.step(action)
        sites, vsite = self._update_goals()
        obs = self.u._get_obs()["observation"]
        arms = self.arms
        d = np.array([np.linalg.norm(self.u.sim.data.get_body_xpos(ALL_TIPS[a]) - sites[a]) for a in arms])
        vmis = np.array([np.linalg.norm(self.u.sim.data.get_body_xvelp(ALL_TIPS[a]) - vsite[a]) for a in arms])
        e_ori = np.array([self._ori_err(a, sites[a]) for a in arms])
        bq = self.u.sim.data.get_body_xquat("chasersat"); bp = self.u.sim.data.get_body_xpos("chasersat")
        att = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(bq / np.linalg.norm(bq),
                                                                 self._base_att0 / np.linalg.norm(self._base_att0)))))))
        drift = float(np.linalg.norm(bp - self._base_pos0))
        if self.w["manip"] > 0 and self._prior is not None:
            cond = np.mean([self._prior.compute_gjm_condition(self.u.sim, a) for a in arms])
        else:
            cond = 0.0
        r_pos = -d.mean(); r_ori = -e_ori.mean()
        r_relvel = -(vmis * (d < self.relvel_gate)).mean()
        r_base = -(att / 10.0 + drift / 0.05)
        r_manip = -float(np.clip(cond / 50.0, 0.0, 2.0))
        clean = bool((d < D_TOL).all() and (vmis < V_TOL).all())
        reward = (self.w["pos"] * r_pos + self.w["ori"] * r_ori + self.w["relvel"] * r_relvel +
                  self.w["base"] * r_base + self.w["manip"] * r_manip + (CAPTURE_BONUS if clean else 0.0))
        info = dict(d=d, vmis=vmis, e_ori=e_ori, clean=clean, omega=self._omega,
                    d_mean=float(d.mean()), vmis_mean=float(vmis.mean()), e_ori_mean=float(e_ori.mean()),
                    base_att_deg=att, base_drift_m=drift, gjm_cond=float(cond), n_arms=len(arms),
                    r_terms=dict(pos=r_pos, ori=r_ori, relvel=r_relvel, base=r_base, manip=r_manip))
        info['reward_dict'] = {
            'd0': float(d[0]), 'd1': float(d[1]),
            'success_docking_relaxed': float(clean),
            'success_hold_docking_relaxed': float(clean),
            'max_hold_docking_relaxed_steps': 0.0,
        }
        return obs, float(reward), clean, info

    def current_goals(self):
        return np.array([self.u.goal, self.u.goal1, self.u.goal2, self.u.goal3])
