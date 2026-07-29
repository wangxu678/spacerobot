#!/usr/bin/env python3
"""
Unified experiment runner for free-floating multi-arm despin capture.
Usage:
  python experiment_runner.py --config single --d 0.0 --omega 0.10 --phase0 140 --seed 0
  python experiment_runner.py --batch exp1  # batch run all Experiment 1 conditions
"""
import numpy as np, mujoco, sys, os, json, argparse, csv, time as time_mod
os.chdir(os.path.dirname(__file__))
sys.path.insert(0, '.')
import gate_a_reachability as G, gate_bc_dynamics as BC
G.JOINT_SUFFIX['arm0'] = ''; G.JOINT_SUFFIX['arm1'] = '1'
G.JOINT_SUFFIX['arm2'] = '2'; G.JOINT_SUFFIX['arm3'] = '3'  # aliases
# map to what gate_a_reachability expects
G.JOINT_SUFFIX['arm3'] = '2'; G.JOINT_SUFFIX['arm4'] = '3'

# ── fixed model params ──
G.TARGET_CENTER = np.array([0.95, 0.0, 3.92])
DOCK_Z = 0.35; BOARD_TOP = 0.34; PAD_R = 0.03
GAP_CONTACT = DOCK_Z - (BOARD_TOP + PAD_R)  # -0.02
STANDOFF = 0.10
descent_range = STANDOFF - GAP_CONTACT  # 0.12

# ── control params ──
KP = 12.0; KD = 1.0; K_NULL = 1.0; DLS_LAMB = 0.05
DESCENT_SPEED = 0.012; DESCENT_SLOW = 0.003; SLOW_THRESH = 0.015
K_ADM = 150.0; D_ADM = 25.0; F_BIAS = 8.0; ADM_THRESH = 0.03
COUPLE_GAIN = 15.0; TAU_MAX = 15.0  # 3-axis despin couple
# Reaction wheel
RW_KP = 50.0; RW_KD = 20.0; RW_MAX = 10.0  # Nm, max RW torque
HZ = 500; SIM_S = 25.0
LATCH_FREEZE_THRESH = 0.0  # latch when pad touches plate surface

S_IDLE = 0; S_APPROACH = 1; S_LATCHED = 2

# ── dock sites for eccentricity sweep ──
DOCK_SITES_POS = {
    0.00: "dock_y0",
    0.05: "dock_y5p",
    0.10: "dock_y10p",
    0.15: "dock_y15p",
    0.18: "dock_y18p",
}
DOCK_SITES_NEG = {
    0.00: "dock_y0",
    0.05: "dock_y5n",
    0.10: "dock_y10n",
    0.15: "dock_y15n",
    0.18: "dock_y18n",
}


def cf(model, data, pad_name, plate_name):
    """Contact force between two named geoms."""
    p1id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
    p2id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, plate_name)
    total = 0.0
    for i in range(data.ncon):
        c = data.contact[i]; f6 = np.zeros(6)
        if {c.geom1, c.geom2} == {p1id, p2id}:
            mujoco.mj_contactForce(model, data, i, f6)
            total += np.linalg.norm(f6[:3])
    return total


def omega_for_nutation(theta_deg, omega_mag, Is=15.0, It=30.0):
    """Convert nutation angle (deg) + total |ω| to body-frame angular velocity.
    Axisymmetric body: z=spin axis (Is), x,y=transverse (It)."""
    th = np.radians(theta_deg)
    ratio = (Is / It) * np.tan(th)
    ws = omega_mag / np.sqrt(1 + ratio**2)
    wt = ws * ratio
    return np.array([wt, 0.0, ws])


def quat_to_angle(q_wxyz):
    """Convert quaternion (w,x,y,z) to rotation angle in radians."""
    w = np.clip(abs(q_wxyz[0]), 0.0, 1.0)
    return 2.0 * np.arccos(w)


def quat_mult(q1, q2):
    """Multiply two quaternions (wxyz). q1 ⊗ q2."""
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def quat_inv(q):
    """Inverse of unit quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


class ExperimentRunner:
    def __init__(self, config='single', d=0.0, omega=0.10, phase0=140, seed=0,
                 use_rw=True, nutation_deg=0.0):
        """nutation_deg: 0=pure spin, >0=nutation angle (target must have unequal inertia)"""
        self.config = config
        self.d = d
        self.omega0 = omega
        self.phase0 = phase0
        self.use_rw = False  # OFF: measure raw base disturbance
        self.nutation_deg = nutation_deg

        # Select dock site: arm3→negative y, arm4→positive y
        d_key = min(DOCK_SITES_POS.keys(), key=lambda k: abs(k - d))
        self.d_actual = d_key
        self.dock_name3 = DOCK_SITES_NEG[d_key]  # arm3→neg y
        self.dock_name4 = DOCK_SITES_POS[d_key]  # arm4→pos y

        self._init_model()
        self._init_metrics()

    def _init_model(self):
        self.model, self.data = G.load()
        m, d = self.model, self.data

        # Arm info
        self.a0 = G.arm_joint_info(m, 'arm0'); self.a1 = G.arm_joint_info(m, 'arm1')
        self.a3 = G.arm_joint_info(m, 'arm3'); self.a4 = G.arm_joint_info(m, 'arm4')
        self.ds0 = [j['dadr'] for j in self.a0]; self.ds1 = [j['dadr'] for j in self.a1]
        self.ds3 = [j['dadr'] for j in self.a3]; self.ds4 = [j['dadr'] for j in self.a4]

        # Actuator indices
        stem = 'arm:{}_T{}'
        self.ac0 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, stem.format(s, '')) for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
        self.ac1 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, stem.format(s, '1')) for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
        self.ac3 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, stem.format(s, '2')) for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
        self.ac4 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, stem.format(s, '3')) for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]

        # Joint addresses
        self.tq, self.td, _ = G.joint_qadr(m, 'targetsat:joint')
        _, self.bd, _ = G.joint_qadr(m, 'chasersat:joint')
        self.bd6 = list(range(self.bd, self.bd + 6))

        # Body IDs
        self.tip3 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame2')
        self.tip4 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame3')
        self.target_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')
        # Target body-frame inertia for |H| tracking (MuJoCo 2.1: diagonal only)
        ib = m.body_inertia[self.target_id]  # (Ixx, Iyy, Izz)
        self.I_body_target = np.diag(ib)

        # Latch IDs
        self.e3 = BC.eq_id(m, "latch3")
        self.e4 = BC.eq_id(m, "latch4")

        # Compute dock_T: arm3→y=-d, arm4→y=+d (v45-compatible)
        self.dk3T = np.array([0., -self.d_actual, DOCK_Z])
        if self.config == 'dual':
            d4_val = self.d_actual  # symmetric magnitude, sign handled by dk4T
            self.dk4T = np.array([0., d4_val, DOCK_Z])
        else:
            self.dk4T = np.array([0., 0.18, DOCK_Z])  # not used
        self.nT = np.array([0., 0., 1.])
        self.q_seed = np.radians([0, -90, 90, -90, -90, 0])

    def _init_metrics(self):
        self.metrics = {
            'config': self.config,
            'd_nominal': self.d,
            'd_actual': self.d_actual,
            'omega0': self.omega0,
            'nutation_deg': self.nutation_deg,
            'phase0': self.phase0,
            'latched': False,
            't_latch': None,
            'phase_latch': None,
            'wz_target_final': None,
            'wx_target_initial': None, 'wy_target_initial': None, 'wz_target_initial': None,
            'wx_target_final': None, 'wy_target_final': None,
            'H_initial': None, 'H_final': None,
            'F_contact_peak_N': 0.0, 'F_couple_peak_N': 0.0,
            'wz_base_final': None,
            't_settle': None,
            'dtheta_base_max_deg': 0.0,
            'phi_nut_max_deg': 0.0,
            'drift_target_cm': 0.0,
            'tau_peak_Nm': 0.0,
            'success': False,
            'n_steps': 0,
        }

    def run(self):
        m, d = self.model, self.data
        nT, q_seed = self.nT, self.q_seed

        # ── reset & init ──
        mujoco.mj_resetData(m, d)
        G.set_target_pose(m, d, G.TARGET_CENTER,
                          G.quat_about_axis(G.SPIN_AXIS, np.radians(self.phase0)))
        mujoco.mj_forward(m, d)
        rw = d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3, 3)
        tc = d.xpos[self.target_id].copy()
        self.p0_target = tc.copy()
        # Initial base attitude
        self.q0_base = d.qpos[self.bd + 3:self.bd + 7].copy()
        # Initial target spin axis
        self.w0 = d.qvel[self.td + 3:self.td + 6].copy()
        self.w0_hat = self.w0 / max(np.linalg.norm(self.w0), 1e-10)

        # ── IK both docking arms to hover ──
        # Arm3: dock at negative y (or center)
        dk3_w = G.site_world_pos(m, d, self.dock_name3)
        for kk in range(6): d.qpos[self.a3[kk]['qadr']] = q_seed[kk]
        G.ik_position(m, d, self.a3, G.EE_BODIES['arm3'], dk3_w + np.array([0, 0, STANDOFF]))

        if self.config == 'dual':
            dk4_w = G.site_world_pos(m, d, self.dock_name4)
            for kk in range(6): d.qpos[self.a4[kk]['qadr']] = q_seed[kk]
            G.ik_position(m, d, self.a4, G.EE_BODIES['arm4'], dk4_w + np.array([0, 0, STANDOFF]))
        else:
            # Arm4 stays folded at home
            for kk in range(6): d.qpos[self.a4[kk]['qadr']] = 0.0

        # Side arms (arm0/arm1) stay folded
        for k in range(6):
            d.qpos[self.a0[k]['qadr']] = 0.0
            d.qpos[self.a1[k]['qadr']] = 0.0

        mujoco.mj_forward(m, d)
        self.qref3 = np.array([d.qpos[j['qadr']] for j in self.a3])
        self.qref4 = np.array([d.qpos[j['qadr']] for j in self.a4])
        if self.nutation_deg > 0.1:
            d.qvel[self.td + 3:self.td + 6] = omega_for_nutation(
                self.nutation_deg, self.omega0)
        else:
            d.qvel[self.td + 3:self.td + 6] = G.SPIN_AXIS * self.omega0

        # Record initial 3-axis ω and |H|
        w_init = d.qvel[self.td + 3:self.td + 6].copy()
        self.metrics['wx_target_initial'] = float(w_init[0])
        self.metrics['wy_target_initial'] = float(w_init[1])
        self.metrics['wz_target_initial'] = float(w_init[2])
        R0 = d.xmat[self.target_id].reshape(3, 3)
        Iw0 = R0 @ self.I_body_target @ R0.T
        self.metrics['H_initial'] = float(np.linalg.norm(Iw0 @ w_init))

        sub = int(round(1.0 / HZ / m.opt.timestep))
        steps = int(SIM_S * HZ)

        s3 = S_IDLE; s4 = S_IDLE
        cs3 = cs4 = None; tl3 = tl4 = 0.
        dfrac3 = dfrac4 = 0.
        latched3 = False; latched4 = False
        t_settle_recorded = False

        for k in range(steps):
            t = k / HZ
            rw = d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3, 3)
            tc = d.xpos[self.target_id].copy()
            om = d.qvel[self.td + 3:self.td + 6].copy()
            d.ctrl[:] = 0.0; d.qfrc_applied[:] = 0.0

            F3 = cf(m, d, 'pad2', 'plate_top')
            F4 = cf(m, d, 'pad3', 'plate_top') if self.config == 'dual' else 0.0
            if F3 > self.metrics['F_contact_peak_N']:
                self.metrics['F_contact_peak_N'] = float(F3)
            if F4 > self.metrics['F_contact_peak_N']:
                self.metrics['F_contact_peak_N'] = float(F4)

            # both condition: dock must be on arm3's side (+y for d>0)
            if abs(self.d_actual) < 0.01:
                both = True  # center dock always reachable
            else:
                both = (tc + rw @ self.dk3T)[1] > tc[1]
            if self.config == 'dual' and abs(self.d_actual) >= 0.01:
                both = both and (tc + rw @ self.dk4T)[1] < tc[1]

            for (nm, arm, ds, ac, tip, dkT, qref, state, t_last, cs, F, dfrac) in [
                ('arm3', self.a3, self.ds3, self.ac3, self.tip3, self.dk3T, self.qref3, s3, tl3, cs3, F3, dfrac3),
                ('arm4', self.a4, self.ds4, self.ac4, self.tip4, self.dk4T, self.qref4, s4, tl4, cs4, F4, dfrac4)]:

                if self.config == 'single' and nm == 'arm4':
                    # Hold arm4 at home
                    q4 = np.array([d.qpos[j['qadr']] for j in self.a4])
                    d.ctrl[ac] = np.clip(-5.0 * q4 - 2.0 * d.qvel[ds], -2, 2)
                    continue

                J, ee_world = BC.arm_ee_gjm(m, d, G.EE_BODIES[nm], ds, self.bd6)
                Jf = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, Jf, None, tip)
                ev_w = Jf @ d.qvel  # world-frame EE velocity
                # World-frame approach: use actual target z-axis as plate normal
                n_world = rw @ np.array([0., 0., 1.])  # target z-axis in world
                dk_world = tc + rw @ dkT  # dock point in world
                perr_world = dk_world - ee_world
                gap = np.dot(perr_world, n_world)
                gap_board = gap - GAP_CONTACT
                dxy = np.linalg.norm(perr_world - gap * n_world)

                if state == S_IDLE and cs is None and t > 0.3 and dxy < 0.05 and np.linalg.norm(ev_w) < 0.05 and both:
                    cs = t; state = S_APPROACH; dfrac = 0.0

                if state == S_APPROACH and both:
                    ga = abs(gap_board)
                    spd = DESCENT_SLOW if ga < SLOW_THRESH else DESCENT_SPEED
                    dfrac = min(1.0, dfrac + (1.0 / HZ) * spd / descent_range)
                target_gap = STANDOFF - dfrac * descent_range

                is_latched = (nm == 'arm3' and latched3) or (nm == 'arm4' and latched4)
                if not is_latched:
                    ga = abs(gap_board)
                    if ga < ADM_THRESH:
                        # Admittance near plate: gentle force, no bounce
                        setpoint_world = dk_world + target_gap * n_world
                        err_world = setpoint_world - ee_world
                        F_adm = K_ADM * err_world + D_ADM * (-ev_w) + np.array([0., 0., -F_BIAS])
                        d.ctrl[ac] = np.clip(J.T @ F_adm, -3.0, 3.0)
                    else:
                        # Velocity servo: approach from distance
                        setpoint_world = dk_world + target_gap * n_world
                        err_world = setpoint_world - ee_world
                        v_des_world = KP * err_world + KD * (-ev_w)
                        v_des_world += np.cross(om, ee_world - tc)
                        JJt = J @ J.T + DLS_LAMB ** 2 * np.eye(3)
                        Jp = J.T @ np.linalg.inv(JJt)
                        qt = Jp @ v_des_world
                        if state == S_IDLE:
                            qn = np.zeros(6); qnow = np.array([d.qpos[j['qadr']] for j in arm])
                            qn[0] = K_NULL * (qref[0] - qnow[0])
                            qn[1] = K_NULL * (qref[1] - qnow[1])
                            qt = qt + (np.eye(6) - Jp @ J) @ qn
                        d.ctrl[ac] = np.clip(qt, -2, 2)
                else:
                    d.ctrl[ac] = 0.0

                if nm == 'arm3':
                    cs3 = cs; s3 = state; tl3 = t_last; dfrac3 = dfrac
                else:
                    cs4 = cs; s4 = state; tl4 = t_last; dfrac4 = dfrac

            # Handle side arms (arm0/arm1): hold folded for now
            for ac in [self.ac0, self.ac1]:
                d.ctrl[ac] = 0.0

            # ── Per-arm sequential latch activation (world-frame) ──
            n_world = rw @ np.array([0., 0., 1.])
            gb3 = (np.dot((tc + rw @ self.dk3T) - d.xpos[self.tip3], n_world) - GAP_CONTACT)
            if self.config == 'dual':
                gb4 = (np.dot((tc + rw @ self.dk4T) - d.xpos[self.tip4], n_world) - GAP_CONTACT)
            else:
                gb4 = -999

            # Arm3 latch (single or first in dual)
            if not latched3 and gb3 >= LATCH_FREEZE_THRESH and s3 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e3, "tip_frame2", "targetsat")
                m.eq_active[self.e3] = 1
                latched3 = True; s3 = S_LATCHED
                if not self.metrics['latched']:
                    self.metrics['latched'] = True
                    self.metrics['t_latch'] = float(t)
                    self.metrics['phase_latch'] = float(np.degrees(
                        2 * np.arctan2(d.qpos[self.tq + 6], d.qpos[self.tq + 3])) % 360)

            # Arm4 latch (dual: second arm, sequential)
            if self.config == 'dual' and not latched4 and gb4 >= LATCH_FREEZE_THRESH and s4 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e4, "tip_frame3", "targetsat")
                m.eq_active[self.e4] = 1
                latched4 = True; s4 = S_LATCHED

            # ── 3-axis force couple (minimum-norm pseudoinverse) ──
            if latched3 or latched4:
                tau_des = -COUPLE_GAIN * om
                tau_des = np.clip(tau_des, -TAU_MAX, TAU_MAX)
                # Collect latched arms
                arm_info = []
                if latched3:
                    J3c, ee3c = BC.arm_ee_gjm(m, d, G.EE_BODIES['arm3'], self.ds3, self.bd6)
                    arm_info.append((J3c, ee3c - tc, self.ds3))
                if latched4:
                    J4c, ee4c = BC.arm_ee_gjm(m, d, G.EE_BODIES['arm4'], self.ds4, self.bd6)
                    arm_info.append((J4c, ee4c - tc, self.ds4))
                n = len(arm_info)
                # Coupling matrix A: 3 × 3n,  [r]× for each arm
                A = np.zeros((3, 3 * n))
                for i, (_, r, _) in enumerate(arm_info):
                    rx, ry, rz = r
                    A[:, 3*i:3*(i+1)] = np.array(
                        [[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
                # Minimum-norm force solution: F = Aᵀ(AAᵀ+λI)⁻¹ τ
                AAT = A @ A.T
                lam_reg = 1e-6
                F_all = A.T @ np.linalg.solve(AAT + lam_reg * np.eye(3), tau_des)
                for i, (Jc, _, ds) in enumerate(arm_info):
                    Fi = F_all[3*i:3*(i+1)]
                    fi_norm = float(np.linalg.norm(Fi))
                    if fi_norm > self.metrics['F_couple_peak_N']:
                        self.metrics['F_couple_peak_N'] = fi_norm
                    d.qfrc_applied[ds] += Jc.T @ Fi

            # ── Reaction wheel (base stabilization) ──
            if self.use_rw:
                base_wz = d.qvel[self.bd + 5]
                base_q = d.qpos[self.bd + 3:self.bd + 7]
                w, x, y_q, z_ = base_q
                yaw = np.arctan2(2 * (w * z_ + x * y_q), 1 - 2 * (y_q * y_q + z_ * z_))
                tau_rw = np.clip(-RW_KP * yaw - RW_KD * base_wz, -RW_MAX, +RW_MAX)
                d.qfrc_applied[self.bd + 5] += tau_rw

            mujoco.mj_step(m, d, nstep=sub)

            # ── Metrics update ──
            wz_tgt = d.qvel[self.td + 5]
            wz_base = d.qvel[self.bd + 5]

            # Settle time
            if not t_settle_recorded and (latched3 or latched4) and abs(wz_tgt) < 0.01:
                self.metrics['t_settle'] = float(t)
                t_settle_recorded = True

            # Base attitude drift
            q_now = d.qpos[self.bd + 3:self.bd + 7].copy()
            q_rel = quat_mult(q_now, quat_inv(self.q0_base))
            angle = np.degrees(quat_to_angle(q_rel))
            if angle > self.metrics['dtheta_base_max_deg']:
                self.metrics['dtheta_base_max_deg'] = float(angle)

            # Target nutation angle
            w_now = d.qvel[self.td + 3:self.td + 6].copy()
            w_norm = np.linalg.norm(w_now)
            if w_norm > 1e-10:
                phi = np.degrees(np.arccos(np.clip(
                    np.dot(w_now, self.w0_hat) / w_norm, -1.0, 1.0)))
                if phi > self.metrics['phi_nut_max_deg']:
                    self.metrics['phi_nut_max_deg'] = float(phi)

            # Peak joint torque
            for ds_list in [self.ds3, self.ds4]:
                for dof in ds_list:
                    abs_tau = abs(d.qfrc_applied[dof])
                    if abs_tau > self.metrics['tau_peak_Nm']:
                        self.metrics['tau_peak_Nm'] = float(abs_tau)

            self.metrics['n_steps'] = k

        # ── Final metrics ──
        w_final = d.qvel[self.td + 3:self.td + 6].copy()
        self.metrics['wx_target_final'] = float(w_final[0])
        self.metrics['wy_target_final'] = float(w_final[1])
        self.metrics['wz_target_final'] = float(w_final[2])
        Rf = d.xmat[self.target_id].reshape(3, 3)
        Iwf = Rf @ self.I_body_target @ Rf.T
        self.metrics['H_final'] = float(np.linalg.norm(Iwf @ w_final))
        self.metrics['wz_base_final'] = float(d.qvel[self.bd + 5])
        drift = np.linalg.norm(d.xpos[self.target_id] - self.p0_target)
        self.metrics['drift_target_cm'] = float(drift * 100)  # cm
        both_latched = latched3 and (latched4 if self.config == 'dual' else True)
        self.metrics['success'] = (both_latched and
                                   abs(self.metrics['wz_target_final']) < 0.01)

        return self.metrics

    def render_video(self, path='experiment_render.mp4', camera='cam_oblique'):
        """Run simulation and save video (reuses run() logic with rendering)."""
        import imageio.v2 as imageio
        m, d = self.model, self.data
        nT, q_seed = self.nT, self.q_seed

        mujoco.mj_resetData(m, d)
        G.set_target_pose(m, d, G.TARGET_CENTER,
                          G.quat_about_axis(G.SPIN_AXIS, np.radians(self.phase0)))
        mujoco.mj_forward(m, d)
        self.p0_target = d.xpos[self.target_id].copy()
        self.q0_base = d.qpos[self.bd + 3:self.bd + 7].copy()
        self.w0 = d.qvel[self.td + 3:self.td + 6].copy()
        self.w0_hat = self.w0 / max(np.linalg.norm(self.w0), 1e-10)

        dk3_w = G.site_world_pos(m, d, self.dock_name3)
        for kk in range(6): d.qpos[self.a3[kk]['qadr']] = q_seed[kk]
        G.ik_position(m, d, self.a3, G.EE_BODIES['arm3'], dk3_w + np.array([0, 0, STANDOFF]))
        if self.config == 'dual':
            dk4_w = G.site_world_pos(m, d, self.dock_name4)
            for kk in range(6): d.qpos[self.a4[kk]['qadr']] = q_seed[kk]
            G.ik_position(m, d, self.a4, G.EE_BODIES['arm4'], dk4_w + np.array([0, 0, STANDOFF]))
        else:
            for kk in range(6): d.qpos[self.a4[kk]['qadr']] = 0.0
        for arm in [self.a0, self.a1]:
            for kk in range(6): d.qpos[arm[kk]['qadr']] = 0.0
        mujoco.mj_forward(m, d)
        self.qref3 = np.array([d.qpos[j['qadr']] for j in self.a3])
        self.qref4 = np.array([d.qpos[j['qadr']] for j in self.a4])
        if self.nutation_deg > 0.1:
            d.qvel[self.td + 3:self.td + 6] = omega_for_nutation(
                self.nutation_deg, self.omega0)
        else:
            d.qvel[self.td + 3:self.td + 6] = G.SPIN_AXIS * self.omega0

        sub = int(round(1.0 / HZ / m.opt.timestep))
        steps = int(SIM_S * HZ)
        ren = mujoco.Renderer(m, height=480, width=640)
        frames = []; render_every = 100

        s3 = S_IDLE; s4 = S_IDLE; cs3 = cs4 = None; tl3 = tl4 = 0.
        dfrac3 = dfrac4 = 0.
        latched3 = False; latched4 = False

        for k in range(steps):
            t = k / HZ
            rw = d.xmat[mujoco.mj_name2id(m, 1, 'targetsat')].reshape(3, 3)
            tc = d.xpos[self.target_id].copy()
            om = d.qvel[self.td + 3:self.td + 6].copy()
            d.ctrl[:] = 0.0; d.qfrc_applied[:] = 0.0
            n_world = rw @ np.array([0., 0., 1.])

            both = True if abs(self.d_actual) < 0.01 else (
                (tc + rw @ self.dk3T)[1] > tc[1])
            if self.config == 'dual' and abs(self.d_actual) >= 0.01:
                both = both and ((tc + rw @ self.dk4T)[1] < tc[1])

            for (nm, arm, ds, ac, tip, dkT, qref, state, t_last, cs, F, dfrac) in [
                ('arm3', self.a3, self.ds3, self.ac3, self.tip3, self.dk3T, self.qref3, s3, tl3, cs3, 0.0, dfrac3),
                ('arm4', self.a4, self.ds4, self.ac4, self.tip4, self.dk4T, self.qref4, s4, tl4, cs4, 0.0, dfrac4)]:

                if self.config == 'single' and nm == 'arm4':
                    q4 = np.array([d.qpos[j['qadr']] for j in self.a4])
                    d.ctrl[ac] = np.clip(-5.0 * q4 - 2.0 * d.qvel[ds], -2, 2)
                    continue

                J, ee_w = BC.arm_ee_gjm(m, d, G.EE_BODIES[nm], ds, self.bd6)
                Jf = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, Jf, None, tip)
                ev_w = Jf @ d.qvel; dk_w = tc + rw @ dkT
                perr_w = dk_w - ee_w; gap = np.dot(perr_w, n_world)
                gap_board = gap - GAP_CONTACT
                dxy = np.linalg.norm(perr_w - gap * n_world)

                if state == S_IDLE and cs is None and t > 0.3 and dxy < 0.05 and np.linalg.norm(ev_w) < 0.05 and both:
                    cs = t; state = S_APPROACH; dfrac = 0.0

                if state == S_APPROACH and both:
                    ga = abs(gap_board)
                    if self.config == 'dual' and ga < DUAL_SLOW_THRESH:
                        spd = DESCENT_SLOW
                    elif self.config == 'dual':
                        spd = DESCENT_SPEED_DUAL
                    else:
                        spd = DESCENT_SPEED_FAST
                    dfrac = min(1.0, dfrac + (1.0 / HZ) * spd / descent_range)
                target_gap = STANDOFF - dfrac * descent_range

                is_latched = (nm == 'arm3' and latched3) or (nm == 'arm4' and latched4)
                if not is_latched:
                    setpoint_w = dk_w + target_gap * n_world
                    err_w = setpoint_w - ee_w
                    vd = KP * err_w + KD * (-ev_w) + np.cross(om, ee_w - tc)
                    JJt = J @ J.T + DLS_LAMB ** 2 * np.eye(3)
                    Jp = J.T @ np.linalg.inv(JJt); qt = Jp @ vd
                    if state == S_IDLE:
                        qn = np.zeros(6); qnow = np.array([d.qpos[j['qadr']] for j in arm])
                        qn[0] = K_NULL * (qref[0] - qnow[0]); qn[1] = K_NULL * (qref[1] - qnow[1])
                        qt = qt + (np.eye(6) - Jp @ J) @ qn
                    d.ctrl[ac] = np.clip(qt, -2, 2)
                else:
                    d.ctrl[ac] = 0.0

                if nm == 'arm3': cs3 = cs; s3 = state; tl3 = t_last; dfrac3 = dfrac
                else: cs4 = cs; s4 = state; tl4 = t_last; dfrac4 = dfrac

            # Latch activation
            gb3 = (np.dot((tc + rw @ self.dk3T) - d.xpos[self.tip3], n_world) - GAP_CONTACT)
            gb4 = (np.dot((tc + rw @ self.dk4T) - d.xpos[self.tip4], n_world) - GAP_CONTACT) if self.config == 'dual' else -999
            if not latched3 and gb3 >= 0 and s3 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e3, "tip_frame2", "targetsat")
                m.eq_active[self.e3] = 1; latched3 = True; s3 = S_LATCHED
            if self.config == 'dual' and not latched4 and gb4 >= 0 and s4 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e4, "tip_frame3", "targetsat")
                m.eq_active[self.e4] = 1; latched4 = True; s4 = S_LATCHED

            # 3-axis force couple (minimum-norm pseudoinverse)
            if latched3 or latched4:
                tau_des = -COUPLE_GAIN * om
                tau_des = np.clip(tau_des, -TAU_MAX, TAU_MAX)
                arm_info_v = []
                if latched3:
                    J3v, ee3v = BC.arm_ee_gjm(m, d, G.EE_BODIES['arm3'], self.ds3, self.bd6)
                    arm_info_v.append((J3v, ee3v - tc, self.ds3))
                if latched4:
                    J4v, ee4v = BC.arm_ee_gjm(m, d, G.EE_BODIES['arm4'], self.ds4, self.bd6)
                    arm_info_v.append((J4v, ee4v - tc, self.ds4))
                nv = len(arm_info_v)
                Av = np.zeros((3, 3 * nv))
                for i, (_, rv, _) in enumerate(arm_info_v):
                    rx, ry, rz = rv
                    Av[:, 3*i:3*(i+1)] = np.array(
                        [[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
                AATv = Av @ Av.T
                Fv = Av.T @ np.linalg.solve(AATv + 1e-6 * np.eye(3), tau_des)
                for i, (Jv, _, dsv) in enumerate(arm_info_v):
                    d.qfrc_applied[dsv] += Jv.T @ Fv[3*i:3*(i+1)]

            # Side arms
            for ac in [self.ac0, self.ac1]:
                d.ctrl[ac] = 0.0

            mujoco.mj_step(m, d, nstep=sub)
            if k % render_every == 0:
                ren.update_scene(d, camera=camera)
                frames.append(np.ascontiguousarray(ren.render()))

        imageio.mimsave(path, frames, fps=12, macro_block_size=None)
        print(f'wrote {path} ({len(frames)} frames)')
        ren.close()
def run_batch(experiment='exp1', n_phases=1):
    """Batch run for experiments."""
    if experiment == 'exp1':
        # Experiment 1: single arm, scan eccentricity d
        configs = [('single', d) for d in [0.0, 0.05, 0.10, 0.15, 0.18]]
    elif experiment == 'exp2':
        # Experiment 2: dual arm, scan eccentricity d
        configs = [('dual', d) for d in [0.0, 0.05, 0.10, 0.15, 0.18]]
    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    all_results = []
    for config, d in configs:
        for i_phase in range(n_phases):
            # Pick phase: for off-center single arm, start when dock is on arm3's side
            if abs(d) > 0.01:
                phase0 = (140 + i_phase * 360 // n_phases) % 360  # cos<0, dock on correct side
            else:
                phase0 = (0 + i_phase * 360 // n_phases) % 360  # center dock, any phase
            print(f"\n{'='*50}")
            print(f"Running: config={config}, d={d:.2f}, phase0={phase0}°")
            print(f"{'='*50}")

            runner = ExperimentRunner(
                config=config, d=d, omega=0.10, phase0=phase0,
                use_rw=True)
            metrics = runner.run()

            # Print key metrics
            print(f"  latched={metrics['latched']} t_latch={metrics['t_latch']}")
            print(f"  wz_tgt_final={metrics['wz_target_final']:+.4f}  wz_base_final={metrics['wz_base_final']:+.4f}")
            print(f"  t_settle={metrics['t_settle']}  success={metrics['success']}")
            print(f"  dtheta_base={metrics['dtheta_base_max_deg']:.1f}°  phi_nut={metrics['phi_nut_max_deg']:.1f}°")
            print(f"  drift={metrics['drift_target_cm']:.1f}cm  tau_peak={metrics['tau_peak_Nm']:.1f}Nm")

            all_results.append(metrics)

    # Save CSV
    csv_path = f'experiment_{experiment}.csv'
    keys = ['config', 'd_nominal', 'd_actual', 'omega0', 'nutation_deg', 'phase0',
            'latched', 't_latch', 'phase_latch',
            'wx_target_initial', 'wy_target_initial', 'wz_target_initial',
            'wx_target_final', 'wy_target_final', 'wz_target_final',
            'H_initial', 'H_final',
            'F_contact_peak_N', 'F_couple_peak_N',
            'wz_base_final', 't_settle',
            'dtheta_base_max_deg', 'phi_nut_max_deg', 'drift_target_cm',
            'tau_peak_Nm', 'success']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved {len(all_results)} results to {csv_path}")
    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='single', choices=['single', 'dual', 'quad'])
    parser.add_argument('--d', type=float, default=0.0)
    parser.add_argument('--omega', type=float, default=0.10)
    parser.add_argument('--phase0', type=float, default=140)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--nutation_deg', type=float, default=0.0)
    parser.add_argument('--batch', default=None, help='exp1, exp2, etc.')
    parser.add_argument('--n_phases', type=int, default=1)
    parser.add_argument('--render', action='store_true', help='Save video of the run')

    args = parser.parse_args()

    if args.batch:
        run_batch(experiment=args.batch, n_phases=args.n_phases)
    else:
        runner = ExperimentRunner(
            config=args.config, d=args.d, omega=args.omega,
            phase0=args.phase0, seed=args.seed, use_rw=True,
            nutation_deg=args.nutation_deg)
        if args.render:
            runner.render_video('experiment_render.mp4')
        else:
            metrics = runner.run()
            print(json.dumps(metrics, indent=2, default=float))
