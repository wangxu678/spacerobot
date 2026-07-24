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
DESCENT_SPEED = 0.012          # unified: same approach speed for single/dual
DESCENT_SLOW = 0.003           # final approach for all configs
SLOW_THRESH = 0.015            # slow descent within 1.5cm of plate
COUPLE_GAIN = 15.0; TAU_MAX = 15.0; NUT_GAIN = 5.0  # 3-axis despin
# Admittance control (switched near plate to avoid velocity-servo bounce)
K_ADM = 150.0; D_ADM = 25.0; F_BIAS = 8.0; ADM_THRESH = 0.03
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
            't_latch3': None, 't_latch4': None,
            'phase_latch': None,
            't_settle': None, 't_detumble': None,
            'wx_target_final': None, 'wy_target_final': None, 'wz_target_final': None,
            'w_norm_target_final': None,
            'wz_base_final': None,
            'dtheta_base_max_deg': 0.0,
            'phi_nut_max_deg': 0.0,
            'drift_target_cm': 0.0,
            'tau_peak_Nm': 0.0,
            'contact_force_peak_N': 0.0, 'contact_force_mean_N': 0.0,
            'H_target_z_pre': None, 'H_target_z_post': None,
            'H_base_z_pre': None, 'H_base_z_post': None,
            'H_total_z_pre': None, 'H_total_z_post': None,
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
            it = m.body_inertia[self.target_id]
            if abs(it[0] - it[1]) < 1.0:  # axisymmetric
                d.qvel[self.td + 3:self.td + 6] = omega_for_nutation(
                    self.nutation_deg, self.omega0, Is=it[2], It=it[0])
            else:  # triaxial: simple tilt, nutation evolves naturally
                th = np.radians(self.nutation_deg)
                d.qvel[self.td + 3:self.td + 6] = np.array([
                    self.omega0 * np.sin(th), 0.0, self.omega0 * np.cos(th)])
        else:
            d.qvel[self.td + 3:self.td + 6] = G.SPIN_AXIS * self.omega0

        sub = int(round(1.0 / HZ / m.opt.timestep))
        steps = int(SIM_S * HZ)

        s3 = S_IDLE; s4 = S_IDLE
        cs3 = cs4 = None; tl3 = tl4 = 0.
        dfrac3 = dfrac4 = 0.
        latched3 = False; latched4 = False
        t_settle_recorded = False
        H_recorded = False  # latch-time H snapshot

        for k in range(steps):
            t = k / HZ
            rw = d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3, 3)
            tc = d.xpos[self.target_id].copy()
            om = d.qvel[self.td + 3:self.td + 6].copy()
            d.ctrl[:] = 0.0; d.qfrc_applied[:] = 0.0

            F3 = cf(m, d, 'pad2', 'plate_top')
            F4 = cf(m, d, 'pad3', 'plate_top') if self.config == 'dual' else 0.0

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
                        # ADMITTANCE near plate: F = K*err + D*(-vel) + bias → tau = J^T @ F
                        # Gentle constant-force approach — no velocity-servo bounce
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

            # Snapshot H just before first latch
            if not H_recorded and (latched3 or latched4):
                mujoco.mj_subtreeVel(m, d)
                self.metrics['H_target_z_pre'] = float(d.subtree_angmom[self.target_id][2])
                self.metrics['H_base_z_pre'] = float(d.subtree_angmom[mujoco.mj_name2id(m, 1, 'chasersat')][2])
                self.metrics['H_total_z_pre'] = float(d.subtree_angmom[0][2])
                H_recorded = True

            # Arm3 latch (single or first in dual)
            if not latched3 and gb3 >= LATCH_FREEZE_THRESH and s3 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e3, "tip_frame2", "targetsat")
                d.eq_active[self.e3] = 1
                latched3 = True; s3 = S_LATCHED
                self.metrics['t_latch3'] = float(t)
                if not self.metrics['latched']:
                    self.metrics['latched'] = True
                    self.metrics['phase_latch'] = float(np.degrees(
                        2 * np.arctan2(d.qpos[self.tq + 6], d.qpos[self.tq + 3])) % 360)

            # Arm4 latch (dual: second arm, sequential)
            if self.config == 'dual' and not latched4 and gb4 >= LATCH_FREEZE_THRESH and s4 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e4, "tip_frame3", "targetsat")
                d.eq_active[self.e4] = 1
                latched4 = True; s4 = S_LATCHED
                self.metrics['t_latch4'] = float(t)

            # ── Adaptive zero-net-force couple allocation ──
            if latched3 or latched4:
                n_latched = (1 if latched3 else 0) + (1 if latched4 else 0)
                min_rn = 0.02; F_max = 50.0  # max single-arm contact force
                # Desired torque: oppose ω on all 3 axes, priority z > x,y
                tau_d = -COUPLE_GAIN * om  # [τx, τy, τz]
                tau_d = np.clip(tau_d, -TAU_MAX, +TAU_MAX)
                tau_d[2] = np.clip(tau_d[2], -TAU_MAX, +TAU_MAX)  # z gets full authority
                tau_d[0] = np.clip(tau_d[0], -TAU_MAX*0.4, +TAU_MAX*0.4)  # x,y limited
                tau_d[1] = np.clip(tau_d[1], -TAU_MAX*0.4, +TAU_MAX*0.4)

                def apply_adaptive(which, ds, tip):
                    J, ee = BC.arm_ee_gjm(m, d, G.EE_BODIES[which], ds, self.bd6)
                    rv = ee - tc  # world-frame vector from target COM to contact
                    rn = max(np.linalg.norm(rv), min_rn)
                    that_t = np.cross(np.array([0, 0, 1.]), rv / rn)  # tangential dir

                    if n_latched == 2:
                        # TWO arms: use d = r1 - r2 for pure-couple computation
                        # This requires reading the other arm's contact point.
                        # Simplified: use self.d_actual for the lever arm
                        d_vec = rv; d_vec[2] = 0.  # xy projection
                        d_norm_sq = max(np.dot(d_vec, d_vec), min_rn**2)
                        # Zero-net-force couple: F1 = (τz/d²)(ez×d), F2 = -F1
                        Fc_z = (tau_d[2] / (n_latched * d_norm_sq)) * np.cross([0, 0, 1.], d_vec)
                        # Small x/y correction via differential normal (for nutation)
                        sign = +1 if which == 'arm4' else -1
                        d_eff = max(self.d_actual, 0.05)
                        Fc_x = np.array([0., 0., sign * tau_d[0] / (2.0 * d_eff)])
                        Fc_y = np.array([sign * tau_d[1] / (2.0 * d_eff), 0., 0.])
                        Fc = Fc_z + Fc_x + Fc_y
                    else:
                        # ONE arm: scale down, accept net force
                        Fc = (tau_d[2] / (n_latched * rn)) * (-np.sign(rv[1]) * that_t)

                    # Constraint check
                    f_mag = np.linalg.norm(Fc)
                    if f_mag > F_max: Fc *= F_max / f_mag
                    d.qfrc_applied[ds] += J.T @ Fc

                if latched3: apply_adaptive('arm3', self.ds3, self.tip3)
                if latched4: apply_adaptive('arm4', self.ds4, self.tip4)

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

            # Settle time & detumble time
            if not t_settle_recorded and (latched3 or latched4) and abs(wz_tgt) < 0.01:
                self.metrics['t_settle'] = float(t)
                self.metrics['t_detumble'] = float(t) - (self.metrics['t_latch3'] or 0)
                t_settle_recorded = True

            # Contact force tracking
            F_contact = cf(m, d, 'pad2', 'plate_top')
            if self.config == 'dual': F_contact += cf(m, d, 'pad3', 'plate_top')
            if F_contact > self.metrics['contact_force_peak_N']:
                self.metrics['contact_force_peak_N'] = float(F_contact)
            if latched3 or latched4:
                n_contact_steps = k - int((self.metrics['t_latch3'] or 0) * HZ) + 1
                if n_contact_steps > 0:
                    old_mean = self.metrics['contact_force_mean_N']
                    self.metrics['contact_force_mean_N'] = old_mean + (F_contact - old_mean) / n_contact_steps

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
        mujoco.mj_subtreeVel(m, d)
        self.metrics['H_target_z_post'] = float(d.subtree_angmom[self.target_id][2])
        self.metrics['H_base_z_post'] = float(d.subtree_angmom[mujoco.mj_name2id(m, 1, 'chasersat')][2])
        self.metrics['H_total_z_post'] = float(d.subtree_angmom[0][2])

        w_tgt_final = d.qvel[self.td + 3:self.td + 6].copy()
        self.metrics['wx_target_final'] = float(w_tgt_final[0])
        self.metrics['wy_target_final'] = float(w_tgt_final[1])
        self.metrics['wz_target_final'] = float(w_tgt_final[2])
        self.metrics['w_norm_target_final'] = float(np.linalg.norm(w_tgt_final))
        self.metrics['wz_base_final'] = float(d.qvel[self.bd + 5])
        drift = np.linalg.norm(d.xpos[self.target_id] - self.p0_target)
        self.metrics['drift_target_cm'] = float(drift * 100)  # cm
        both_latched = latched3 and (latched4 if self.config == 'dual' else True)
        self.metrics['success'] = (both_latched and
                                   self.metrics['w_norm_target_final'] < 0.01)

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
            it = m.body_inertia[self.target_id]
            if abs(it[0] - it[1]) < 1.0:  # axisymmetric
                d.qvel[self.td + 3:self.td + 6] = omega_for_nutation(
                    self.nutation_deg, self.omega0, Is=it[2], It=it[0])
            else:  # triaxial: simple tilt, nutation evolves naturally
                th = np.radians(self.nutation_deg)
                d.qvel[self.td + 3:self.td + 6] = np.array([
                    self.omega0 * np.sin(th), 0.0, self.omega0 * np.cos(th)])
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
                    spd = DESCENT_SLOW if ga < SLOW_THRESH else DESCENT_SPEED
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
                d.eq_active[self.e3] = 1; latched3 = True; s3 = S_LATCHED
            if self.config == 'dual' and not latched4 and gb4 >= 0 and s4 == S_APPROACH:
                BC.capture_weld_relpose(m, d, self.e4, "tip_frame3", "targetsat")
                d.eq_active[self.e4] = 1; latched4 = True; s4 = S_LATCHED

            # Force couple
            if latched3 or latched4:
                tau_z = np.clip(-COUPLE_GAIN * om[2], -TAU_MAX, +TAU_MAX)
                for (ds, l) in [(self.ds3, latched3), (self.ds4, latched4)]:
                    if not l: continue
                    J2, ee2 = BC.arm_ee_gjm(m, d, G.EE_BODIES['arm3'] if l is latched3 else G.EE_BODIES['arm4'], ds, self.bd6)
                    rv = ee2 - tc; rv[2] = 0.; rn = max(np.linalg.norm(rv), 0.02)
                    that = np.cross(np.array([0, 0, 1.]), rv / rn)
                    Fc = -tau_z / (2.0 * rn) * that
                    d.qfrc_applied[ds] += J2.T @ Fc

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
            print(f"  latched={metrics['latched']} t_latch3={metrics['t_latch3']} t_latch4={metrics['t_latch4']} t_detumble={metrics['t_detumble']}")
            print(f"  wx={metrics['wx_target_final']:+.4f} wy={metrics['wy_target_final']:+.4f} wz={metrics['wz_target_final']:+.4f} |w|={metrics['w_norm_target_final']:.4f}")
            print(f"  t_settle={metrics['t_settle']}  success={metrics['success']}")
            print(f"  dtheta_base={metrics['dtheta_base_max_deg']:.1f}°  drift={metrics['drift_target_cm']:.1f}cm")
            print(f"  H_target: {metrics['H_target_z_pre']:.1f}→{metrics['H_target_z_post']:.1f} Nms  H_base: {metrics['H_base_z_pre']:.1f}→{metrics['H_base_z_post']:.1f}")
            print(f"  H_total pre→post: {metrics['H_total_z_pre']:.1f}→{metrics['H_total_z_post']:.1f}")

            all_results.append(metrics)

    # Save CSV
    csv_path = f'experiment_{experiment}.csv'
    keys = ['config', 'd_nominal', 'd_actual', 'omega0', 'nutation_deg', 'phase0',
            'latched', 't_latch3', 't_latch4', 'phase_latch', 't_settle', 't_detumble',
            'wx_target_final', 'wy_target_final', 'wz_target_final', 'w_norm_target_final',
            'wz_base_final',
            'dtheta_base_max_deg', 'phi_nut_max_deg', 'drift_target_cm',
            'tau_peak_Nm', 'contact_force_peak_N', 'contact_force_mean_N',
            'H_target_z_pre', 'H_target_z_post', 'H_base_z_pre', 'H_base_z_post',
            'H_total_z_pre', 'H_total_z_post', 'success']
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
