#!/usr/bin/env python3
"""
Fixed state machine for top-arm socket capture.
Key fixes vs contact_state_machine.py:
  1. CLOSED-LOOP 3D position servo toward a descending setpoint
     (replaces open-loop vT_z=-V_APPROACH that arm4's DLS couldn't track)
  2. both=False → PAUSE descent (don't reset to hover)
  3. Reduced DLS lambda (0.05) to minimize task-space leakage
  4. Null-space bias DISABLED during descent (DLS N is not strictly orthogonal)
  5. Descent speed ramp for gentle contact
"""
import numpy as np, mujoco, imageio.v2 as imageio, csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import gate_a_reachability as G, gate_bc_dynamics as BC
G.JOINT_SUFFIX['arm1'] = ''; G.JOINT_SUFFIX['arm2'] = '1'

# ── geometry ──
DOCK_Z    = 0.35
BOARD_TOP = 0.34
PAD_R     = 0.03
GAP_CONTACT = DOCK_Z - (BOARD_TOP + PAD_R)  # ~ -0.02

# ── control ──
OMEGA0     = 0.10
STANDOFF   = 0.10
KP         = 12.0       # position gain (velocity-level servo in target frame)
KD         = 1.0        # damping gain
K_NULL     = 1.0        # null-space posture bias (disabled during descent)
DLS_LAMB   = 0.05       # reduced from 0.1 → less task-space leakage
DESCENT_SPEED_FAST = 0.020  # m/s above SLOW_THRESHOLD
DESCENT_SPEED_SLOW = 0.002  # m/s below SLOW_THRESHOLD (2 mm/s for gentle contact)
SLOW_THRESHOLD     = 0.020  # m gap threshold for slow descent
DESCENT_RAMP  = 0.3     # s ramp time at start of descent

# ── contact detection ──
F_THRESH_ENTER = 1.0    # N to enter CONTACT
F_THRESH_EXIT  = 0.3    # N to exit CONTACT (lower hysteresis)
T_SETTLE       = 0.3    # s S2→S3 hold time
MAG_FORCE      = 80.0   # N magnetic pull
MAG_RAMP       = 0.05   # s magnetic ramp

# ── timing ──
HZ       = 500
SIM_S    = 25.0
FPS      = 20

S_IDLE = 0; S_APPROACH = 1; S_CONTACT = 2; S_MAGNET = 3
S_NAMES = {0: 'IDLE', 1: 'APPROACH', 2: 'CONTACT', 3: 'MAGNET'}


def pad_board_force(model, data, pad_name, plate_name):
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
    plid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, plate_name)
    tot = 0.0
    for i in range(data.ncon):
        c = data.contact[i]; f6 = np.zeros(6)
        if {c.geom1, c.geom2} == {pid, plid}:
            mujoco.mj_contactForce(model, data, i, f6)
            tot += np.linalg.norm(f6[:3])
    return tot


def main():
    model, data = G.load()
    a3 = G.arm_joint_info(model, 'arm3'); a4 = G.arm_joint_info(model, 'arm4')
    ds3 = [j['dadr'] for j in a3]; ds4 = [j['dadr'] for j in a4]
    ac3 = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'arm:{s}_T2')
           for s in ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')]
    ac4 = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'arm:{s}_T3')
           for s in ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')]
    tq, td, _ = G.joint_qadr(model, 'targetsat:joint')
    _, bd, _ = G.joint_qadr(model, 'chasersat:joint'); bd6 = list(range(bd, bd + 6))
    tid3 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame2')
    tid4 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame3')
    dk3T = np.array([0., -0.18, DOCK_Z]); dk4T = np.array([0., 0.18, DOCK_Z])
    nT   = np.array([0., 0., 1.])
    q_seed = np.radians([0, -90, 90, -90, -90, 0])

    # ── init hover ──
    mujoco.mj_resetData(model, data)
    G.set_target_pose(model, data, G.TARGET_CENTER,
                      G.quat_about_axis(G.SPIN_AXIS, np.radians(180)))
    mujoco.mj_forward(model, data)
    rw = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3, 3)
    for (arm, nm, dkT, tid, dk_w) in [
        (a3, 'arm3', dk3T, tid3, G.site_world_pos(model, data, 'dock_right')),
        (a4, 'arm4', dk4T, tid4, G.site_world_pos(model, data, 'dock_left'))]:
        for kk in range(6): data.qpos[arm[kk]['qadr']] = q_seed[kk]
        G.ik_position(model, data, arm, G.EE_BODIES[nm], dk_w + np.array([0, 0, STANDOFF]))
    mujoco.mj_forward(model, data)
    qref3 = np.array([data.qpos[j['qadr']] for j in a3])
    qref4 = np.array([data.qpos[j['qadr']] for j in a4])
    data.qvel[td + 3:td + 6] = G.SPIN_AXIS * OMEGA0

    sub = int(round(1.0 / HZ / model.opt.timestep))
    steps = int(SIM_S * HZ)

    # ── per-arm state ──
    state3 = S_IDLE; state4 = S_IDLE
    cs3 = None; cs4 = None            # close_start time
    t_enter_s2_3 = None; t_enter_s2_4 = None
    t_last_both_3 = 0.0; t_last_both_4 = 0.0
    descent_frac3 = 0.0; descent_frac4 = 0.0  # 0=hover, 1=pad touches plate (gap=GAP_CONTACT)
    peakF = 0.0

    # ── log ──
    log_file = open('contact_log_fixed.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['t', 'state3', 'state4', 'gap3', 'gap4', 'F3', 'F4',
                     'z_pad3', 'z_pad4', 'z_board3', 'z_board4', 'om_z', 'desc3', 'desc4'])

    ren = mujoco.Renderer(model, height=300, width=400)
    frames = []
    render_every = 250  # render every 250 steps → ~2fps @ 500Hz (much faster)

    for k in range(steps):
        t = k / HZ
        rw = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3, 3)
        tc = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].copy()
        om = data.qvel[td + 3:td + 6].copy()
        data.ctrl[:] = 0.0; data.qfrc_applied[:] = 0.0

        F3 = pad_board_force(model, data, 'pad2', 'plate_R')
        F4 = pad_board_force(model, data, 'pad3', 'plate_L')
        peakF = max(peakF, F3, F4)

        both = (tc + rw @ dk3T)[1] > tc[1] and (tc + rw @ dk4T)[1] < tc[1]

        # ── per-arm state machine & control ──
        for (nm, arm, ds, ac, tid, dkT, qref, state, t_ent_s2, t_last,
             cs, F, dfrac, plate_nm) in [
            ('arm3', a3, ds3, ac3, tid3, dk3T, qref3, state3, t_enter_s2_3,
             t_last_both_3, cs3, F3, descent_frac3, 'plate_R'),
            ('arm4', a4, ds4, ac4, tid4, dk4T, qref4, state4, t_enter_s2_4,
             t_last_both_4, cs4, F4, descent_frac4, 'plate_L')]:

            J, ee = BC.arm_ee_gjm(model, data, G.EE_BODIES[nm], ds, bd6)
            Jf = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, Jf, None, tid)
            ev_w = Jf @ data.qvel
            epT = rw.T @ (ee - tc)
            evT = rw.T @ (ev_w - np.cross(om, ee - tc))
            perr = dkT - epT
            p_lat = perr - np.dot(perr, nT) * nT
            gap = np.dot(perr, nT)       # 0=at dock, negative=above
            gap_board = gap - GAP_CONTACT  # 0=pad touching plate
            hgap = np.dot(dkT + STANDOFF * nT - epT, nT)
            dxy = np.linalg.norm(p_lat)
            z_pad = ee[2]

            # ── STATE TRANSITIONS ──
            # S0 → S1: lateral + velocity alignment + both
            if state == S_IDLE and cs is None and t > 2.0 and dxy < 0.03 \
               and np.linalg.norm(evT) < 0.03 and both:
                cs = t
                state = S_APPROACH
                dfrac = 0.0

            # S1 → S2: contact force detected (pad touches plate)
            if state == S_APPROACH and F >= F_THRESH_ENTER:
                state = S_CONTACT
                t_ent_s2 = t

            # S1 → S0: timeout only if both lost for >10s
            if state == S_APPROACH and not both:
                if t - t_last > 10.0:
                    state = S_IDLE; cs = None; dfrac = 0.0
            if both:
                t_last = t

            # S2 → S3: settle time elapsed, contact held (don't fall back easily)
            if state == S_CONTACT:
                if t_ent_s2 is not None and (t - t_ent_s2) >= T_SETTLE:
                    state = S_MAGNET

            # ── CONTROL per state ──
            # Descent setpoint: 0=hover(STANDOFF above dock), 1=pad touches plate
            # Total descent range = STANDOFF - GAP_CONTACT (e.g. 0.10 - (-0.02) = 0.12m)
            descent_range = STANDOFF - GAP_CONTACT
            if state == S_APPROACH and both and dfrac < 1.0:
                dfrac = min(1.0, dfrac + (1.0 / HZ) * DESCENT_SPEED / descent_range)
            # else: hold current dfrac (pause on both=False, don't reset)

            # Setpoint interpolates from hover (STANDOFF above dock) to plate contact (GAP_CONTACT below dock)
            so_current = STANDOFF - dfrac * descent_range
            setpoint_T = dkT + so_current * nT
            setpoint_err = setpoint_T - epT

            # ── FULL 3D CLOSED-LOOP POSITION SERVO ──
            if state <= S_APPROACH:
                vT = KP * setpoint_err + KD * (-evT)
            else:
                # CONTACT/MAGNET: zero active control, let magnetics handle it
                vT = np.zeros(3)

            # ── Magnetic force in CONTACT/MAGNET ──
            if state >= S_CONTACT:
                if t_ent_s2 is not None:
                    mag_ramp = min(1.0, (t - t_ent_s2) / MAG_RAMP)
                else:
                    mag_ramp = 1.0
                F_mag = MAG_FORCE * mag_ramp
                plate_center = tc + rw @ dkT + np.array([0, 0, BOARD_TOP - DOCK_Z])
                p2p = plate_center - ee
                dist = max(np.linalg.norm(p2p), 1e-6)
                F_mag_vec = F_mag * p2p / dist
                data.qfrc_applied[ds] += J.T @ F_mag_vec
                data.qfrc_applied[td:td + 3] -= F_mag_vec

            # ── Joint velocity command ──
            vw = rw @ vT + np.cross(om, ee - tc)
            JJt = J @ J.T + DLS_LAMB ** 2 * np.eye(3)
            Jp = J.T @ np.linalg.inv(JJt)
            qt = Jp @ vw

            # Null-space bias: only in IDLE (hover hold), disabled otherwise
            if state == S_IDLE:
                qn = np.zeros(6)
                qnow = np.array([data.qpos[j['qadr']] for j in arm])
                qn[0] = K_NULL * (qref[0] - qnow[0])
                qn[1] = K_NULL * (qref[1] - qnow[1])
                qt = qt + (np.eye(6) - Jp @ J) @ qn

            if state <= S_APPROACH:
                data.ctrl[ac] = np.clip(qt, -2.0, 2.0)
            else:
                data.ctrl[ac] = 0.0  # zero ctrl in CONTACT/MAGNET

            # write back
            if nm == 'arm3':
                cs3 = cs; state3 = state; t_enter_s2_3 = t_ent_s2
                t_last_both_3 = t_last; descent_frac3 = dfrac
            else:
                cs4 = cs; state4 = state; t_enter_s2_4 = t_ent_s2
                t_last_both_4 = t_last; descent_frac4 = dfrac

        # ── Force-couple detumble when both arms in CONTACT/MAGNET ──
        # Apply tangential forces via joint torques ONLY.
        # MuJoCo contact dynamics transmit reaction forces/torques to target naturally.
        if state3 >= S_CONTACT and state4 >= S_CONTACT:
            wz = om[2]
            couple_gain = 8.0   # Nm/(rad/s) — gentler
            tau_c = np.clip(-couple_gain * wz, -10, 10)  # decelerating torque
            for (nm, ds, dkT) in [('arm3', ds3, dk3T), ('arm4', ds4, dk4T)]:
                J, ee = BC.arm_ee_gjm(model, data, G.EE_BODIES[nm], ds, bd6)
                rv = ee - tc; rv[2] = 0.; rn = np.linalg.norm(rv)
                if rn < 1e-6: continue
                # Tangential direction: cross(z_hat, r_hat) gives CCW tangent
                that = np.cross(np.array([0, 0, 1.]), rv / rn)
                # Each arm contributes half the couple torque
                # F_t = tau / (2 * r_perp), applied in tangential direction
                r_perp = rn  # moment arm ≈ distance from target center in xy plane
                Ft = tau_c / (2.0 * r_perp)
                Fc = Ft * that
                # Apply joint torques only (no direct target force)
                data.qfrc_applied[ds] += J.T @ Fc

        mujoco.mj_step(model, data, nstep=sub)

        # log every 10 steps
        if k % 10 == 0:
            z_p3 = data.xpos[tid3][2]; z_p4 = data.xpos[tid4][2]
            z_b3 = (tc + rw @ dk3T)[2] + (BOARD_TOP - DOCK_Z)
            z_b4 = (tc + rw @ dk4T)[2] + (BOARD_TOP - DOCK_Z)
            g3 = np.dot(dk3T - rw.T @ (data.xpos[tid3] - tc), nT)
            g4 = np.dot(dk4T - rw.T @ (data.xpos[tid4] - tc), nT)
            writer.writerow([f'{t:.3f}', state3, state4,
                             f'{g3 * 100:.2f}', f'{g4 * 100:.2f}',
                             f'{F3:.2f}', f'{F4:.2f}',
                             f'{z_p3:.4f}', f'{z_p4:.4f}',
                             f'{z_b3:.4f}', f'{z_b4:.4f}',
                             f'{om[2]:.4f}',
                             f'{descent_frac3:.3f}', f'{descent_frac4:.3f}'])

        if k % render_every == 0:
            ren.update_scene(data, camera='cam_oblique')
            frames.append(np.ascontiguousarray(ren.render()))

        if k % (1 * HZ) == 0:
            g3 = np.dot(dk3T - rw.T @ (data.xpos[tid3] - tc), nT) * 100
            g4 = np.dot(dk4T - rw.T @ (data.xpos[tid4] - tc), nT) * 100
            print(f't={t:4.0f}s  S3={S_NAMES[state3]:8s} S4={S_NAMES[state4]:8s}  '
                  f'g3={g3:+5.1f}cm  g4={g4:+5.1f}cm  '
                  f'F3={F3:.1f}N F4={F4:.1f}N  '
                  f'df3={descent_frac3:.2f} df4={descent_frac4:.2f}  both={both}')

    log_file.close()
    actual_fps = FPS / (render_every / 25)  # scale fps to match subsampling
    imageio.mimsave('contact_sm_fixed.mp4', frames, fps=8, macro_block_size=None)
    print(f'\nwrote contact_sm_fixed.mp4 ({len(frames)} frames)')
    print(f'final: S3={S_NAMES[state3]} S4={S_NAMES[state4]}  peakF={peakF:.0f}N  '
          f'omega {OMEGA0:.3f}→{om[2]:.4f}')
    print(f'log: contact_log_fixed.csv')
    ren.close()


if __name__ == '__main__':
    main()
