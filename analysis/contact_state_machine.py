#!/usr/bin/env python3
"""
PR1: S0→S1 approach with velocity clamping.  Pure open-loop slow descent.
xy + nullspace untouched.  Logging per spec.
"""
import numpy as np, mujoco, imageio.v2 as imageio, csv, os
import gate_a_reachability as G, gate_bc_dynamics as BC
G.JOINT_SUFFIX['arm1']=''; G.JOINT_SUFFIX['arm2']='1'

# ── geometry constants (from model) ──
DOCK_Z   = 0.35          # target-frame z of dock site
BOARD_TOP= 0.34          # target-frame z of plate top
PAD_R    = 0.03          # pad sphere radius, m
GAP_CONTACT = DOCK_Z - (BOARD_TOP + PAD_R)  # gap when pad touches plate = -0.02

# ── control params ──
OMEGA0   = 0.10
V_APPROACH = 0.005       # m/s  S1 descent speed
KP_XY    = 12.0; KD_XY = 1.0
K_NULL   = 1.0
DLS_LAMB = 0.1
STANDOFF = 0.10
DEPTH    = 0.05          # allow descent past dock a bit

# z-direction gains (full / contact / magnet)
KP_Z_FULL    = 0.0       # S0/S1: no z position servo (open-loop)
KD_Z_FREE    = 1.0
KP_Z_CONTACT = 0.05 * 12.0   # S2 low-gain
KD_Z_CONTACT = 0.3  *  1.0
KP_Z_MAGNET  = 0.0       # S3: zero
KD_Z_MAGNET  = 0.2  *  1.0

# ── contact detection ──
F_THRESH_ENTER = 1.0     # N
F_THRESH_EXIT  = 0.1     # N
T_SETTLE       = 0.2     # s  S2→S3 hold time

# ── hemisphere ──
def in_win(ph360, arm3):
    """arm3 dock on left (+y), arm4 dock on right (-y) after phase."""
    # dock3 (y=-0.18) is in LEFT (+y) = arm3's window
    # dock4 (y=+0.18) is in RIGHT (-y) = arm4's window
    pass  # handled dynamically using world positions

def both_ready(tc, rw, dk3T, dk4T):
    d3 = tc + rw@dk3T; d4 = tc + rw@dk4T
    return d3[1] > tc[1] and d4[1] < tc[1]

# ── contact force ──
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

# ── per-arm state ──
S_IDLE=0; S_APPROACH=1; S_CONTACT=2; S_MAGNET=3
S_NAMES = {0:'IDLE',1:'APPROACH',2:'CONTACT',3:'MAGNET'}

# ── main ──
def main():
    model, data = G.load()
    a3 = G.arm_joint_info(model, 'arm3'); a4 = G.arm_joint_info(model, 'arm4')
    ds3 = [j['dadr'] for j in a3]; ds4 = [j['dadr'] for j in a4]
    ac3 = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'arm:{s}_T2') for s in
           ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    ac4 = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'arm:{s}_T3') for s in
           ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    tq, td, _ = G.joint_qadr(model, 'targetsat:joint')
    _, bd, _ = G.joint_qadr(model, 'chasersat:joint'); bd6 = list(range(bd, bd+6))
    tid3 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame2')
    tid4 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'tip_frame3')
    dk3T = np.array([0., -0.18, DOCK_Z]); dk4T = np.array([0., 0.18, DOCK_Z])
    nT   = np.array([0., 0., 1.])
    q_seed = np.radians([0, -90, 90, -90, -90, 0])

    # init hover
    mujoco.mj_resetData(model, data)
    G.set_target_pose(model, data, G.TARGET_CENTER,
                      G.quat_about_axis(G.SPIN_AXIS, np.radians(180)))
    mujoco.mj_forward(model, data)
    rw = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3,3)
    for (arm, nm, dkT, tid, dk_w) in [
        (a3, 'arm3', dk3T, tid3, G.site_world_pos(model, data, 'dock_right')),
        (a4, 'arm4', dk4T, tid4, G.site_world_pos(model, data, 'dock_left'))]:
        for kk in range(6): data.qpos[arm[kk]['qadr']] = q_seed[kk]
        G.ik_position(model, data, arm, G.EE_BODIES[nm], dk_w + np.array([0, 0, STANDOFF]))
    mujoco.mj_forward(model, data)
    qref3 = np.array([data.qpos[j['qadr']] for j in a3])
    qref4 = np.array([data.qpos[j['qadr']] for j in a4])
    data.qvel[td+3:td+6] = G.SPIN_AXIS * OMEGA0

    HZ = 500; sub = int(round(1.0 / HZ / model.opt.timestep))
    SIM_S = 40.0; steps = int(SIM_S * HZ)
    state3 = S_IDLE; state4 = S_IDLE
    t_enter_s2_3 = None; t_enter_s2_4 = None
    t_last_both_3 = 0.0; t_last_both_4 = 0.0
    cs3 = None; cs4 = None     # close_start per arm (S0→S1 trigger)
    peakF = 0.0

    # log
    log_file = open('contact_log.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['t','state3','state4','gap3','gap4','F3','F4','z_pad3','z_pad4','z_board3','z_board4','om_z'])

    frames = []; ren = mujoco.Renderer(model, height=400, width=540)
    FPS = 20

    for k in range(steps):
        t = k / HZ
        rw = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].reshape(3,3)
        tc = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'targetsat')].copy()
        om = data.qvel[td+3:td+6].copy()
        data.ctrl[:] = 0.0; data.qfrc_applied[:] = 0.0

        F3 = pad_board_force(model, data, 'pad2', 'plate_R')
        F4 = pad_board_force(model, data, 'pad3', 'plate_L')
        peakF = max(peakF, F3, F4)

        both = both_ready(tc, rw, dk3T, dk4T)

        # ── per-arm state machine & control ──
        for (nm, arm, ds, ac, tid, dkT, qref, state, t_ent_s2, t_last, cs, F, plate_nm) in [
            ('arm3', a3, ds3, ac3, tid3, dk3T, qref3, state3, t_enter_s2_3, t_last_both_3, cs3, F3, 'plate_R'),
            ('arm4', a4, ds4, ac4, tid4, dk4T, qref4, state4, t_enter_s2_4, t_last_both_4, cs4, F4, 'plate_L')]:

            J, ee = BC.arm_ee_gjm(model, data, G.EE_BODIES[nm], ds, bd6)
            Jf = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, Jf, None, tid)
            ev_w = Jf @ data.qvel
            epT = rw.T @ (ee - tc)
            evT = rw.T @ (ev_w - np.cross(om, ee - tc))
            perr = dkT - epT
            p_lat = perr - np.dot(perr, nT) * nT
            gap = np.dot(perr, nT)   # gap from dock: 0=at-dock, negative=above, positive=below
            gap_board = gap - GAP_CONTACT  # 0=pad touching plate
            hgap = np.dot(dkT + STANDOFF * nT - epT, nT)
            dxy = np.linalg.norm(p_lat)
            z_pad = ee[2]
            z_board = (tc + rw @ dkT)[2] + (BOARD_TOP - DOCK_Z)  # world z of plate top

            # ── STATE TRANSITIONS ──
            # S0 → S1: lateral alignment + hemisphere
            if state == S_IDLE and cs is None and t > 2.0 and dxy < 0.03 and np.linalg.norm(evT) < 0.03 and both:
                cs = t  # close start
                state = S_APPROACH

            # S1 → S2: contact detected
            if state == S_APPROACH and F >= F_THRESH_ENTER:
                state = S_CONTACT
                t_ent_s2 = t

            # S1 → S0: timeout if both=False for >5s
            if state == S_APPROACH and not both:
                if t - t_last > 5.0:
                    state = S_IDLE; cs = None
            if both:
                t_last = t

            # S2 → S3: settle time elapsed, contact held throughout
            if state == S_CONTACT:
                if F < F_THRESH_EXIT:
                    state = S_APPROACH; t_ent_s2 = None  # back to S1
                elif t_ent_s2 is not None and (t - t_ent_s2) >= T_SETTLE:
                    state = S_MAGNET

            # S2 → S1: contact lost (already handled above)

            # ── CONTROL per state ──
            vT_xy = KP_XY * p_lat + KD_XY * (-evT + np.dot(evT, nT) * nT)  # xy unchanged

            if state == S_IDLE:
                # ====== exact copy of stable_baseline S_IDLE ======
                vT_z = KP_XY * hgap  # hold hover

            elif state == S_APPROACH:
                # descent: normal speed to dock, then slow to plate
                if both:
                    if gap < 0.0:
                        vT_z = -V_APPROACH  # slow descent once near dock
                    else:
                        vT_z = -0.08       # normal descent speed (as baseline)
                else:
                    vT_z = KP_XY * hgap    # hold position
                    if t - t_last > 5.0:
                        state = S_IDLE; cs = None; t_last = t

            elif state == S_CONTACT:
                # low-gain position servo toward gap=GAP_CONTACT
                vT_z = -KP_Z_CONTACT * gap_board
                # magnetic ON (with optional ramp)
                if t_ent_s2 is not None:
                    ramp = min(1.0, (t - t_ent_s2) / 0.05)  # 50ms ramp
                else:
                    ramp = 1.0
                F_mag = 80.0 * ramp
                plate_center = tc + rw @ dkT + np.array([0, 0, BOARD_TOP - DOCK_Z + 0.005])
                p2p = plate_center - ee; dist = np.linalg.norm(p2p)
                F_mag_vec = F_mag * p2p / max(dist, 1e-6)
                data.qfrc_applied[ds] += J.T @ F_mag_vec
                data.qfrc_applied[td:td+3] -= F_mag_vec

            elif state == S_MAGNET:
                vT_z = 0.0  # KP_z = 0, fully hands-off in z
                # magnetic still on
                plate_center = tc + rw @ dkT + np.array([0, 0, BOARD_TOP - DOCK_Z + 0.005])
                p2p = plate_center - ee; dist = np.linalg.norm(p2p)
                F_mag_vec = 80.0 * p2p / max(dist, 1e-6)
                data.qfrc_applied[ds] += J.T @ F_mag_vec
                data.qfrc_applied[td:td+3] -= F_mag_vec

            vT = vT_xy + vT_z * nT
            vw = rw @ vT + np.cross(om, ee - tc)
            JJt = J @ J.T + DLS_LAMB ** 2 * np.eye(3)
            Jp = J.T @ np.linalg.inv(JJt)
            qt = Jp @ vw
            qn = np.zeros(6); qnow = np.array([data.qpos[j['qadr']] for j in arm])
            qn[0] = K_NULL * (qref[0] - qnow[0]); qn[1] = K_NULL * (qref[1] - qnow[1])
            data.ctrl[ac] = np.clip(qt + (np.eye(6) - Jp @ J) @ qn, -2.0, 2.0)

            # write back
            if nm == 'arm3': cs3 = cs; state3 = state; t_enter_s2_3 = t_ent_s2; t_last_both_3 = t_last
            else: cs4 = cs; state4 = state; t_enter_s2_4 = t_ent_s2; t_last_both_4 = t_last

        mujoco.mj_step(model, data, nstep=sub)

        # log every 10 steps
        if k % 10 == 0:
            z_p3 = data.xpos[tid3][2]; z_p4 = data.xpos[tid4][2]
            z_b3 = (tc + rw @ dk3T)[2] + (BOARD_TOP - DOCK_Z)
            z_b4 = (tc + rw @ dk4T)[2] + (BOARD_TOP - DOCK_Z)
            g3 = np.dot(dk3T - rw.T @ (data.xpos[tid3] - tc), nT)
            g4 = np.dot(dk4T - rw.T @ (data.xpos[tid4] - tc), nT)
            writer.writerow([f'{t:.3f}', state3, state4, f'{g3*100:.2f}', f'{g4*100:.2f}',
                             f'{F3:.2f}', f'{F4:.2f}', f'{z_p3:.4f}', f'{z_p4:.4f}',
                             f'{z_b3:.4f}', f'{z_b4:.4f}', f'{om[2]:.4f}'])

        if k % 25 == 0: ren.update_scene(data, camera='cam_oblique')
        frames.append(np.ascontiguousarray(ren.render()))

        if k % (1 * HZ) == 0:
            print(f't={t:.0f} S3={S_NAMES[state3]} S4={S_NAMES[state4]} '
                  f'g3={np.dot(dk3T-rw.T@(data.xpos[tid3]-tc),nT)*100:+.1f} '
                  f'g4={np.dot(dk4T-rw.T@(data.xpos[tid4]-tc),nT)*100:+.1f} '
                  f'F3={F3:.1f} F4={F4:.1f} both={both}')

    log_file.close()
    imageio.mimsave('contact_sm.mp4', frames[::5], fps=FPS, macro_block_size=None)
    print(f'wrote contact_sm.mp4 ({len(frames)//5} frames) '
          f'S3={S_NAMES[state3]} S4={S_NAMES[state4]} peakF={peakF:.0f}N '
          f'omega={OMEGA0:.3f}->{om[2]:.4f}')
    print('log: contact_log.csv')
    ren.close()

if __name__ == '__main__':
    main()
