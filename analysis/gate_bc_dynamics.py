#!/usr/bin/env python3
"""
Gate B/C -- latch + force-couple detumble dynamics (free-floating base).

Concept-closure test (not actuator-fidelity yet):
  1. Place arm3/arm4 EEs on the two off-axis dock points via IK (at a latch phase).
  2. Spin the target about z at omega0.
  3. Activate the two weld equalities (capture current relpose) = "latch".
  4. Apply a coordinated force-COUPLE (equal/opposite tangential EE forces -> pure -omega_z
     torque, zero net force) via qfrc_applied = J^T F, decelerating the target.
  5. Measure: stop angle (deg target rotates after latch), peak base counter-spin,
     latch constraint impulse, residual omega.

Uses gate_a_reachability for load/IK/site helpers.
"""
import os, sys, json
import numpy as np
import mujoco
import gate_a_reachability as G

OMEGA0      = 0.3          # rad/s target initial spin about z
LATCH_PHASE = 25.0         # deg; center of feasible window (Gate A on dock XML: 15-35)
R_Y         = 0.55          # dock knob standoff from axis (moment arm), m
KP_DECEL    = 60.0         # couple gain: tau_z = -KP*omega_z (N*m per (rad/s)), capped
TAU_MAX     = 8.0          # N*m couple cap (Gate A torque budget said ~7 Nm @0.5rad/s)
SIM_SECONDS = 8.0
CTRL_HZ     = 500

def quat_mul(a, b):
    w1,x1,y1,z1 = a; w2,x2,y2,z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2,
                     w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2])
def quat_conj(q): return np.array([q[0],-q[1],-q[2],-q[3]])

def eq_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)

def capture_weld_relpose(model, data, eqid, b1_name, b2_name):
    """Set weld eq_data so the constraint holds the CURRENT relative pose (no snap)."""
    b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b1_name)
    b2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b2_name)
    x1, x2 = data.xpos[b1].copy(), data.xpos[b2].copy()
    q1, q2 = data.xquat[b1].copy(), data.xquat[b2].copy()
    R1 = data.xmat[b1].reshape(3,3)
    relpos_b1 = R1.T @ (x2 - x1)
    relquat = quat_mul(quat_conj(q1), q2)
    # mjEQ_WELD eq_data (mjNEQDATA=11): [anchor(3), relpose_pos(3), relpose_quat(4), torquescale(1)]
    d = np.zeros(model.eq_data.shape[1])
    d[0:3] = 0.0
    d[3:6] = relpos_b1
    d[6:10] = relquat
    d[10] = 1.0
    model.eq_data[eqid] = d

def arm_ee_jacp(model, data, ee_body, dofs):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
    jacp = np.zeros((3, model.nv)); mujoco.mj_jacBody(model, data, jacp, None, bid)
    return jacp[:, dofs], data.xpos[bid].copy()

def arm_ee_gjm(model, data, ee_body, arm_dofs, base_dofs):
    """Free-floating Generalized Jacobian (position, 3x6) for one arm's tip.
    Folds base reaction via momentum conservation:  J_gjm = J_m - J_b H_b^-1 H_bm.
    Same formula as utils/quad_arm_gjm_prior.compute_gjm_true, in the DeepMind mujoco API."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
    jacp = np.zeros((3, model.nv)); mujoco.mj_jacBody(model, data, jacp, None, bid)
    M = np.zeros((model.nv, model.nv)); mujoco.mj_fullM(model, M, data.qM)
    H_b  = M[np.ix_(base_dofs, base_dofs)]
    H_bm = M[np.ix_(base_dofs, arm_dofs)]
    J_b  = jacp[:, base_dofs]
    J_m  = jacp[:, arm_dofs]
    J_gjm = J_m - J_b @ np.linalg.solve(H_b, H_bm)
    return J_gjm, data.xpos[bid].copy()

def arm_ee_gjm6(model, data, ee_body, arm_dofs, base_dofs):
    """Full 6-DOF GJM (position 3x6 + angular 3x6 stacked to 6x6).
    Angular rows use the same momentum-conservation formula."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, bid)
    M = np.zeros((model.nv, model.nv)); mujoco.mj_fullM(model, M, data.qM)
    H_b  = M[np.ix_(base_dofs, base_dofs)]
    H_bm = M[np.ix_(base_dofs, arm_dofs)]
    H_b_inv_H_bm = np.linalg.solve(H_b, H_bm)
    Jp_b = jacp[:, base_dofs]; Jp_m = jacp[:, arm_dofs]
    Jr_b = jacr[:, base_dofs]; Jr_m = jacr[:, arm_dofs]
    Jp_gjm = Jp_m - Jp_b @ H_b_inv_H_bm
    Jr_gjm = Jr_m - Jr_b @ H_b_inv_H_bm
    return np.vstack([Jp_gjm, Jr_gjm]), data.xpos[bid].copy()

def run(model, data, arm3, arm4, dofs3, dofs4, tgt_dadr, tgt_qadr, base_dadr,
        omega0, latch_phase):
    mujoco.mj_resetData(model, data)
    for e in ["latch3","latch4"]:
        data.eq_active[eq_id(model,e)] = 0
    q0 = G.quat_about_axis(G.SPIN_AXIS, np.radians(latch_phase))
    G.set_target_pose(model, data, G.TARGET_CENTER, q0)
    mujoco.mj_forward(model, data)
    G.ik_position(model, data, arm3, G.EE_BODIES["arm3"], G.site_world_pos(model, data, "dock_left"))
    G.ik_position(model, data, arm4, G.EE_BODIES["arm4"], G.site_world_pos(model, data, "dock_right"))
    mujoco.mj_forward(model, data)
    data.qvel[tgt_dadr+3:tgt_dadr+6] = G.SPIN_AXIS * omega0
    e3, e4 = eq_id(model,"latch3"), eq_id(model,"latch4")
    capture_weld_relpose(model, data, e3, "tip_frame2", "targetsat")
    capture_weld_relpose(model, data, e4, "tip_frame3", "targetsat")
    data.eq_active[e3] = 1; data.eq_active[e4] = 1
    mujoco.mj_forward(model, data)

    steps = int(SIM_SECONDS * CTRL_HZ)
    substeps = max(1, int(round(1.0/CTRL_HZ/model.opt.timestep)))
    wz_hist, base_hist, ang_hist, t_hist = [], [], [], []
    Fc_hist, Tc_hist = [], []   # latch constraint force / torque on target
    theta_prev = None; sweep = 0.0
    for k in range(steps):
        wz = data.qvel[tgt_dadr+5]
        tau = np.clip(-KP_DECEL*wz, -TAU_MAX, TAU_MAX)
        Fmag = tau/(2*R_Y)
        data.qfrc_applied[:] = 0.0
        for (arm_dofs, ee) in [(dofs3, G.EE_BODIES["arm3"]), (dofs4, G.EE_BODIES["arm4"])]:
            J, eepos = arm_ee_jacp(model, data, ee, arm_dofs)
            r = eepos - G.TARGET_CENTER; r[2] = 0.0
            rn = np.linalg.norm(r)
            if rn < 1e-6: continue
            that = np.cross(np.array([0,0,1.0]), r/rn)
            tau_j = J.T @ (Fmag*that)
            for i,dof in enumerate(arm_dofs):
                data.qfrc_applied[dof] += tau_j[i]
        mujoco.mj_step(model, data, nstep=substeps)
        # measure
        wz = data.qvel[tgt_dadr+5]
        wb = np.linalg.norm(data.qvel[base_dadr+3:base_dadr+6])
        qz = data.qpos[tgt_qadr+3:tgt_qadr+7]
        ang = np.degrees(2*np.arctan2(qz[3], qz[0]))
        if theta_prev is not None:
            d = ang - theta_prev
            d = (d + 180) % 360 - 180
            sweep += abs(d)
        theta_prev = ang
        # clean latch load: generalized constraint force/torque on the target body dofs
        Fc = np.linalg.norm(data.qfrc_constraint[tgt_dadr:tgt_dadr+3])
        Tc = np.linalg.norm(data.qfrc_constraint[tgt_dadr+3:tgt_dadr+6])
        t_hist.append((k+1)/CTRL_HZ); wz_hist.append(float(wz))
        base_hist.append(float(wb)); ang_hist.append(float(sweep))
        Fc_hist.append(float(Fc)); Tc_hist.append(float(Tc))
        if abs(wz) < 0.02*omega0:
            break
    stop_idx = len(wz_hist)-1
    return dict(omega0=omega0, latch_phase=latch_phase,
                stop_time=t_hist[stop_idx], stop_sweep_deg=ang_hist[stop_idx],
                residual_omega=abs(wz_hist[stop_idx]),
                peak_base_spin=max(base_hist),
                peak_latch_force_N=max(Fc_hist), peak_latch_torque_Nm=max(Tc_hist),
                settle_latch_force_N=float(np.median(Fc_hist[len(Fc_hist)//2:])) if len(Fc_hist)>4 else max(Fc_hist))

def main():
    model, data = G.load()
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    model.geom_contype[gid] = 0; model.geom_conaffinity[gid] = 0
    arm3 = G.arm_joint_info(model, "arm3"); arm4 = G.arm_joint_info(model, "arm4")
    dofs3 = [j["dadr"] for j in arm3]; dofs4 = [j["dadr"] for j in arm4]
    tgt_qadr, tgt_dadr, _ = G.joint_qadr(model, "targetsat:joint")
    base_qadr, base_dadr, _ = G.joint_qadr(model, "chasersat:joint")

    print(f"{'omega0':>7} {'stop_deg':>9} {'stop_s':>7} {'resid_w':>8} "
          f"{'base_w':>8} {'latchF_pk':>10} {'latchF_set':>11} {'latchT_pk':>10}")
    rows = []
    for w0 in [0.1, 0.3, 0.5]:
        r = run(model, data, arm3, arm4, dofs3, dofs4, tgt_dadr, tgt_qadr, base_dadr, w0, LATCH_PHASE)
        rows.append(r)
        print(f"{w0:7.2f} {r['stop_sweep_deg']:9.1f} {r['stop_time']:7.2f} "
              f"{r['residual_omega']:8.4f} {r['peak_base_spin']:8.4f} "
              f"{r['peak_latch_force_N']:10.1f} {r['settle_latch_force_N']:11.1f} "
              f"{r['peak_latch_torque_Nm']:10.1f}")
    budget = 40.0
    ok = all(r["stop_sweep_deg"] < budget and r["residual_omega"] < 0.03 for r in rows)
    print(f"\n[GATE B/C concept] {'PASS' if ok else 'CHECK'} "
          f"(all omega0 detumble within {budget} deg follow budget)")
    with open(os.path.join(os.path.dirname(__file__),"gate_bc_results.json"),"w") as f:
        json.dump(rows, f, indent=2)

if __name__ == "__main__":
    main()
