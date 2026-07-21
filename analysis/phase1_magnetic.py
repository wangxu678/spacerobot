#!/usr/bin/env python3
"""
Phase 1 capture via ROTATING CO-FLY FRAME (method B). Staged debug per spec.
Level set by DEBUG env: 1 = fly-along only (never close), 2 = + close+latch, 3 = omega sweep.

Co-fly law (in the target's rotating frame the dock point is stationary):
  ee_pos_T = R_t^T (ee_world - center)
  ee_vel_T = R_t^T (ee_vel_world - omega x (ee_world - center))   # de-rotate (remove apparent vel)
  F_T = KP (setpoint_T - ee_pos_T) + KD (0 - ee_vel_T)
  F_world = R_t @ F_T ; tau = J^T F_world
Safety: (1) 2 s fly-along at standoff=0.10 before any close; close only when pos<2cm & vel<2cm/s
        & predicted phase in +-60 deg, standoff ramps 0.10->0 over 0.5 s.
        (2) after latch, zero all arm3 tracking force (weld holds).
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

DEBUG    = int(os.environ.get("DEBUG","1"))
LATCH_ON = int(os.environ.get("LATCH","1"))   # 0 = Debug 2a close-only, 1 = 2b/2c latch
OMEGA0   = float(os.environ.get("OMEGA0","0.10"))
INIT_PHASE = float(os.environ.get("INIT_PHASE","40.0"))   # start just before window (60-215deg) so EE converges as target rotates in
KP, KD   = 12.0, 1.0     # VELOCITY-level gains (fixed for Debug 2)
STANDOFF = 0.10
FLY_T    = 2.0           # fly-along duration before close allowed
CLOSE_DUR= 0.5
POS_TOL, VEL_TOL = 0.03, 0.03   # close gate (spec Debug 2: perr<3cm, vel<3cm/s)
WIN_HALF = 60.0
F_MAG_ON = 2.0     # N: first pad-plate contact spike -> declare captured
F_TOUCH  = 1.0           # N: contact force above which descent freezes (soft touch)
MAG_FORCE = 80.0          # N (stronger magnet for firm contact)
MAG_SUSTAIN = 0.10        # s
DESCEND_SPEED = 0.05     # m/s descent toward top face during close
ORI_GAIN  = 3.0           # angular gain: rotate tool-z toward world -z during final approach
K_NULL   = 1.0
T_SUSTAIN= 0.010
TC_WRIST = 0.08
SIM_S, HZ= 25.0, 500
TORQUE_CLAMP = 150.0
DLS_LAMBDA = 0.1     # damped least squares lambda for GJM pinv

def Rt_of(model,data):
    return data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].reshape(3,3)

def pad_plate_force(model,data,pad,plate):
    pid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,pad)
    plid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,plate)
    f6=np.zeros(6); tot=0.
    for i in range(data.ncon):
        c=data.contact[i]
        if {c.geom1,c.geom2}=={pid,plid}:
            mujoco.mj_contactForce(model,data,i,f6); tot+=np.linalg.norm(f6[:3])
    return tot

def in_win(ph):
    # feasible top-face window (Gate A): target phase 60..215 deg
    p=ph%360
    return 60.0<=p<=215.0

def run(model,data,arm3,arm4,dofs3,dofs4,qadr4,tgt_qadr,tgt_dadr,base_dadr,e3,base_dofs,act3,act4):
    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(INIT_PHASE)))
    mujoco.mj_forward(model,data)
    # dock offset in target frame (constant) & normal in target frame
    Rt=Rt_of(model,data)
    dock_w=G.site_world_pos(model,data,"dock_left")
    dock_T=Rt.T@(dock_w-G.TARGET_CENTER)
    normal_T=Rt.T@np.array([0.,0,1.])   # TOP-FACE dock: +z normal -> approach from ABOVE (-z)
    # init arm3 at standoff ABOVE the dock, using elbow-up seed (press-down posture)
    setpoint_T=dock_T+STANDOFF*normal_T   # standoff above the top face
    G.seed_elbow_up(model,data,arm3)
    G.ik_position(model,data,arm3,G.EE_BODIES["arm3"],G.TARGET_CENTER+Rt@setpoint_T)
    mujoco.mj_forward(model,data)
    q_ref=np.array([data.qpos[j["qadr"]] for j in arm3])   # elbow-up reference for null-space bias
    mujoco.mj_forward(model,data)
    tid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES["arm3"])
    home4=data.qpos[qadr4].copy()
    data.qvel[tgt_dadr+3:tgt_dadr+6]=G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    latched=False; latch_t=None; run_c=0.; peakF=0.; close_start=None
    slide=None; vmis_latch=None
    L=dict(t=[],perr=[],verr=[],phase=[],eex=[],eey=[],dockx=[],docky=[],vmis=[],cf=[],omega=[],base=[],standoff=[])
    for k in range(steps):
        t=k/HZ
        Rt=Rt_of(model,data)
        tcenter=data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].copy()  # ACTUAL target center (free-floating)
        omega=data.qvel[tgt_dadr+3:tgt_dadr+6].copy()
        phase=np.degrees(2*np.arctan2(data.qpos[tgt_qadr+6],data.qpos[tgt_qadr+3]))
        data.qfrc_applied[:]=0.
        # arm4 hold home: velocity servo to zero (actuator damping holds it near home)
        data.ctrl[act4]=0.0

        J,eepos=BC.arm_ee_gjm(model,data,G.EE_BODIES["arm3"],dofs3,base_dofs)
        # actual EE world velocity (full jacobian . full qvel), for co-fly velocity error
        Jfull=np.zeros((3,model.nv)); mujoco.mj_jacBody(model,data,Jfull,None,
                mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES["arm3"]))
        eevel_w=Jfull@data.qvel
        # co-fly frame transforms
        ee_pos_T=Rt.T@(eepos-tcenter)
        ee_vel_T=Rt.T@(eevel_w-np.cross(omega,eepos-tcenter))
        cf=pad_plate_force(model,data,"pad2","plate_L")
        # --- approach vs SOFT DESCENT ---
        # co-fly lateral tracking is always position-servo; the NORMAL (down) axis switches to a
        # gentle constant-speed descent once armed, and freezes on contact so we never hard-press
        # a spinning free body (that was flinging it away). Compliant wrist absorbs the touch.
        # desired co-fly velocity: lateral = position servo to dock (in-plane), normal = descent
        perr=dock_T-ee_pos_T
        n_hat=normal_T/np.linalg.norm(normal_T)           # points UP (from dock toward standoff)
        perr_lat=perr-np.dot(perr,n_hat)*n_hat            # in-plane error only
        # arm the descent when LATERALLY aligned + speed-matched + inside window (vertical handled by descent)
        if DEBUG>=2 and not latched and close_start is None:
            if (t>FLY_T and np.linalg.norm(perr_lat)<POS_TOL
                    and np.linalg.norm(ee_vel_T)<VEL_TOL and in_win(phase+np.degrees(OMEGA0*0.3))):
                close_start=t
        v_des_T = KP*perr_lat + KD*(-ee_vel_T)
        if close_start is not None and not latched:
            # armed: gently descend toward dock along -n_hat, freeze on contact OR at dock depth
            gap_now = np.dot(perr, n_hat)  # + = EE still above dock
            if cf < F_TOUCH and gap_now < +0.08:  # stop descent 8cm past dock (plate is ~5cm below dock)
                v_des_T += -DESCEND_SPEED*n_hat           # gentle downward toward top face
            # cf>=F_TOUCH: no normal command -> stop pressing, hold, let latch fire
        else:
            gap_now = STANDOFF
            # pre-arm: hold standoff ABOVE the dock (servo the normal axis toward +STANDOFF)
            v_des_T += KP*(np.dot(perr,n_hat)+STANDOFF)*n_hat
        v_des_world = Rt@v_des_T + np.cross(omega, eepos-tcenter)  # + apparent co-fly vel
        # --- orientation pull (final descent only) ---
        # When pad is within 3cm of the plate, also rotate tool-z toward world -z so the pad
        # contacts the plate FLAT (not at an angle that would scoop the spinning target away).
        orientation_active = (close_start is not None and gap_now < 0.03 and not latched)
        if orientation_active:
            J6, _ = BC.arm_ee_gjm6(model, data, G.EE_BODIES["arm3"], dofs3, base_dofs)
            # angular velocity to rotate tool-z toward world -z
            Rtip = data.xmat[tid].reshape(3,3).copy()
            tool_z = Rtip[:, 2]
            w_des = ORI_GAIN * np.cross(tool_z, [0., 0., -1.])    # world angular velocity
            v_des_6 = np.concatenate([v_des_world, w_des])
            JJt6 = J6 @ J6.T + (DLS_LAMBDA**2) * np.eye(6)
            qvel_task = J6.T @ np.linalg.solve(JJt6, v_des_6)
            N6 = np.eye(6) - np.linalg.pinv(J6) @ J6
        else:
            gap_now = STANDOFF
            JJt = J@J.T + (DLS_LAMBDA**2)*np.eye(3)
            Jpinv = J.T @ np.linalg.inv(JJt)
            qvel_task = Jpinv @ v_des_world
            N6 = np.eye(6) - Jpinv @ J
        # NULL-SPACE bias: keep elbow-up posture (forearm off chaser body).
        q_now = np.array([data.qpos[j["qadr"]] for j in arm3])
        qdot_null = np.zeros(6)
        qdot_null[0] = K_NULL*(q_ref[0] - q_now[0])
        qdot_null[1] = K_NULL*(q_ref[1] - q_now[1])
        qvel_des = qvel_task + N6 @ qdot_null
        if not latched:
            qvel_des=np.clip(qvel_des,-2.0,2.0)
            data.ctrl[act3]=qvel_des                                # actuator velocity servo (arm3)
        # --- MAGNETIC ENGAGEMENT (replaces rigid weld latch) ---
        # When pad is close to plate, apply an attractive magnetic force pulling the pad
        # toward the plate centre. Combined with high friction (μ≈1.0) on the contact pair,
        # this creates a Coulomb-friction sliding contact: the target's spin tangentially
        # slides the pad across the plate face, friction dissipates energy → detumble.
        # --- MAGNETIC CAPTURE ---
        # Magnetic+friction contact is naturally intermittent (stick-slip on spinning surface).
        # Declare capture on FIRST real contact, then keep magnetic pull going to let friction
        # detumble the target. Unlike rigid grab, no sustained-contact threshold is needed.
        if not latched and cf > F_MAG_ON:
            dk=G.site_world_pos(model,data,"dock_left"); ee=G.body_world_pos(model,data,"tip_frame2")
            tang=np.cross([0,0,1.],dk-tcenter); tang/=np.linalg.norm(tang)
            slide=abs(np.dot(ee-dk,tang))
            vmis_latch=np.linalg.norm(np.cross(omega,dk-tcenter)-J@data.qvel[dofs3])
            latched=True; latch_t=t
        if latched:
            # magnetic attraction keeps pulling pad to plate (continuously)
            plate_center = tcenter + Rt@dock_T
            pad_to_plate = plate_center - eepos
            dist = np.linalg.norm(pad_to_plate)
            direction = pad_to_plate / max(dist, 1e-6)
            F_mag = MAG_FORCE * direction
            tj_mag = J.T @ F_mag
            for i, dof in enumerate(dofs3):
                data.qfrc_applied[dof] += tj_mag[i]
            data.qfrc_applied[tgt_dadr:tgt_dadr+3] -= F_mag
            data.ctrl[act3]=0.0    # stop active tracking; magnetic + friction handles capture
        np.clip(data.qfrc_applied,-TORQUE_CLAMP,TORQUE_CLAMP,out=data.qfrc_applied)
        mujoco.mj_step(model,data,nstep=sub)
        peakF=max(peakF,cf)
        # log (recompute co-fly err post-step for plotting)
        dk=G.site_world_pos(model,data,"dock_left")
        L["t"].append(t); L["perr"].append(float(np.linalg.norm(perr))); L["verr"].append(float(np.linalg.norm(ee_vel_T)))
        L["phase"].append(phase); L["eex"].append(float(eepos[0])); L["eey"].append(float(eepos[1]))
        L["dockx"].append(float(dk[0])); L["docky"].append(float(dk[1]))
        L["vmis"].append(float(np.linalg.norm(np.cross(omega,dk-tcenter)-eevel_w)))
        L["cf"].append(float(cf)); L["omega"].append(float(data.qvel[tgt_dadr+5]))
        L["base"].append(float(np.linalg.norm(data.qvel[base_dadr+3:base_dadr+6]))); L["standoff"].append(float(np.dot(dock_T-ee_pos_T,n_hat)))
        if latched and t>latch_t+2: break
    return dict(latched=latched,latch_t=latch_t,peakF=peakF,slide=slide,vmis_latch=vmis_latch,log=L)

def setpoint_T_full(dock_T,normal_T,so):  # setpoint at given standoff (top-face: above)
    return dock_T+so*normal_T

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    qadr4=[j["qadr"] for j in arm4]
    # actuator indices by NAME (robust to model changes, e.g. removed side arms)
    act3=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T2")
          for s in ("shoulder_pan","shoulder_lift","elbow","wrist_1","wrist_2","wrist_3")]
    act4=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T3")
          for s in ("shoulder_pan","shoulder_lift","elbow","wrist_1","wrist_2","wrist_3")]
    tgt_qadr,tgt_dadr,_=G.joint_qadr(model,"targetsat:joint")
    _,base_dadr,_=G.joint_qadr(model,"chasersat:joint")
    base_dofs=list(range(base_dadr,base_dadr+6))
    e3=BC.eq_id(model,"latch3"); model.eq_solref[e3]=[TC_WRIST,1.0]

    r=run(model,data,arm3,arm4,dofs3,dofs4,qadr4,tgt_qadr,tgt_dadr,base_dadr,e3,base_dofs,act3,act4)
    L=r["log"]
    print(f"DEBUG={DEBUG} omega0={OMEGA0}")
    print(f"  final co-fly pos err: {L['perr'][-1]*100:.2f} cm   vel err: {L['verr'][-1]*100:.2f} cm/s")
    print(f"  min pos err: {min(L['perr'])*100:.2f} cm   converged(<2cm): {min(L['perr'])<0.02}")
    if DEBUG>=2:
        print(f"  latched={r['latched']} at t={r['latch_t']}, peakF={r['peakF']:.1f} N")
        print(f"  slide={r['slide']*100 if r['slide'] else None} cm, vmis={r['vmis_latch']*100 if r['vmis_latch'] else None} cm/s")
        print(f"  omega after={L['omega'][-1]:.4f} (from {OMEGA0})")
    json.dump(r,open(f"phase1B_d{DEBUG}.json","w"),default=float)
    # plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t=np.array(L["t"])
    if DEBUG==1:
        fig,ax=plt.subplots(1,2,figsize=(12,4))
        ax[0].semilogy(t,np.array(L["perr"])*100); ax[0].axhline(2,color='orange',ls='--',label="2 cm")
        ax[0].set_title("co-fly position error [cm]"); ax[0].set_xlabel("t [s]"); ax[0].legend()
        ax[1].semilogy(t,np.array(L["verr"])*100); ax[1].axhline(2,color='orange',ls='--',label="2 cm/s")
        ax[1].set_title("co-fly velocity error [cm/s]"); ax[1].set_xlabel("t [s]"); ax[1].legend()
        plt.tight_layout(); plt.savefig("phase1B_debug1.png",dpi=90); print("wrote phase1B_debug1.png")
    else:
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        ax[0,0].plot(t,L["eex"],label="EE x"); ax[0,0].plot(t,L["dockx"],'--',label="dock x")
        ax[0,0].plot(t,L["eey"],label="EE y"); ax[0,0].plot(t,L["docky"],'--',label="dock y")
        if r["latch_t"]: ax[0,0].axvline(r["latch_t"],color='r',ls=':')
        ax[0,0].legend(); ax[0,0].set_title("EE vs dock");
        ax[0,1].plot(t,L["phase"]); ax[0,1].axhspan(-WIN_HALF,WIN_HALF,color='g',alpha=0.15)
        if r["latch_t"]: ax[0,1].axvline(r["latch_t"],color='r',ls=':')
        ax[0,1].set_title("phase [deg]")
        ax[1,0].plot(t,np.array(L["vmis"])*100); ax[1,0].axhline(3,color='orange',ls='--')
        if r["latch_t"]: ax[1,0].axvline(r["latch_t"],color='r',ls=':')
        ax[1,0].set_title("tang vel mismatch [cm/s]")
        ax[1,1].plot(t,L["cf"]); ax[1,1].axhline(F_MAG_ON,color='orange',ls='--'); ax[1,1].axhline(100,color='r',ls=':')
        if r["latch_t"]: ax[1,1].axvline(r["latch_t"],color='r',ls=':')
        ax[1,1].set_title("contact force [N]")
        plt.tight_layout(); plt.savefig(f"phase1B_debug{DEBUG}.png",dpi=90); print(f"wrote phase1B_debug{DEBUG}.png")

if __name__=="__main__":
    main()
