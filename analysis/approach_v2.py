#!/usr/bin/env python3
"""
Item 2, Steps 2-3: approach + REAL-contact capture of a spinning target's off-axis plate.

Controller per spec:
  - PREDICT the dock pose T_latch seconds ahead (don't chase the current, already-moved point)
  - PHASE TIMING: only close in when predicted phase is inside the feasible window (15-35 deg);
    otherwise track at a pre-latch standoff
  - TANGENTIAL VELOCITY MATCHING: feedforward v_dock = omega x (dock - center)
  - approach along the plate normal (local +x of the rotating target = "into the -x face")
  - LATCH on REAL contact: pad-plate contact force > F_LATCH sustained > T_SUSTAIN, then weld
Records time series for the 4 alignment plots + latch metrics.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

import sys
OMEGA0      = float(sys.argv[1]) if len(sys.argv)>1 else 0.10
WINDOW      = (15.0, 35.0)     # feasible phase window (deg), Gate A
T_LATCH     = 0.30            # s lookahead for prediction
KP_XY, KD_XY = 400.0, 80.0   # in-plane impedance (approach + tangential match)
KP_Z, KD_Z   = 400.0, 80.0
STANDOFF    = 0.10           # m pre-latch back-off along plate normal
CLOSE_RATE  = 0.5            # m/s max closing speed once in-window
F_LATCH     = 2.0            # N contact force to arm latch
T_SUSTAIN   = 0.010          # s contact must persist
TC_WRIST    = 0.08           # compliant weld
SIM_S, HZ   = 20.0, 500

def in_window(phase_deg):
    p = phase_deg % 360.0
    return WINDOW[0] <= p <= WINDOW[1]

def pad_contact_force(model, data, pad, plate):
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad)
    plid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, plate)
    f6 = np.zeros(6); tot = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if {c.geom1, c.geom2} == {pid, plid}:
            mujoco.mj_contactForce(model, data, i, f6); tot += abs(f6[0])
    return tot

def main():
    model, data = G.load()
    arm3 = G.arm_joint_info(model,"arm3"); arm4 = G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    tgt_qadr,tgt_dadr,_ = G.joint_qadr(model,"targetsat:joint")
    _,base_dadr,_ = G.joint_qadr(model,"chasersat:joint")
    e3,e4 = BC.eq_id(model,"latch3"), BC.eq_id(model,"latch4")
    model.eq_solref[e3]=[TC_WRIST,1.0]; model.eq_solref[e4]=[TC_WRIST,1.0]

    # start: arms at pre-latch standoff behind the plates at phase 0
    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(25.0))); mujoco.mj_forward(model,data)
    for arm,ee,dn in [(arm3,"arm3","dock_left"),(arm4,"arm4","dock_right")]:
        dock=G.site_world_pos(model,data,dn); n=np.array([1.,0,0])  # local +x = world +x at phase0
        G.ik_position(model,data,arm,G.EE_BODIES[ee],dock-STANDOFF*n)
    mujoco.mj_forward(model,data)
    data.qvel[tgt_dadr+3:tgt_dadr+6]=G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    latched=False; latch_t=None; contact_run=0.0
    peak_contact=0.0; slide_at_latch=None; relv_at_latch=None
    L=dict(t=[],phase=[],ee_x=[],ee_y=[],dock_x=[],dock_y=[],vtan_mis=[],cf=[],omega_t=[],in_win=[])

    for k in range(steps):
        t=k/HZ
        phase_now=np.degrees(2*np.arctan2(data.qpos[tgt_qadr+6],data.qpos[tgt_qadr+3]))
        omega=data.qvel[tgt_dadr+3:tgt_dadr+6].copy()
        Rt=data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].reshape(3,3)
        normal=Rt@np.array([1.,0,0])   # plate face normal dir (arm approaches along this)
        data.qfrc_applied[:]=0.0
        cf_tot=0.0
        if not latched:
            # predicted phase at t+T_LATCH
            phase_pred=phase_now+np.degrees(OMEGA0*T_LATCH)
            ready=in_window(phase_pred)
            for arm,ee,dn,plate,dofs in [(arm3,"arm3","dock_left","plate_L",dofs3),
                                         (arm4,"arm4","dock_right","plate_R",dofs4)]:
                J,eepos=BC.arm_ee_jacp(model,data,ee,dofs)
                dock=G.site_world_pos(model,data,dn)
                v_dock=np.cross(omega,dock-G.TARGET_CENTER)
                so = 0.0 if ready else STANDOFF
                tgt_pos=dock - so*normal
                eevel=J@data.qvel[dofs]
                F=np.zeros(3)
                F=KP_XY*(tgt_pos-eepos)+KD_XY*(v_dock-eevel)
                tj=J.T@F
                for i,dof in enumerate(dofs): data.qfrc_applied[dof]+=tj[i]
                cf_tot+=pad_contact_force(model,data,"pad2" if ee=="arm3" else "pad3",plate)
            # latch trigger on sustained real contact
            contact_run = contact_run+1.0/HZ if cf_tot>F_LATCH else 0.0
            if contact_run>=T_SUSTAIN:
                # metrics at latch
                d3=G.body_world_pos(model,data,"tip_frame2"); dk3=G.site_world_pos(model,data,"dock_left")
                tang=np.cross([0,0,1.0],(dk3-G.TARGET_CENTER)); tang/=np.linalg.norm(tang)
                slide_at_latch=abs(np.dot(d3-dk3,tang))
                J,_=BC.arm_ee_jacp(model,data,"arm3",dofs3)
                relv_at_latch=np.linalg.norm(np.cross(omega,dk3-G.TARGET_CENTER)-J@data.qvel[dofs3])
                BC.capture_weld_relpose(model,data,e3,"tip_frame2","targetsat")
                BC.capture_weld_relpose(model,data,e4,"tip_frame3","targetsat")
                data.eq_active[e3]=1; data.eq_active[e4]=1
                latched=True; latch_t=t
        else:
            wz=data.qvel[tgt_dadr+5]
            tau=np.clip(-BC.KP_DECEL*wz,-BC.TAU_MAX,BC.TAU_MAX); Fmag=tau/(2*BC.R_Y)
            for ee,dofs in [("arm3",dofs3),("arm4",dofs4)]:
                J,eepos=BC.arm_ee_jacp(model,data,ee,dofs)
                r=eepos-G.TARGET_CENTER; r[2]=0.; rn=np.linalg.norm(r)
                if rn<1e-6: continue
                tj=J.T@(Fmag*np.cross([0,0,1.],r/rn))
                for i,dof in enumerate(dofs): data.qfrc_applied[dof]+=tj[i]
            cf_tot=pad_contact_force(model,data,"pad2","plate_L")+pad_contact_force(model,data,"pad3","plate_R")
        mujoco.mj_step(model,data,nstep=sub)
        peak_contact=max(peak_contact,cf_tot)
        # log
        ee3=G.body_world_pos(model,data,"tip_frame2"); dk3=G.site_world_pos(model,data,"dock_left")
        J,_=BC.arm_ee_jacp(model,data,"arm3",dofs3)
        vmis=np.linalg.norm(np.cross(omega,dk3-G.TARGET_CENTER)-J@data.qvel[dofs3])
        L["t"].append(t); L["phase"].append(phase_now%360); L["ee_x"].append(float(ee3[0]))
        L["ee_y"].append(float(ee3[1])); L["dock_x"].append(float(dk3[0])); L["dock_y"].append(float(dk3[1]))
        L["vtan_mis"].append(float(vmis)); L["cf"].append(float(cf_tot))
        L["omega_t"].append(float(data.qvel[tgt_dadr+5])); L["in_win"].append(1 if in_window(phase_now) else 0)
        if latched and abs(data.qvel[tgt_dadr+5])<0.02*OMEGA0 and t>latch_t+1: break

    print(f"omega0={OMEGA0}: latched={latched} at t={latch_t}")
    print(f"  peak contact force: {peak_contact:.1f} N")
    print(f"  tangential slide at latch: {slide_at_latch*100 if slide_at_latch else None} cm")
    print(f"  tangential vel mismatch at latch: {relv_at_latch} m/s")
    print(f"  final omega_z: {L['omega_t'][-1]:.4f} (from {OMEGA0}); base_w peak {max(abs(x) for x in L['omega_t']):.3f}")
    json.dump(dict(omega0=OMEGA0,latched=latched,latch_t=latch_t,peak_contact=peak_contact,
                   slide_cm=(slide_at_latch*100 if slide_at_latch else None),
                   relv=relv_at_latch, log=L),
              open("approach_v2_result.json","w"))
    # ---- 4 plots ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t=np.array(L["t"]); fig,ax=plt.subplots(2,2,figsize=(12,8))
        ax[0,0].plot(t,L["ee_x"],label="EE x"); ax[0,0].plot(t,L["dock_x"],'--',label="dock x")
        ax[0,0].plot(t,L["ee_y"],label="EE y"); ax[0,0].plot(t,L["dock_y"],'--',label="dock y")
        if latch_t: ax[0,0].axvline(latch_t,color='r',ls=':',label="latch")
        ax[0,0].set_title("EE vs dock position"); ax[0,0].legend(); ax[0,0].set_xlabel("t [s]")
        ax[0,1].plot(t,L["phase"]); ax[0,1].axhspan(WINDOW[0],WINDOW[1],color='g',alpha=0.2,label="window")
        if latch_t: ax[0,1].axvline(latch_t,color='r',ls=':')
        ax[0,1].set_title("target phase [deg]"); ax[0,1].legend(); ax[0,1].set_xlabel("t [s]")
        ax[1,0].plot(t,L["vtan_mis"]);
        if latch_t: ax[1,0].axvline(latch_t,color='r',ls=':')
        ax[1,0].set_title("tangential velocity mismatch [m/s]"); ax[1,0].set_xlabel("t [s]")
        ax[1,1].plot(t,L["cf"]); ax[1,1].axhline(F_LATCH,color='orange',ls='--',label="latch thresh")
        if latch_t: ax[1,1].axvline(latch_t,color='r',ls=':')
        ax[1,1].set_title("contact force [N]"); ax[1,1].legend(); ax[1,1].set_xlabel("t [s]")
        plt.tight_layout(); plt.savefig("approach_v2_plots.png",dpi=90); print("wrote approach_v2_plots.png")
    except Exception as ex:
        print("plot failed:",ex)

if __name__=="__main__":
    main()
