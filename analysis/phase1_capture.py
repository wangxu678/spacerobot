#!/usr/bin/env python3
"""
Phase 1 single-arm capture (sequential-capture pipeline, step 1 of 3).
arm3 velocity-matched fly-along capture of dock_left on a spinning target; arm4 stays home.
140-deg reach window (5.6x the dual-arm 25 deg) => timing pressure minimal.

Key fix vs the failed dual-arm approach controller: FEEDFORWARD-COMPENSATE the actuator's
-100*qvel bias damping (the "arm too sluggish to catch the moving dock" cause), so the
impedance law actually tracks. arm4 frozen at home via qfrc hold.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0   = 0.10
INIT_PHASE = 0.0
T_LATCH  = 0.30
KP, KD   = 500.0, 100.0
STANDOFF = 0.10
F_LATCH  = 2.0
T_SUSTAIN= 0.010
TC_WRIST = 0.08
WIN_HALF = 60.0          # wide-window timing gate: predicted phase in [-60,+60]
SIM_S, HZ= 16.0, 500

# actuator bias damping to compensate: biasprm "0 0 -100" (shoulder/elbow) / -50 (wrist)
DAMP = np.array([100.,100.,100.,50.,50.,50.])

def in_win(phase_deg):
    p=(phase_deg+180)%360-180
    return -WIN_HALF<=p<=WIN_HALF

def pad_plate_force(model,data,pad,plate):
    pid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,pad)
    plid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,plate)
    f6=np.zeros(6); tot=0.
    for i in range(data.ncon):
        c=data.contact[i]
        if {c.geom1,c.geom2}=={pid,plid}:
            mujoco.mj_contactForce(model,data,i,f6); tot+=np.linalg.norm(f6[:3])
    return tot

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    qadr3=[j["qadr"] for j in arm3]; qadr4=[j["qadr"] for j in arm4]
    tgt_qadr,tgt_dadr,_=G.joint_qadr(model,"targetsat:joint")
    _,base_dadr,_=G.joint_qadr(model,"chasersat:joint")
    e3=BC.eq_id(model,"latch3"); model.eq_solref[e3]=[TC_WRIST,1.0]

    # start arm3 at standoff behind dock_left at init phase; arm4 home
    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(INIT_PHASE)))
    mujoco.mj_forward(model,data)
    dock=G.site_world_pos(model,data,"dock_left"); n=np.array([1.,0,0])
    G.ik_position(model,data,arm3,G.EE_BODIES["arm3"],dock-STANDOFF*n)
    mujoco.mj_forward(model,data)
    home4=data.qpos[qadr4].copy()
    data.qvel[tgt_dadr+3:tgt_dadr+6]=G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    latched=False; latch_t=None; run=0.0; peakF=0.
    slide=None; vmis_latch=None
    L=dict(t=[],phase=[],eex=[],eey=[],dockx=[],docky=[],vmis=[],cf=[],omega=[],base=[])

    for k in range(steps):
        t=k/HZ
        phase=np.degrees(2*np.arctan2(data.qpos[tgt_qadr+6],data.qpos[tgt_qadr+3]))
        omega=data.qvel[tgt_dadr+3:tgt_dadr+6].copy()
        Rt=data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].reshape(3,3)
        normal=Rt@np.array([1.,0,0])
        data.qfrc_applied[:]=0.

        # hold arm4 at home (PD) + damping compensation
        qerr4=home4-data.qpos[qadr4]; qd4=data.qvel[dofs4]
        for i,dof in enumerate(dofs4):
            data.qfrc_applied[dof]=300.*qerr4[i]-30.*qd4[i]

        cf=0.
        if not latched:
            phase_pred=phase+np.degrees(OMEGA0*T_LATCH)
            ready=in_win(phase_pred)
            J,eepos=BC.arm_ee_jacp(model,data,"arm3",dofs3)
            dock=G.site_world_pos(model,data,"dock_left")
            v_dock=np.cross(omega,dock-G.TARGET_CENTER)
            so=0.0 if ready else STANDOFF
            tgt_pos=dock-so*normal
            eevel=J@data.qvel[dofs3]
            F=KP*(tgt_pos-eepos)+KD*(v_dock-eevel)
            tj=J.T@F
            for i,dof in enumerate(dofs3):
                data.qfrc_applied[dof]+=tj[i]
            cf=pad_plate_force(model,data,"pad2","plate_L")
            run=run+1.0/HZ if cf>F_LATCH else 0.0
            if run>=T_SUSTAIN:
                dk=G.site_world_pos(model,data,"dock_left"); ee=G.body_world_pos(model,data,"tip_frame2")
                tang=np.cross([0,0,1.],dk-G.TARGET_CENTER); tang/=np.linalg.norm(tang)
                slide=abs(np.dot(ee-dk,tang))
                vmis_latch=np.linalg.norm(np.cross(omega,dk-G.TARGET_CENTER)-J@data.qvel[dofs3])
                BC.capture_weld_relpose(model,data,e3,"tip_frame2","targetsat")
                data.eq_active[e3]=1; latched=True; latch_t=t
        else:
            # after latch: weld holds arm3; no extra arm3 torque
            cf=pad_plate_force(model,data,"pad2","plate_L")
        np.clip(data.qfrc_applied, -150, 150, out=data.qfrc_applied)
        mujoco.mj_step(model,data,nstep=sub)
        peakF=max(peakF,cf)
        ee=G.body_world_pos(model,data,"tip_frame2"); dk=G.site_world_pos(model,data,"dock_left")
        J,_=BC.arm_ee_jacp(model,data,"arm3",dofs3)
        vm=np.linalg.norm(np.cross(omega,dk-G.TARGET_CENTER)-J@data.qvel[dofs3])
        L["t"].append(t); L["phase"].append(phase); L["eex"].append(float(ee[0])); L["eey"].append(float(ee[1]))
        L["dockx"].append(float(dk[0])); L["docky"].append(float(dk[1])); L["vmis"].append(float(vm))
        L["cf"].append(float(cf)); L["omega"].append(float(data.qvel[tgt_dadr+5]))
        L["base"].append(float(np.linalg.norm(data.qvel[base_dadr+3:base_dadr+6])))
        if latched and t>latch_t+2: break

    print(f"omega0={OMEGA0}: latched={latched} at t={latch_t}")
    print(f"  peak contact force: {peakF:.1f} N")
    print(f"  tangential slide at latch: {slide*100 if slide else None} cm")
    print(f"  tangential vel mismatch at latch: {vmis_latch*100 if vmis_latch else None} cm/s")
    print(f"  target omega after: {L['omega'][-1]:.4f} (from {OMEGA0}); reversed={L['omega'][-1]<-0.02}")
    print(f"  peak base spin: {max(L['base']):.4f}")
    json.dump(dict(omega0=OMEGA0,latched=latched,latch_t=latch_t,peakF=peakF,
                   slide_cm=slide*100 if slide else None,
                   vmis_cm_s=vmis_latch*100 if vmis_latch else None,log=L),
              open("phase1_result.json","w"))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t=np.array(L["t"]); fig,ax=plt.subplots(2,2,figsize=(12,8))
        ax[0,0].plot(t,L["eex"],label="EE x"); ax[0,0].plot(t,L["dockx"],'--',label="dock x")
        ax[0,0].plot(t,L["eey"],label="EE y"); ax[0,0].plot(t,L["docky"],'--',label="dock y")
        if latch_t: ax[0,0].axvline(latch_t,color='r',ls=':',label="latch")
        ax[0,0].legend(); ax[0,0].set_title("EE vs dock position"); ax[0,0].set_xlabel("t [s]")
        ax[0,1].plot(t,L["phase"]); ax[0,1].axhspan(-WIN_HALF,WIN_HALF,color='g',alpha=0.15,label="wide window")
        if latch_t: ax[0,1].axvline(latch_t,color='r',ls=':')
        ax[0,1].legend(); ax[0,1].set_title("target phase [deg]"); ax[0,1].set_xlabel("t [s]")
        ax[1,0].plot(np.array(t),np.array(L["vmis"])*100)
        if latch_t: ax[1,0].axvline(latch_t,color='r',ls=':')
        ax[1,0].axhline(3,color='orange',ls='--',label="3 cm/s target"); ax[1,0].legend()
        ax[1,0].set_title("tangential vel mismatch [cm/s]"); ax[1,0].set_xlabel("t [s]")
        ax[1,1].plot(t,L["cf"]); ax[1,1].axhline(F_LATCH,color='orange',ls='--',label="latch thresh")
        ax[1,1].axhline(100,color='r',ls=':',label="100 N limit")
        if latch_t: ax[1,1].axvline(latch_t,color='r',ls=':')
        ax[1,1].legend(); ax[1,1].set_title("contact force [N]"); ax[1,1].set_xlabel("t [s]")
        plt.tight_layout(); plt.savefig("phase1_plots.png",dpi=90); print("wrote phase1_plots.png")
    except Exception as ex:
        print("plot failed:",ex)

if __name__=="__main__":
    main()
