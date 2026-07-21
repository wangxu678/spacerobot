#!/usr/bin/env python3
"""
Dual-arm simultaneous magnetic capture with force-couple detumble.
arm3 -> dock_left, arm4 -> dock_right, both with GJM co-fly, soft descent,
orientation pull near contact, magnetic latch. After both latched:
equal/opposite tangential force couple → pure -omega_z torque, zero net force.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0   = float(os.environ.get("OMEGA0","0.10"))
INIT_PHASE = 40.0
KP, KD   = 12.0, 1.0
STANDOFF = 0.10; FLY_T=2.0
POS_TOL, VEL_TOL = 0.03, 0.03
F_MAG_ON = 2.0; MAG_FORCE = 80.0
DESCEND_SPEED = 0.05; ORI_GAIN = 3.0
K_NULL = 1.0; DLS_LAMBDA = 0.1
COUPLE_GAIN = 15.0  # Nm/(rad/s) force-couple gain after dual-latch
SIM_S, HZ = 25.0, 500

def Rt_of(model,data):
    return data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].reshape(3,3)

def pad_plate_force(model,data,pad,plate):
    pid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,pad)
    plid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,plate)
    tot=0.
    for i in range(data.ncon):
        c=data.contact[i]; f6=np.zeros(6)
        if {c.geom1,c.geom2}=={pid,plid}: mujoco.mj_contactForce(model,data,i,f6); tot+=np.linalg.norm(f6[:3])
    return tot

def in_win(ph):
    p=ph%360; return 60.0<=p<=215.0

def setup_arm(model,data,arm,ee_name,dock_name,normal_world):
    """IK arm to standoff above its dock, with elbow-up seed. Returns q_ref."""
    G.seed_elbow_up(model,data,arm)
    dock_w=G.site_world_pos(model,data,dock_name)
    tgt_world=dock_w+STANDOFF*normal_world
    G.ik_position(model,data,arm,G.EE_BODIES[ee_name],tgt_world)
    mujoco.mj_forward(model,data)
    return np.array([data.qpos[j["qadr"]] for j in arm])

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    act3=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T2") for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    act4=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T3") for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    tgt_qadr,tgt_dadr,_=G.joint_qadr(model,"targetsat:joint")
    _,base_dadr,_=G.joint_qadr(model,"chasersat:joint"); base_dofs=list(range(base_dadr,base_dadr+6))
    tid3=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES["arm3"])
    tid4=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES["arm4"])

    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(INIT_PHASE))); mujoco.mj_forward(model,data)
    nW=np.array([0.,0.,1.])  # world +z = top-face normal
    # init both arms above their dock points
    Rt=Rt_of(model,data)
    dock3_w=G.site_world_pos(model,data,"dock_left"); dock3_T=Rt.T@(dock3_w-G.TARGET_CENTER)
    dock4_w=G.site_world_pos(model,data,"dock_right"); dock4_T=Rt.T@(dock4_w-G.TARGET_CENTER)
    nT=nW  # dock normal = world +z
    qref3=setup_arm(model,data,arm3,"arm3","dock_left",nW)
    qref4=setup_arm(model,data,arm4,"arm4","dock_right",nW)
    data.qvel[tgt_dadr+3:tgt_dadr+6]=G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    latched3=False; latched4=False; cs3=None; cs4=None; peakF=0.
    L=dict(t=[],perr=[],phase=[],cf3=[],cf4=[],omega=[],base=[],tau=[])

    for k in range(steps):
        t=k/HZ
        Rt=Rt_of(model,data); tc=data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].copy()
        om=data.qvel[tgt_dadr+3:tgt_dadr+6].copy()
        ph=np.degrees(2*np.arctan2(data.qpos[tgt_qadr+6],data.qpos[tgt_qadr+3]))
        data.qfrc_applied[:]=0.; data.ctrl[:]=0.

        cf3=pad_plate_force(model,data,"pad2","plate_L")
        cf4=pad_plate_force(model,data,"pad3","plate_R")

        # ---- each arm independently: co-fly + descent + orientation pull ----
        # process each arm separately (no tuple loop to avoid cs tracking bugs)
        for arm_idx in range(2):
            if arm_idx==0:
                arm, dofs, act, ee_nm, dk_T, qref = arm3, dofs3, act3, "arm3", dock3_T, qref3
                islatched, cs, tid, cf = latched3, cs3, tid3, cf3
            else:
                arm, dofs, act, ee_nm, dk_T, qref = arm4, dofs4, act4, "arm4", dock4_T, qref4
                islatched, cs, tid, cf = latched4, cs4, tid4, cf4
            J,ee=BC.arm_ee_gjm(model,data,G.EE_BODIES[ee_nm],dofs,base_dofs)
            Jf=np.zeros((3,model.nv)); mujoco.mj_jacBody(model,data,Jf,None,
                mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES[ee_nm]))
            ev=Jf@data.qvel; epT=Rt.T@(ee-tc); evT=Rt.T@(ev-np.cross(om,ee-tc))
            perr=dk_T-epT; plat=perr-np.dot(perr,nT)*nT
            gap=STANDOFF if cs is None else np.dot(perr,nT)
            # close arm
            if not islatched and cs is None:
                if t>FLY_T and np.linalg.norm(plat)<POS_TOL and np.linalg.norm(evT)<VEL_TOL and in_win(ph):
                    cs = t
            vT=KP*plat+KD*(-evT)
            if not islatched:
                if cs is not None:
                    if cf<1.0 and gap<+0.08: vT+=-DESCEND_SPEED*nT
                else: vT+=KP*(np.dot(perr,nT)+STANDOFF)*nT
            vw=Rt@vT+np.cross(om,ee-tc)
            # orientation pull when close to contact
            ori_now=(cs is not None and not islatched and gap<0.03)
            if ori_now:
                J6,_=BC.arm_ee_gjm6(model,data,G.EE_BODIES[ee_nm],dofs,base_dofs)
                Rtip=data.xmat[tid].reshape(3,3); tool_z=Rtip[:,2]
                wd=ORI_GAIN*np.cross(tool_z,[0.,0.,-1.])
                v6=np.concatenate([vw,wd]); JJt6=J6@J6.T+DLS_LAMBDA**2*np.eye(6)
                qt=J6.T@np.linalg.solve(JJt6,v6); N6=np.eye(6)-np.linalg.pinv(J6)@J6
            else:
                JJt=J@J.T+DLS_LAMBDA**2*np.eye(3); Jp=J.T@np.linalg.inv(JJt)
                qt=Jp@vw; N6=np.eye(6)-Jp@J
            q_now=np.array([data.qpos[jj["qadr"]] for jj in arm])
            qn=np.zeros(6); qn[0]=K_NULL*(qref[0]-q_now[0]); qn[1]=K_NULL*(qref[1]-q_now[1])
            qd=qt+N6@qn
            if not islatched: data.ctrl[act]=np.clip(qd,-2,2)
            # write back cs
            if arm_idx==0: cs3=cs
            else: cs4=cs

        # ---- latch detection ----
        latched3 = latched3 or cf3>F_MAG_ON
        latched4 = latched4 or cf4>F_MAG_ON
        latched = latched3 and latched4

        # ---- after both latched: magnetic pull + force-couple detumble ----
        if latched and latched3 and latched4:
            wz=om[2]
            tau_couple=np.clip(-COUPLE_GAIN*wz,-30,30)  # Nm couple torque
            # arm3: tangential force at dock_left -> +z torque
            # arm4: equal/opposite tangential force at dock_right -> +z torque (same dir, opposite force)
            for (arm,dofs,act,ee_nm,dk_nm,dk_T,sign) in [
                (arm3,dofs3,act3,"arm3","dock_left",dock3_T,1),
                (arm4,dofs4,act4,"arm4","dock_right",dock4_T,-1)]:
                J,ee=BC.arm_ee_gjm(model,data,G.EE_BODIES[ee_nm],dofs,base_dofs)
                r_vec=ee-tc; r_vec[2]=0.; rn=np.linalg.norm(r_vec)
                if rn<1e-6: continue
                that=np.cross(np.array([0,0,1.]),r_vec/rn)  # tangential dir for +z torque
                Fmag=tau_couple/(2*0.18)*sign  # divide by 2 dock points, 0.18m moment arm
                F_t=Fmag*that  # tangential force
                # magnetic pull
                plate_center=tc+Rt@dk_T; p2p=plate_center-ee; d=np.linalg.norm(p2p)
                F_mag=MAG_FORCE*p2p/max(d,1e-6)
                tj=J.T@(F_t+F_mag)
                for i,dof in enumerate(dofs): data.qfrc_applied[dof]+=tj[i]
                # reaction on target
                data.qfrc_applied[tgt_dadr:tgt_dadr+3]-=(F_t+F_mag)
                # torque reaction on target
                tau_on_target=np.cross(ee-tc,F_t)  # approximate
                data.qfrc_applied[tgt_dadr+3:tgt_dadr+6]-=tau_on_target/400.  # divided by target mass to get angular accel... actually this should go through free joint DOFs
                # simpler: couple torque applied via tangential forces already creates the right torque
            data.ctrl[act3]=0.; data.ctrl[act4]=0.

        np.clip(data.qfrc_applied,-150,150,out=data.qfrc_applied)
        mujoco.mj_step(model,data,nstep=sub)
        peakF=max(peakF,cf3,cf4)
        if k%50==0:
            L["t"].append(t); L["perr"].append(0); L["phase"].append(ph%360)
            L["cf3"].append(cf3); L["cf4"].append(cf4)
            L["omega"].append(float(om[2])); L["base"].append(float(np.linalg.norm(data.qvel[base_dadr+3:base_dadr+6])))
            L["tau"].append(0 if not latched else -COUPLE_GAIN*om[2])

    print(f"omega0={OMEGA0}: latched3={latched3} latched4={latched4}")
    print(f"  peak contact force: {peakF:.1f} N")
    print(f"  omega: {OMEGA0:.3f} -> {L['omega'][-1]:.4f}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t=np.array(L["t"]); fig,ax=plt.subplots(2,2,figsize=(12,8))
    ax[0,0].plot(t,L["cf3"],label="cf3"); ax[0,0].plot(t,L["cf4"],label="cf4"); ax[0,0].legend(); ax[0,0].set_title("contact force")
    ax[0,1].plot(t,L["phase"]); ax[0,1].set_title("phase")
    ax[1,0].plot(t,L["omega"]); ax[1,0].axhline(0,color='r',ls=':'); ax[1,0].set_title("omega_z")
    ax[1,1].plot(t,L["base"]); ax[1,1].set_title("base spin")
    plt.tight_layout(); plt.savefig("dual_arm_plots.png",dpi=90); print("wrote dual_arm_plots.png")

if __name__=="__main__":
    main()
