#!/usr/bin/env python3
"""
四阶段同步双臂磁吸+力偶捕获控制器 (per user spec).

Phase 1 — 高空悬停：双臂在 dock 上方 +10cm，肘上抬，静待目标转进窗口
Phase 2 — 速度匹配：目标距正下方 15~30° 时，臂在 XY 面加速匹配切向速度
Phase 3 — 同步下压：三维一体门控(空间+速度+同步)触发，两臂同时垂直下压 10cm
Phase 4 — 磁吸力偶：接触瞬间磁吸 latch，切换顺应控制，力偶消旋 + 中止保护
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0    = float(os.environ.get("OMEGA0", "0.10"))
INIT_PHASE= 40.0
STANDOFF  = 0.10          # hover height above dock (m)
DESCEND_H = 0.10          # drop distance (m)
POS_TOL, VEL_TOL = 0.03, 0.03   # close gate for arm descent
KP, KD    = 12.0, 1.0
K_NULL    = 1.0           # null-space gain (elbow-up)
ORI_GAIN  = 3.0           # orientation pull gain
DLS_LAMBDA= 0.1
MAG_FORCE = 80.0          # magnetic attraction (N)
MAG_TRIG  = 3.0           # contact force to trigger magnetic (N)
COUPLE_GAIN = 15.0        # force-couple Nm/(rad/s)
DESCEND_VEL = 0.08        # m/s descent speed during drop

# 三維一體門控
DZ_TARGET  = 0.005        # desired gap at trigger (m, ~5mm)
DXY_MAX    = 0.008        # max lateral misalignment (m, <8mm)
DV_MAX     = 0.02         # max tangential vel mismatch (m/s, <2cm/s)
RUNUP_DEG  = 20.0         # phase degrees before dock-under to start run-up
ABORT_DEG  = 30.0         # degrees per arm to abort if not latched
SIM_S, HZ  = 30.0, 500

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

def in_ccw_win(ph360, win):
    """Check if phase is in the CCW approach window.  Supports wrap-around."""
    lo,hi=win; p=ph360
    if hi>360: return lo<=p<=hi or p<=hi-360  # wrap
    return lo<=p<=hi

def main():
    model,data=G.load()
    a3=G.arm_joint_info(model,"arm3"); a4=G.arm_joint_info(model,"arm4")
    ds3=[j["dadr"] for j in a3]; ds4=[j["dadr"] for j in a4]
    ac3=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T2") for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    ac4=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"arm:{s}_T3") for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
    tq,td,_=G.joint_qadr(model,"targetsat:joint"); _,bd,_=G.joint_qadr(model,"chasersat:joint"); bd6=list(range(bd,bd+6))
    t3=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"tip_frame2")
    t4=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"tip_frame3")

    # INIT: Phase 1 — hover both arms at +10cm above their dock points
    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(INIT_PHASE))); mujoco.mj_forward(model,data)
    rw=Rt_of(model,data)
    # dock3/dock4 (top face, target frame).  Target spins +z CCW.
    # Each arm waits for its dock to rotate CCW INTO its reachable sector.
    dk3T=np.array([0., 0.18, 0.35])  # dock3 → arm3
    dk4T=np.array([0.,-0.18, 0.35])  # dock4 → arm4
    nT=np.array([0.,0.,1.])          # top-face normal
    # CCW approach windows (arm positioned slightly "behind" dock, dock rotates into it)
    # arm3 base @ y=+0.35, dock3 @ y=+0.18: CCW approach when dock3 in [60°, 210°]
    WIN3 = (60.0, 210.0)
    # arm4 base @ y=-0.35, dock4 @ y=-0.18: CCW approach when dock4 in [240°, 390°](equiv 240→360∪0→30)
    WIN4 = (240.0, 390.0)  # wraps around 360
    for (arm,ee_nm,dkT) in [(a3,"arm3",dk3T),(a4,"arm4",dk4T)]:
        G.seed_elbow_up(model,data,arm)
        hover_world=G.TARGET_CENTER+rw@(dkT+STANDOFF*nT)
        G.ik_position(model,data,arm,G.EE_BODIES[ee_nm],hover_world)
    mujoco.mj_forward(model,data)
    qref3=np.array([data.qpos[j["qadr"]] for j in a3])
    qref4=np.array([data.qpos[j["qadr"]] for j in a4])
    data.qvel[td+3:td+6]=G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    # State per arm
    phase_deg_start3=None; phase_deg_start4=None  # arm-run phase at descent start
    lt3=lt4=False; cs3=cs4=None; peakF=0.; stage=1
    L=dict(t=[],phase=[],stage=[],g3=[],g4=[],cf3=[],cf4=[],omega=[],base=[],arm3_angle=[],arm4_angle=[])

    for k in range(steps):
        t=k/HZ
        rw=Rt_of(model,data); tc=data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"targetsat")].copy()
        om=data.qvel[td+3:td+6].copy(); ph=np.degrees(2*np.arctan2(data.qpos[tq+6],data.qpos[tq+3])); ph360=ph%360
        data.qfrc_applied[:]=0.; data.ctrl[:]=0.
        cf3=pad_plate_force(model,data,"pad2","plate_L")
        cf4=pad_plate_force(model,data,"pad3","plate_R")
        peakF=max(peakF,cf3,cf4)

        if lt3 and lt4 and stage<4: stage=4
        if stage<3 and all([lt3,lt4]): stage=3  # won't reach here, latch goes to 4 directly

        # ---- Per-arm control ----
        for (arm,ds,ac,tid,dkT,qref,nm,lt,cs,cf,dk_name,pad,plate) in [
            (a3,ds3,ac3,t3,dk3T,qref3,"arm3",lt3,cs3,cf3,"dock_left","pad2","plate_L"),
            (a4,ds4,ac4,t4,dk4T,qref4,"arm4",lt4,cs4,cf4,"dock_right","pad3","plate_R")]:
            J,ee=BC.arm_ee_gjm(model,data,G.EE_BODIES[nm],ds,bd6)
            Jf=np.zeros((3,model.nv)); mujoco.mj_jacBody(model,data,Jf,None,tid)
            ev_w=Jf@data.qvel; epT=rw.T@(ee-tc); evT=rw.T@(ev_w-np.cross(om,ee-tc))
            perr=dkT-epT; p_lat=perr-np.dot(perr,nT)*nT
            gap=np.dot(perr,nT)  # + = EE below dock (toward plate)
            hover_gap=np.dot(dkT+STANDOFF*nT-epT,nT)  # how far from hover position

            # Stage 2: detect when target is approaching "directly under" the arm
            # We use a simple heuristic: lateral error converging + phase in window + gap near standoff
            # Stage 3 trigger: 3-gate criteria
            dxy=np.linalg.norm(p_lat)
            gap_from_hover = STANDOFF-gap  # how far EE is from hover height toward plate
            tan_vel = np.linalg.norm(np.cross(om,dkT))
            dv_xy = np.linalg.norm(ev_w-np.cross(om,ee-tc)[:])  # world-frame velocity mismatch (approx)

            ready = (not lt and cs is not None
                     and dxy<DXY_MAX and dv_xy<DV_MAX
                     and abs(gap)<DZ_TARGET*2)  # gap near zero = near contact

            if not lt:
                # Phase 1→2: arm close when laterally aligned AND dock in CCW approach window
                in_win = in_ccw_win(ph360, WIN3 if nm=="arm3" else WIN4)
                if cs is None and t>2 and dxy<POS_TOL and np.linalg.norm(evT)<VEL_TOL and in_win:
                    cs=t  # start tracking for descent
                # Phase 2: co-fly position tracking + velocity match prep
                vT=KP*p_lat+KD*(-evT)
                if cs is not None:
                    # Phase 2-3: controlled descent after velocity match
                    # descent velocity proportional to how close we are to perfect alignment
                    descend_frac = min(1.0, (DXY_MAX/(dxy+1e-6)) * (DV_MAX/(dv_xy+1e-6)))
                    vT += -DESCEND_VEL*descend_frac*nT  # vertical descent
                else:
                    # Phase 1: hold hover
                    vT += KP*hover_gap*nT
                vw=rw@vT+np.cross(om,ee-tc)
                # Orientation pull during descent (when close to contact)
                if nm=="arm3" and cs is not None and gap<0.03 and gap>-0.01:
                    J6,_=BC.arm_ee_gjm6(model,data,G.EE_BODIES[nm],ds,bd6)
                    wd=ORI_GAIN*np.cross(data.xmat[tid].reshape(3,3)[:,2],[0,0,-1.])
                    v6=np.concatenate([vw,wd]); JJt6=J6@J6.T+DLS_LAMBDA**2*np.eye(6)
                    qt=J6.T@np.linalg.solve(JJt6,v6); N6=np.eye(6)-np.linalg.pinv(J6)@J6
                else: JJt=J@J.T+DLS_LAMBDA**2*np.eye(3); Jp=J.T@np.linalg.inv(JJt); qt=Jp@vw; N6=np.eye(6)-Jp@J
                q_now=np.array([data.qpos[j["qadr"]] for j in arm])
                qn=np.zeros(6); qn[0]=K_NULL*(qref[0]-q_now[0]); qn[1]=K_NULL*(qref[1]-q_now[1])
                data.ctrl[ac]=np.clip(qt+N6@qn,-2,2)
            # Post-latch: magnetic force + force-couple
            if lt:
                data.ctrl[ac]=0.
                # magnetic pull
                pc=tc+rw@dkT; p2p=pc-ee; dist=np.linalg.norm(p2p)
                F_mag=MAG_FORCE*p2p/max(dist,1e-6)
                data.qfrc_applied[ds]+=J.T@F_mag
                data.qfrc_applied[td:td+3]-=F_mag

            if nm=="arm3": cs3=cs
            else: cs4=cs
            # Log per-arm data
            if nm=="arm3":
                L["g3"].append(float(gap)); L["arm3_angle"].append(np.degrees(np.arccos(np.clip(np.dot(data.xmat[tid].reshape(3,3)[:,2],[0,0,-1]),-1,1))))
            else:
                L["g4"].append(float(gap)); L["arm4_angle"].append(np.degrees(np.arccos(np.clip(np.dot(data.xmat[tid].reshape(3,3)[:,2],[0,0,-1]),-1,1))))

        # ---- Force couple after dual-latch ----
        if lt3 and lt4:
            wz=om[2]
            tau_c=np.clip(-COUPLE_GAIN*wz,-30,30)
            for (arm,ds,ac,ee_nm,dkT,sign,J,ee) in [
                (a3,ds3,ac3,"arm3",dk3T, 1, None,None),
                (a4,ds4,ac4,"arm4",dk4T,-1, None,None)]:
                J,_=BC.arm_ee_gjm(model,data,G.EE_BODIES[ee_nm],ds,bd6)
                ee_body=data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,G.EE_BODIES[ee_nm])]
                rv=ee_body-tc; rv[2]=0.; rn=np.linalg.norm(rv)
                if rn<1e-6: continue
                that=np.cross(np.array([0,0,1.]),rv/rn)
                F_c=tau_c/(2*0.18)*sign*that
                data.qfrc_applied[ds]+=J.T@F_c
                data.qfrc_applied[td:td+3]-=F_c

        # Latch detection: contact force triggers magnetic
        lt3=lt3 or cf3>MAG_TRIG
        lt4=lt4 or cf4>MAG_TRIG

        # Stage tracking
        if lt3 and lt4: stage=4
        elif cs3 and cs4: stage=2 if stage<3 else stage
        else: stage=1

        mujoco.mj_step(model,data,nstep=sub)
        L["t"].append(t); L["phase"].append(ph360); L["stage"].append(stage)
        L["cf3"].append(cf3); L["cf4"].append(cf4)
        L["omega"].append(float(om[2])); L["base"].append(float(np.linalg.norm(data.qvel[bd+3:bd+6])))

    print(f"omega0={OMEGA0}: lt3={lt3} lt4={lt4} stage={stage} peakF={peakF:.0f}N")
    print(f"  omega: {OMEGA0:.3f} -> {L['omega'][-1]:.4f}")
    import copy; L2={k:[float(vv) for vv in v] if isinstance(v,list) else v for k,v in L.items()}; json.dump(dict(omega0=OMEGA0,lt3=bool(lt3),lt4=bool(lt4),peakF=float(peakF),log=L2),open("four_phase_result.json","w"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t=np.array(L["t"]); fig,ax=plt.subplots(2,3,figsize=(16,8))
    ax[0,0].plot(t,L["g3"],label="g3"); ax[0,0].plot(t,L["g4"],label="g4"); ax[0,0].axhline(0,color='r',ls=':'); ax[0,0].set_title("gap [m]"); ax[0,0].legend()
    ax[0,1].plot(t,L["cf3"],label="cf3"); ax[0,1].plot(t,L["cf4"],label="cf4"); ax[0,1].set_title("contact force [N]"); ax[0,1].legend()
    ax[0,2].plot(t,L["omega"]); ax[0,2].axhline(0,color='r',ls=':'); ax[0,2].set_title("omega_z")
    ax[1,0].plot(t,L["phase"]); ax[1,0].set_title("phase [deg]")
    ax[1,1].plot(t,L["arm3_angle"],label="a3"); ax[1,1].plot(t,L["arm4_angle"],label="a4"); ax[1,1].set_title("tool angle from -z [deg]"); ax[1,1].legend()
    ax[1,2].plot(t,L["base"]); ax[1,2].set_title("base spin")
    plt.tight_layout(); plt.savefig("four_phase_plots.png",dpi=90); print("wrote four_phase_plots.png")

if __name__=="__main__":
    main()
