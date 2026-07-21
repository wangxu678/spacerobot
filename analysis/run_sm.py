import numpy as np, mujoco, imageio.v2 as imageio
import gate_a_reachability as G, gate_bc_dynamics as BC
G.JOINT_SUFFIX['arm1']=''; G.JOINT_SUFFIX['arm2']='1'
DOCK_Z=0.35; BOARD_TOP=0.34; PAD_R=0.03; GAP_C=DOCK_Z-(BOARD_TOP+PAD_R)-0.003
OM=0.1; ST=0.07; HZ=500; KP=12.; KD=1.; KN=1.; DL=0.1
V_FAST=0.04; V_SLOW=0.005; F_ENTER=2.0; F_EXIT=0.5; T_SETTLE=0.2
model,data=G.load()
a3=G.arm_joint_info(model,'arm3'); a4=G.arm_joint_info(model,'arm4'); ds3=[j['dadr'] for j in a3]; ds4=[j['dadr'] for j in a4]
ac3=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f'arm:{s}_T2') for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
ac4=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f'arm:{s}_T3') for s in ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')]
tq,td,_=G.joint_qadr(model,'targetsat:joint'); _,bd,_=G.joint_qadr(model,'chasersat:joint'); bd6=list(range(bd,bd+6))
t3=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'tip_frame2'); t4=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'tip_frame3')
p3=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pad_body2'); p4=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pad_body3')
dk3T=np.array([0.,-0.18,DOCK_Z]); dk4T=np.array([0.,0.18,DOCK_Z]); nT=np.array([0.,0.,1.])
q_seed=np.radians([0,-90,90,-90,-90,0])
mujoco.mj_resetData(model,data)
G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(180))); mujoco.mj_forward(model,data)
rw=data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'targetsat')].reshape(3,3)
for (arm,nm,dkT,tid,dk_w) in [(a3,'arm3',dk3T,t3,G.site_world_pos(model,data,'dock_right')),
                                (a4,'arm4',dk4T,t4,G.site_world_pos(model,data,'dock_left'))]:
    for kk in range(6): data.qpos[arm[kk]['qadr']]=q_seed[kk]
    G.ik_position(model,data,arm,G.EE_BODIES[nm],dk_w+np.array([0,0,ST]))
mujoco.mj_forward(model,data)
qref3=np.array([data.qpos[j['qadr']] for j in a3]); qref4=np.array([data.qpos[j['qadr']] for j in a4])
data.qvel[td+3:td+6]=np.array([0,0,1.])*OM
sub=int(round(1./HZ/model.opt.timestep))
def cf(m,d,p1,p2):
    pid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,p1); plid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,p2); t=0.
    for i in range(d.ncon):
        c=d.contact[i]; f6=np.zeros(6)
        if {c.geom1,c.geom2}=={pid,plid}: mujoco.mj_contactForce(m,d,i,f6); t+=np.linalg.norm(f6[:3])
    return t
s3=s4=0; ts2_3=ts2_4=None; tl3=tl4=0.; cs3=cs4=None; peakF=0.
frames=[]; ren=mujoco.Renderer(model,height=400,width=540)
for k in range(int(40*HZ)):
    t=k/HZ; rw=data.xmat[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'targetsat')].reshape(3,3)
    tc=data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'targetsat')].copy(); om=data.qvel[td+3:td+6].copy()
    data.ctrl[:]=0.; data.qfrc_applied[:]=0.
    # contact via wrist compression
    w3q=data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"wrist_c2")]]; w4q=data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"wrist_c3")]]
    F3=max(0.,-w3q)*500.; F4=max(0.,-w4q)*500.; peakF=max(peakF,F3,F4)
    both=(tc+rw@dk3T)[1]>tc[1] and (tc+rw@dk4T)[1]<tc[1]
    for (nm,arm,ds,ac,tid,pid,dkT,qref,st,ts2,tl,cs,F) in [
        ('arm3',a3,ds3,ac3,t3,p3,dk3T,qref3,s3,ts2_3,tl3,cs3,F3),
        ('arm4',a4,ds4,ac4,t4,p4,dk4T,qref4,s4,ts2_4,tl4,cs4,F4)]:
        # GJM for pad_body2 (includes compliant wrist in Jacobian, controls pad directly)
        pad_pos=data.xpos[pid]
        J,_=BC.arm_ee_gjm(model,data,'pad_body2' if nm=='arm3' else 'pad_body3',ds,bd6)
        Jf=np.zeros((3,model.nv)); mujoco.mj_jacBody(model,data,Jf,None,pid)
        ev_w=Jf@data.qvel
        pdT=rw.T@(pad_pos-tc); evT=rw.T@(ev_w-np.cross(om,pad_pos-tc))
        perr=dkT-pdT; p_lat=perr-np.dot(perr,nT)*nT; gap=np.dot(perr,nT)  # pad gap
        hgap=np.dot(dkT+ST*nT-pdT,nT); dxy=np.linalg.norm(p_lat)
        if st==0 and cs is None and t>1. and dxy<0.03 and np.linalg.norm(evT)<0.03 and both: cs=t; st=1
        if st==1 and F>=F_ENTER: st=2; ts2=t
        if st==1 and not both and t-tl>5.: st=0; cs=None
        if both: tl=t
        if st==2:
            if ts2 is not None and (t-ts2)>=T_SETTLE: st=3  # lock contact, no fallback
        vT_xy=KP*p_lat+KD*(-evT+np.dot(evT,nT)*nT)
        if st==0: vT_z=KP*hgap
        elif st==1:
            if both: vT_z=-V_SLOW if gap>GAP_C+0.02 else -V_FAST
            else: vT_z=KP*hgap
        elif st==2:
            vT_z=0.
            ramp=min(1.,(t-ts2)/0.05) if ts2 else 1.
            pc=tc+rw@dkT+np.array([0,0,BOARD_TOP-DOCK_Z+0.005]); p2p=pc-pad_pos; d=np.linalg.norm(p2p)
            Fm=200.*ramp*p2p/max(d,1e-6); data.qfrc_applied[ds]+=J.T@Fm; data.qfrc_applied[td:td+3]-=Fm
        elif st==3:
            vT_z=0.3*KP*(GAP_C-gap)  # soft spring hold at contact
            pc=tc+rw@dkT+np.array([0,0,BOARD_TOP-DOCK_Z+0.005]); p2p=pc-pad_pos; d=np.linalg.norm(p2p)
            Fm=200.*p2p/max(d,1e-6); data.qfrc_applied[ds]+=J.T@Fm; data.qfrc_applied[td:td+3]-=Fm
        vT=vT_xy+vT_z*nT; vw=rw@vT+np.cross(om,pad_pos-tc)
        JJt=J@J.T+DL**2*np.eye(3); Jp=J.T@np.linalg.inv(JJt); qt=Jp@vw
        qn=np.zeros(6); qnow=np.array([data.qpos[j['qadr']] for j in arm]); qn[0]=KN*(qref[0]-qnow[0]); qn[1]=KN*(qref[1]-qnow[1])
        data.ctrl[ac]=np.clip(qt+(np.eye(6)-Jp@J)@qn,-2,2)
        if nm=='arm3': cs3=cs; s3=st; ts2_3=ts2; tl3=tl
        else: cs4=cs; s4=st; ts2_4=ts2; tl4=tl
    mujoco.mj_step(model,data,nstep=sub)
    if k%25==0: ren.update_scene(data,camera='cam_oblique'); frames.append(np.ascontiguousarray(ren.render()))
    if k%500==0:
        g3=np.dot(dk3T-rw.T@(data.xpos[p3]-tc),nT)*100; g4=np.dot(dk4T-rw.T@(data.xpos[p4]-tc),nT)*100
        print(f't={t:.0f} s3={s3} s4={s4} g3={g3:.1f} g4={g4:.1f} F3={F3:.1f} F4={F4:.1f}')
imageio.mimsave('sm_pure_vel.mp4',frames,fps=20,macro_block_size=None)
print(f'wrote sm_pure_vel.mp4 ({len(frames)} frames) s3={s3} s4={s4} peakF={peakF:.0f}N om={OM:.3f}->{om[2]:.4f}')
ren.close()
