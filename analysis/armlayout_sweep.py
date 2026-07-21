#!/usr/bin/env python3
"""
Expensive B2: arm-layout sweep (simulation only, no hardware change, original side-arm XML
untouched). Sweeps the TOP-arm mount bodies chasersat_base3/base4:
  - y spacing +-Y, x position X, outward tilt (rotation about world x, mirrored per arm)
via runtime model.body_pos / model.body_quat (position-level -> mj_forward recomputes).
Fixed: dock r_y=0.55, target x=0.95, tilt=0 (known cheap-B2 optimum). Reports window + blocker,
top combos, phase-wheel plots for top 3, and a Pareto (window vs layout-change magnitude).
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G

Y_SPACING = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
X_POS     = [0.20, 0.30, 0.40]
TILT_DEG  = [0.0, 15.0, 30.0]
CUR_Y, CUR_X = 0.35, 0.30
Z_MOUNT = 0.4726
N_PHASE = 72
TARGET_CENTER = np.array([0.95, 0.0, 4.55])

def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
def rx(theta):
    return np.array([np.cos(theta/2), np.sin(theta/2), 0, 0])

def set_layout(model, b3, b4, q3_0, q4_0, X, Y, tilt_deg):
    model.body_pos[b3] = [X,  Y, Z_MOUNT]
    model.body_pos[b4] = [X, -Y, Z_MOUNT]
    th = np.radians(tilt_deg)
    model.body_quat[b3] = qmul(rx(-th), q3_0)   # +y arm tilts toward +y (outward)
    model.body_quat[b4] = qmul(rx(+th), q4_0)   # -y arm tilts toward -y (outward)

def max_window(feas, n=N_PHASE):
    s=set(feas); best=0
    for st in s:
        if (st-1)%n in s: continue
        L=0;k=st
        while k%n in s: L+=1;k+=1
        best=max(best,L)
    return best*(360.0/n)

def eval_layout(model,data,arm3,arm4,b3,b4,q3_0,q4_0,X,Y,tilt):
    set_layout(model,b3,b4,q3_0,q4_0,X,Y,tilt)
    feas=[]; aT=aa=ur=0
    for i in range(N_PHASE):
        th=2*np.pi*i/N_PHASE; mujoco.mj_resetData(model,data)
        set_layout(model,b3,b4,q3_0,q4_0,X,Y,tilt)
        G.set_target_pose(model,data,TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,th)); mujoco.mj_forward(model,data)
        r=G.evaluate_pose(model,data,arm3,arm4,G.site_world_pos(model,data,"dock_left"),
                          G.site_world_pos(model,data,"dock_right"))
        if not r["reach"]: ur+=1
        tags=' '.join(g1+'|'+g2 for g1,g2,_ in r["native_contacts"])
        if 'targetsat' in tags: aT+=1
        if r["proxy_collision"]: aa+=1
        if r["feasible"]: feas.append(i)
    blk=max([("unreach",ur),("arm-target",aT),("arm-arm",aa)],key=lambda x:x[1])
    return feas, max_window(feas), blk[0]

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")
    b3=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"chasersat_base3")
    b4=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"chasersat_base4")
    q3_0=model.body_quat[b3].copy(); q4_0=model.body_quat[b4].copy()

    # sanity: baseline must reproduce 25 deg
    feas,win,blk=eval_layout(model,data,arm3,arm4,b3,b4,q3_0,q4_0,CUR_X,CUR_Y,0.0)
    print(f"[sanity] baseline Y={CUR_Y} X={CUR_X} tilt=0 -> window={win:.1f} deg (expect ~25)")

    rows=[]
    print(f"{'X':>5} {'Y':>5} {'tilt':>5} {'nfeas':>6} {'win':>6} {'blocker':>11}")
    for X in X_POS:
        for Y in Y_SPACING:
            for tilt in TILT_DEG:
                feas,win,blk=eval_layout(model,data,arm3,arm4,b3,b4,q3_0,q4_0,X,Y,tilt)
                chg=abs(Y-CUR_Y)+abs(X-CUR_X)+np.radians(tilt)*0.35
                rows.append(dict(X=X,Y=Y,tilt=tilt,nfeas=len(feas),win=win,blocker=blk,
                                 feas=feas,change=round(chg,3)))
                print(f"{X:5.2f} {Y:5.2f} {tilt:5.0f} {len(feas):6d} {win:6.1f} {blk:>11}")
    rows.sort(key=lambda r:(-r["win"],-r["nfeas"]))
    print("\n=== TOP 5 by window ===")
    for r in rows[:5]:
        print(f"  X={r['X']} Y={r['Y']} tilt={r['tilt']:.0f}  window={r['win']:.1f} deg  nfeas={r['nfeas']}  change={r['change']} (blk:{r['blocker']})")
    best=rows[0]
    v = ('>=40 ADOPT' if best['win']>=40 else '30-40 hybrid' if best['win']>=30 else '<30 rethink task')
    print(f"\n[verdict] best window={best['win']:.1f} deg -> {v}")
    json.dump(rows, open("armlayout_sweep.json","w"))

    # ---- plots: phase wheels (top 3) + pareto ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig=plt.figure(figsize=(15,4))
        for i,r in enumerate(rows[:3]):
            ax=fig.add_subplot(1,4,i+1,projection='polar')
            ang=np.array(r["feas"])*2*np.pi/N_PHASE
            ax.scatter(ang,np.ones_like(ang),c='g',s=40)
            ax.set_title(f"X={r['X']} Y={r['Y']} tilt={r['tilt']:.0f}\nwin={r['win']:.0f} deg",fontsize=9)
            ax.set_yticklabels([]); ax.set_ylim(0,1.2)
        axp=fig.add_subplot(1,4,4)
        ch=[r["change"] for r in rows]; wn=[r["win"] for r in rows]
        axp.scatter(ch,wn,alpha=0.5)
        # pareto front
        pf=sorted(rows,key=lambda r:r["change"])
        best_so=-1; pfx=[]; pfy=[]
        for r in pf:
            if r["win"]>best_so: best_so=r["win"]; pfx.append(r["change"]); pfy.append(r["win"])
        axp.plot(pfx,pfy,'r-o',label="Pareto front")
        axp.axhline(40,color='g',ls='--',label="40 deg target"); axp.axhline(25,color='gray',ls=':',label="current 25")
        axp.set_xlabel("layout change magnitude"); axp.set_ylabel("window [deg]"); axp.legend(fontsize=8)
        axp.set_title("Pareto: window vs layout change")
        plt.tight_layout(); plt.savefig("armlayout_summary.png",dpi=90); print("wrote armlayout_summary.png")
    except Exception as ex:
        print("plot failed:",ex)

if __name__=="__main__":
    main()
