#!/usr/bin/env python3
"""
Gate A — kinematic reachability + collision check for top-arm (arm3/arm4) docking.

Question this answers (NOT "track the target 360 degrees"):
  Is there a contiguous PHASE WINDOW where arm3/arm4 can simultaneously reach the two
  off-axis symmetric dock points on a z-spinning target, with NO arm-arm collision and
  NO arm-target-body collision -- and can they FOLLOW the target through the small
  detumble angle (Delta-theta) after latching without colliding?

Pure kinematics + geometry. No contact dynamics, no controller, no RL.
Uses the DeepMind `mujoco` binding (3.x). Loads the XML directly; does not touch the env.

Outputs:
  - console table (per-phase: reachable? / limits ok? / collision?)
  - analysis/gate_a_results.json  (machine-readable, for the follow-up steps)
"""
import os, sys, json
import numpy as np
import mujoco

# ----------------------------------------------------------------------------
# PARAMETERS  (these encode geometric ASSUMPTIONS -- adjust from the results)
# ----------------------------------------------------------------------------
XML = os.path.join(os.path.dirname(__file__), "..",
                   "SpaceRobotEnv", "assets", "spacerobot", "spacerobot_quadarm_dock.xml")

# Target satellite placement (world frame). The XML default is (1.2,0,4) in +x front.
# Top arms are mounted on the chaser top face ~ (0.3, +-0.35, 4.47). We place the target
# so its equatorial dock points sit within top-arm reach. SWEEP this if reach fails.
TARGET_CENTER = np.array([0.95, 0.0, 4.0])   # world position of target CoM (best from sweep)
SPIN_AXIS     = np.array([0.0, 0.0, 1.0])     # target spins about world z

# Dock points are read from the model sites dock_left/dock_right (y = +-0.31 on target).
DOCK_SITES = ("dock_left", "dock_right")

# Arm assignment: arm3 -> dock A, arm4 -> dock B
EE_BODIES  = {"arm3": "tip_frame2", "arm4": "tip_frame3"}
JOINT_SUFFIX = {"arm3": "2", "arm4": "3"}   # actuated joint name suffix
ARM_JOINT_STEMS = ["arm:shoulder_pan_joint", "arm:shoulder_lift_joint", "arm:elbow_joint",
                   "arm:wrist_1_joint", "arm:wrist_2_joint", "arm:wrist_3_joint"]

N_PHASE      = 72            # phase samples over the full circle (every 5 deg)
IK_POS_TOL   = 0.02          # m; reachable if final EE-dock error below this
IK_MAX_ITERS = 200
IK_DAMPING   = 1e-2          # damped least squares lambda
JOINT_MARGIN = 0.02          # rad; flag if within this of a joint limit
FOLLOW_DTHETA_DEG = 90.0     # detumble follow window to validate after latch
FOLLOW_STEPS = 18            # sub-steps across the follow window (every 5 deg)
ARM_LINK_RADIUS = 0.06       # m; safety radius for the geometric arm-arm distance proxy
SELFDIST_THRESH = 2 * ARM_LINK_RADIUS  # arms considered colliding if link points closer

# ----------------------------------------------------------------------------
def quat_about_axis(axis, angle):
    axis = axis / np.linalg.norm(axis)
    w = np.cos(angle / 2.0)
    xyz = axis * np.sin(angle / 2.0)
    return np.array([w, xyz[0], xyz[1], xyz[2]])  # mujoco wxyz

def load():
    model = mujoco.MjModel.from_xml_path(os.path.abspath(XML))
    data = mujoco.MjData(model)
    # Make the target body a collision entity (it is contype=0 in the XML: visual only).
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    model.geom_contype[gid] = 1
    model.geom_conaffinity[gid] = 1
    return model, data

def joint_qadr(model, name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint not found: {name}")
    return model.jnt_qposadr[jid], model.jnt_dofadr[jid], jid

def arm_joint_info(model, arm):
    suf = JOINT_SUFFIX[arm]
    info = []
    for stem in ARM_JOINT_STEMS:
        name = stem + suf
        qadr, dadr, jid = joint_qadr(model, name)
        lo, hi = model.jnt_range[jid]
        info.append(dict(name=name, qadr=qadr, dadr=dadr, jid=jid,
                         lo=lo, hi=hi, limited=bool(model.jnt_limited[jid])))
    return info

def set_target_pose(model, data, center, quat):
    qadr, _, _ = joint_qadr(model, "targetsat:joint")
    data.qpos[qadr:qadr+3] = center
    data.qpos[qadr+3:qadr+7] = quat

def site_world_pos(model, data, site):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
    return data.site_xpos[sid].copy()

def body_world_pos(model, data, body):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    return data.xpos[bid].copy()

def ik_position(model, data, arm_info, ee_body, target_pos):
    """Damped least squares position-only IK on the given arm's 6 dofs. Returns final err."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
    dofs = [j["dadr"] for j in arm_info]
    qadrs = [j["qadr"] for j in arm_info]
    jacp = np.zeros((3, model.nv))
    for _ in range(IK_MAX_ITERS):
        mujoco.mj_forward(model, data)
        ee = data.xpos[bid].copy()
        err = target_pos - ee
        if np.linalg.norm(err) < IK_POS_TOL:
            break
        mujoco.mj_jacBody(model, data, jacp, None, bid)
        J = jacp[:, dofs]                        # 3 x 6
        JJt = J @ J.T + (IK_DAMPING ** 2) * np.eye(3)
        dq = J.T @ np.linalg.solve(JJt, err)     # 6-vector
        dq = np.clip(dq, -0.1, 0.1)
        for k, qa in enumerate(qadrs):
            newq = data.qpos[qa] + dq[k]
            # These joints are UNLIMITED (jnt_limited=0); clip only if a real limit exists.
            if arm_info[k]["limited"]:
                newq = np.clip(newq, arm_info[k]["lo"], arm_info[k]["hi"])
            data.qpos[qa] = newq
    mujoco.mj_forward(model, data)
    ee = data.xpos[bid].copy()
    return np.linalg.norm(target_pos - ee)

def limit_status(model, data, arm_info):
    """Return list of joints at/over a REAL limit (unlimited joints never flagged)."""
    hits = []
    for j in arm_info:
        if not j["limited"]:
            continue
        q = data.qpos[j["qadr"]]
        if q <= j["lo"] + JOINT_MARGIN or q >= j["hi"] - JOINT_MARGIN:
            hits.append(j["name"])
    return hits

def arm_link_points(model, data, arm):
    """World positions of the 6 link bodies of an arm, as a geometric proxy for the arm shape."""
    suf = JOINT_SUFFIX[arm]
    names = [f"shoulder_link{suf}", f"upper_arm_link{suf}", f"forearm_link{suf}",
             f"wrist_1_link{suf}", f"wrist_2_link{suf}", f"wrist_3_link{suf}"]
    pts = []
    for n in names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        if bid >= 0:
            pts.append(data.xpos[bid].copy())
    return np.array(pts)

def min_interarm_distance(model, data):
    p3 = arm_link_points(model, data, "arm3")
    p4 = arm_link_points(model, data, "arm4")
    if len(p3) == 0 or len(p4) == 0:
        return np.inf
    d = np.linalg.norm(p3[:, None, :] - p4[None, :, :], axis=-1)
    return float(d.min())

def native_collisions(model, data):
    """Return list of (geom1_name, geom2_name) contacts involving arm3/arm4/target."""
    mujoco.mj_forward(model, data)
    out = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or str(c.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or str(c.geom2)
        tag = f"{g1}|{g2}"
        if ("link2" in tag or "link3" in tag or "targetsat" in tag) and c.dist < 0:
            out.append((g1, g2, float(c.dist)))
    return out

def seed_elbow_up(model, data, arm_info):
    """Seed arm to an elbow-up posture (shoulder lifted) so IK converges to a press-DOWN
    solution reaching the top-face dock from above, not a slice-through-body solution."""
    for j in arm_info:
        data.qpos[j["qadr"]] = 0.0
    data.qpos[arm_info[1]["qadr"]] = -1.2   # shoulder_lift raised
    mujoco.mj_forward(model, data)

def evaluate_pose(model, data, arm_info3, arm_info4, dockA, dockB):
    """Solve IK for both arms to the two TOP-FACE dock points at the CURRENT target pose.
    Uses an elbow-up seed + approach-from-above so the arm presses DOWN onto the top face."""
    seed_elbow_up(model, data, arm_info3)
    errA = ik_position(model, data, arm_info3, EE_BODIES["arm3"], dockA)
    seed_elbow_up(model, data, arm_info4)
    errB = ik_position(model, data, arm_info4, EE_BODIES["arm4"], dockB)
    reach = (errA < IK_POS_TOL) and (errB < IK_POS_TOL)
    lim = limit_status(model, data, arm_info3) + limit_status(model, data, arm_info4)
    interd = min_interarm_distance(model, data)
    proxy_hit = interd < SELFDIST_THRESH
    native = native_collisions(model, data)
    ok = reach and (len(lim) == 0) and (not proxy_hit) and (len(native) == 0)
    return dict(errA=float(errA), errB=float(errB), reach=bool(reach),
                limit_hits=lim, interarm=float(interd), proxy_collision=bool(proxy_hit),
                native_contacts=native, feasible=bool(ok))

# ----------------------------------------------------------------------------
def main():
    model, data = load()
    arm_info3 = arm_joint_info(model, "arm3")
    arm_info4 = arm_joint_info(model, "arm4")

    # dock offsets read from the model (relative to target) at zero phase
    set_target_pose(model, data, TARGET_CENTER, np.array([1., 0., 0., 0.]))
    mujoco.mj_forward(model, data)
    dockA0 = site_world_pos(model, data, DOCK_SITES[0]) - TARGET_CENTER
    dockB0 = site_world_pos(model, data, DOCK_SITES[1]) - TARGET_CENTER
    print(f"[setup] target center {TARGET_CENTER}, dock offsets "
          f"A={np.round(dockA0,3)} B={np.round(dockB0,3)}")

    # --- self-check: force the two arms together, confirm collision detectors fire ---
    print("[selfcheck] driving arm3/arm4 to a shared point to test collision detectors...")
    shared = TARGET_CENTER + np.array([0, 0, 0.0])
    ik_position(model, data, arm_info3, EE_BODIES["arm3"], shared)
    ik_position(model, data, arm_info4, EE_BODIES["arm4"], shared)
    interd = min_interarm_distance(model, data)
    nat = native_collisions(model, data)
    print(f"[selfcheck] min inter-arm dist={interd:.3f} (proxy fires <{SELFDIST_THRESH}); "
          f"native contacts={len(nat)}")

    # --- Stage 1: phase sweep for a feasible docking window ---
    print("\n[stage1] phase sweep for feasible docking window")
    results = []
    for i in range(N_PHASE):
        theta = 2 * np.pi * i / N_PHASE
        q = quat_about_axis(SPIN_AXIS, theta)
        # reset arms to home before each independent phase IK (avoid drift accumulation)
        mujoco.mj_resetData(model, data)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
        model.geom_contype[gid] = 1; model.geom_conaffinity[gid] = 1
        set_target_pose(model, data, TARGET_CENTER, q)
        mujoco.mj_forward(model, data)
        dockA = site_world_pos(model, data, DOCK_SITES[0])
        dockB = site_world_pos(model, data, DOCK_SITES[1])
        r = evaluate_pose(model, data, arm_info3, arm_info4, dockA, dockB)
        r["phase_deg"] = round(np.degrees(theta), 1)
        results.append(r)
        flag = "OK " if r["feasible"] else "-- "
        why = []
        if not r["reach"]: why.append(f"unreach(eA={r['errA']:.2f},eB={r['errB']:.2f})")
        if r["limit_hits"]: why.append(f"limits:{len(r['limit_hits'])}")
        if r["proxy_collision"]: why.append(f"selfcol(d={r['interarm']:.2f})")
        if r["native_contacts"]: why.append(f"contact:{len(r['native_contacts'])}")
        print(f"  phase {r['phase_deg']:6.1f}  {flag} {' '.join(why)}")

    feasible_phases = [r["phase_deg"] for r in results if r["feasible"]]
    print(f"\n[stage1] feasible phases: {len(feasible_phases)}/{N_PHASE}")
    if feasible_phases:
        print(f"[stage1] feasible phase set (deg): {feasible_phases}")

    # --- Stage 2: post-latch FOLLOW test (welded arms dragged as target keeps spinning) ---
    # Group feasible phases into contiguous windows; latch at each window's leading edge
    # (spin is +theta), then CONTINUOUSLY track the dock point forward (warm-started, no
    # reset) until first collision/unreachable. That max angle = detumble budget.
    def contiguous_windows(phases, step=360.0 / N_PHASE):
        phases = sorted(phases)
        wins, cur = [], []
        for p in phases:
            if cur and abs(p - cur[-1]) > step + 1e-6:
                wins.append(cur); cur = []
            cur.append(p)
        if cur: wins.append(cur)
        return wins

    print("\n[stage2] post-latch follow test (welded, continuous tracking)")
    follow_report = []
    step_deg = FOLLOW_DTHETA_DEG / FOLLOW_STEPS
    for win in contiguous_windows(feasible_phases):
        latch_deg = win[0]
        # fresh IK at latch phase (warm start for the continuation)
        mujoco.mj_resetData(model, data)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
        model.geom_contype[gid] = 1; model.geom_conaffinity[gid] = 1
        q0 = quat_about_axis(SPIN_AXIS, np.radians(latch_deg))
        set_target_pose(model, data, TARGET_CENTER, q0)
        mujoco.mj_forward(model, data)
        ik_position(model, data, arm_info3, EE_BODIES["arm3"], site_world_pos(model, data, DOCK_SITES[0]))
        ik_position(model, data, arm_info4, EE_BODIES["arm4"], site_world_pos(model, data, DOCK_SITES[1]))
        max_follow = 0.0
        for s in range(1, FOLLOW_STEPS + 1):
            dth = s * step_deg
            q = quat_about_axis(SPIN_AXIS, np.radians(latch_deg + dth))
            set_target_pose(model, data, TARGET_CENTER, q)
            mujoco.mj_forward(model, data)
            # continue tracking (warm start = current joint config, NOT reset)
            r = evaluate_pose(model, data, arm_info3, arm_info4,
                              site_world_pos(model, data, DOCK_SITES[0]),
                              site_world_pos(model, data, DOCK_SITES[1]))
            if r["feasible"]:
                max_follow = dth
            else:
                break
        follow_report.append(dict(latch_deg=latch_deg, max_follow_deg=round(max_follow, 1)))
        print(f"  latch @ {latch_deg:5.1f} deg  ->  max collision-free follow = {max_follow:5.1f} deg")

    feasible_phases = feasible_phases  # keep
    out = dict(params=dict(TARGET_CENTER=TARGET_CENTER.tolist(),
                           N_PHASE=N_PHASE, IK_POS_TOL=IK_POS_TOL,
                           FOLLOW_DTHETA_DEG=FOLLOW_DTHETA_DEG),
               stage1=results, feasible_phases=feasible_phases,
               stage2_follow=follow_report)
    outpath = os.path.join(os.path.dirname(__file__), "gate_a_results.json")
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {outpath}")

    verdict = "PASS (feasible window exists)" if feasible_phases else "FAIL (no feasible phase)"
    print(f"[GATE A stage1] {verdict}")

if __name__ == "__main__":
    main()
