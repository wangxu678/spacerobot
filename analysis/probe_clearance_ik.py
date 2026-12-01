"""P1-01 位形可行性（闸门实验）

问题：存不存在「末端垫片法向贴面 + 该臂所有 link 都不侵入目标立方体」的位形？

真值来源的教训（很关键）：
  1. 解析近似曾把「穿透 30 mm」误估成「间距 35 mm」，所以不能用解析；
  2. mj_geomDistance 对 mesh-mesh 会返回 0.000000（未实现/退化），也不可信；
  3. 唯一可信的是**仿真自己在用的碰撞管线**：把目标 contype/conaffinity 打开、
     给目标设一个较大的 geom_margin，然后读 d.contact[i].dist —— 这正是
     probe_intrusion.py 量到 30.8 mm 穿透的同一条通路。

所以本脚本：
  MjSpec 编出与 contact_bench 相同的模型（4 个末端球垫片 + 目标可碰 + margin=6 cm），
  对每个候选位形调用 mj_forward，从 d.contact 里读「该臂 link / 该臂垫片 ↔ 目标」的有符号距离。

判据：
  垫片→目标:  -2 mm < d  （允许 ≤2 mm 的轻微压入，因为本来就要接触）
  其它 link→目标: d > +5 mm（不在 contact 列表里也算通过，因为 margin=6 cm > 5 mm）
  基座→目标: d > +5 mm

输出：repo/spacerobot/docs/results/P1-01_feasibility.json
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_repo():
    """在几种常见位置里找到含 spacerobot_quadarm.xml 的仓库副本。"""
    cands = [".", "..", "repo/spacerobot", "repo/side-capture",
             "../repo/spacerobot", "../repo/side-capture"]
    for c in cands:
        p = os.path.abspath(os.path.join(HERE, c))
        if os.path.exists(os.path.join(p, "SpaceRobotEnv", "assets", "spacerobot",
                                       "spacerobot_quadarm.xml")):
            return p
    raise RuntimeError("找不到 SpaceRobotEnv 仓库副本（spacerobot_quadarm.xml）")


REPO = _find_repo()
REPO_REAL = REPO
sys.path.insert(0, REPO)
os.chdir(REPO)

import mujoco  # noqa: E402

SCENE = os.path.join(REPO, "SpaceRobotEnv", "assets", "spacerobot", "spacerobot_quadarm.xml")

ARM_BODIES = [
    ["base_link", "shoulder_link", "upper_arm_link", "forearm_link",
     "wrist_1_link", "wrist_2_link", "wrist_3_link", "tip_frame"],
] + [
    [f"{n}{a}" for n in ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
                         "wrist_1_link", "wrist_2_link", "wrist_3_link", "tip_frame")]
    for a in (1, 2, 3)
]
TIP = ["tip_frame", "tip_frame1", "tip_frame2", "tip_frame3"]
TOOL = (1, 1, 2, 2)          # 各臂工具轴在 wrist_3_link 局部坐标下的列索引
TGT_QPOS = 31
HALF = 0.30
PAD_R = 0.045
FACES = [("+x", [1, 0, 0]), ("-x", [-1, 0, 0]),
         ("+y", [0, 1, 0]), ("-y", [0, -1, 0]),
         ("+z", [0, 0, 1]), ("-z", [0, 0, -1])]
GAPS = [0.0, 0.02, 0.06]
N_RESTART = 100
POS_TOL = 0.005
AX_TOL = 10.0
CLEAR_MIN = 0.005
MARGIN = 0.06


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def build():
    """与 contact_bench.build 同构：注入 4 个球垫片，打开目标碰撞，加大 margin。"""
    spec = mujoco.MjSpec.from_file(SCENE)
    for tip in TIP:
        b = spec.body(tip)
        g = b.add_geom()
        g.name = "pad_" + tip
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [PAD_R, 0.0, 0.0]
        g.contype = 1
        g.conaffinity = 1
    g = spec.geom("targetsat_body")
    g.contype = 1
    g.conaffinity = 1
    g.margin = MARGIN
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[0:7] = [0, 0, 4, 1, 0, 0, 0]
    d.qpos[TGT_QPOS:TGT_QPOS + 7] = [0.95, 0, 4, 1, 0, 0, 0]
    d.qpos[7:31] = 0.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    return m, d


def arm_geom_sets(m):
    tgt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "chasersat")
    out = []
    for a in range(4):
        bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ARM_BODIES[a]}
        links = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies
                 and not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g).startswith("pad_")]
        pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad_" + TIP[a])
        out.append((links, pad))
    return out, tgt, base


def measure(m, d, links, pad, tgt, base):
    """跑一次碰撞检测，返回 (垫片间距, 其它 link 最小间距, 罪魁 geom 名, 基座间距)。"""
    mujoco.mj_forward(m, d)
    d_pad = MARGIN          # 若不在 contact 列表，说明 > MARGIN
    d_link = MARGIN
    worst = ""
    d_base = MARGIN
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if g1 == tgt:
            other = g2
        elif g2 == tgt:
            other = g1
        else:
            continue
        if other == pad:
            d_pad = min(d_pad, float(c.dist))
        elif other == base:
            d_base = min(d_base, float(c.dist))
        elif other in links:
            if float(c.dist) < d_link:
                d_link = float(c.dist)
                worst = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other)
    return d_pad, d_link, worst, d_base


def pose_ik(m, d, arm, p_des, n_des, seed, iters=400, lam=0.01, w=0.25, use_ori=True,
            n_axis=None, d_local=None):
    """use_ori=False 时只约束末端位置。

    工具轴的正确取法：**腕_3 原点 → tip_frame 原点** 的几何方向，在 wrist_3 局部
    坐标下是常向量 d_local（由零位形算出）。原先用 TOOL=(1,1,2,2) 猜"哪个局部轴是
    工具轴"，猜错了 123–155°，导致 ORI 变体全线 0/72 —— 那不是几何不可行，是约束
    加错了轴。垫片贴在腕部外侧，所以工具轴应**指向面**，即目标方向 = -外法向。
    """
    if n_axis is None:
        n_axis = n_des
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TIP[arm])
    wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                           "wrist_3_link" + ("" if arm == 0 else str(arm)))
    qadr, dadr = 7 + 6 * arm, 6 + 6 * arm
    dofs = list(range(dadr, dadr + 6))
    q = seed.copy()
    ep = p_des - d.xpos[tip]
    ea = np.zeros(3)
    for _ in range(iters):
        d.qpos[qadr:qadr + 6] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ep = p_des - d.xpos[tip]
        ta = d.xmat[wr].reshape(3, 3) @ d_local
        ea = np.cross(ta, n_axis)
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jp, jr, tip)
        if use_ori:
            J = np.vstack([jp[:, dofs], w * (-skew(ta) @ jr[:, dofs])])
            e = np.concatenate([ep, w * ea])
        else:
            J = jp[:, dofs]
            e = ep
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
        nrm = np.linalg.norm(dq)
        if nrm > 0.3:
            dq *= 0.3 / nrm
        q = q + dq
    d.qpos[qadr:qadr + 6] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    ta = d.xmat[wr].reshape(3, 3) @ d_local
    return q, float(np.linalg.norm(p_des - d.xpos[tip])), float(
        np.degrees(np.arccos(np.clip(ta @ n_axis, -1, 1))))


def main():
    quick = "--quick" in sys.argv
    n_restart = 60 if quick else N_RESTART
    gaps = [0.02] if quick else GAPS
    arms = [3] if quick else list(range(4))
    ax_tol = AX_TOL
    if "--ax" in sys.argv:
        ax_tol = float(sys.argv[sys.argv.index("--ax") + 1])
    if "--arms" in sys.argv:
        arms = [int(x) for x in sys.argv[sys.argv.index("--arms") + 1].split(",")]
    if "--gaps" in sys.argv:
        gaps = [float(x) for x in sys.argv[sys.argv.index("--gaps") + 1].split(",")]
    m, d = build()
    sets, tgt, base = arm_geom_sets(m)
    tip_id = {a: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TIP[a]) for a in range(4)}
    tc = np.array(d.qpos[TGT_QPOS:TGT_QPOS + 3], copy=True)
    rng = np.random.RandomState(7)
    rows = []

    # 工具轴：腕_3 原点 → tip_frame 原点的几何方向，在 wrist_3 局部坐标下是常向量
    D_LOCAL = {}
    for a in range(4):
        wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                               "wrist_3_link" + ("" if a == 0 else str(a)))
        v = np.array(d.xpos[tip_id[a]]) - np.array(d.xpos[wr])
        D_LOCAL[a] = d.xmat[wr].reshape(3, 3).T @ (v / max(np.linalg.norm(v), 1e-9))
    print("工具轴局部向量 D_LOCAL:", {a: np.round(D_LOCAL[a], 3) for a in range(4)})

    print("=" * 100)
    print("P1-01 位形可行性：垫片法向贴面 AND 臂身不入体   (真值 = 仿真碰撞管线 d.contact.dist)")
    print("判据: pad>-2mm  其它link>%.0fmm  基座>%.0fmm   pos<%.0fmm  ax<%.0fdeg  restarts=%d  margin=%.0fmm"
          % (1000 * CLEAR_MIN, 1000 * CLEAR_MIN, 1000 * POS_TOL, AX_TOL, n_restart, 1000 * MARGIN))
    print("=" * 100)

    if "--diag" in sys.argv:
        # 自检 A：零位形（臂张开，远离目标）应给出大间距
        for a in range(4):
            links, pad = sets[a]
            dpad, dlink, w, dbase = measure(m, d, links, pad, tgt, base)
            print("自检A 零位形 arm%d: link 最小间距 %+7.1f mm (%s)  基座 %+7.1f mm"
                  % (a, 1000 * dlink, w or "-", 1000 * dbase))
        # 自检 B：把目标搬到 arm0 的挂载点，必定深度穿入，必须量到大幅负值
        d.qpos[TGT_QPOS:TGT_QPOS + 3] = [0.30, 0.553, 4.08]
        mujoco.mj_forward(m, d)
        for a in (0, 1):
            links, pad = sets[a]
            dpad, dlink, w, dbase = measure(m, d, links, pad, tgt, base)
            print("自检B arm%d (目标搬到 arm0 挂载点): link 最小间距 %+7.1f mm (%s)"
                  % (a, 1000 * dlink, w or "-"))
        d.qpos[TGT_QPOS:TGT_QPOS + 3] = [0.95, 0.0, 4.0]
        mujoco.mj_forward(m, d)
        print("-" * 100)

    t0 = time.time()
    for arm in arms:
        links, pad = sets[arm]
        for fname, n in FACES:
            n = np.array(n, dtype=float)
            for gap in gaps:
                p_des = tc + n * (HALF + gap + PAD_R)
                out = {}
                for tag, use_ori, flip in (("FREE", False, False),
                                           ("ORI-", True, True),
                                           ("ORI+", True, False)):
                    n_axis = -n if flip else n
                    n_ok = 0
                    recs = []
                    for _ in range(n_restart):
                        q, e_pos, e_ax = pose_ik(m, d, arm, p_des, n,
                                                 rng.uniform(-np.pi, np.pi, 6),
                                                 use_ori=use_ori, n_axis=n_axis,
                                                 d_local=D_LOCAL[arm])
                        if not (np.isfinite(e_pos) and np.isfinite(e_ax)):
                            continue
                        if e_pos > POS_TOL:
                            continue
                        if use_ori and e_ax > ax_tol:
                            continue
                        n_ok += 1
                        dpad, dlink, w, dbase = measure(m, d, links, pad, tgt, base)
                        wr_id = mujoco.mj_name2id(
                            m, mujoco.mjtObj.mjOBJ_BODY,
                            "wrist_3_link" + ("" if arm == 0 else str(arm)))
                        axv = np.array(d.xpos[tip_id[arm]]) - np.array(d.xpos[wr_id])
                        axv /= max(np.linalg.norm(axv), 1e-9)
                        ang_geo = float(np.degrees(np.arccos(np.clip(axv @ (-n), -1, 1))))
                        ok = (dpad > -0.002) and (dlink > CLEAR_MIN) and (dbase > CLEAR_MIN)
                        recs.append(dict(q=q.tolist(), e_pos=round(e_pos, 5),
                                         e_ax=round(e_ax, 2), ang_geo=round(ang_geo, 1),
                                         d_pad=round(dpad, 4), d_link=round(dlink, 4),
                                         worst_geom=w, d_base=round(dbase, 4),
                                         feasible=bool(ok)))
                    best = max(recs, key=lambda r: r["d_link"]) if recs else None
                    out[tag] = dict(n_ik_ok=n_ok, n_feasible=sum(1 for r in recs if r["feasible"]),
                                    best=best, all=recs)
                row = dict(arm=arm, face=fname, gap=gap, **out)
                rows.append(row)
                print("arm%d %-3s gap=%.2f | FREE 合格%3d 可行%3d | ORI- 合格%3d 可行%3d %+7.1f | ORI+ 合格%3d 可行%3d %s"
                      % (arm, fname, gap,
                         out["FREE"]["n_ik_ok"], out["FREE"]["n_feasible"],
                         out["ORI-"]["n_ik_ok"], out["ORI-"]["n_feasible"],
                         1000 * out["ORI-"]["best"]["d_link"] if out["ORI-"]["best"] else float("nan"),
                         out["ORI+"]["n_ik_ok"], out["ORI+"]["n_feasible"],
                         ("  <<< FREE" if out["FREE"]["n_feasible"] else "")
                         + ("  <<< ORI-" if out["ORI-"]["n_feasible"] else "")))
        print("-" * 100)

    elapsed = time.time() - t0
    for tag in ("FREE", "ORI-", "ORI+"):
        feas = [r for r in rows if r[tag]["n_feasible"] > 0]
        print("[%s] 用时 %.1f s   可行组合 %d / %d" % (tag, elapsed, len(feas), len(rows)))
        for r in feas:
            b = r[tag]["best"]
            fz = sorted(x["ang_geo"] for x in r[tag]["all"] if x["feasible"])
            print("   arm%d %s gap=%.2f  n=%d  link间距 %.1f mm  pad间距 %.1f mm  ax %.0f°  几何轴角 min/中位 %.0f/%.0f°"
                  % (r["arm"], r["face"], r["gap"], r[tag]["n_feasible"],
                     1000 * b["d_link"], 1000 * b["d_pad"], b["e_ax"],
                     fz[0], fz[len(fz) // 2]))

    out = os.path.join(REPO_REAL, "docs", "results", "P1-01_feasibility.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(meta=dict(scene=SCENE, n_restart=n_restart, gaps=gaps, pad_r=PAD_R,
                                 pos_tol=POS_TOL, ax_tol=ax_tol, clear_min=CLEAR_MIN,
                                 margin=MARGIN, d_local={a: D_LOCAL[a].tolist() for a in D_LOCAL},
                                 elapsed_s=elapsed), rows=rows),
                  f, ensure_ascii=False)
    print("saved ->", out)


if __name__ == "__main__":
    main()
