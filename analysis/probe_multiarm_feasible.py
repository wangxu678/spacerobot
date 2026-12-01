"""候选 I 的几何闸门：多臂同时摩擦接触是否可行？

问题：能不能让 2 / 3 / 4 条臂**同时**贴在不同面上，且
  (a) 每个垫片都贴到指定面的面心（误差 < 5 mm），
  (b) 任何臂 link 都不侵入目标（净空 > 5 mm），
  (c) 臂与臂之间也不互相碰撞？

做法：
  1. 对每个 (臂, 面) 做垫片球心的位置 IK（探针会把腕部推到面外），
     用真碰撞管线判定净空，收集 30 个干净位形；
  2. 对每个组合（2/3/4 臂），随机抽取各臂的位形拼成整机位形，
     跑一次 mj_forward，分类统计接触：
       垫片-目标 = 正常；link-目标 / 臂-臂 = 失败原因；
  3. 输出每个组合的成功率与最好净空。

用法：python probe_multiarm_feasible.py [--probe 0.22] [--trials 2000]
"""

import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repo", "side-capture"))

import mujoco  # noqa: E402
import contact_bench as cb  # noqa: E402

PROBE = float(sys.argv[sys.argv.index("--probe") + 1]) if "--probe" in sys.argv else 0.22
TRIALS = int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 2000
N_RESTART = 400
KEEP = 30
GAP = 0.02
TOL = 0.005
CLEAR_MIN = 0.005

FACE_N = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0],
          "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}

LINE = ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
        "wrist_1_link", "wrist_2_link", "wrist_3_link", "tip_frame")
ARM_BODIES = [[n if a == 0 else n + str(a) for n in LINE] for a in range(4)]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def build():
    m, d, info = cb.build(flag=False, arm_collide=True, tgt_margin=0.06, probe_len=PROBE)
    cb.reset_state(m, d)
    return m, d, info


def classify(m):
    """geom -> (arm 序号, 是不是垫片)；目标 geom -> None"""
    tgt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    owner = {}
    pads = {}
    for a in range(4):
        bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ARM_BODIES[a]}
        pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad" + str(a))
        pads[a] = pid
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in bodies:
                owner[g] = (a, g == pid)
    return tgt, owner, pads


def pad_ik(m, d, arm, p_des, seed, iters=400, lam=0.01):
    """把垫片球心送到 p_des（探针偏移由 geom 本身带）。"""
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tip_frame" + ("" if arm == 0 else str(arm)))
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad" + str(arm))
    qa = 7 + 6 * arm
    dofs = list(range(6 + 6 * arm, 12 + 6 * arm))
    q = seed.copy()
    ep = np.zeros(3)
    for _ in range(iters):
        d.qpos[qa:qa + 6] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        pt = np.array(d.geom_xpos[pid], copy=True)
        ep = p_des - pt
        if np.linalg.norm(ep) < 5e-4:
            break
        jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, None, pt, tip)
        J = jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), ep)
        nn = np.linalg.norm(dq)
        if nn > 0.2:
            dq *= 0.2 / nn
        q = q + dq
    d.qpos[qa:qa + 6] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return q, float(np.linalg.norm(p_des - d.geom_xpos[pid]))


def self_state(m, d, arm, tgt, owner, pads):
    """单臂位形下：本臂 link 到目标的最小间距 + 本臂自碰撞数。"""
    mujoco.mj_forward(m, d)
    dmin = 0.06
    nself = 0
    for i in range(d.ncon):
        c = d.contact[i]
        a1, p1 = owner.get(c.geom1, (-1, False))
        a2, p2 = owner.get(c.geom2, (-1, False))
        if c.geom1 == tgt or c.geom2 == tgt:
            other = c.geom2 if c.geom1 == tgt else c.geom1
            oa, opad = owner.get(other, (-1, False))
            if oa == arm and not opad:
                dmin = min(dmin, float(c.dist))
        elif a1 == arm and a2 == arm:
            nself += 1
    return dmin, nself


def joint_state(m, d, tgt, owner, pads, arms):
    """整机位形下分类统计接触。

    注意：本模型的「视觉网格」在各臂内部本来就有轻微互穿（零位形下 forearm 与
    wrist_2 就差 −11.6 mm），所以**同一臂内部的自穿不参与否决**，只否决
    「臂身 vs 目标」和「臂 vs 臂」。
    """
    mujoco.mj_forward(m, d)
    res = dict(pad_gap={}, link_pen=0.06, self_hit=0, inter_hit=0, pad_hit=0)
    for i in range(d.ncon):
        c = d.contact[i]
        a1, p1 = owner.get(c.geom1, (-1, False))
        a2, p2 = owner.get(c.geom2, (-1, False))
        if c.geom1 == tgt or c.geom2 == tgt:
            other = c.geom2 if c.geom1 == tgt else c.geom1
            oa, opad = owner.get(other, (-1, False))
            if oa in arms and opad:
                res["pad_gap"][oa] = min(res["pad_gap"].get(oa, 1e9), float(c.dist))
                res["pad_hit"] += 1
            elif oa in arms:
                res["link_pen"] = min(res["link_pen"], float(c.dist))
        elif a1 >= 0 and a2 >= 0:
            if a1 == a2:
                res["self_hit"] += 1
            else:
                res["inter_hit"] += 1
    return res


def main():
    t0 = time.time()
    m, d, info = build()
    tgt, owner, pads = classify(m)
    tc = np.array(d.qpos[31:34], copy=True)
    rng = np.random.RandomState(3)
    pad_r = float(m.geom_size[pads[0]][0])

    print("=" * 96)
    print("多臂同时摩擦接触可行性   probe=%.2f m  gap=%.2f m  判据: pad<5mm, link净空>5mm, 无臂-臂碰"
          % (PROBE, GAP))
    print("=" * 96)

    # ---- 第一步：每个 (臂,面) 收集干净位形 ----
    pools = {}
    for arm in range(4):
        for fname in FACE_N:
            n = np.array(FACE_N[fname], float)
            p_des = tc + n * (0.3 + pad_r + GAP)
            good = []
            for _ in range(N_RESTART):
                cb.reset_state(m, d)
                q, err = pad_ik(m, d, arm, p_des, rng.uniform(-np.pi, np.pi, 6))
                if err > TOL:
                    continue
                d.qpos[7 + 6 * arm:13 + 6 * arm] = q
                dmin, nself = self_state(m, d, arm, tgt, owner, pads)
                if nself == 0 and dmin > CLEAR_MIN:
                    good.append(q)
                    if len(good) >= KEEP:
                        break
            pools[(arm, fname)] = good
            print("  arm%d -> %-3s 干净位形 %2d / %d" % (arm, fname, len(good), N_RESTART))
        print("-" * 96)

    # ---- 第二步：组合搜索 ----
    COMBOS = [
        ("两臂 ±y（现方案）", {0: "+y", 1: "-y"}),
        ("三臂 +z", {0: "+y", 1: "-y", 2: "+z"}),
        ("三臂 -x", {0: "+y", 1: "-y", 2: "-x"}),
        ("四臂 +z/-x", {0: "+y", 1: "-y", 2: "+z", 3: "-x"}),
        ("四臂 -x/+z", {0: "+y", 1: "-y", 2: "-x", 3: "+z"}),
        ("四臂 +z/+z", {0: "+y", 1: "-y", 2: "+z", 3: "+z"}),
        ("四臂 -x/-x", {0: "+y", 1: "-y", 2: "-x", 3: "-x"}),
    ]
    out = []
    print("%-18s %8s %8s %10s %10s %10s" %
          ("组合", "尝试", "成功", "成功率", "最好净空", "失败原因"))
    for label, assign in COMBOS:
        if any(len(pools[(a, f)]) == 0 for a, f in assign.items()):
            print("%-18s  跳过（有臂-面无干净位形）" % label)
            out.append(dict(label=label, assign=assign, ok=False, reason="no clean pose"))
            continue
        arms = sorted(assign)
        ok = 0
        best = -1e9
        reasons = dict(link=0, selfc=0, inter=0, pad=0)
        for _ in range(TRIALS):
            cb.reset_state(m, d)                     # 闲置臂回到零位
            for a in arms:
                q = pools[(a, assign[a])][rng.randint(len(pools[(a, assign[a])]))]
                d.qpos[7 + 6 * a:13 + 6 * a] = q
            r = joint_state(m, d, tgt, owner, pads, arms)
            bad = (r["link_pen"] < CLEAR_MIN) or r["inter_hit"] or (len(r["pad_gap"]) != len(arms))
            if bad:
                if r["link_pen"] < CLEAR_MIN:
                    reasons["link"] += 1
                if r["self_hit"]:
                    reasons["selfc"] += 1
                if r["inter_hit"]:
                    reasons["inter"] += 1
                if len(r["pad_gap"]) != len(arms):
                    reasons["pad"] += 1
                continue
            ok += 1
            best = max(best, r["link_pen"])
        rate = 100.0 * ok / TRIALS
        print("%-18s %8d %8d %9.1f%% %10s %10s"
              % (label, TRIALS, ok, rate,
                 "%.1f mm" % (1000 * best) if best > -1e8 else "-",
                 "link%d self%d inter%d pad%d" % (reasons["link"], reasons["selfc"],
                                                  reasons["inter"], reasons["pad"])))
        out.append(dict(label=label, assign=assign, ok=ok > 0, rate=rate,
                        best_clear=best if best > -1e8 else None, reasons=reasons))

    print("-" * 96)
    print("用时 %.1f s" % (time.time() - t0))
    dst = os.path.join(HERE, "repo", "spacerobot", "docs", "results", "P3-00_multiarm_feasible.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(dict(meta=dict(probe=PROBE, gap=GAP, trials=TRIALS, keep=KEEP),
                       pools={f"{a}:{f}": len(v) for (a, f), v in pools.items()},
                       combos=out), f, ensure_ascii=False)
    print("saved ->", dst)


if __name__ == "__main__":
    main()
