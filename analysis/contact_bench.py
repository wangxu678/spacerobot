"""接触参数试验台：用 MjSpec 在原模型上注入末端球垫片，然后做参数扫描。

三组实验：
  E1 单侧推 vs 双侧夹 —— 证明"推会跑、夹不会跑"，并测两侧法向力是否自动平衡
  E2 接触参数扫描 (solref / solimp / timestep) —— 测峰值力、力纹波、穿透深度、分离次数
  E3 接近速度扫描 —— 测峰值力与目标退速度
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "repo", "side-capture")
sys.path.insert(0, REPO)
os.chdir(REPO)

import mujoco

SCENE = os.path.join(REPO, "SpaceRobotEnv", "assets", "spacerobot", "spacerobot_quadarm.xml")
PADS = {"tip_frame": "pad0", "tip_frame1": "pad1", "tip_frame2": "pad2", "tip_frame3": "pad3"}
TIP_NAMES = ["tip_frame", "tip_frame1", "tip_frame2", "tip_frame3"]


def probe_axes(model, data, tip_names):
    """工具轴（腕_3 原点 → tip_frame 原点）在 tip_frame 局部坐标下的单位向量。

    这是"探针"方向：垫片球沿这个方向从 tip_frame 平移出去，所以垫片球心到腕部的
    距离 = probe_len，臂身就被推离目标表面，解决了 P2-01 的"腕先碰到面"。
    """
    out = {}
    for a, tip in enumerate(tip_names):
        wr = "wrist_3_link" + ("" if a == 0 else str(a))
        b_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tip)
        b_wr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wr)
        v = np.array(data.xpos[b_tip]) - np.array(data.xpos[b_wr])
        v /= max(np.linalg.norm(v), 1e-9)
        R = data.xmat[b_tip].reshape(3, 3)
        out[a] = R.T @ v
    return out


def build(solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
          pad_r=0.045, timestep=0.001, friction=(1.0, 0.01, 0.001),
          condim=4, flag=False, arm_collide=False, tgt_margin=0.0,
          probe_len=0.0, _axes=None):
    """返回 (model, data, 元信息)。用位掩码只让 pad 与目标碰撞。

    arm_collide=False（默认，= 之前所有视频/曲线的条件）：
        目标 contype/conaffinity = 2/2，只有 pad(4/6) 能撞上目标，
        **臂身(1/1)与目标永不碰撞** —— 所以 30.8 mm 的臂身穿入在物理上是不可见的。
    arm_collide=True（P2-01 真接触条件）：
        目标改成 3/3，臂身(1/1)、基座(3/3)、pad(4/6) 全都与目标碰撞。
    probe_len>0（P1-05 G1）：垫片球从 tip_frame 沿工具轴外移 probe_len 米，
        相当于装了一根探针。这样臂身到接触点的距离 ≈ probe_len，不会再先贴到面。

    flag=True 时在目标卫星顶面某个角上加一根"旗杆"（纯视觉，无质量、不碰撞），
    否则立方体四重对称，旋转在画面上看不出来。
    """
    if probe_len > 0 and _axes is None:
        # 两遍编译：先用零偏移模型量出工具轴方向，再把垫片搬过去
        m0, d0, info0 = build(solref, solimp, pad_r, timestep, friction, condim,
                              flag, arm_collide, tgt_margin, 0.0, None)
        reset_state(m0, d0)
        axes = probe_axes(m0, d0, TIP_NAMES)
        return build(solref, solimp, pad_r, timestep, friction, condim,
                     flag, arm_collide, tgt_margin, probe_len, axes)

    spec = mujoco.MjSpec.from_file(SCENE)

    # 基座：加 bit2，才能与目标碰（防止目标穿进本体）
    g = spec.geom("chasersat")
    g.contype = 3
    g.conaffinity = 3
    # 目标：只与 bit2 的伙伴碰；arm_collide 时再加上 bit1（臂身）
    g = spec.geom("targetsat_body")
    g.contype = 3 if arm_collide else 2
    g.conaffinity = 3 if arm_collide else 2
    g.margin = tgt_margin
    g.friction = [friction[0], 0.005, 0.0001]
    # 接触维度由两个 geom 的 condim 取最大值决定（实测：目标默认 4 会把 pad 的 3 吞掉），
    # 所以必须两边一起设，--condim 3 才真的等于"没有绕法向的钻孔摩擦"。
    g.condim = condim

    # 四个末端球垫片（probe_len>0 时沿工具轴外移）
    for a, (tip, padname) in enumerate(PADS.items()):
        body = spec.body(tip)
        pg = body.add_geom()
        pg.name = padname
        pg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        pg.size = [pad_r, 0.0, 0.0]
        if _axes is not None and probe_len > 0:
            ax = np.asarray(_axes[a])
            pg.pos = list(probe_len * ax)
            # 视觉用的探针杆（无质量、不参与碰撞），否则垫片球看起来是悬空的
            shaft = body.add_geom()
            shaft.name = "probe_shaft_" + padname
            shaft.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            shaft.fromto = [0.0, 0.0, 0.0] + list(probe_len * ax)
            shaft.size = [0.018, 0.0, 0.0]
            shaft.contype = 0
            shaft.conaffinity = 0
            shaft.density = 0.0
            shaft.rgba = [0.85, 0.85, 0.9, 1.0]
        pg.contype = 4
        pg.conaffinity = 6
        pg.condim = condim
        pg.friction = list(friction)
        pg.solref = [solref[0], solref[1]]
        pg.solimp = list(solimp)
        pg.rgba = [0.0, 1.0, 1.0, 0.6]

    if flag:
        tb = spec.body("targetsat")
        pole = tb.add_geom()
        pole.name = "spin_flag_pole"
        pole.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        pole.fromto = [0.3, 0.3, 0.28, 0.3, 0.3, 0.50]
        pole.size = [0.015, 0.0, 0.0]
        pole.rgba = [1.0, 0.9, 0.0, 1.0]
        pole.contype = 0
        pole.conaffinity = 0
        pole.density = 0.0
        ball = tb.add_geom()
        ball.name = "spin_flag_ball"
        ball.type = mujoco.mjtGeom.mjGEOM_SPHERE
        ball.pos = [0.3, 0.3, 0.50]
        ball.size = [0.045, 0.0, 0.0]
        ball.rgba = [1.0, 0.9, 0.0, 1.0]
        ball.contype = 0
        ball.conaffinity = 0
        ball.density = 0.0

    spec.option.timestep = timestep
    model = spec.compile()
    data = mujoco.MjData(model)

    pad_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in PADS.values()}
    info = dict(
        pad_ids=pad_ids,
        tip_ids={t: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, t) for t in TIP_NAMES},
        tgt_geom=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body"),
        tgt_body=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "targetsat"),
        base_body=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chasersat"),
    )
    return model, data, info


def reset_state(model, data):
    """把模型恢复到 env 的 reset 状态（基座在 4m，目标在 0.95m，臂用 initial qpos 近似）。"""
    mujoco.mj_resetData(model, data)
    data.qpos[0:7] = [0, 0, 4, 1, 0, 0, 0]
    data.qpos[31:38] = [0.95, 0, 4, 1, 0, 0, 0]
    # 用一个"半张开的预备姿态"，避免自碰撞
    for a in range(4):
        data.qpos[7 + 6 * a:13 + 6 * a] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def ik_arm(model, data, arm, p_des, seed, iters=400, lam=0.02, use_pad=False):
    """6 自由度位置 IK。use_pad=True 时把**垫片球心**（而非 tip_frame 原点）送到 p_des，
    这是装了探针之后唯一正确的做法。"""
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TIP_NAMES[arm])
    pg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PADS[TIP_NAMES[arm]])
    qa, dofs = 7 + 6 * arm, list(range(6 + 6 * arm, 12 + 6 * arm))
    q = seed.copy()
    ep = p_des - data.xpos[tip]
    for _ in range(iters):
        data.qpos[qa:qa + 6] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        pt = np.array(data.geom_xpos[pg] if use_pad else data.xpos[tip], copy=True)
        ep = p_des - pt
        if np.linalg.norm(ep) < 5e-4:
            break
        jp = np.zeros((3, model.nv))
        if use_pad:
            mujoco.mj_jac(model, data, jp, None, pt, tip)
        else:
            mujoco.mj_jacBody(model, data, jp, None, tip)
        J = jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), ep)
        n = np.linalg.norm(dq)
        if n > 0.2:
            dq *= 0.2 / n
        q = q + dq
    return q, float(np.linalg.norm(ep))


def prepare(model, data, info, v_n, gap=0.02, pad_r=0.045, omega=0.15, rng_seed=0,
            mode="vel", f_n=20.0):
    """把两侧臂摆到接触点外 gap 处，给目标一个 omega，返回控制用的 ctrl。

    mode="vel"  : ctrl = J^+ v_des  （速度指令，撞上去时力矩由速度误差决定）
    mode="force": ctrl = J^T f_des / 100  （力指令，堵住时输出约 f_n 牛顿）
    """
    rng = np.random.RandomState(rng_seed)
    tc = np.array(data.qpos[31:34], copy=True)
    off = gap + pad_r
    reset_state(model, data)
    poses = {}
    for arm, sign in ((0, +1.0), (1, -1.0)):
        target = np.array([tc[0] - 0.15, tc[1] + sign * (0.30 + off), tc[2]])
        best = None
        for _ in range(300):
            reset_state(model, data)                      # 每次尝试前复位其它臂
            q, err = ik_arm(model, data, arm, target, rng.uniform(-np.pi, np.pi, 6))
            if err > 0.005:
                continue
            data.qpos[7 + 6 * arm:13 + 6 * arm] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_forward(model, data)
            if data.ncon == 0:
                best = q.copy()
                break
        if best is None:
            raise RuntimeError("arm%d 找不到无接触起始位形" % arm)
        poses[arm] = best

    reset_state(model, data)
    for arm, q in poses.items():
        data.qpos[7 + 6 * arm:13 + 6 * arm] = q
    data.qvel[35] = omega          # 目标绕 z 自转
    mujoco.mj_forward(model, data)

    ctrls = np.zeros(model.nu)
    for arm, sign in ((0, +1.0), (1, -1.0)):
        tip = info["tip_ids"][TIP_NAMES[arm]]
        dofs = list(range(6 + 6 * arm, 12 + 6 * arm))
        jp = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jp, None, tip)
        J = jp[:, dofs]
        if mode == "vel":
            v_des = np.array([0.0, -sign * v_n, 0.0])
            cq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), v_des)
        else:
            f_des = np.array([0.0, -sign * f_n, 0.0])
            cq = (J.T @ f_des) / 100.0
        ctrls[6 * arm:6 * arm + 6] = np.clip(cq, -0.419, 0.419)
    return ctrls, poses


def run(model, data, info, ctrls, nsteps, arms=(0, 1)):
    """步进并统计。返回 dict。"""
    data.ctrl[:] = 0.0
    for a in arms:
        data.ctrl[6 * a:6 * a + 6] = ctrls[6 * a:6 * a + 6]
    pad_ids = info["pad_ids"]
    tg = info["tgt_geom"]
    Fn = {a: [] for a in (0, 1)}
    peak = 0.0
    pen = 0.0
    sep = 0
    prev_contact = {0: False, 1: False}
    w0 = float(data.qvel[35])
    p0 = np.array(data.qpos[31:34], copy=True)
    for _ in range(nsteps):
        mujoco.mj_step(model, data)
        cur = {0: False, 1: False}
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 == tg or c.geom2 == tg:
                other = c.geom2 if c.geom1 == tg else c.geom1
                for a, pname in PADS.items():
                    if pad_ids[pname] == other:
                        aa = int(pname[-1])
                        f6 = np.zeros(6)
                        mujoco.mj_contactForce(model, data, i, f6)
                        Fn[aa].append(abs(float(f6[0])))
                        peak = max(peak, abs(float(f6[0])))
                        pen = min(pen, float(c.dist))
                        cur[aa] = True
        for a in (0, 1):
            if prev_contact[a] and not cur[a]:
                sep += 1
            prev_contact[a] = cur[a]
    w1 = float(data.qvel[35])
    dp = np.linalg.norm(np.array(data.qpos[31:34]) - p0)
    vb = np.linalg.norm(data.qvel[0:3])
    n1 = float(np.mean(Fn[0])) if Fn[0] else 0.0
    n2 = float(np.mean(Fn[1])) if Fn[1] else 0.0
    rip = 0.0
    if Fn[0]:
        rip = float(np.std(Fn[0]) / (np.mean(Fn[0]) + 1e-9))
    return dict(peak=peak, pen=pen * 1000, sep=sep, w0=w0, w1=w1,
                dp=dp * 1000, vb=vb, N1=n1, N2=n2, ripple=rip,
                nc0=len(Fn[0]), nc1=len(Fn[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["all", "e1", "e2", "e3"])
    args = ap.parse_args()

    # ---------- E1: 控制模式（速度指令 vs 力指令）× 起始间隙 ----------
    if args.exp in ("all", "e1"):
        print("=" * 100)
        print("E1  控制模式 × 起始间隙   (ω=0.15 rad/s, 双侧夹)")
        print("%-22s %7s %7s %7s %7s %8s %8s %8s %7s" %
              ("case", "N1(N)", "N2(N)", "峰值N", "纹波%", "Δω", "漂移mm", "分离次", "基座v"))
        cases = [
            ("速度指令 gap=20mm", dict(mode="vel", gap=0.020), 2.0),
            ("力指令   gap=20mm", dict(mode="force", gap=0.020), 2.0),
            ("速度指令 gap=2mm", dict(mode="vel", gap=0.002), 1.0),
            ("力指令   gap=2mm", dict(mode="force", gap=0.002), 1.0),
        ]
        for tag, kw, dur in cases:
            model, data, info = build()
            reset_state(model, data)
            ctrls, _ = prepare(model, data, info, v_n=0.02, **kw)
            r = run(model, data, info, ctrls, int(dur / model.opt.timestep))
            print("%-22s %7.1f %7.1f %7.1f %7.1f %8.4f %8.1f %8d %7.4f" %
                  (tag, r["N1"], r["N2"], r["peak"], r["ripple"] * 100,
                   r["w0"] - r["w1"], r["dp"], r["sep"], r["vb"]))

    # ---------- E2: 接触参数扫描（力指令 + 2mm 起始间隙）----------
    if args.exp in ("all", "e2"):
        print()
        print("=" * 100)
        print("E2  接触参数扫描 (双侧夹, 力指令 f_n=20N, gap=2mm, 1.0 s)")
        print("%-28s %8s %8s %9s %9s %8s %9s" %
              ("solref tc / solimp dmin,dmax", "N1(N)", "峰值N", "纹波%", "穿透μm", "分离次", "Δω"))
        solrefs = [(0.005, 1.0), (0.01, 1.0), (0.02, 1.0), (0.05, 1.0)]
        solimps = [(0.99, 0.99, 0.01, 0.5, 2.0),
                   (0.95, 0.99, 0.01, 0.5, 2.0),
                   (0.90, 0.95, 0.001, 0.5, 2.0),
                   (0.80, 0.90, 0.001, 0.5, 2.0)]
        for sr in solrefs:
            for si in solimps:
                model, data, info = build(solref=sr, solimp=si)
                reset_state(model, data)
                try:
                    ctrls, _ = prepare(model, data, info, v_n=0.02, mode="force", gap=0.002)
                except RuntimeError as exc:
                    print("  skip", exc)
                    continue
                r = run(model, data, info, ctrls, int(1.0 / model.opt.timestep))
                print("%-28s %8.1f %8.1f %9.1f %9.1f %8d %9.4f" %
                      ("%.3f / %.2f,%.2f" % (sr[0], si[0], si[1]),
                       r["N1"], r["peak"], r["ripple"] * 100, -r["pen"], r["sep"],
                       r["w0"] - r["w1"]))

    # ---------- E3: 法向力 & 起始间隙 ----------
    if args.exp in ("all", "e3"):
        print()
        print("=" * 100)
        print("E3a 法向力扫描 (力指令, gap=2mm, tc=0.02, 1.0 s)")
        print("%10s %8s %8s %9s %9s %8s %9s" %
              ("f_n(N)", "N1(N)", "峰值N", "纹波%", "穿透μm", "分离次", "Δω"))
        for fn in (10.0, 20.0, 40.0, 60.0, 80.0):
            model, data, info = build()
            reset_state(model, data)
            ctrls, _ = prepare(model, data, info, v_n=0.02, mode="force", gap=0.002, f_n=fn)
            r = run(model, data, info, ctrls, int(1.0 / model.opt.timestep))
            print("%10.0f %8.1f %8.1f %9.1f %9.1f %8d %9.4f" %
                  (fn, r["N1"], r["peak"], r["ripple"] * 100, -r["pen"], r["sep"], r["w0"] - r["w1"]))

        print()
        print("E3b 起始间隙扫描 (力指令 f_n=20N, 1.0 s) —— 间隙决定首个冲击的峰值力")
        print("%10s %8s %8s %9s %9s %8s %9s" %
              ("gap(mm)", "N1(N)", "峰值N", "纹波%", "穿透μm", "分离次", "Δω"))
        for gap in (0.0005, 0.001, 0.002, 0.005, 0.020, 0.050):
            model, data, info = build()
            reset_state(model, data)
            ctrls, _ = prepare(model, data, info, v_n=0.02, mode="force", gap=gap)
            r = run(model, data, info, ctrls, int(1.0 / model.opt.timestep))
            print("%10.1f %8.1f %8.1f %9.1f %9.1f %8d %9.4f" %
                  (gap * 1000, r["N1"], r["peak"], r["ripple"] * 100, -r["pen"], r["sep"],
                   r["w0"] - r["w1"]))


if __name__ == "__main__":
    main()
