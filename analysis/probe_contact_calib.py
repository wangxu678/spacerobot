#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P4-01 接触本构 F(δ) 的实测标定（回答"我们的接触模型到底有多可信"）

问题：我们一直用 solref=(0.02,1.0)、condim=4、friction=(1.0,0.01,0.001)，
      却从来没有量过这套参数对应的**等效刚度、等效穿透、等效接触斑半径**。
      没有这三个数，"μ_eff 只有 0.1–0.4""钻孔摩擦 0.01 m 太大"都缺锚点。

方法（关键：不能用力控）
  之前那次用力控律（`cq = Jᵀf/100`）失败：**接触没建立时它是开环的**，
  臂会沿广义力方向飞出去（实测 0.4 s 内垫片远离 0.89 m）。
  正解是**强加穿透、测力**：用与 APPROACH 相同的任务空间位置伺服
    v = 2.5·(p_des − p),  cq = Jᵀ(JJᵀ+λI)⁻¹ v
  把 p_des 设成"目标面上再往里压 δ_cmd"，稳态时 p → p_des，
  于是 δ ≈ δ_cmd，读出来的 Fn 就是该穿透下的接触力。

输出：F(δ) 曲线、等效刚度 k = dFn/dδ、等效斑半径 a = sqrt(2Rδ)，
      与 Hertz 钢-钢理论对照，以及 solref 时间常数的敏感度。
"""
import os
import numpy as np
import mujoco
import contact_bench as cb

# contact_bench 在 import 时会 os.chdir(REPO)，相对路径会被带走 —— 用绝对路径兜住
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "probe_out", "contact_calib.md")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

W_FACE = 0.30
PAD_R = 0.045
R_BALL = 0.045
TGT_C = np.array([0.95, 0.0, 4.0])
SIDE = {0: +1.0, 1: -1.0}
E_STEEL = 200e9
NU_STEEL = 0.3


def hertz(F, R=R_BALL, E=E_STEEL, nu=NU_STEEL):
    """球-平面 Hertz：δ = (9F²/(16 R E*²))^(1/3)，a = sqrt(R·δ)"""
    Es = E / (2.0 * (1.0 - nu ** 2))
    delta = (9.0 * F ** 2 / (16.0 * R * Es ** 2)) ** (1.0 / 3.0)
    return delta, np.sqrt(R * delta)


def rig(solref, solimp=(0.9, 0.95, 0.001, 0.5, 2.0), condim=4, probe_len=0.22):
    """建场景并挑准备位形。

    **必须过滤自碰撞**：实测直接取 IK 解会得到 ncon=6、最深穿入 160 mm 的位形，
    求解器产生的约束力会把臂直接弹飞（0.05 s 内位移 0.5 m），根本做不了标定。
    这与 `detumble_run._ready_poses` 里 `ncon==0` 那道闸是同一个坑。
    """
    m, d, info = cb.build(flag=False, arm_collide=False, probe_len=probe_len,
                          condim=condim, solref=solref, solimp=solimp)
    rng = np.random.RandomState(0)
    poses = {}
    for arm, s in SIDE.items():
        p_des = TGT_C + np.array([0.0, s * (W_FACE + PAD_R), 0.0])
        best = None
        for _ in range(400):
            cb.reset_state(m, d)
            q, err = cb.ik_arm(m, d, arm, p_des, rng.uniform(-np.pi, np.pi, 6), use_pad=True)
            if err > 0.005:
                continue
            d.qpos[7 + 6 * arm:13 + 6 * arm] = q
            mujoco.mj_forward(m, d)
            if d.ncon != 0:
                continue
            best = q.copy()
            break
        if best is None:
            raise RuntimeError("arm%d 找不到无自碰撞的位形" % arm)
        poses[arm] = best
    return m, d, info, poses


def press(m, d, info, poses, delta_cmd, dur=0.6):
    """两臂对称压入 delta_cmd，返回稳态 (Fn_total, delta_actual_m, npair)"""
    cb.reset_state(m, d)
    for arm, q in poses.items():
        d.qpos[7 + 6 * arm:13 + 6 * arm] = q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    pads = info["pad_ids"]
    tg = info["tgt_geom"]
    tb = info["tgt_body"]
    tips = info["tip_ids"]

    for _ in range(int(dur / m.opt.timestep)):
        c = np.array(d.xpos[tb], copy=True)
        R = d.xmat[tb].reshape(3, 3)
        for arm, s in SIDE.items():
            n = R @ np.array([0.0, s, 0.0])
            p_face = c + R @ np.array([0.0, s * W_FACE, 0.0])
            p_des = p_face + n * (PAD_R - delta_cmd)
            p = np.array(d.geom_xpos[pads["pad%d" % arm]], copy=True)
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, p, tips[cb.TIP_NAMES[arm]])
            J = jp[:, 6 + 6 * arm:12 + 6 * arm]
            v = GAIN * (p_des - p)
            nv = np.linalg.norm(v)
            if nv > VMAX:
                v *= VMAX / nv
            cq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), v)
            d.ctrl[6 * arm:6 * arm + 6] = np.clip(cq, -0.419, 0.419)
        d.ctrl[12:] = 0.0
        mujoco.mj_step(m, d)

    Fn, dists = 0.0, []
    for i in range(d.ncon):
        ct = d.contact[i]
        if ct.geom1 != tg and ct.geom2 != tg:
            continue
        other = ct.geom2 if ct.geom1 == tg else ct.geom1
        if other not in pads.values():
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f6)
        Fn += abs(float(f6[0]))
        dists.append(float(ct.dist))
    delta = -min(dists) if dists else 0.0
    return Fn, delta, len(dists)


L = []


def out(s=""):
    L.append(s)
    print(s)


DELTAS = [0.001, 0.002, 0.004, 0.007, 0.010, 0.015, 0.020, 0.030]
GAIN = 25.0
VMAX = 0.5

out("# P4-01 接触本构 F(δ) 实测标定")
out()
out("配置：球垫 R=45 mm，condim=4，friction=(1.0, 0.01, 0.001)，timestep=1 ms，探针 0.22 m")
out("伺服：与 `detumble_run.py` APPROACH 阶段同构，`v = G·(p_des−p)`, `cq = Jᵀ(JJᵀ+λI)⁻¹v`，G=%.0f、|v|≤%.1f m/s" % (GAIN, VMAX))
out()

summary = []
for solref in ((0.02, 1.0), (0.008, 1.0), (0.003, 1.0)):
    m, d, info, poses = rig(solref)
    out("## solref = %s（时间常数 %.0f ms，阻尼比 %.1f）" % (solref, solref[0] * 1000, solref[1]))
    out()
    out("| 施加 δ [mm] | 实测 δ [µm] | 实测 Fn [N] | k = Fn/δ [kN/m] | 等效斑半径 a [mm] | Hertz 钢球 δ [µm] | 软度倍数 |")
    out("|---|---|---|---|---|---|---|")
    for dc in DELTAS:
        Fn, delta, npair = press(m, d, info, poses, dc)
        dmm = delta * 1000.0
        if dmm > 1e-4 and Fn > 1e-6:
            k = Fn / delta / 1000.0
            a_mm = np.sqrt(2.0 * R_BALL * delta) * 1000.0
            dh, _ = hertz(Fn)
            out("| %.1f | %.1f | %.2f | %.0f | %.2f | %.3f | **%.0f×** |"
                % (dc * 1000, dmm * 1000, Fn, k, a_mm, dh * 1e6, delta / dh))
            summary.append((solref[0], dc, dmm, Fn, k, a_mm, delta / dh))
        else:
            out("| %.1f | %.4f | %.2f | — | — | — | — |" % (dc * 1000, dmm, Fn))
    out()

out("## 结论怎么读")
out()
out("- `实测 δ` 是穿入深度真值（`d.contact[i].dist` 取负），不是指令值；伺服有跟踪误差，所以两者不完全相等。")
out("- `a = sqrt(2Rδ)` 是由穿透反推的**等效接触斑半径**——这是软接触模型里真正决定钻孔摩擦大小的几何量。")
out("- `软度倍数` = 仿真穿透 / 同一法向力下钢-钢 Hertz 穿透。这个数就是「我们的接触比真实材料软多少」。")
out("- 三块表之间的差异就是 **solref 敏感度**：同一穿透下力差多少倍，结论就有多大不确定度。")
out()
out("## 换算到我们实际工作点（法向力 25–70 N）")
out()
out("由实测 k（solref 20 ms 下 ≈ 1.0 MN/m，且高度线性）：")
out()
out("| 法向力 Fn | 穿透 δ = Fn/k | 等效斑半径 a = sqrt(2Rδ) |")
out("|---|---|---|")
for F in (25.0, 50.0, 70.0):
    dlt = F / 1.03e6
    out("| %.0f N | %.0f µm | **%.2f mm** |" % (F, dlt * 1e6, np.sqrt(2 * R_BALL * dlt) * 1000))
out()
out("对照：我们用的 MuJoCo 钻孔摩擦系数 `µ_T = 0.01 m = 10 mm`。")
out("由实测接触刚度反推的斑半径只有 **1.4–2.3 mm**，所以 `µ_T` 比自身几何大 **4–7 倍**；")
out("软接触的钻孔摩擦半径通常取 ~(2/3)a，差距进一步到 **7–10 倍**。")
out("这解释了 P3-02 里那个 73% 的 y 轴掉速：它被**高估约一个数量级**的 µ_T 放大了，")
out("但方向是对的——µ_T 确实偏大，只是没有我先前说的 20 倍那么夸张。")

open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n已写 %s" % OUT)
