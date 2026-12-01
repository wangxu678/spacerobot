#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3-01  四臂构型是否值得？—— 接触力旋量的"构型能力"对比（离线，不依赖 MuJoCo）

要回答的三个问题
----------------
Q1 把 4 臂减到 2 臂，损失的是"力矩大小"还是"别的什么"？
Q2 顶臂对(arm2/arm3) 与 侧臂对(arm0/arm1) 在能力上有区别吗？
Q3 4 臂相对于 2 臂的不可替代性，能不能写成一个数？

模型约定
--------
* 目标：0.6 m 立方体，m=400 kg，I=diag(24,24,24)，质心在几何中心。
* 接触：面上一点 + 外法向 n；机械臂只能**推**（f_n >= 0），
  切向受摩擦锥 |t| <= mu * f_n 限制。
* **合外力约束 sum(f_i)=0**（纯力偶）。理由：只有合外力为零，目标才不会被推离，
  这才是"消旋"而不是"顶飞"。放开这一条，任何单点接触都能凭空造出大力矩，
  但那是在给 400 kg 的目标加速平移，不是我们要的工况。
* 归一化 sum(f_n)=1 N。于是"某方向的力矩权限 h(d)"就是
  **每牛法向预载能换到的力矩（N·m per N）**，是构型之间的无量纲比较基准。

摩擦锥用 K=16 边的内接棱锥线性化（保守，比真锥小 ~0.5%），可以精确用 LP 求解。

另外两个从 W 矩阵直接读出来的数：
* rank(W)：6 维力旋量里能被独立驱动的维数；
* null(W) 维数 = 3m - rank(W)：**内部力/力分配的自由度**。
  这一维数才是"4 臂 vs 2 臂"最本质的差别（文献 OP-2/OP-3 说的
  "轨迹规划与力分配被当成两个独立问题"、"接触力分配影响基座姿态稳定性"，
  说的正是这个自由度有没有地方用）。
"""
import json
import numpy as np
from scipy.optimize import linprog

MU = 1.0
K = 16
HALF = 0.30          # 立方体半宽
PAD_R = 0.045
M_TGT = 400.0
I_TGT = 24.0
OMEGA0 = 0.15
T_STOP = 3.0

# 面：外法向 n，切平面基 (u, v)
FACES = {
    '+x': ((+1, 0, 0), (0, 1, 0), (0, 0, 1)),
    '-x': ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
    '+y': ((0, +1, 0), (1, 0, 0), (0, 0, 1)),
    '-y': ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    '+z': ((0, 0, +1), (1, 0, 0), (0, 1, 0)),
    '-z': ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
}


def skew(r):
    return np.array([[0.0, -r[2], r[1]],
                     [r[2], 0.0, -r[0]],
                     [-r[1], r[0], 0.0]])


def make_contacts(spec):
    """spec: [(face, a, b), ...]  a,b 为面内横向偏移（沿 u, v）"""
    out = []
    for face, a, b in spec:
        n, u, v = (np.array(x, float) for x in FACES[face])
        r = HALF * n + a * u + b * v
        out.append((r, n, u, v))
    return out


def wrench_matrix(conts):
    """W: 6 x 3m，列基为每个接触点的 (n, u, v) 三个力分量（允许推也允许拉，
    只用于读 rank / null dim；真正的单向 + 摩擦锥在 LP 里加）。"""
    m = len(conts)
    W = np.zeros((6, 3 * m))
    for i, (r, n, u, v) in enumerate(conts):
        basis = np.column_stack([n, u, v])
        W[0:3, 3 * i:3 * i + 3] = basis
        W[3:6, 3 * i:3 * i + 3] = skew(r) @ basis
    return W


def build_lp(conts, mu=MU):
    m = len(conts)
    nv = m * (1 + K)
    Wt = np.zeros((6, nv))          # 旋量映射
    for i, (r, n, u, v) in enumerate(conts):
        b = np.zeros((3, 1 + K))
        b[:, 0] = -n                 # 推压：力沿 -n
        for k in range(K):
            th = 2.0 * np.pi * k / K
            b[:, 1 + k] = np.cos(th) * u + np.sin(th) * v
        i0 = i * (1 + K)
        Wt[0:3, i0:i0 + 1 + K] = b
        Wt[3:6, i0:i0 + 1 + K] = skew(r) @ b
    A_eq = np.zeros((4, nv))
    A_eq[0:3, :] = Wt[0:3, :]
    for i in range(m):
        A_eq[3, i * (1 + K)] = 1.0   # sum f_n = 1
    b_eq = np.array([0.0, 0.0, 0.0, 1.0])
    A_ub = np.zeros((m, nv))
    for i in range(m):
        i0 = i * (1 + K)
        A_ub[i, i0] = -mu            # -mu*f_n + sum lam <= 0
        A_ub[i, i0 + 1:i0 + 1 + K] = 1.0
    b_ub = np.zeros(m)
    bounds = [(0.0, None)] * nv
    return Wt, A_eq, b_eq, A_ub, b_ub, bounds


def support(conts, d, mu=MU):
    """max d·tau  s.t. 纯力偶 + 摩擦锥 + sum f_n = 1"""
    Wt, A_eq, b_eq, A_ub, b_ub, bounds = build_lp(conts, mu)
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    c = -(Wt[3:6, :].T @ d)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')
    if not res.success:
        return 0.0, None
    return float(-res.fun), res.x


def fib_sphere(n=400):
    i = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi),
                            np.sin(th) * np.sin(phi),
                            np.cos(phi)])


DIRS = fib_sphere(400)


def analyze(name, spec, mu=MU, ndir=400):
    conts = make_contacts(spec)
    W = wrench_matrix(conts)
    rank = int(np.linalg.matrix_rank(W, tol=1e-9 * max(1.0, np.linalg.norm(W))))
    null = 3 * len(conts) - rank
    hx, _ = support(conts, [1, 0, 0], mu)
    hy, _ = support(conts, [0, 1, 0], mu)
    hz, _ = support(conts, [0, 0, 1], mu)
    if ndir < len(DIRS):
        dd = DIRS[np.linspace(0, len(DIRS) - 1, ndir).astype(int)]
    else:
        dd = DIRS
    hs = np.array([support(conts, d, mu)[0] for d in dd])
    k = int(np.argmin(hs))
    tau_req = I_TGT * OMEGA0 / T_STOP
    return {
        "name": name,
        "spec": [[f, a, b] for f, a, b in spec],
        "m": len(conts),
        "rank_W": rank,
        "null_dim": null,
        "h_x": hx, "h_y": hy, "h_z": hz,
        "h_min": float(hs[k]),
        "h_max": float(hs.max()),
        "worst_dir": [float(x) for x in dd[k]],
        "aniso": float(hs.min() / hs.max()) if hs.max() > 0 else 0.0,
        "tau_req": tau_req,
        "fn_req_x": tau_req / hx if hx > 1e-9 else float('inf'),
        "fn_req_y": tau_req / hy if hy > 1e-9 else float('inf'),
        "fn_req_z": tau_req / hz if hz > 1e-9 else float('inf'),
    }


def best_placement(name, faces, grid=(-0.20, -0.10, 0.0, 0.10, 0.20), mu=MU, ndir=26):
    """对 2 臂构型做一次"最优接触点位置"搜索：给双足一个尽量有利的上界。
    每个面内的横向偏移 (a,b) 在网格上取，最大化全方向最小力矩权限 h_min。"""
    best = None
    assert len(faces) == 2
    for a0 in grid:
        for b0 in grid:
            for a1 in grid:
                for b1 in grid:
                    spec = [(faces[0], a0, b0), (faces[1], a1, b1)]
                    conts = make_contacts(spec)
                    if ndir < len(DIRS):
                        dd = DIRS[np.linspace(0, len(DIRS) - 1, ndir).astype(int)]
                    else:
                        dd = DIRS
                    hs = np.array([support(conts, d, mu)[0] for d in dd])
                    key = (hs.min(), hs.sum())
                    if best is None or key > best[0]:
                        best = (key, spec, hs)
    key, spec, hs = best
    conts = make_contacts(spec)
    W = wrench_matrix(conts)
    rank = int(np.linalg.matrix_rank(W, tol=1e-9 * max(1.0, np.linalg.norm(W))))
    hx, _ = support(conts, [1, 0, 0], mu)
    hy, _ = support(conts, [0, 1, 0], mu)
    hz, _ = support(conts, [0, 0, 1], mu)
    tau_req = I_TGT * OMEGA0 / T_STOP
    return {
        "name": name,
        "spec": [[f, a, b] for f, a, b in spec],
        "m": 2, "rank_W": rank, "null_dim": 6 - rank,
        "h_x": hx, "h_y": hy, "h_z": hz,
        "h_min": float(hs.min()), "h_max": float(hs.max()),
        "worst_dir": [float(x) for x in DIRS[np.argmin(hs)]],
        "aniso": float(hs.min() / hs.max()) if hs.max() > 0 else 0.0,
        "tau_req": tau_req,
        "fn_req_x": tau_req / hx if hx > 1e-9 else float('inf'),
        "fn_req_y": tau_req / hy if hy > 1e-9 else float('inf'),
        "fn_req_z": tau_req / hz if hz > 1e-9 else float('inf'),
    }


def pure_couple_torque_rank(conts):
    """纯力偶(sum f=0)下，扭矩能张开几维。
    取 null(W_force) 的一组基 N，扭矩映射 M = W_torque @ N，返回 rank(M)、
    该子空间维数、以及 M 的左零空间（= 物理上无法产生的扭矩方向，"盲轴"）。"""
    m = len(conts)
    Wf = np.zeros((3, 3 * m))
    Wt = np.zeros((3, 3 * m))
    for i, (r, n, u, v) in enumerate(conts):
        basis = np.column_stack([n, u, v])
        Wf[:, 3 * i:3 * i + 3] = basis
        Wt[:, 3 * i:3 * i + 3] = skew(r) @ basis
    u_, s_, vt_ = np.linalg.svd(Wf)
    tol = 1e-9 * max(1.0, s_[0])
    r_f = int((s_ > tol).sum())
    N = vt_[r_f:].T                      # (3m-r_f) 维零空间基
    if N.shape[1] == 0:
        return 0, 0, np.zeros((3, 0))
    M = Wt @ N
    u2, s2, vt2 = np.linalg.svd(M)
    r_t = int((s2 > 1e-9 * max(1.0, s2[0])).sum())
    blind = u2[:, r_t:]                  # 左零空间 = 无法产生的扭矩方向
    return r_t, N.shape[1], blind


def couple_feasible(conts, mu=MU):
    """在单向推压 + 摩擦锥下，sum(f_i)=0 且 sum(f_n)=1 到底有没有解？
    没有解 ⇒ 这两个接触点连"纯力偶"都构不成，任何动作都会把目标推开。"""
    Wt, A_eq, b_eq, A_ub, b_ub, bounds = build_lp(conts, mu)
    res = linprog(np.zeros(Wt.shape[1]), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq,
                  b_eq=b_eq, bounds=bounds, method='highs')
    return bool(res.success)


def blind_axis_2contact(conts):
    """两接触点的解析定理：盲轴 = 两接触点连线方向（单位向量）。"""
    assert len(conts) == 2
    d = conts[0][0] - conts[1][0]
    return d / np.linalg.norm(d)


CONFIGS = [
    ("2臂 侧臂对  +y/-y  (面心)", [('+y', 0, 0), ('-y', 0, 0)]),
    ("2臂 顶臂对  +y/-y  (面心)", [('+y', 0, 0), ('-y', 0, 0)]),
    ("2臂 非对面  +y/+z       ", [('+y', 0, 0), ('+z', 0, 0)]),
    ("3臂 +y/-y/+z            ", [('+y', 0, 0), ('-y', 0, 0), ('+z', 0, 0)]),
    ("3臂 +y/-y/-x            ", [('+y', 0, 0), ('-y', 0, 0), ('-x', 0, 0)]),
    ("4臂 +y/-y/-x/+z         ", [('+y', 0, 0), ('-y', 0, 0), ('-x', 0, 0), ('+z', 0, 0)]),
]


def fmt_row(r):
    def f(x, nd=3):
        if x == float('inf'):
            return "∞"
        return ("%." + str(nd) + "f") % x
    return "| %-26s | %d | %d | %d | %s | %s | %s | %s | %s |" % (
        r["name"].strip(), r["m"], r["rank_W"], r["null_dim"],
        f(r["h_x"]), f(r["h_y"]), f(r["h_z"]), f(r["h_min"]), f(r["h_min"] / max(r["h_max"], 1e-12), 2))


def enrich(r):
    """补上纯力偶扭矩秩 / 盲轴 / 实际可达的力矩维数"""
    spec = [(f, a, b) for f, a, b in r["spec"]]
    conts = make_contacts(spec)
    r_t, cdim, blind = pure_couple_torque_rank(conts)
    r["torque_dof"] = r_t
    r["couple_dim"] = cdim
    r["couple_ok"] = couple_feasible(conts)
    if blind.shape[1] >= 1:
        w = np.array(blind[:, 0], float)
        w = w / np.linalg.norm(w)
        if w[int(np.argmax(np.abs(w)))] < 0:
            w = -w
        r["blind_axis"] = [float(x) for x in w]
    else:
        r["blind_axis"] = None
    if len(conts) == 2:
        b = blind_axis_2contact(conts)
        if b[1] < 0:
            b = -b
        r["blind_axis_join"] = [float(x) for x in b]
    return r


def main():
    L = []

    def out(s=""):
        L.append(s)
        print(s.encode("utf-8", "replace").decode("utf-8", "replace"))

    out("=" * 108)
    out("P3-01 四臂构型能力对比   目标 0.6m 立方体 m=400 kg I=24   mu=%.2f   归一化 sum(f_n)=1 N" % MU)
    out("h(d) = 每牛法向预载能换到的力矩 [N·m/N]；h_min = 全方向最小（=0 表示该方向完全不可控）")
    out("=" * 108)
    rows = []
    out("## 表 A  各构型的力旋量能力（接触点在面心）")
    out()
    out("| 构型 | 接触点 m | rank(W) 全旋量 | 内部力零空间维数 | 纯力偶扭矩维数 | h_x | h_y | h_z | h_min | 最小/最大 |")
    out("|---|---|---|---|---|---|---|---|---|---|")
    for name, spec in CONFIGS:
        r = enrich(analyze(name, spec))
        rows.append(r)
        out("| %s | %d | %d | %d | **%s** | %.3f | %.3f | %.3f | %.3f | %.2f |" % (
            r["name"].strip(), r["m"], r["rank_W"], r["null_dim"],
            ("%d/3" % r["torque_dof"]) if r["couple_ok"] else "纯力偶不可行",
            r["h_x"], r["h_y"], r["h_z"], r["h_min"],
            r["h_min"] / max(r["h_max"], 1e-12)))

    out()
    out("## 表 B  给双足最有利的接触点位置（网格 ±0.20 m 全搜索，最大化 h_min）")
    out()
    out("| 构型 | 点位(a,b) | rank(W) | 内部力零空间 | 纯力偶扭矩维数 | h_x | h_y | h_z | h_min | 盲轴 |")
    out("|---|---|---|---|---|---|---|---|---|---|")
    for name, faces in (("2臂 侧臂对 +y/-y 最优点位", ['+y', '-y']),
                        ("2臂 非对面 +y/+z 最优点位", ['+y', '+z'])):
        r = enrich(best_placement(name, faces))
        rows.append(r)
        pts = " ".join("(%+.2f,%+.2f)" % (a, b) for _, a, b in r["spec"])
        bl = "无" if r["blind_axis"] is None else "(%.2f,%.2f,%.2f)" % tuple(r["blind_axis"])
        out("| %s | %s | %d | %d | **%s** | %.3f | %.3f | %.3f | %.3f | %s |" % (
            r["name"].strip(), pts, r["rank_W"], r["null_dim"],
            ("%d/3" % r["torque_dof"]) if r["couple_ok"] else "纯力偶不可行",
            r["h_x"], r["h_y"], r["h_z"], r["h_min"], bl))

    out()
    out("## 表 C  达成 ω=0.15 rad/s、3 s 停机（τ=%.2f N·m）所需总法向力 [N]" % (I_TGT * OMEGA0 / T_STOP))
    out()
    out("| 构型 | 绕 x | 绕 y | 绕 z |")
    out("|---|---|---|---|")
    for r in rows:
        def g(x):
            return "**不可控**" if x == float('inf') else "%.2f" % x
        out("| %s | %s | %s | %s |" % (r["name"].strip(), g(r["fn_req_x"]),
                                       g(r["fn_req_y"]), g(r["fn_req_z"])))

    out()
    out("## 表 D  两接触点的盲轴验证（定理：双臂的纯力偶扭矩被锁在 b·T=0 的平面内，")
    out("        b = 两接触点连线方向；故绕 b 的自旋**任何力都消不掉**）")
    out()
    out("| 构型 | 两点连线方向 b | 实际左零空间 | 沿 b 的力矩权限 h(b) |")
    out("|---|---|---|---|")
    for r in rows:
        if "blind_axis_join" not in r:
            continue
        conts = make_contacts([(f, a, b) for f, a, b in r["spec"]])
        b = np.array(r["blind_axis_join"], float)
        hb, _ = support(conts, b, MU)
        out("| %s | (%+.2f,%+.2f,%+.2f) | (%+.2f,%+.2f,%+.2f) | %.6f |" % (
            r["name"].strip(), b[0], b[1], b[2],
            r["blind_axis"][0], r["blind_axis"][1], r["blind_axis"][2], hb))

    out()
    out("说明：h(b) 严格为 0 ⇒ 沿两点连线的自旋不可控。这不是数值误差，是结构性的：")
    out("      两个点接触一共只有 6 个力变量，W 是 6x6，其核的方向 f1=d, f2=-d（d=两点连线）")
    out("      给出零旋量，故 rank(W)<=5，左零空间 v=(skew(r1)b, b)；纯力偶 F=0 代入 v·w=0")
    out("      得 b·T=0 —— 扭矩被锁在二维平面里，第三轴永久缺失。")
    out("      三个不共线的接触点才可能让纯力偶扭矩映射满秩 3。")

    outpath = "probe_out/arm_config_ablation.md"
    with open(outpath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    outj = {
        "meta": {"mu": MU, "K": K, "half": HALF, "m_tgt": M_TGT, "I_tgt": I_TGT,
                 "omega0": OMEGA0, "t_stop": T_STOP, "ndir": len(DIRS),
                 "note": "纯力偶 sum(f_i)=0 + 单向推压 + 线性化摩擦锥；h 单位为 N·m per N"},
        "configs": rows,
    }
    with open("probe_out/arm_config_ablation.json", "w", encoding="utf-8") as fh:
        json.dump(outj, fh, ensure_ascii=False, indent=1)
    print("\n已写 %s 与 probe_out/arm_config_ablation.json" % outpath)


if __name__ == "__main__":
    main()
