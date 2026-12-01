"""一次完整的消旋运行：接近（表面跟踪）→ 接触 → 摩擦制动 → 刚化夹持。

与 contact_bench 的区别：
  1. 接触点放在目标 +y/-y 面的**中部**（dx=0）。放在拖曳侧 dx=-0.15 时，
     目标转 2 度垫片就脱开 5 mm，之后一直在蹭棱角。
  2. 接近段用位置/速度控制（能真正走到点），接触后用导纳（力）控制（不会弹开）。
  3. 有状态机：APPROACH → BRAKE → LOCK。
用法：
  python detumble_run.py --headless    # 只跑，打印时间序列
  python detumble_run.py               # 跑并渲染成 gif
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repo", "side-capture"))

import mujoco  # noqa: E402
import contact_bench as cb  # noqa: E402
import render_full as rf  # noqa: E402

try:
    F = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    FB = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 18)
except Exception:
    F = FB = ImageFont.load_default()

TIP = cb.TIP_NAMES
SIDE = {0: +1.0, 1: -1.0}
_ARM_LINK_NAMES = ("base_link", "shoulder_link", "upper_arm_link", "forearm_link",
                   "wrist_1_link", "wrist_2_link", "wrist_3_link", "tip_frame")
ARM_BODIES = [[n if a == 0 else n + str(a) for n in _ARM_LINK_NAMES] for a in range(4)]
W_FACE = 0.3          # 目标半宽
PAD_R = 0.045
X_OFF = 0.0           # 接触点相对目标中心的 x 偏移（0 = 面中部）
GAP0 = 0.08           # 起始间隙
V_APP = 0.04          # 接近速度 m/s
F_BRAKE = 25.0        # 制动法向力
F_LOCK = 70.0         # 刚化法向力
K_LAT = 600.0         # 横向刚度 N/m
OMEGA0 = 0.15
SPIN = [2]            # 初始自旋轴：0=x 1=y 2=z；由 --spin-axis 切换（构型能力对照用）
CONDIM = [4]          # 接触维数：4=含绕法向"钻孔"摩擦，3=纯三维摩擦锥
DUR = 8.0
OLD_READY = [False]      # 由 main 里的 --old-ready 切换，复现旧基线


class Run:
    def __init__(self, arm_collide=False, probe_len=0.0):
        self.arm_collide = arm_collide
        self.probe_len = probe_len
        self.model, self.data, self.info = cb.build(flag=True, arm_collide=arm_collide,
                                                    probe_len=probe_len,
                                                    condim=CONDIM[0])
        rf.clean_visuals(self.model)
        cb.reset_state(self.model, self.data)
        self.tgt = self.info["tgt_body"]
        self.pads = self.info["pad_ids"]
        self.tg = self.info["tgt_geom"]
        self.pad_id_set = set(self.pads.values())
        # 影子模型：同场景但臂身可碰目标、目标 margin 6 cm，专门用来量"看不见的穿透"
        self.sm, self.sd, sinfo = cb.build(flag=False, arm_collide=True, tgt_margin=0.06,
                                           probe_len=probe_len, condim=CONDIM[0])
        self.stg = sinfo["tgt_geom"]
        self.spad_set = set(sinfo["pad_ids"].values())
        self.poses = self._ready_poses()
        self.reset()

    # ---------------- 初始位形 ----------------
    def _ready_poses(self):
        d, m = self.data, self.model
        c = np.array([0.95, 0.0, 4.0])
        poses = {}
        rng = np.random.RandomState(0)
        old_mode = OLD_READY[0]        # True 时复现旧基线（首个 IK 成功即接受，不看净空）
        for arm, s in SIDE.items():
            p_des = c + np.array([X_OFF, s * (W_FACE + PAD_R + GAP0), 0.0])
            n_out = np.array([0.0, s, 0.0])          # 该面的外法向
            best, best_score, best_clear = None, 1e9, -1e9
            for _ in range(400):
                cb.reset_state(m, d)
                q, err = cb.ik_arm(m, d, arm, p_des, rng.uniform(-np.pi, np.pi, 6),
                                   use_pad=True)
                if err > 0.005:
                    continue
                d.qpos[7 + 6 * arm:13 + 6 * arm] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_forward(m, d)
                if old_mode:
                    # 旧基线：只要求 err<5mm 且名义掩码下 ncon==0
                    if d.ncon != 0:
                        continue
                    best = q.copy()
                    best_clear = self._link_clearance(arm)
                    break
                # 新逻辑：自碰撞必须干净（ncon==0，在名义掩码下），且与目标净空 >=5 mm
                if d.ncon != 0:
                    continue
                clear = self._link_clearance(arm)
                if clear < 0.005:
                    continue
                # 探针方向必须大致指向目标：几何工具轴（腕_3→tip）与外法向的夹角，
                # 最优是 180°（工具轴指向面内）。score 用它的偏差。
                wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                       "wrist_3_link" + ("" if arm == 0 else str(arm)))
                axv = np.array(d.xpos[self.info["tip_ids"][TIP[arm]]]) - np.array(d.xpos[wr])
                axv /= max(np.linalg.norm(axv), 1e-9)
                ang = float(np.degrees(np.arccos(np.clip(axv @ (-n_out), -1, 1))))
                if ang < best_score:
                    best, best_score, best_clear = q.copy(), ang, clear
                if ang < 25.0:
                    break
            if best is None:
                raise RuntimeError("arm%d 找不到准备位形" % arm)
            poses[arm] = best
            print("  arm%d 准备位形净空 %+.1f mm   工具轴对准误差 %.0f°%s"
                  % (arm, 1000 * best_clear, best_score, "   (旧基线：不筛选)" if old_mode else ""))
        return poses

    def _link_clearance(self, arm):
        """该臂 link 相对目标的有符号最小距离（负=穿入）。

        用一个**影子模型**来量：同一场景但目标 contype/conaffinity=3/3（臂身可碰），
        每帧只把 qpos 拷过去再 mj_forward。不用运行时改掩码 —— 实测发现运行时改
        m.geom_contype 后 mj_forward 并不会让原来的臂-目标对产生接触，会静默失效。
        """
        sm, sd = self.sm, self.sd
        sd.qpos[:] = self.data.qpos
        mujoco.mj_forward(sm, sd)
        tg = self.stg
        best = 0.06
        bodies = self._arm_body_sets()
        for i in range(sd.ncon):
            ct = sd.contact[i]
            if ct.geom1 != tg and ct.geom2 != tg:
                continue
            other = ct.geom2 if ct.geom1 == tg else ct.geom1
            if other in self.spad_set:
                continue
            if int(sm.geom_bodyid[other]) not in bodies[arm]:
                continue
            best = min(best, float(ct.dist))
        return best

    def _arm_body_sets(self):
        if not hasattr(self, "_abs"):
            self._abs = {a: {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                             for n in ARM_BODIES[a]} for a in range(4)}
        return self._abs

    def reset(self, omega=OMEGA0):
        cb.reset_state(self.model, self.data)
        for arm, q in self.poses.items():
            self.data.qpos[7 + 6 * arm:13 + 6 * arm] = q
        self.data.qvel[33 + SPIN[0]] = omega
        mujoco.mj_forward(self.model, self.data)
        self.mode = "APPROACH"
        self.gap_cmd = GAP0
        self.f_des = {0: 0.0, 1: 0.0}
        self.p_hold = {0: np.zeros(3), 1: np.zeros(3)}
        self.nsep = 0
        self.prev_contact = {0: False, 1: False}
        self.t_brake0 = None
        self.t_lock0 = None
        self.theta0 = self._theta()

    # ---------------- 状态量 ----------------
    def _theta(self):
        R = self.data.xmat[self.tgt].reshape(3, 3)
        a = SPIN[0]
        if a == 2:
            return float(np.arctan2(R[1, 0], R[0, 0]))
        if a == 1:
            return float(np.arctan2(R[0, 2], R[2, 2]))
        return float(np.arctan2(R[2, 1], R[1, 1]))

    def _forces(self):
        f = {0: 0.0, 1: 0.0}
        hit = {0: False, 1: False}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 != self.tg and c.geom2 != self.tg:
                continue
            other = c.geom2 if c.geom1 == self.tg else c.geom1
            for pname, pid in self.pads.items():
                if pid == other:
                    a = int(pname[-1])
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, i, f6)
                    f[a] += abs(float(f6[0]))
                    hit[a] = True
        return f, hit

    def _geom(self, arm):
        d = self.data
        c = np.array(d.xpos[self.tgt], copy=True)
        R = d.xmat[self.tgt].reshape(3, 3).copy()
        s = SIDE[arm]
        n = R @ np.array([0.0, s, 0.0])                     # 由目标指向垫片
        p_face = c + R @ np.array([X_OFF, s * W_FACE, 0.0])  # 面上的接触点（随体）
        p = np.array(d.geom_xpos[self.pads["pad%d" % arm]], copy=True)  # 垫片球心
        return c, R, n, p_face, p

    # ---------------- 控制 ----------------
    def control(self):
        d, m = self.data, self.model
        w = np.array(d.qvel[33:36], copy=True)
        wmag = abs(float(w[SPIN[0]]))
        fn_now, hit = self._forces()

        for a in (0, 1):
            if self.prev_contact[a] and not hit[a]:
                self.nsep += 1
        self.prev_contact = hit

        if self.mode == "APPROACH":
            v_gap = V_APP if self.gap_cmd > 0.010 else 0.010   # 最后 1 cm 放慢
            self.gap_cmd = max(0.0, self.gap_cmd - v_gap * m.opt.timestep)
            if (hit[0] and hit[1]) or self.gap_cmd <= 0.0005:
                self.mode = "BRAKE"
                self.t_brake0 = float(d.time)
                # 刹车片从此固定在惯性系里（不能跟着目标转，否则机械臂会把目标推着走）
                for a in (0, 1):
                    self.p_hold[a] = np.array(d.geom_xpos[self.pads["pad%d" % a]], copy=True)
        if self.mode == "BRAKE":
            self.f_des = {0: F_BRAKE, 1: F_BRAKE}
            if self.t_brake0 is not None and (
                    wmag < 0.03 or float(d.time) - self.t_brake0 > 4.0):
                self.mode = "LOCK"
                self.t_lock0 = float(d.time)
        elif self.mode == "LOCK":
            k = min(1.0, (float(d.time) - self.t_lock0) / 0.5)
            self.f_des = {0: F_BRAKE + (F_LOCK - F_BRAKE) * k,
                          1: F_BRAKE + (F_LOCK - F_BRAKE) * k}

        for a in (0, 1):
            c, R, n, p_face, p = self._geom(a)
            tip = self.info["tip_ids"][TIP[a]]
            dofs = list(range(6 + 6 * a, 12 + 6 * a))
            jp = np.zeros((3, m.nv))
            # 雅可比取在**垫片球心**（装了探针后它离 tip_frame 有 probe_len）
            mujoco.mj_jac(m, d, jp, None, p, tip)
            J = jp[:, dofs]

            if self.mode == "APPROACH":
                # 目标点：面上接触点沿法向张开 gap_cmd，随目标一起转（表面跟踪）
                p_des = p_face + n * (PAD_R + self.gap_cmd)
                v_face = np.cross(w, p_face - c)
                v = 2.5 * (p_des - p) + v_face
                nv = np.linalg.norm(v)
                if nv > 0.12:
                    v *= 0.12 / nv
                cq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), v)
            else:
                # 力指令：法向 f_des（沿 -n），切向用弹簧把垫片拉回接触点
                f = -self.f_des[a] * n
                lat = self.p_hold[a] - p
                lat = lat - (lat @ n) * n
                f = f + K_LAT * lat
                cq = (J.T @ f) / 100.0
            d.ctrl[6 * a:6 * a + 6] = np.clip(cq, -0.419, 0.419)
        d.ctrl[12:] = 0.0

    # ---------------- 主循环 ----------------
    def run(self, dur=DUR, renderer=None, cam=None, every=20, collect=None):
        nsteps = int(dur / self.model.opt.timestep)
        frames, snaps = [], []
        for k in range(nsteps):
            self.control()
            mujoco.mj_step(self.model, self.data)
            if k % 5 == 0 and collect is not None:
                collect.append(rf.geom_corners(self.model, self.data))
            if renderer is None or k % every:
                continue
            f, _ = self._forces()
            renderer.update_scene(self.data, camera=cam)
            im = Image.fromarray(renderer.render()).convert("RGB")
            dd = ImageDraw.Draw(im)
            wpx, hpx = im.size
            dd.rectangle([0, 0, wpx, 56], fill=(0, 0, 0))
            dd.text((10, 5), "一次完整运行   t = %.1f s   阶段：%s"
                     % (self.data.time, {"APPROACH": "接近", "BRAKE": "摩擦制动",
                                         "LOCK": "刚化夹持"}[self.mode]),
                     fill=(255, 255, 255), font=FB)
            dd.text((10, 31),
                    "目标 ω%c %.3f rad/s   本体 ω%c %+.3f   已转 %.1f°   法向力 +y %.0f / -y %.0f N   脱开 %d 次"
                    % ("xyz"[SPIN[0]], self.data.qvel[33 + SPIN[0]],
                       "xyz"[SPIN[0]], self.data.qvel[3 + SPIN[0]],
                       np.degrees(self._theta() - self.theta0), f[0], f[1], self.nsep),
                    fill=(80, 255, 200), font=F)
            frames.append(im)
            if len(snaps) < 6 and k in (0, nsteps // 5, 2 * nsteps // 5,
                                        3 * nsteps // 5, 4 * nsteps // 5, nsteps - every):
                snaps.append(im)
        return frames, snaps


def body_angmom(m, d, ids):
    """指定 body 集合相对世界原点的角动量之和。"""
    L = np.zeros(3)
    for b in ids:
        mass = float(m.body_mass[b])
        if mass <= 0:
            continue
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, np.array(d.xipos[b], copy=True), b)
        v = jp @ d.qvel
        w = jr @ d.qvel
        R = d.ximat[b].reshape(3, 3)
        I = R @ np.diag(np.array(m.body_inertia[b], copy=True)) @ R.T
        L += mass * np.cross(d.xipos[b], v) + I @ w
    return L


def main():
    global X_OFF
    headless = "--headless" in sys.argv
    arm_collide = "--collide" in sys.argv
    OLD_READY[0] = "--old-ready" in sys.argv
    probe_len = 0.0
    for i, a in enumerate(sys.argv):
        if a == "--probe" and i + 1 < len(sys.argv):
            probe_len = float(sys.argv[i + 1])
        if a == "--spin-axis" and i + 1 < len(sys.argv):
            SPIN[0] = "xyz".index(sys.argv[i + 1])
        if a == "--xoff" and i + 1 < len(sys.argv):
            X_OFF = float(sys.argv[i + 1])
        if a == "--condim" and i + 1 < len(sys.argv):
            CONDIM[0] = int(sys.argv[i + 1])
    r = Run(arm_collide=arm_collide, probe_len=probe_len)
    print("探针长度 %.3f m   臂身 vs 目标碰撞 %s"
          % (probe_len, "打开" if arm_collide else "关闭"))
    print("准备位形（垫片球心）：",
          {a: np.round(r.data.geom_xpos[r.pads["pad%d" % a]], 3) for a in (0, 1)})
    base_id = r.info["base_body"]
    tgt_id = r.info["tgt_body"]
    others = [i for i in range(1, r.model.nbody) if i not in (base_id, tgt_id)]

    if headless:
        tr = []
        min_link_all = 1e9
        for k in range(int(DUR / r.model.opt.timestep)):
            r.control()
            mujoco.mj_step(r.model, r.data)
            if k % 25 == 0:
                min_link_all = min(min_link_all,
                                   min(r._link_clearance(0), r._link_clearance(1)))
            if k % 250 == 0:
                f, _ = r._forces()
                L = body_angmom(r.model, r.data, [tgt_id])
                Lb = body_angmom(r.model, r.data, [base_id])
                La = body_angmom(r.model, r.data, others)
                tr.append((r.data.time, r.data.qvel[33 + SPIN[0]], r.data.qvel[3 + SPIN[0]],
                           np.degrees(r._theta() - r.theta0),
                           f[0], f[1], r.mode, r.gap_cmd,
                           L[SPIN[0]], Lb[SPIN[0]], La[SPIN[0]], (L + Lb + La)[SPIN[0]],
                           (r.data.xpos[tgt_id][1] - 0.0) * 1000,
                           min(r._link_clearance(0), r._link_clearance(1))))
        print("%6s %8s %8s %8s %6s %6s  %-9s | %7s %7s %7s %7s | %8s %8s" %
              ("t", "ω%c目标" % "xyz"[SPIN[0]], "ω%c本体" % "xyz"[SPIN[0]], "已转°", "F+y", "F-y", "阶段",
               "L目标", "L本体", "L臂", "L合计", "目标Δy mm", "link净空mm"))
        for t, wz, wb, th, f0, f1, mode, g, l0, lb, la, lt, dy, cl in tr:
            print("%6.2f %8.4f %8.4f %8.1f %6.1f %6.1f  %-9s | %7.3f %7.3f %7.3f %7.3f | %8.1f %8.1f"
                  % (t, wz, wb, th, f0, f1, mode, l0, lb, la, lt, dy, 1000 * cl))
        print("脱开次数", r.nsep, " 全程最小 link 净空 %.1f mm" % (1000 * min_link_all))
        return

    r.reset()
    pts = []
    r.run(dur=DUR, collect=pts)
    env = np.vstack(pts)
    lo, hi = env.min(axis=0), env.max(axis=0)
    print("运行包络", np.round(lo, 3), np.round(hi, 3))
    lookat, dist = rf.fit_camera(r.model, r.data, env, 90.0, -30.0)
    cam = rf.make_cam(lookat, dist + 0.05, 90.0, -30.0)
    print("机位 lookat", np.round(lookat, 3), "dist %.2f" % dist)

    r.reset()
    rr = mujoco.Renderer(r.model, 540, 720)
    frames, snaps = r.run(dur=DUR, renderer=rr, cam=cam)
    rr.close()
    tag = "一次完整运行"
    if "--out" in sys.argv:
        tag = sys.argv[sys.argv.index("--out") + 1]
    gif = os.path.join(OUT, tag + ".gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=45, loop=0, optimize=True)
    w, h = frames[0].size
    th = [s.resize((w // 2, h // 2)) for s in snaps[:6]]
    sheet = Image.new("RGB", (2 * w // 2, 3 * h // 2), (0, 0, 0))
    for i, t in enumerate(th):
        sheet.paste(t, ((i // 3) * (w // 2), (i % 3) * (h // 2)))
    sheet.save(os.path.join(OUT, tag + "_sheet.png"))
    print("saved", gif, len(frames), "frames  脱开", r.nsep)


if __name__ == "__main__":
    main()
