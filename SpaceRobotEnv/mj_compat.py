"""
mujoco_py 兼容层（官方 mujoco >= 3.2 实现）

目的
----
让仓库里 ``import mujoco_py`` 的代码**一行不改**地跑在官方 ``mujoco`` Python
绑定上（Windows / Linux / macOS 通用）。u
本模块被 ``SpaceRobotEnv/__init__.py`` 首行 import，并把自己注册到
``sys.modules['mujoco_py']``，因此后续任何 ``import mujoco_py`` 都会命中它。

实现的 API 面来自仓库实际调用（见 spacerobot-windows移植日志.md）：
    load_model_from_path / MjSim / MjViewer / MjRenderContextOffscreen
    functions.mj_jacBody / functions.mj_fullM
    sim.step/forward/reset/get_state/set_state/nsubsteps/data/model
    sim.model.*  body_name2id/joint_name2id/geom_name2id/geom_id2name/site_name2id/
                 body_jntadr/jnt_dofadr/jnt_qposadr/nv/na/nmocap/opt.timestep/
                 geom_pos/site_pos/actuator_ctrlrange/eq_data/eq_type/...
    sim.data.*   qpos/qvel/ctrl/qfrc_applied/act/time/sensordata/ncon/contact/
                 body_xpos/body_xquat/body_xmat/actuator_force/qM/mocap_pos/mocap_quat/
                 get_body_xpos/get_body_xquat/get_body_xmat/get_body_xvelp/get_body_xvelr/
                 get_body_jacp/get_body_jacr/get_site_xpos/
                 get_joint_qpos/get_joint_qvel/set_joint_qpos/set_joint_qvel

已知语义差异（写进日志，答辩/论文可引用）
------------------------------------------
1. ``MjSim.step()`` 与 mujoco_py 一致：循环 ``nsubsteps`` 次 ``mj_step``。
   注意：``SpaceRobotQuadArm._set_action`` 又自己循环 ``n_substeps`` 次调用
   ``sim.step()``，所以一次 env.step 实际推进 ``n_substeps**2`` 个物理子步
   （见日志"问题 #4"）。本兼容层**故意保持原行为**，不在这里偷偷修，便于先复现。
2. ``get_body_xvelp/xvelr`` 按 mujoco_py 的实现还原为 ``mj_jacBody(...) @ qvel``
   （body 坐标系原点的线速度/角速度）。
3. 离屏渲染返回的是 **bottom-up** 图像（与 mujoco_py 一致），调用方仍需
   ``img[::-1]`` 翻成 top-down。
4. mujoco_py 的 ``get_body_xpos`` 等返回内部数组视图，本层返回 **copy**，
   避免调用方误写；仓库里的用法都只读，不影响结果。
"""

from __future__ import annotations

import sys
import types

import numpy as np
import mujoco

__version__ = "2.1.2.14+mujoco_compat"


# --------------------------------------------------------------------------- #
# 错误类型 / 常量（mujoco_py.const）
# --------------------------------------------------------------------------- #
class MujocoException(Exception):
    pass


error = MujocoException


class const:
    """mujoco_py.const 里被用到的常量（值取自 mjtEq）。"""

    EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)
    EQ_CONNECT = int(mujoco.mjtEq.mjEQ_CONNECT)
    EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)
    EQ_TENDON = int(mujoco.mjtEq.mjEQ_TENDON)
    EQ_DISTANCE = int(mujoco.mjtEq.mjEQ_DISTANCE)


_OBJ = mujoco.mjtObj


def _unwrap(obj, attr="_m"):
    return getattr(obj, attr, obj)


# --------------------------------------------------------------------------- #
# MjSimState
# --------------------------------------------------------------------------- #
class MjSimState:
    """与 mujoco_py.mjsimstate.MjSimState 等价的最小实现。"""

    __slots__ = ("time", "qpos", "qvel", "act", "udd_state")

    def __init__(self, time, qpos, qvel, act=None, udd_state=None):
        self.time = float(time)
        self.qpos = np.array(qpos, dtype=np.float64, copy=True)
        self.qvel = np.array(qvel, dtype=np.float64, copy=True)
        self.act = None if act is None else np.array(act, dtype=np.float64, copy=True)
        self.udd_state = {} if udd_state is None else dict(udd_state)

    def flatten(self):
        parts = [np.array([self.time]), self.qpos, self.qvel]
        if self.act is not None:
            parts.append(self.act)
        return np.concatenate(parts)

    def __repr__(self):
        return "MjSimState(time=%r, nq=%d, nv=%d)" % (
            self.time,
            self.qpos.size,
            self.qvel.size,
        )


# --------------------------------------------------------------------------- #
# Model 包装
# --------------------------------------------------------------------------- #
class MjModelWrapper:
    """给 mujoco.MjModel 补上 mujoco_py 的 *_name2id / *_id2name 等接口。"""

    def __init__(self, mjmodel: "mujoco.MjModel"):
        self._m = mjmodel

    # --- 透传所有原生字段（opt / body_jntadr / jnt_dofadr / nv / na / nmocap ...） ---
    def __getattr__(self, name):
        return getattr(self._m, name)

    @property
    def ptr(self):
        return self._m

    # --- 名字 <-> id ---
    def _name2id(self, objtype, name):
        i = mujoco.mj_name2id(self._m, objtype, str(name))
        if i < 0:
            raise ValueError("mujoco: no %s named %r" % (objtype, name))
        return int(i)

    def _id2name(self, objtype, idx):
        return mujoco.mj_id2name(self._m, objtype, int(idx))

    def body_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_BODY, name)

    def body_id2name(self, idx):
        return self._id2name(_OBJ.mjOBJ_BODY, idx)

    def joint_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_JOINT, name)

    def joint_id2name(self, idx):
        return self._id2name(_OBJ.mjOBJ_JOINT, idx)

    def geom_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_GEOM, name)

    def geom_id2name(self, idx):
        return self._id2name(_OBJ.mjOBJ_GEOM, idx)

    def site_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_SITE, name)

    def site_id2name(self, idx):
        return self._id2name(_OBJ.mjOBJ_SITE, idx)

    def actuator_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_ACTUATOR, name)

    def camera_name2id(self, name):
        return self._name2id(_OBJ.mjOBJ_CAMERA, name)

    # --- 列表型接口（gym.utils.robot_get_obs 需要 joint_names） ---
    @property
    def joint_names(self):
        return [self._id2name(_OBJ.mjOBJ_JOINT, i) or "" for i in range(self._m.njnt)]

    @property
    def body_names(self):
        return [self._id2name(_OBJ.mjOBJ_BODY, i) or "" for i in range(self._m.nbody)]

    def __repr__(self):
        return "MjModelWrapper(nq=%d, nv=%d, nu=%d)" % (
            self._m.nq,
            self._m.nv,
            self._m.nu,
        )


# --------------------------------------------------------------------------- #
# Data 包装
# --------------------------------------------------------------------------- #
class MjDataWrapper:
    """给 mujoco.MjData 补上 mujoco_py 的 body_xpos 等别名与 get_* 辅助函数。"""

    def __init__(self, sim: "MjSim"):
        self._sim = sim
        self._m = sim._m
        self._d = sim._d
        self._vel_cache = None

    # --- 透传原生字段：qpos/qvel/ctrl/qfrc_applied/act/time/mocap_pos/mocap_quat/xpos... ---
    def __getattr__(self, name):
        return getattr(self._d, name)

    @property
    def model(self):
        return self._sim.model

    # --- mujoco_py 的别名 ---
    @property
    def body_xpos(self):
        return self._d.xpos

    @property
    def body_xquat(self):
        return self._d.xquat

    @property
    def body_xmat(self):
        return self._d.xmat

    def _body_velocities(self):
        """全部刚体的 frame-origin 线速度 / 角速度 (nbody, 3)，按仿真时间缓存。"""
        key = float(self._d.time)
        if self._vel_cache is not None and self._vel_cache[0] == key:
            return self._vel_cache[1], self._vel_cache[2]
        m, d = self._m, self._d
        nb = int(m.nbody)
        vp = np.zeros((nb, 3))
        vr = np.zeros((nb, 3))
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        qvel = d.qvel
        for bid in range(1, nb):
            mujoco.mj_jacBody(m, d, jacp, jacr, bid)
            vp[bid] = jacp @ qvel
            vr[bid] = jacr @ qvel
        self._vel_cache = (key, vp, vr)
        return vp, vr

    @property
    def body_xvelp(self):
        return self._body_velocities()[0]

    @property
    def body_xvelr(self):
        return self._body_velocities()[1]

    @property
    def actuator_force(self):
        return self._d.actuator_force

    @property
    def qM(self):
        return self._d.qM

    @property
    def ncon(self):
        return int(self._d.ncon)

    @property
    def contact(self):
        return self._d.contact

    @property
    def sensordata(self):
        return self._d.sensordata

    # --- body / site 查询 ---
    def get_body_xpos(self, name):
        return np.array(self._d.xpos[self.model.body_name2id(name)], copy=True)

    def get_body_xquat(self, name):
        return np.array(self._d.xquat[self.model.body_name2id(name)], copy=True)

    def get_body_xmat(self, name):
        bid = self.model.body_name2id(name)
        return np.array(self._d.xmat[bid], copy=True).reshape(3, 3)

    def get_body_xvelp(self, name):
        jacp = self.get_body_jacp(name)
        return jacp @ self._d.qvel

    def get_body_xvelr(self, name):
        jacr = self.get_body_jacr(name)
        return jacr @ self._d.qvel

    def get_body_jacp(self, name, jacp=None):
        bid = self.model.body_name2id(name)
        out = np.zeros((3, self._m.nv)) if jacp is None else jacp
        mujoco.mj_jacBody(self._m, self._d, out, None, bid)
        return out

    def get_body_jacr(self, name, jacr=None):
        bid = self.model.body_name2id(name)
        out = np.zeros((3, self._m.nv)) if jacr is None else jacr
        mujoco.mj_jacBody(self._m, self._d, None, out, bid)
        return out

    def get_site_xpos(self, name):
        return np.array(self._d.site_xpos[self.model.site_name2id(name)], copy=True)

    def get_site_xmat(self, name):
        sid = self.model.site_name2id(name)
        return np.array(self._d.site_xmat[sid], copy=True).reshape(3, 3)

    # --- joint 读写 ---
    def _jnt_qpos_slice(self, name):
        jid = self.model.joint_name2id(name)
        adr = int(self._m.jnt_qposadr[jid])
        n = 7 if int(self._m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE) else 1
        return adr, n

    def _jnt_dof_slice(self, name):
        jid = self.model.joint_name2id(name)
        adr = int(self._m.jnt_dofadr[jid])
        n = 6 if int(self._m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE) else 1
        return adr, n

    def get_joint_qpos(self, name):
        adr, n = self._jnt_qpos_slice(name)
        return self._d.qpos[adr] if n == 1 else np.array(self._d.qpos[adr : adr + n], copy=True)

    def get_joint_qvel(self, name):
        adr, n = self._jnt_dof_slice(name)
        return self._d.qvel[adr] if n == 1 else np.array(self._d.qvel[adr : adr + n], copy=True)

    def set_joint_qpos(self, name, value):
        adr, n = self._jnt_qpos_slice(name)
        if n == 1:
            self._d.qpos[adr] = value
        else:
            self._d.qpos[adr : adr + n] = value

    def set_joint_qvel(self, name, value):
        adr, n = self._jnt_dof_slice(name)
        if n == 1:
            self._d.qvel[adr] = value
        else:
            self._d.qvel[adr : adr + n] = value

    def __repr__(self):
        return "MjDataWrapper(nq=%d, nv=%d)" % (self._d.qpos.size, self._d.qvel.size)


# --------------------------------------------------------------------------- #
# MjSim
# --------------------------------------------------------------------------- #
class MjSim:
    """mujoco_py.MjSim 的兼容实现。"""

    def __init__(self, model, data=None, nsubsteps=1, **kwargs):
        if not isinstance(model, MjModelWrapper):
            model = MjModelWrapper(model)
        self.model = model
        self._m = model._m
        self._d = mujoco.MjData(self._m) if data is None else _unwrap(data, "_d")
        self.nsubsteps = int(nsubsteps)
        self.data = MjDataWrapper(self)
        self.extras = {}
        self.udd_state = {}
        mujoco.mj_forward(self._m, self._d)

    # --- 推进 ---
    def step(self, with_udd=True):
        for _ in range(self.nsubsteps):
            mujoco.mj_step(self._m, self._d)

    def forward(self):
        mujoco.mj_forward(self._m, self._d)

    def reset(self):
        mujoco.mj_resetData(self._m, self._d)
        mujoco.mj_forward(self._m, self._d)

    # --- 状态存取 ---
    def get_state(self):
        act = None if int(self._m.na) == 0 else np.array(self._d.act, copy=True)
        return MjSimState(self._d.time, self._d.qpos, self._d.qvel, act, self.udd_state)

    def set_state(self, value):
        self._d.time = float(value.time)
        self._d.qpos[:] = value.qpos
        self._d.qvel[:] = value.qvel
        if value.act is not None and int(self._m.na) > 0:
            self._d.act[:] = value.act
        mujoco.mj_forward(self._m, self._d)

    def set_state_from_flattened(self, value):
        arr = np.asarray(value)
        nq, nv = int(self._m.nq), int(self._m.nv)
        na = int(self._m.na)
        self._d.time = float(arr[0])
        self._d.qpos[:] = arr[1 : 1 + nq]
        self._d.qvel[:] = arr[1 + nq : 1 + nq + nv]
        if na:
            self._d.act[:] = arr[1 + nq + nv : 1 + nq + nv + na]
        mujoco.mj_forward(self._m, self._d)

    # --- 便捷离屏渲染（mujoco_py 的 MjSim.render） ---
    def render(self, width=None, height=None, *, camera_name=None, depth=False,
               mode="offscreen", device_id=-1, segmentation=False):
        global _DEFAULT_RENDERER
        if _DEFAULT_RENDERER is None or _DEFAULT_RENDERER[0] is not self:
            _DEFAULT_RENDERER = (self, _RenderContext(self, offscreen=True))
        ctx = _DEFAULT_RENDERER[1]
        w = width or 500
        h = height or 500
        ctx.render(w, h, camera_id=None if camera_name is None else self.model.camera_name2id(camera_name))
        rgb, dep = ctx.read_pixels(w, h, depth=depth)
        return (rgb, dep) if depth else rgb

    def __repr__(self):
        return "MjSim(nsubsteps=%d, nq=%d, nv=%d)" % (
            self.nsubsteps,
            self._m.nq,
            self._m.nv,
        )


_DEFAULT_RENDERER = None


# --------------------------------------------------------------------------- #
# 相机 / 渲染
# --------------------------------------------------------------------------- #
class _Camera:
    """mujoco_py 的 sim.viewer.cam（MjvCamera）可写子集。"""

    def __init__(self):
        self.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        self.fixedcamid = -1
        self.trackbodyid = -1
        self.lookat = np.zeros(3)
        self.distance = 5.0
        self.azimuth = 90.0
        self.elevation = -45.0

    def to_mjv_camera(self):
        cam = mujoco.MjvCamera()
        cam.type = self.type
        cam.fixedcamid = self.fixedcamid
        cam.trackbodyid = self.trackbodyid
        cam.lookat[:] = self.lookat
        cam.distance = float(self.distance)
        cam.azimuth = float(self.azimuth)
        cam.elevation = float(self.elevation)
        return cam

    def apply_to(self, cam):
        cam.type = self.type
        cam.fixedcamid = self.fixedcamid
        cam.trackbodyid = self.trackbodyid
        cam.lookat[:] = self.lookat
        cam.distance = float(self.distance)
        cam.azimuth = float(self.azimuth)
        cam.elevation = float(self.elevation)


class _RenderContext:
    """离屏渲染上下文：mujoco.Renderer 的薄包装。"""

    def __init__(self, sim, offscreen=True, width=500, height=500):
        self.sim = sim
        self.offscreen = offscreen
        self.cam = _Camera()
        self._renderer = None
        self._size = (int(width), int(height))
        self._depth = False

    def _ensure(self, width, height):
        size = (int(width), int(height))
        if self._renderer is None or self._size != size:
            self._size = size
            self._renderer = mujoco.Renderer(self.sim._m, height=size[1], width=size[0])
            if self._depth:
                self._renderer.enable_depth_rendering()

    def render(self, width, height, camera_id=None):
        self._ensure(width, height)
        cam = None
        if camera_id is None:
            cam = self.cam.to_mjv_camera()
        self._renderer.update_scene(self.sim._d, camera=camera_id if cam is None else cam)

    def read_pixels(self, width, height, depth=True, segmentation=False):
        self._ensure(width, height)
        rgb = self._renderer.render()
        # mujoco.Renderer 返回 top-down；mujoco_py 返回 bottom-up，这里对齐 mujoco_py
        rgb = np.ascontiguousarray(rgb[::-1])
        if not depth:
            return rgb, None
        self._renderer.enable_depth_rendering()
        dep = self._renderer.render()
        self._renderer.disable_depth_rendering()
        dep = np.ascontiguousarray(dep[::-1]).astype(np.float32)
        return rgb, dep

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class MjRenderContextOffscreen(_RenderContext):
    """mujoco_py.MjRenderContextOffscreen 兼容实现。"""

    def __init__(self, sim, offscreen=True, device_id=-1, opengl_backend=None, quiet=False,
                 width=500, height=500):
        super().__init__(sim, offscreen=True, width=width, height=height)


class MjViewer:
    """mujoco_py.MjViewer 兼容实现（mujoco.viewer.launch_passive）。

    打不开窗口时降级为 no-op（记录一次 warning），保证训练脚本不因渲染崩溃。
    """

    def __init__(self, sim, *args, **kwargs):
        self.sim = sim
        self.cam = _Camera()
        self._viewer = None
        self._failed = False
        self._closed = False

    def _ensure(self):
        if self._viewer is not None or self._failed or self._closed:
            return
        try:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.sim._m, self.sim._d)
            # 视角初值从 free camera 默认值开始，避免第一帧看着不对
            self.cam.apply_to(self._viewer.cam)
        except Exception as exc:  # pragma: no cover - 取决于桌面环境
            self._failed = True
            print(
                "[mj_compat] 无法打开实时窗口（%s: %s），已降级为无渲染。"
                "训练不受影响；需要画面上帝请用 rgb_array 模式。" % (type(exc).__name__, exc),
                file=sys.stderr,
            )

    def render(self, width=None, height=None):
        self._ensure()
        if self._viewer is None:
            return
        self.cam.apply_to(self._viewer.cam)
        if not self._viewer.is_running():
            return
        self._viewer.sync()

    def is_running(self):
        if self._viewer is None:
            return not self._failed and not self._closed
        return bool(self._viewer.is_running())

    def close(self):
        self._closed = True
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None


# --------------------------------------------------------------------------- #
# mujoco_py.functions
# --------------------------------------------------------------------------- #
def _norm_jac(buf, nv):
    """mujoco_py 允许传入一维 (3*nv,) 缓冲区，官方 mujoco 要求 (3, nv)。

    这里把一维输入原地 reshape 成二维视图（共享内存，写回调用方缓冲区）。
    """
    if buf is None:
        return None
    arr = np.asarray(buf)
    if arr.ndim == 1:
        if arr.size != 3 * int(nv):
            raise ValueError("jacobian buffer size %d != 3*nv (%d)" % (arr.size, 3 * int(nv)))
        return arr.reshape(3, int(nv))
    return arr


def _mj_jacBody(model, data, jacp, jacr, body_id):
    m = _unwrap(model)
    mujoco.mj_jacBody(m, _unwrap(data, "_d"), _norm_jac(jacp, m.nv), _norm_jac(jacr, m.nv), int(body_id))


def _mj_jacBodyCom(model, data, jacp, jacr, body_id):
    m = _unwrap(model)
    mujoco.mj_jacBodyCom(m, _unwrap(data, "_d"), _norm_jac(jacp, m.nv), _norm_jac(jacr, m.nv), int(body_id))


def _mj_jacGeom(model, data, jacp, jacr, geom_id):
    m = _unwrap(model)
    mujoco.mj_jacGeom(m, _unwrap(data, "_d"), _norm_jac(jacp, m.nv), _norm_jac(jacr, m.nv), int(geom_id))


def _mj_jacSite(model, data, jacp, jacr, site_id):
    m = _unwrap(model)
    mujoco.mj_jacSite(m, _unwrap(data, "_d"), _norm_jac(jacp, m.nv), _norm_jac(jacr, m.nv), int(site_id))


def _mj_fullM(model, dst, M):
    m = _unwrap(model)
    out = np.asarray(dst)
    if out.ndim == 1:
        out = out.reshape(int(m.nv), int(m.nv))
    mujoco.mj_fullM(m, out, np.asarray(M))


def _mj_forward(model, data):
    mujoco.mj_forward(_unwrap(model), _unwrap(data, "_d"))


def _mj_step(model, data):
    mujoco.mj_step(_unwrap(model), _unwrap(data, "_d"))


def _mj_inverse(model, data):
    mujoco.mj_inverse(_unwrap(model), _unwrap(data, "_d"))


class _FunctionsNamespace:
    mj_jacBody = staticmethod(_mj_jacBody)
    mj_jacBodyCom = staticmethod(_mj_jacBodyCom)
    mj_jacGeom = staticmethod(_mj_jacGeom)
    mj_jacSite = staticmethod(_mj_jacSite)
    mj_fullM = staticmethod(_mj_fullM)
    mj_forward = staticmethod(_mj_forward)
    mj_step = staticmethod(_mj_step)
    mj_inverse = staticmethod(_mj_inverse)


functions = _FunctionsNamespace()


# --------------------------------------------------------------------------- #
# 模块级入口
# --------------------------------------------------------------------------- #
def load_model_from_path(path):
    """mujoco_py.load_model_from_path 的替代：返回 MjModelWrapper。"""
    return MjModelWrapper(mujoco.MjModel.from_xml_path(str(path)))


def load_model_from_xml(xml_string):
    return MjModelWrapper(mujoco.MjModel.from_xml_string(str(xml_string)))


MjModel = mujoco.MjModel
MjData = mujoco.MjData


def _install_self_as_mujoco_py():
    """把本模块注册成 ``mujoco_py``，并补齐子模块属性。"""
    this = sys.modules[__name__]
    sys.modules.setdefault("mujoco_py", this)

    fn_mod = types.ModuleType("mujoco_py.functions")
    for k in dir(_FunctionsNamespace):
        if not k.startswith("_"):
            setattr(fn_mod, k, getattr(_FunctionsNamespace, k))
    sys.modules.setdefault("mujoco_py.functions", fn_mod)

    const_mod = types.ModuleType("mujoco_py.const")
    const_mod.__dict__.update({k: v for k, v in vars(const).items() if not k.startswith("_")})
    sys.modules.setdefault("mujoco_py.const", const_mod)

    this.functions = fn_mod
    this.const = const_mod


_install_self_as_mujoco_py()
