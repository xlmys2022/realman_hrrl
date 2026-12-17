"""笛卡尔自适应阻抗。这里设置各阶段阻抗和自适应律，逐毫秒的计算在 controller.cpp。"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

from settings import ROOT, CONFIG, TASK, SUBSTEPS, DT

GAINS = CONFIG["impedance"]


def parameters():
    # 与 controller.cpp 中的 Parameters 对应。适应率按平动、转动分开。
    # ε = e + velocity_weight * de
    # ΔF = α(ε − γα F)，ΔK = β(ε e − γβ K)，在内环中逐轴限幅。
    g = GAINS
    values = np.array(
        [
            g["velocity_weight"],
            g["stiffness_ratio"],
            *g["alpha"],
            *g["beta"],
            *g["gamma_alpha"],
            *g["gamma_beta"],
            *g["ff_limit"],
            *g["ff_step"],
            *g["stiffness_step"],
            g["filter_alpha"],
            g["force_limit"],
            *g["torque_step"],
            *g["speed_limit_pi"],
        ],
        dtype=np.float64,
    )
    if values.shape != (30,):
        raise ValueError("请核对 config.yaml 中阻抗参数的轴数")
    return values


ASSETS = ROOT / "assets"
NOMINAL = np.array(TASK["nominal"])
DOWN = np.diag([1.0, -1.0, -1.0])


def tilt(angle):
    return Rotation.from_rotvec([0, angle, 0]).as_matrix() @ DOWN


def compile_controller():
    # 使用当前解释器的 MuJoCo 头文件和共享库，不依赖其他环境。
    package = Path(mj.__file__).parent
    source = Path(__file__).with_name("controller.cpp")
    output = source.with_name(f"controller-{mj.__version__}.so")
    if not output.exists() or source.stat().st_mtime > output.stat().st_mtime:
        tmp = str(output) + f".{os.getpid()}"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(source),
                "-I" + str(package / "include"),
                str(package / f"libmujoco.so.{mj.__version__}"),
                "-Wl,-rpath," + str(package),
                "-o",
                tmp,
            ],
            check=True,
        )
        os.replace(tmp, output)
    advance = ct.CDLL(str(output)).advance
    advance.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 2
    advance.restype = ct.c_int
    return advance


advance = compile_controller()


@lru_cache
def model(name):
    return mj.MjModel.from_xml_path(str(ASSETS / (name + ".xml")))


def fk(m, d, q):
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    body = d.body("tool")
    R = body.xmat.reshape(3, 3).copy()
    return body.xpos + R @ m.site("tcp").pos, R


def ik(p, R, seed=(0, 0.3, 1.2, 0, 1.75, -3.14)):
    """只用于初始化，控制循环不执行位置伺服。"""
    m = model("robot")
    d = mj.MjData(m)
    q = np.array(seed, dtype=float)
    J = np.empty((6, 6))
    for _ in range(150):
        x, A = fk(m, d, q)
        err = np.r_[p - x, Rotation.from_matrix(R @ A.T).as_rotvec()]
        if np.linalg.norm(err) < 1e-9:
            return q
        mj.mj_jac(m, d, J[:3], J[3:], x, m.body("tool").id)
        delta = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err)
        q = np.clip(q + np.clip(delta, -0.15, 0.15), *m.jnt_range.T)
    raise ValueError(f"IK 未收敛: {q}, {err}")


class Robot:
    def __init__(self):
        self.m = model("insertion")
        self.arm = model("robot")
        self.data = mj.MjData(self.m)
        self.virtual = mj.MjData(self.arm)
        self.raw = mj.MjData(self.arm)
        self.tip = self.arm.site("tcp").id
        assert self.m.nq == self.m.nv == self.m.nu == 6 and self.m.nsensordata == 12
        assert self.m.body("tool").id == self.arm.body("tool").id
        # 与 controller.cpp 中 Command/State 的连续 double 数组一一对应。
        self.command = np.zeros(61)
        self.state = np.zeros(32)
        self.cmd = Command(self.command)
        self.goal, self.R, self.dtau, self.dq = (
            self.cmd.goal,
            self.cmd.R,
            self.cmd.dtau,
            self.cmd.dq,
        )
        self.force, self.actual_k, self.ff, self.base, self.measured, _ = np.split(
            self.state, [6, 12, 18, 24, 30]
        )
        if self.m.opt.timestep != DT:
            raise ValueError("积分步长与 MJCF 不符，请运行 python -m tools.build_scene")
        self.params = parameters()
        self.args = (
            self.m._address,
            self.data._address,
            self.arm._address,
            self.virtual._address,
            self.command.ctypes.data,
            self.state.ctypes.data,
            self.params.ctypes.data,
            self.tip,
        )

    def reset(self, q, hole, rotation):
        mj.mj_resetData(self.m, self.data)
        self.data.mocap_pos[0] = hole
        mj.mju_mat2Quat(self.data.mocap_quat[0], rotation.ravel())
        self.data.qpos[:] = q
        mj.mj_forward(self.m, self.data)
        self.data.ctrl[:] = self.data.qfrc_bias
        self.state.fill(0)
        self.command.fill(0)
        self.goal[:], self.R[:] = self.pose()
        self.cmd.set_impedance("initial")
        self.actual_k[:] = self.cmd.k

    def pose(self, virtual=False):
        return fk(self.arm, self.raw, self.data.qpos + self.dq if virtual else self.data.qpos)

    def step(self, steps=SUBSTEPS):
        return advance(*self.args, steps)


class Command:
    """FSM 仅可填写这些指令，不接收场景模型和物理状态。"""

    def __init__(self, values):
        (
            self.goal,
            rotation,
            self.vel,
            self.wrench,
            self.k,
            self.damping,
            self.amp,
            self.freq,
            self.phase,
            self.dtau,
            self.dq,
        ) = np.split(values, [3, 12, 18, 24, 30, 36, 42, 48, 49, 55])
        self.R = rotation.reshape(3, 3)

    def set_impedance(self, stage):
        # 接近与初始接触共用初始阻抗。仅修改目标下界和阻尼，实际刚度保留历史。
        gains = GAINS["initial" if stage in ("approach", "touch") else stage]
        self.k[:] = gains["k"]
        self.damping[:] = gains["d"]
