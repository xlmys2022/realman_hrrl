"""40 Hz 阶段控制与残差注入，1 kHz 自适应阻抗内环见 controller.cpp。"""

import ctypes as ct
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
TASK, GAINS = CONFIG["task"], CONFIG["impedance"]
SUBSTEPS = TASK["steps_per_tick"]
PERIOD = CONFIG["scene"]["timestep"] * SUBSTEPS
NOMINAL = np.array(TASK["nominal"])
START, PRE = NOMINAL + TASK["start_offset"], NOMINAL + TASK["pre_offset"]
TILT = TASK["initial_tilt"]
DOWN = np.diag([1.0, -1.0, -1.0])
DIMS = {"baseline": 0, "rpl": 6, "rfl": 6, "hrrl": 12}
TORQUE_SCALE = np.array(CONFIG["residual"]["torque"])
ANGLE_SCALE = np.array(CONFIG["residual"]["angle"])


def parameters(g):
    # 顺序对应 C++ Parameters，成对参数分别用于平动和转动。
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
        raise ValueError("请核对阻抗参数的轴数")
    return values


PARAMS = parameters(GAINS)


@cache
def compile_controller():
    # 使用当前 Python 环境的 MuJoCo。Linux 加载后即可移除临时动态库。
    package = Path(mj.__file__).parent
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "controller.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                ROOT / "controller.cpp",
                "-I" + str(package / "include"),
                package / f"libmujoco.so.{mj.__version__}",
                "-Wl,-rpath," + str(package),
                "-o",
                output,
            ],
            check=True,
        )
        advance = ct.CDLL(str(output)).advance
    advance.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 2
    advance.restype = ct.c_int
    return advance


@cache
def model(name):
    return mj.MjModel.from_xml_path(str(ROOT / "assets" / f"{name}.xml"))


def tilt(angle):
    return Rotation.from_rotvec([0, angle, 0]).as_matrix() @ DOWN


def fk(m, d, q):
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    body = d.body("tool")
    R = body.xmat.reshape(3, 3).copy()
    return body.xpos + R @ m.site("tcp").pos, R


@cache
def initial_joints():
    """只在初始化时求起始位姿的逆解。"""
    m = model("robot")
    d = mj.MjData(m)
    q = np.array([0, 0.3, 1.2, 0, 1.75, -3.14])
    p, R = START, tilt(TILT)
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
    def __init__(self, mode):
        self.mode = mode
        self.m, self.arm = model("insertion"), model("robot")
        self.data, self.feedback = mj.MjData(self.m), mj.MjData(self.arm)
        if self.m.opt.timestep != CONFIG["scene"]["timestep"]:
            raise ValueError("仿真步长与 config.yaml 不一致")
        # 与 C++ Command、State 共享连续的 double 数组。
        self.command, self.state = np.zeros(55), np.zeros(20)
        (
            self.goal,
            rotation,
            self.wrench,
            self.k,
            self.damping,
            self.amp,
            self.freq,
            self.phase,
            self.dtau,
            self.dq,
        ) = np.split(self.command, [3, 12, 18, 24, 30, 36, 42, 43, 49])
        self.R = rotation.reshape(3, 3)
        self.force = self.state[:6]
        self.advance = compile_controller()
        self.args = (
            self.m._address,
            self.data._address,
            self.arm._address,
            self.feedback._address,
            self.command.ctypes.data,
            self.state.ctypes.data,
            PARAMS.ctypes.data,
            self.arm.site("tcp").id,
            SUBSTEPS,
        )

    def reset(self, hole, rotation):
        mj.mj_resetData(self.m, self.data)
        self.data.mocap_pos[0] = hole
        mj.mju_mat2Quat(self.data.mocap_quat[0], rotation.ravel())
        self.data.qpos[:] = initial_joints()
        mj.mj_forward(self.m, self.data)
        self.data.ctrl[:] = self.data.qfrc_bias
        self.state.fill(0)
        self.state[6:12] = GAINS["initial"]["k"]
        self.command.fill(0)

    def pose(self, virtual=False):
        q = self.data.qpos
        return fk(self.arm, self.feedback, q + self.dq if virtual else q)

    def inject(self, action):
        # 非干预阶段必须清空上一拍的残差。反馈只改变控制器内部的关节读数。
        self.dtau.fill(0)
        self.dq.fill(0)
        if action is not None:
            if self.mode in ("rpl", "hrrl"):
                self.dtau[:] = TORQUE_SCALE * action[:6]
            if self.mode in ("rfl", "hrrl"):
                self.dq[:] = ANGLE_SCALE * action[-6:]

    def step(self):
        return self.advance(*self.args)


def smooth(x):
    u = min(x, 1.0)
    return u * u * (3 - 2 * u)


class FSM:
    def __init__(self):
        self.name = "approach"
        self.ticks = 0
        self.contact = None
        self.edge = None
        self.error = ""
        self.touch_count = 0
        self.lateral = 0.0
        self.blocked = 0

    def switch(self, name):
        self.name = name
        self.ticks = 0

    def update(self, p, R, force):
        """转移条件不依赖真实孔中心、接触点或接触对象。"""
        self.ticks += 1
        cfg = TASK[self.name]
        f = R @ force[:3]
        if self.name == "approach":
            if self.ticks >= cfg["min_ticks"] and np.linalg.norm(p - PRE) < cfg["tolerance"]:
                self.switch("touch")
            elif self.ticks > cfg["timeout_ticks"]:
                self.error = "approach_timeout"
        elif self.name == "touch":
            self.touch_count = self.touch_count + 1 if f[2] > cfg["force"] else 0
            if self.touch_count >= cfg["stable_ticks"]:
                self.contact = p.copy()
                self.switch("search")
            elif self.ticks >= cfg["timeout_ticks"]:
                self.error = "no_contact"
        elif self.name == "search":
            drop = self.contact[2] - p[2]
            # 轴尖受力位置偏心时，力矩可提示孔边在横向哪一侧。
            moment = (R @ force[3:])[0]
            if abs(moment) > cfg["moment_threshold"] and f[2] > cfg["min_normal_force"]:
                limit = cfg["lateral_limit"]
                self.lateral = np.clip(self.lateral - cfg["lateral_gain"] * moment, -limit, limit)
            self.blocked = self.blocked + 1 if f[0] < -cfg["block_force"] else 0
            edge = drop > cfg["drop"] and f[0] < -cfg["edge_force"]
            if self.blocked >= cfg["block_ticks"] or edge:
                self.edge = p.copy()
                self.switch("align")
            elif self.ticks >= cfg["timeout_ticks"]:
                self.error = "search_timeout"
        elif self.name == "align":
            if self.ticks >= cfg["min_ticks"] and R[2, 2] < -cfg["vertical_cos"]:
                self.switch("insert")
            elif self.ticks >= cfg["timeout_ticks"]:
                self.error = "alignment_timeout"
        elif self.name == "insert" and self.ticks >= cfg["timeout_ticks"]:
            self.error = "insert_timeout"

    def setpoint(self, r, p):
        cfg = TASK[self.name]
        t = (self.ticks + 1) * PERIOD
        r.phase[:] = t - PERIOD
        r.amp.fill(0)
        r.wrench.fill(0)
        r.R[:] = tilt(TILT)
        gains = GAINS["initial" if self.name in ("approach", "touch") else self.name]
        r.k[:], r.damping[:] = gains["k"], gains["d"]
        if self.name == "approach":
            r.goal[:] = START + (PRE - START) * smooth(t / cfg["duration"])
        elif self.name == "touch":
            r.goal[:] = PRE - [0, 0, t * cfg["speed"]]
        elif self.name == "search":
            r.goal[:] = self.contact + [min(cfg["speed"] * t, cfg["travel"]), self.lateral, 0]
            u = t - cfg["reverse_after"]
            if u > 0:
                r.goal[0] -= cfg["reverse_speed"] * u
                r.goal[1] += cfg["sweep_amplitude"] * np.sin(cfg["sweep_omega"] * u)
            r.wrench[2] = -cfg["down_force"]
        elif self.name == "align":
            r.goal[:] = self.edge
            r.R[:] = tilt(TILT * (1 - smooth(t / cfg["duration"])))
            r.wrench[2] = -cfg["down_force"]
        elif self.name == "insert":
            r.goal[:] = self.edge
            r.R[:] = DOWN
            r.wrench[2] = -cfg["down_force"]
            # 轴向压紧，工具系叠加两组不同频率的正弦力和力矩。
            r.amp[:] = cfg["amplitude"]
            if self.contact[2] - p[2] > cfg["reduce_after"]:
                r.amp[:] *= cfg["reduced_scale"]
            r.freq[:] = cfg["frequency"]
        elif self.name == "recovery":
            r.R[:] = self.retract_R
            r.goal[:] = self.retract_p + [0, 0, min(t * cfg["speed"], cfg["travel"])]
