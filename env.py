"""单环境。tick() 对应一个 FSM 周期，只有搜孔、插入计为策略步。"""

from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from settings import CONFIG, TASK, TRAIN
from controllers.impedance import Robot, ik, tilt, NOMINAL
from controllers.state_machine import FSM, START, TILT, ACTIVE
from controllers.residual import inject

COURSE = CONFIG["curriculum"]
TABLE = COURSE["scenarios"]
POS, ROT, FORCE, MOMENT = TASK["observation_scale"]


class Curriculum:
    def __init__(self, scenario, train):
        initial, evaluation, self.increment = TABLE[scenario]
        self.sigma = np.array(initial if train else evaluation)
        self.train = train
        self.window = []

    def update(self, success):
        if self.train:
            self.window.append(int(success))
            if len(self.window) == COURSE["window"]:
                rate = np.mean(self.window)
                direction = int(rate > COURSE["upper"]) - int(rate < COURSE["lower"])
                self.sigma = np.maximum(0, self.sigma + direction * np.array(self.increment))
                self.window.clear()

    def sample(self, rng):
        x, y, a, b = rng.standard_normal(4) * np.repeat(self.sigma, 2)
        return NOMINAL + [x, y, 0], Rotation.from_euler("xy", [a, b]).as_matrix()


@lru_cache
def initial():
    return ik(START, tilt(TILT))


def observe(p, R, contact, force):
    # xyz 欧拉角的 roll 在 pi 附近展开，避免跨越 ±pi 引起跳变
    roll = np.arctan2(-R[2, 1], -R[2, 2])
    pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.concatenate(
        (
            (p - contact) / POS,
            np.array([roll, pitch, yaw]) / ROT,
            force[:3] / FORCE,
            force[3:] / MOMENT,
        )
    ).astype(np.float32)


def reward(tcp, goal):
    return float(np.linalg.norm(tcp - goal) < TASK["success_radius"])


class Insertion:
    def __init__(
        self, mode="baseline", scenario=TRAIN["scenario"], seed=TRAIN["seed"], train=False
    ):
        self.r = Robot()
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.course = Curriculum(scenario, train)

    def reset(self, pose=None, jitter=None):
        self.hole, self.rotation = pose if pose is not None else self.course.sample(self.rng)
        self.bottom = self.hole - CONFIG["scene"]["hole_depth"] * self.rotation[:, 2]
        self.r.reset(initial() if jitter is None else initial() + jitter, self.hole, self.rotation)
        self.fsm = FSM()
        self.p, self.R = self.r.pose()
        self.reason = ""
        self.count = 0
        self.ticks = 0
        self.stage_ticks = {}

    @property
    def active(self):
        return self.fsm.name in ACTIVE

    def observation(self):
        return observe(self.p, self.R, self.fsm.contact, self.r.force)

    def tick(self, action=None):
        r, sm = self.r, self.fsm
        assert not self.reason
        if self.active:
            self.count += 1
        inject(r.cmd, self.mode, action if self.active else None)
        sm.setpoint(r.cmd, r.pose(True)[0] if np.any(r.dq) else self.p)
        self.ticks += 1
        self.stage_ticks[sm.name] = sm.ticks + 1
        status = r.step()
        self.p, self.R = r.pose()
        if status:
            self.reason = ("", "overload", "joint_limit")[status]
        elif reward(self.p, self.bottom):
            self.reason = "success"
        else:
            feedback = r.pose(True) if np.any(r.dq) else (self.p, self.R)
            sm.update(*feedback, r.force)
            self.reason = sm.error
        return int(self.reason == "success")

    def recover(self):
        r = self.r
        inject(r.cmd, self.mode)
        self.fsm.switch("recovery")
        self.fsm.retract_p, self.fsm.retract_R = r.pose()
        if self.reason not in ("overload", "joint_limit"):
            for i in range(TASK["recovery"]["ticks"]):
                self.fsm.ticks = i
                self.fsm.setpoint(r.cmd, self.p)
                if r.step():
                    break
