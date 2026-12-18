"""轴孔插入环境。只有搜孔和插入阶段推进策略，真实孔位只用于布置和判定。"""

import numpy as np
from scipy.spatial.transform import Rotation

from controller import CONFIG, NOMINAL, TASK, FSM, Robot

COURSE, EVAL = CONFIG["curriculum"], CONFIG["evaluation"]
POS, ROT, FORCE, MOMENT = TASK["observation_scale"]


def sample_pose(rng, sigma):
    x, y, a, b = rng.standard_normal(4) * np.repeat(sigma, 2)
    return NOMINAL + [x, y, 0], Rotation.from_euler("xy", [a, b]).as_matrix()


def evaluation_poses(episodes, seed=EVAL["seed"]):
    """训练验证、独立测试和回放共用固定难度，按案例编号配对。"""
    rng = np.random.default_rng(seed)
    return [sample_pose(rng, EVAL["sigma"]) for _ in range(episodes)]


class Insertion:
    def __init__(self, mode, seed=None):
        self.r = Robot(mode)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sigma = np.array(COURSE["initial"])
            self.window = []
            self.reset(sample_pose(self.rng, self.sigma))

    def reset(self, pose):
        self.hole, self.rotation = pose
        self.bottom = self.hole - CONFIG["scene"]["hole_depth"] * self.rotation[:, 2]
        self.r.reset(self.hole, self.rotation)
        self.fsm = FSM()
        self.p, self.R = self.r.pose()
        self.reason = ""
        self.count = self.ticks = 0
        self.stage_ticks = {}

    @property
    def active(self):
        return self.fsm.name in ("search", "insert")

    def observation(self):
        # 在 π 附近展开 roll，避免跨越 ±π 引起跳变。
        R, force = self.R, self.r.force
        angles = np.array(
            [
                np.arctan2(-R[2, 1], -R[2, 2]),
                np.arcsin(np.clip(-R[2, 0], -1, 1)),
                np.arctan2(R[1, 0], R[0, 0]),
            ]
        )
        return np.concatenate(
            ((self.p - self.fsm.contact) / POS, angles / ROT, force[:3] / FORCE, force[3:] / MOMENT)
        ).astype(np.float32)

    def tick(self, action=None):
        r, sm = self.r, self.fsm
        self.count += int(self.active)
        r.inject(action if self.active else None)
        virtual = np.any(r.dq)
        sm.setpoint(r, r.pose(True)[0] if virtual else self.p)
        self.ticks += 1
        self.stage_ticks[sm.name] = sm.ticks + 1
        status = r.step()
        self.p, self.R = r.pose()
        if status:
            self.reason = ("", "overload", "joint_limit")[status]
        elif np.linalg.norm(self.p - self.bottom) < TASK["success_radius"]:
            self.reason = "success"
        else:
            feedback = r.pose(True) if virtual else (self.p, self.R)
            sm.update(*feedback, r.force)
            self.reason = sm.error
        return int(self.reason == "success")

    def recover(self):
        if self.reason in ("overload", "joint_limit"):
            return
        self.r.inject(None)
        self.fsm.switch("recovery")
        self.fsm.retract_p, self.fsm.retract_R = self.p, self.R
        for i in range(TASK["recovery"]["ticks"]):
            self.fsm.ticks = i
            self.fsm.setpoint(self.r, self.p)
            if self.r.step():
                break

    def train_step(self, action):
        reward = self.tick(action)
        if not self.reason:
            return
        # 各环境独立按不重叠的完整回合窗口调整训练难度。
        self.window.append(reward)
        if len(self.window) == COURSE["window"]:
            rate = np.mean(self.window)
            direction = int(rate > COURSE["upper"]) - int(rate < COURSE["lower"])
            self.sigma = np.maximum(0, self.sigma + direction * np.array(COURSE["increment"]))
            self.window.clear()
        decisions = self.count
        self.recover()
        self.reset(sample_pose(self.rng, self.sigma))
        return reward, decisions
