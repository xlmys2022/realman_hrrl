"""40 Hz 状态机，只接收运动学测量、腕力和名义目标。"""

import numpy as np
from settings import TASK, PERIOD
from .impedance import NOMINAL, tilt, DOWN

TILT = TASK["initial_tilt"]
START = NOMINAL + TASK["start_offset"]
PRE = NOMINAL + TASK["pre_offset"]
ACTIVE = ("search", "insert")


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
        self.sunk_ticks = 0
        self.last_drop = 0.0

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
            # 沿斜面滑动也会累积高度差，要求连续几个周期都有明显下沉。
            # 仅使用反馈位移，即使侧向阻挡力很小也能转正。
            sunk = False
            if "entry_step" in cfg:
                falling = drop - self.last_drop > cfg["entry_step"]
                # 贴着斜面滑动也会下沉。V4 只在基座 Z 向支撑力同时较小时计数。
                light_contact = abs(f[2]) < cfg.get("entry_max_force", np.inf)
                self.sunk_ticks = self.sunk_ticks + 1 if falling and light_contact else 0
                self.last_drop = drop
                sunk = drop > cfg["drop"] and self.sunk_ticks >= cfg["entry_ticks"]
            edge = drop > cfg["drop"] and f[0] < -cfg["edge_force"]
            if self.blocked >= cfg["block_ticks"] or edge or sunk:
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
        r.vel.fill(0)
        r.amp.fill(0)
        r.wrench.fill(0)
        r.R[:] = tilt(TILT)
        r.set_impedance(self.name)
        if self.name == "approach":
            r.goal[:] = START + (PRE - START) * smooth(t / cfg["duration"])
        elif self.name == "touch":
            r.goal[:] = PRE - [0, 0, t * cfg["speed"]]
        elif self.name == "search":
            r.goal[:] = self.contact + [min(cfg["speed"] * t, cfg["travel"]), self.lateral, 0]
            if t > cfg["reverse_after"]:
                r.goal[0] -= cfg["reverse_speed"] * (t - cfg["reverse_after"])
            # 先直扫名义孔位，再叠加横向正弦扫动。X 换向时 Y 相位连续。
            # 旧配置没有 sweep_start，仍从回扫时刻开始摆动。
            u = t - cfg.get("sweep_start", cfg["reverse_after"])
            if u > 0:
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
