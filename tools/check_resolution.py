"""纯离线诊断。比较网格密度、物理积分精度、接触穿透和补偿读数。"""

from pathlib import Path
import tempfile
import shutil
import numpy as np
import mujoco as mj
from env import Insertion
from settings import CONFIG, DT, SUBSTEPS
from controllers.residual import ANGLE_SCALE, TORQUE_SCALE
from controllers.impedance import ASSETS
from tools.build_scene import build


def run(folder, n, substeps):
    build(n, folder)
    e = Insertion(scenario="none")
    r = e.r
    r.m = mj.MjModel.from_xml_path(str(folder / "insertion.xml"))
    r.m.opt.timestep = DT / substeps
    r.data = mj.MjData(r.m)
    r.args = (r.m._address, r.data._address, *r.args[2:])
    e.reset()
    raw = r.step
    depth = 0.0
    peak = 0.0
    margin = 1e9

    def measure():
        nonlocal depth, peak, margin
        if r.data.ncon:
            depth = max(depth, -r.data.contact.dist.min())
        peak = max(peak, np.linalg.norm(r.force[:3]))
        margin = min(
            margin,
            np.min(
                np.minimum(r.data.qpos - r.m.jnt_range[:, 0], r.m.jnt_range[:, 1] - r.data.qpos)
            ),
        )

    def advance():
        # 两种积分精度下仍然每 1 ms 更新控制器一次；半毫秒时额外保持力矩一次。
        t0 = float(r.cmd.phase[0])
        for j in range(SUBSTEPS):
            r.cmd.phase[:] = t0 + DT * j
            status = raw(1)
            measure()
            if status:
                return status
            for _ in range(substeps - 1):
                mj.mj_step(r.m, r.data)
                measure()

    r.step = advance
    while not e.reason:
        e.tick()
    return n, r.m.opt.timestep, e.reason, e.ticks, depth * 1000, peak, margin


def probe():
    e = Insertion(scenario="none")
    r = e.r
    print("mode,axis,sign,dx_mm,dy_mm,dz_mm,rotation_deg,max_velocity")
    for mode, scale in [("rpl", TORQUE_SCALE), ("rfl", ANGLE_SCALE)]:
        for i in range(6):
            for sign in [1, -1]:
                e.reset()
                p, A = r.pose()
                target = r.dtau if mode == "rpl" else r.dq
                target[i] = sign * CONFIG["policy"]["initial_std"] * scale[i]
                assert not r.step()
                x, B = r.pose()
                angle = np.rad2deg(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
                print(mode, i + 1, sign, *((x - p) * 1000), angle, max(abs(r.data.qvel)), sep=",")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        shutil.copytree(ASSETS / "meshes", folder / "meshes")
        shutil.copy(ASSETS / "insertion.xml", folder)
        print("facets,dt_s,result,ticks,max_penetration_mm,peak_filtered_N,min_joint_margin_rad")
        for n in [64, 96]:
            for substeps in [1, 2]:
                print(*run(folder, n, substeps), sep=",")
    probe()
