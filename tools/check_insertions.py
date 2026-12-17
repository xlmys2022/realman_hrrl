"""把已成功的回合按原动作重放，在物理步层面检查是否穿透。诊断值不返回控制器。"""

import csv
from pathlib import Path
import argparse
import numpy as np
from env import Insertion
from settings import DT, SUBSTEPS, EVAL
from evaluate import write_rows


def inspect(mode):
    path = Path("results") / (mode + "_both.csv")
    with path.open() as file:
        cases = list(csv.DictReader(file))
    recorded = {} if mode == "baseline" else np.load(path.with_suffix(".npz"), allow_pickle=False)
    e = Insertion(mode, "both", EVAL["seed"])
    original = e.r.step
    rows = []
    for case in cases:
        e.reset()
        if case["reason"] != "success":
            continue
        maximum = 0.0
        joint_margin = np.inf

        def monitored():
            nonlocal maximum, joint_margin
            t0 = e.r.cmd.phase[0]
            for j in range(SUBSTEPS):
                e.r.cmd.phase[:] = t0 + DT * j
                status = original(1)
                d = e.r.data
                limits = e.r.m.jnt_range
                joint_margin = min(
                    joint_margin, np.min(np.minimum(d.qpos - limits[:, 0], limits[:, 1] - d.qpos))
                )
                if d.ncon:
                    maximum = max(maximum, -d.contact.dist.min())
                if status:
                    return status

        e.r.step = monitored
        actions = recorded.get(case["case"])
        while not e.reason:
            e.tick(actions[e.count] if actions is not None and e.active else None)
        assert e.reason == "success" and e.ticks == int(case["ticks"])
        rows.append(
            dict(
                case=case["case"],
                max_penetration_mm=maximum * 1000,
                min_joint_margin_rad=joint_margin,
                peak_force_N=e.r.state[-2],
            )
        )
    write_rows(path.with_name(mode + "_contacts.csv"), rows)
    if rows:
        mm = [r["max_penetration_mm"] for r in rows]
        print(
            mode,
            len(mm),
            "max penetration mm (median, P95, worst)",
            np.percentile(mm, [50, 95, 100]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="*", default=["baseline", "rpl", "rfl", "hrrl"])
    for mode in p.parse_args().modes:
        inspect(mode)
