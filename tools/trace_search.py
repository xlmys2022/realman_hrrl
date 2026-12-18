"""用正式评估保存的动作回放搜孔轨迹。几何诊断仅在控制步结束后读取。"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from env import Insertion
from evaluate import write_rows
from settings import EVAL, CONFIG

OUT = Path("results/hrrl_500k")


def trace(job):
    e, pose, actions, case = job
    e.reset(pose)
    samples = []
    start_insert = None
    max_depth = None
    while not e.reason:
        stage = e.fsm.name
        e.tick(actions[e.count] if e.active else None)
        # 将轴尖中心投影到真实孔口平面，记录相对中心的偏移，绝不传回控制器。
        local = e.rotation.T @ (e.p - e.hole) * 1000
        if stage == "search":
            samples.append(local)
        if stage == "align" and e.fsm.name == "insert":
            start_insert = local
        if stage == "insert":
            max_depth = max(max_depth if max_depth is not None else -np.inf, -local[2])
    assert e.count == len(actions) and e.ticks == int(case["ticks"])
    assert e.reason == case["reason"]
    np.testing.assert_allclose(-local[2], float(case["depth_mm"]), atol=1e-8)
    row = dict(
        case=case["case"],
        reason=e.reason,
        min_radius_mm=None,
        min_abs_y_mm=None,
        y_span_mm=None,
        switch_radius_mm=None,
        insert_start_radius_mm=None,
        max_depth_mm=max_depth,
        search_rms_tau=None,
        search_rms_q=None,
        insert_rms_tau=None,
        insert_rms_q=None,
    )
    if samples:
        p = np.stack(samples)
        radii = np.linalg.norm(p[:, :2], axis=1)
        row.update(
            min_radius_mm=radii.min(), min_abs_y_mm=np.min(abs(p[:, 1])), y_span_mm=np.ptp(p[:, 1])
        )
        if start_insert is not None:
            row.update(
                switch_radius_mm=radii[-1], insert_start_radius_mm=np.linalg.norm(start_insert[:2])
            )
        for stage, part in [("search", actions[: len(p)]), ("insert", actions[len(p) :])]:
            if len(part):
                # 归一化动作均方根。各通道先除以自身最大允许幅值，单位一致。
                row[stage + "_rms_tau"] = np.sqrt(np.mean(part[:, :6] ** 2))
                row[stage + "_rms_q"] = np.sqrt(np.mean(part[:, 6:] ** 2))
    return row


def replay(label, directory):
    with (directory / "hrrl_both.csv").open() as file:
        cases = list(csv.DictReader(file))
    rng = np.random.default_rng(EVAL["seed"])
    envs = [Insertion("hrrl", "both") for _ in range(6)]
    rows = []
    with np.load(directory / "hrrl_both.npz") as data, ThreadPoolExecutor(len(envs)) as pool:
        for start in range(0, len(cases), len(envs)):
            jobs = []
            for e, case in zip(envs, cases[start : start + len(envs)]):
                actions = data.get(case["case"], np.empty((0, 12)))
                jobs.append((e, e.course.sample(rng), actions, case))
            rows.extend(pool.map(trace, jobs))
    write_rows(OUT / f"trace_{label}.csv", rows)
    radius = CONFIG["scene"]["hole_radius"] * 1000
    for reason in ("search_timeout", "insert_timeout", "success"):
        group = [r for r in rows if r["reason"] == reason]
        if not group:
            continue
        print(
            label,
            reason,
            len(group),
            "TCP never projected inside opening during search",
            sum(r["min_radius_mm"] > radius for r in group),
        )
        for key in list(group[0])[2:]:
            vals = [r[key] for r in group if r[key] is not None]
            if vals:
                print(key, "median", round(float(np.median(vals)), 4))
        if reason == "insert_timeout":
            print(
                "outside at insert start",
                sum(r["insert_start_radius_mm"] > radius for r in group),
                "never passed 5mm depth",
                sum(r["max_depth_mm"] < 5 for r in group),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["200k", "500k", "both"], nargs="?", default="both")
    args = parser.parse_args()
    if args.stage != "500k":
        replay("200k", Path("results"))
    if args.stage != "200k":
        replay("500k", OUT)
