"""按同一批孔位姿比较四种控制方法，训练验证也使用此评估函数。"""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from controller import DIMS, NOMINAL, PERIOD, ROOT, SUBSTEPS
from env import EVAL, Insertion, evaluation_poses
from policy import Policy


def load_policy(mode, models):
    if mode == "baseline":
        return None
    ck = torch.load(models / f"{mode}.pt", weights_only=True, map_location="cpu")
    if ck["mode"] != mode:
        raise ValueError(f"模型与方法 {mode} 不符")
    net = Policy(DIMS[mode])
    net.load_state_dict(ck["policy"])
    return net.eval()


def episode_result(e, case):
    # 孔系下的轴向深度、横向误差和倾角仅写入评估结果。
    relative = e.rotation.T @ (e.p - e.hole)
    axis = e.rotation[:, 2]
    ticks = e.stage_ticks
    return dict(
        case=case,
        success=int(e.reason == "success"),
        reason=e.reason,
        ticks=e.ticks,
        decisions=e.count,
        touch_s=PERIOD * (ticks.get("approach", 0) + ticks.get("touch", 0)),
        search_s=PERIOD * ticks.get("search", 0),
        insert_s=PERIOD * ticks.get("insert", 0),
        peak_force_N=e.r.state[-2],
        saturated_ratio=e.r.state[-1] / (6 * SUBSTEPS * e.ticks),
        depth_mm=-1000 * relative[2],
        lateral_mm=1000 * np.linalg.norm(relative[:2]),
        tilt_rad=np.arccos(np.clip(-e.R[:, 2] @ axis, -1, 1)),
        dx_mm=1000 * (e.hole - NOMINAL)[0],
        dy_mm=1000 * (e.hole - NOMINAL)[1],
        nx=axis[0],
        ny=axis[1],
        nz=axis[2],
    )


@torch.no_grad()
def evaluate(mode, net, poses, n=EVAL["envs"]):
    n = min(n, len(poses))
    envs = [Insertion(mode) for _ in range(n)]
    cases = list(range(n))
    for i, env in enumerate(envs):
        env.reset(poses[i])
    if net is not None:
        h, c = net.zeros(n)
    cursor = n
    rows = [None] * len(poses)
    with ThreadPoolExecutor(n) as pool:
        while ids := [i for i, e in enumerate(envs) if not e.reason]:
            active = [i for i in ids if envs[i].active]
            actions = net.predict(envs, active, h, c) if active and net is not None else {}
            rewards = pool.map(Insertion.tick, (envs[i] for i in ids), (actions.get(i) for i in ids))
            for i, _ in zip(ids, rewards):
                e = envs[i]
                if not e.reason:
                    continue
                rows[cases[i]] = episode_result(e, cases[i])
                e.recover()
                if cursor < len(poses):
                    cases[i] = cursor
                    e.reset(poses[cursor])
                    cursor += 1
                    if net is not None:
                        h[:, i] = c[:, i] = 0
    return rows


def summary(mode, rows, success, baseline):
    n, rate = len(rows), success.mean()
    # 95% Wilson 区间。配对增益和损失均相对同一案例的 Baseline。
    z = 1.96
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    counts = Counter(r["reason"] for r in rows)
    times = [r["ticks"] for r in rows if r["success"]]
    return dict(
        mode=mode,
        episodes=n,
        success=int(success.sum()),
        rate=rate,
        lo=center - half,
        hi=center + half,
        search_timeout=counts["search_timeout"],
        insert_timeout=counts["insert_timeout"],
        other_failure=n - success.sum() - counts["search_timeout"] - counts["insert_timeout"],
        gained=np.count_nonzero(success > baseline),
        lost=np.count_nonzero(success < baseline),
        peak_force_p95=np.percentile([r["peak_force_N"] for r in rows], 95),
        success_time_s=np.mean(times) * PERIOD if times else None,
    )


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path, default=ROOT / "output/results")
    parser.add_argument("--episodes", type=int, default=EVAL["episodes"])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("回合数必须为正")
    torch.set_num_threads(1)
    poses = evaluation_poses(args.episodes)
    totals = []
    policies = {mode: load_policy(mode, args.models) for mode in DIMS}
    for mode, net in policies.items():
        rows = evaluate(mode, net, poses)
        success = np.array([r["success"] for r in rows])
        if mode == "baseline":
            baseline = success
        totals.append(summary(mode, rows, success, baseline))
        write_rows(args.out / f"{mode}.csv", rows)
        print(f"{mode.upper()}  {success.sum()}/{len(rows)}  {success.mean():.2%}", flush=True)
    write_rows(args.out / "summary.csv", totals)
