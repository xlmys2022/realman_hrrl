"""固定难度、成对测试。网络只看 observation()，真值用于结束后的几何诊断。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from env import Insertion, NOMINAL, TABLE
from settings import EVAL, TRAIN, SUBSTEPS, PERIOD, CONFIG
from controllers.residual import DIMS
from policy import Policy


def load_policy(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck.get("settings", CONFIG) != CONFIG:
        import warnings

        warnings.warn("当前 YAML 与训练时不同，按当前配置评估")
    mode = ck["config"]["mode"]
    policy = Policy(DIMS[mode])
    policy.load_state_dict(ck["policy"])
    policy.eval()
    return policy, mode, ck["config"]["scenario"]


def summarize(e, case):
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


def run(job):
    e, action = job
    e.tick(action)


@torch.no_grad()
def evaluate(policy, mode, scenario, episodes, seed=EVAL["seed"], n=EVAL["envs"], record=None, *, sigma=None):
    """每种方法按同一顺序评估完全相同的孔位姿样本。"""
    device = "cpu" if policy is None else policy.log_std.device
    envs = [Insertion(mode, scenario, seed) for _ in range(min(n, episodes))]
    rng = np.random.default_rng(seed)
    # 可选的统一测试难度只用于生成孔位，控制和策略无法读取。
    sampler = envs[0].course
    if sigma is not None:
        sampler.sigma = np.asarray(sigma, dtype=float)
    poses = [sampler.sample(rng) for _ in range(episodes)]
    cases = list(range(len(envs)))
    for i, e in enumerate(envs):
        e.reset(poses[i])
    if policy is not None:
        h, c = policy.zeros(len(envs))
    cursor = len(envs)
    rows = []
    with ThreadPoolExecutor(n) as pool:
        while len(rows) < episodes:
            ids = [i for i, e in enumerate(envs) if not e.reason]
            active = [i for i in ids if envs[i].active]
            actions = {}
            if active and policy is not None:
                x = np.stack([envs[i].observation() for i in active])
                mean, _, state = policy(
                    torch.as_tensor(x[None], device=device), (h[:, active], c[:, active])
                )
                h[:, active], c[:, active] = state
                actions = dict(zip(active, mean[0].tanh().cpu().numpy()))
            # 保留按正式批大小推理的动作。单独重算一个样本可能因浮点舍入而改变接触轨迹。
            if record is not None:
                for i, a in actions.items():
                    record.setdefault(str(cases[i]), []).append(a.copy())
            list(pool.map(run, [(envs[i], actions.get(i)) for i in ids]))
            for i in ids:
                e = envs[i]
                if e.reason:
                    rows.append(summarize(e, cases[i]))
                    e.recover()
                    if cursor < episodes:
                        cases[i] = cursor
                        e.reset(poses[cursor])
                        cursor += 1
                        if policy is not None:
                            h[:, i] = 0
                            c[:, i] = 0
    return sorted(rows, key=lambda x: x["case"])


def write_rows(path, rows, append=False):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--scenario", choices=TABLE)
    parser.add_argument("--episodes", type=int, default=EVAL["episodes"])
    parser.add_argument("--seed", type=int, default=EVAL["seed"])
    parser.add_argument("--out")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, mode, default = (
        load_policy(args.checkpoint) if args.checkpoint else (None, "baseline", TRAIN["scenario"])
    )
    scenario = args.scenario or default
    actions = {}
    rows = evaluate(policy, mode, scenario, args.episodes, args.seed, record=actions)
    write_rows(args.out or f"results/{mode}_{scenario}.csv", rows)
    if actions:
        path = Path(args.out or f"results/{mode}_{scenario}.csv")
        np.savez_compressed(path.with_suffix(".npz"), **actions)
    print(mode, scenario, Counter(r["reason"] for r in rows))
