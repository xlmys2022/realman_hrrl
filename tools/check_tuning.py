"""冻结 HRRL，独立进程内试调参数。只用 70001 验证流之后的新样本。"""

import argparse
import numpy as np
import torch
import yaml

from controllers.residual import ANGLE_SCALE, TORQUE_SCALE
from evaluate import evaluate, load_policy, write_rows
from plot import col, read
from settings import TRAIN, TASK, EVAL
from tools.validation_stages import NEW, OUT

DEV = OUT / "diagnostics"


def trial(name, options, policy, reference, skip, count):
    # 三个参数只在该进程的一次评估中生效，原 YAML 与所有模型均只读。
    search = TASK["search"]
    gain = search["lateral_gain"]
    torque, angle = TORQUE_SCALE.copy(), ANGLE_SCALE.copy()
    rng = np.random.default_rng(TRAIN["validation_seed"])
    rng.standard_normal((skip, 4))  # 跳过已经用于验证的案例，每个孔位四个独立扰动。
    mode = "hrrl" if policy is not None else "baseline"
    try:
        search["lateral_gain"] = options.get("lateral_gain", gain)
        TORQUE_SCALE[:] = torque * options.get("torque_factor", 1)
        ANGLE_SCALE[:] = angle * options.get("angle_factor", 1)
        rows = evaluate(policy, mode, "both", count, seed=rng)
    finally:
        search["lateral_gain"] = gain
        TORQUE_SCALE[:] = torque
        ANGLE_SCALE[:] = angle
    if reference is None:
        reference = rows
    for key in ("case", "dx_mm", "dy_mm", "nx", "ny", "nz"):
        np.testing.assert_array_equal(col(rows, key), col(reference, key))
    old, new = col(reference, "success"), col(rows, "success")
    inserted = col(rows, "insert_s") > 0
    stats = dict(
        profile=name,
        mode=mode,
        episodes=len(rows),
        inserted=int(sum(inserted)),
        success=int(sum(new)),
        rate=new.mean(),
        gained=int(sum(new > old)),
        lost=int(sum(new < old)),
        search_timeout=sum(r["reason"] == "search_timeout" for r in rows),
        insert_timeout=sum(r["reason"] == "insert_timeout" for r in rows),
        protection=sum(r["reason"] in ("overload", "joint_limit") for r in rows),
        peak_p95=float(np.percentile(col(rows, "peak_force_N"), 95)),
    )
    print(stats, flush=True)
    return rows, stats


def candidate(net, options, case=None, output=None):
    """仅在独立进程的推理阶段改变残差幅值。回放时仍使用该档物理缩放。"""
    folder = DEV / "paired_larger_residual"
    TORQUE_SCALE[:] *= options["torque_factor"]
    ANGLE_SCALE[:] *= options["angle_factor"]
    if case is not None:
        from visualize import replay

        replay(
            NEW / "checkpoints/final.pt",
            "both",
            EVAL["seed"],
            case,
            output,
            live=not output,
            actions=folder / "hrrl_both.npz",
        )
        return
    actions = {}
    rows = evaluate(net, "hrrl", "both", EVAL["episodes"], record=actions)
    original = read(OUT / "hrrl_both.csv")
    for key in ("case", "dx_mm", "dy_mm", "nx", "ny", "nz"):
        np.testing.assert_array_equal(col(rows, key), col(original, key))
    write_rows(folder / "hrrl_both.csv", rows)
    np.savez_compressed(folder / "hrrl_both.npz", **actions)
    before = col(original, "success")
    after = col(rows, "success")
    stats = dict(
        episodes=len(rows),
        success=int(after.sum()),
        rate=after.mean(),
        inserted=int(sum(col(rows, "insert_s") > 0)),
        gained=int(sum(after > before)),
        lost=int(sum(after < before)),
        p95_force=np.percentile(col(rows, "peak_force_N"), 95),
        max_force=max(col(rows, "peak_force_N")),
        protection=sum(r["reason"] in ("overload", "joint_limit") for r in rows),
    )
    write_rows(folder / "summary.csv", [stats])
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", help="在另外一段验证流中复核单个候选参数")
    p.add_argument("--paired", action="store_true", help="在原测试集单列 1.5 倍残差的推理结果")
    p.add_argument("--case", type=int, help="用 1.5 倍残差回放指定案例")
    p.add_argument("--output", help="回放保存为 MP4")
    args = p.parse_args()
    torch.set_num_threads(1)
    net, mode, scenario = load_policy(NEW / "checkpoints/final.pt")
    assert mode == "hrrl" and scenario == "both"
    config = yaml.safe_load((DEV / "trials.yaml").read_text())
    profiles = config["profiles"]
    if args.paired or args.case is not None:
        candidate(net, profiles["larger_residual"], args.case, args.output)
        raise SystemExit(0)
    skip = TRAIN["eval_episodes"]
    count = config["episodes"]
    folder = DEV
    if args.confirm:
        profiles = {"original": {}, args.confirm: profiles[args.confirm]}
        skip += count
        count = config["confirmation_episodes"]
        folder = DEV / ("confirm_" + args.confirm)
    results = []
    # 单独复核残差放大时，Baseline 没有动作，不重复运行。
    models = (
        (net,) if args.confirm and "lateral_gain" not in profiles[args.confirm] else (net, None)
    )
    for model in models:
        original = None
        for label, settings in profiles.items():
            if model is None and label != "original" and "lateral_gain" not in settings:
                continue
            rows, stats = trial(label, settings, model, original, skip, count)
            if original is None:
                original = rows
            results.append(stats)
            write_rows(folder / (stats["mode"] + "_" + label + ".csv"), rows)
            write_rows(folder / "summary.csv", results)
