"""按 HRRL 最后一次更新的课程难度，比较四种方法。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluate import evaluate, load_policy, write_rows
from plot import MODES, compare, training
from settings import CONFIG, EVAL, TRAIN


def main(runs, out, episodes):
    seed, scenario = TRAIN["seed"], TRAIN["scenario"]
    policies = {"baseline": None}
    for mode in MODES[1:]:
        path = runs / mode / scenario / f"seed_{seed:04d}" / "checkpoints" / "final.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["settings"] != CONFIG or ck["step"] != TRAIN["steps"]:
            raise ValueError(f"配置或训练步数不匹配，请检查 {path}")
        policy, method, task = load_policy(path)
        if (method, task, ck["config"]["seed"]) != (mode, scenario, seed):
            raise ValueError(f"模型或种子不匹配，请检查 {path}")
        policies[mode] = policy
        if mode == "hrrl":
            # 各环境独立升降，取最终两项标准差的均值，与 train.csv 末行一致。
            sigma = np.mean([e["sigma"] for e in ck["sampler"]["envs"]], axis=0)

    out.mkdir(parents=True, exist_ok=True)
    # 只覆盖当前评估进程的采样难度，保留原训练配置和训练期间的固定验证集。
    test_config = deepcopy(CONFIG)
    test_config["curriculum"]["scenarios"][scenario][1] = sigma.tolist()
    test_config["evaluation"]["episodes"] = episodes
    (out / "test_config.yaml").write_text(yaml.safe_dump(test_config, sort_keys=False))
    print(f"统一测试难度  {sigma[0]*1000:.4f} mm  {sigma[1]:.6f} rad")
    for mode in MODES:
        actions = {}
        # 每次都重置相同随机种子，compare 会逐例检查孔位置和孔轴方向。
        rows = evaluate(policies[mode], mode, scenario, episodes, seed=EVAL["seed"],
                        record=actions, sigma=sigma)
        path = out / f"{mode}_{scenario}.csv"
        write_rows(path, rows)
        if actions:
            np.savez_compressed(path.with_suffix(".npz"), **actions)
        print(f"{mode.upper()}  {sum(r['success'] for r in rows)}/{episodes}")
    compare(out, scenario)
    training(runs, out, scenario, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=EVAL["episodes"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.runs, args.out, args.episodes)
