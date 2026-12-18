"""在空目录复核 90001 评估流的第 300 至 599 号案例。运行方式见报告。"""
import argparse
from pathlib import Path
import numpy as np
import torch
import yaml
from controllers.residual import TORQUE_SCALE, ANGLE_SCALE
from evaluate import load_policy, evaluate, write_rows
from settings import CONFIG

def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=list("ABC"))
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    v = args.variant
    output = args.directory / (v + ".csv")
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    run = Path("runs/hrrl/both") / ("seed_0001_1000k_x1p5" if v == "C" else "seed_0001_1000k")
    assert CONFIG == yaml.safe_load((run/"config.yaml").read_text())
    torch.set_num_threads(1)
    net, mode, task = load_policy(run/"checkpoints/final.pt")
    if v == "B":
        TORQUE_SCALE[:] *= 1.5
        ANGLE_SCALE[:] *= 1.5
    rng = np.random.default_rng(90001)
    # 同一评估流每例 4 个高斯变量，跳过原测试 300 例。
    rng.standard_normal((300, 4))
    actions = {}
    rows = evaluate(net, mode, task, 300, seed=rng, n=8, record=actions)
    for row in rows:
        row["case"] += 300
    write_rows(output, rows)
    np.savez_compressed(output.with_suffix(".npz"), **{str(300+int(i)):a for i,a in actions.items()})
    print(v, sum(r["success"] for r in rows), len(rows))

if __name__ == "__main__":
    main()

