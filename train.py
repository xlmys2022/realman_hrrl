"""从零训练一种残差策略，仅保存最终模型和训练曲线。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from controller import DIMS, ROOT
from env import evaluation_poses
from evaluate import evaluate, write_rows
from policy import PPO, TRAIN, Policy, Sampler, update


def train(mode, steps, device, out):
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN["seed"])
    net = Policy(DIMS[mode]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=PPO["learning_rate"], eps=PPO["adam_eps"])
    poses = evaluation_poses(TRAIN["eval_episodes"], TRAIN["validation_seed"])
    interval = TRAIN["eval_every"]
    curve = []
    with ThreadPoolExecutor(TRAIN["envs"]) as pool:
        sampler = Sampler(net, mode, pool)
        # 预热执行零残差，仅优化价值损失。
        sequences, _ = sampler.collect(PPO["warmup_episodes"], warm=True)
        update(net, optimizer, sequences, warm=True)
        step = 0
        while True:
            if step % interval == 0 or step == steps:
                rows = evaluate(mode, net.eval(), poses, TRAIN["envs"])
                net.train()
                rate = np.mean([r["success"] for r in rows])
                print(f"{mode.upper()}  {step}/{steps}  验证成功率 {rate:.1%}", flush=True)
                if step == steps:
                    break

            budget = min(steps - step, PPO["rollout"], interval - step % interval)
            sequences, episodes = sampler.collect(budget)
            stats = update(net, optimizer, sequences)
            step += budget
            sigma = np.stack([env.sigma for env in sampler.envs])
            row = dict(
                step=step,
                **stats,
                episodes=len(episodes),
                success=np.mean(episodes) if episodes else 0.0,
                sigma_p=sigma[:, 0].mean(),
                sigma_r=sigma[:, 1].mean(),
                std=net.log_std.exp().mean().item(),
            )
            for i, (p, r) in enumerate(sigma):
                row[f"sigma_p_{i}"], row[f"sigma_r_{i}"] = p, r
            curve.append(row)

    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.save(dict(mode=mode, step=steps, policy=net.state_dict()), out / "models" / f"{mode}.pt")
    write_rows(out / "results" / f"{mode}_train.csv", curve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["rpl", "rfl", "hrrl"], default="hrrl")
    parser.add_argument("--steps", type=int, default=TRAIN["steps"])
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("训练步数必须为正")
    train(args.mode, args.steps, args.device, args.out)
