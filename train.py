"""一个训练种子，独立训练环境课程和独立固定难度验证集。"""

import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from policy import Policy
from ppo import Sampler, update, optimizer_for
from controllers.residual import DIMS
from settings import CONFIG, ROOT, TRAIN, PPO
from evaluate import evaluate, write_rows


def save(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    os.replace(tmp, path)


def train(args):
    torch.set_num_threads(1)
    device = args.device
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=True)
        cfg = ck["config"]
        if ck.get("settings", CONFIG) != CONFIG:
            raise ValueError("请先恢复原训练目录的 config.yaml，再执行续训")
    else:
        cfg = {
            k: getattr(args, k)
            for k in ("mode", "seed", "scenario", "envs", "rollout", "eval_every", "eval_episodes")
        }
    mode, scenario, seed = cfg["mode"], cfg["scenario"], cfg["seed"]
    folder = Path(args.out or f"runs/{mode}/{scenario}/seed_{seed:04d}")
    if (folder / "train.csv").exists():
        raise ValueError("请使用空目录。续训用 --resume 和新的 --out，保留原记录。")
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(dict(**cfg, device=device, target=args.steps, resume=args.resume), indent=2)
    )
    (folder / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    writer = SummaryWriter(str(folder / "tensorboard"))
    torch.manual_seed(seed)
    net = Policy(DIMS[mode]).to(device)
    optim = optimizer_for(net)
    agent = Sampler(net, mode, scenario, cfg["envs"], seed, device)
    step, best = 0, -1.0
    if ck:
        net.load_state_dict(ck["policy"])
        optim.load_state_dict(ck["optim"])
        step, best = ck["step"], ck["best"]
        agent.restore(ck["sampler"])
        torch.set_rng_state(ck["rng"].cpu())
        if device == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        assert args.steps > step
    else:
        # 预热按完整回合计数，孤立 Critic 损失，策略均值和标准差不更新。
        paths, episodes = agent.collect(PPO["warmup_episodes"], warm=True)
        update(net, optim, paths, device, warm=True)
        assert len(episodes) == PPO["warmup_episodes"] and not net.actor[-1].weight.any()
        write_rows(folder / "warmup.csv", episodes)
    start = time.perf_counter()
    begin = step
    while True:
        if step % cfg["eval_every"] == 0 or step == args.steps or step == begin:
            net.eval()
            rows = evaluate(
                net,
                mode,
                scenario,
                cfg["eval_episodes"],
                seed=TRAIN["validation_seed"],
                n=cfg["envs"],
            )
            net.train()
            sr = sum(row["success"] for row in rows) / len(rows)
            write_rows(
                folder / "evaluation.csv", [dict(step=step, success=sr, episodes=len(rows))], True
            )
            writer.add_scalar("fixed/success", sr, step)
            print(
                f"{mode} {step}: validation={sr:.3f}, elapsed={time.perf_counter()-start:.1f}s",
                flush=True,
            )
            data = dict(
                config=cfg,
                settings=CONFIG,
                step=step,
                best=max(best, sr),
                policy=net.state_dict(),
                optim=optim.state_dict(),
                sampler=agent.snapshot(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
            )
            save(checkpoints / f"step_{step:08d}.pt", data)
            if sr > best:
                save(checkpoints / "best.pt", data)
                best = sr
            if step == args.steps:
                save(checkpoints / "final.pt", data)
                break
        budget = min(
            args.steps - step, cfg["rollout"], cfg["eval_every"] - step % cfg["eval_every"]
        )
        t = time.perf_counter()
        samples, episodes = agent.collect(budget)
        assert sum(map(len, samples)) == budget
        stats = update(net, optim, samples, device)
        step += budget
        sigma = np.stack([e.course.sigma for e in agent.envs])
        stats.update(
            episodes=len(episodes),
            success=float(np.mean([v["success"] for v in episodes])) if episodes else 0.0,
            sigma_p=sigma[:, 0].mean(),
            sigma_r=sigma[:, 1].mean(),
            std=net.log_std.exp().mean().item(),
            steps_per_sec=budget / (time.perf_counter() - t),
        )
        write_rows(folder / "train.csv", [dict(step=step, **stats)], True)
        write_rows(folder / "episodes.csv", [dict(step=step, **row) for row in episodes], True)
        write_rows(
            folder / "curriculum.csv",
            [dict(step=step, env=i, sigma_p=p, sigma_r=r) for i, (p, r) in enumerate(sigma)],
            True,
        )
        for k, value in stats.items():
            writer.add_scalar("train/" + k, value, step)
        writer.flush()
    agent.pool.shutdown()
    writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rpl", "rfl", "hrrl"], default=TRAIN["mode"])
    p.add_argument(
        "--scenario", choices=["position", "orientation", "both"], default=TRAIN["scenario"]
    )
    p.add_argument("--steps", type=int, default=TRAIN["steps"])
    p.add_argument("--seed", type=int, default=TRAIN["seed"])
    p.add_argument("--envs", type=int, default=TRAIN["envs"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--rollout", type=int, default=PPO["rollout"])
    p.add_argument("--eval-every", type=int, default=TRAIN["eval_every"])
    p.add_argument("--eval-episodes", type=int, default=TRAIN["eval_episodes"])
    p.add_argument("--resume")
    p.add_argument("--out")
    train(p.parse_args())
