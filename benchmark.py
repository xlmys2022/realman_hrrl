"""比较端到端有效步数，包含物理、推理、CPU/设备传输、复位与 PPO 反向传播。"""

import argparse
import time
import torch
from policy import Policy
from settings import CONFIG, TRAIN, PPO
from controllers.residual import DIMS
from ppo import Sampler, update, optimizer_for


def measure(n, device, steps):
    torch.manual_seed(TRAIN["seed"])
    net = Policy(DIMS[TRAIN["mode"]]).to(device)
    optim = optimizer_for(net)
    agent = Sampler(net, TRAIN["mode"], TRAIN["scenario"], n, TRAIN["seed"], device)
    for repeat in range(CONFIG["benchmark"]["repeats"]):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        batch, episodes = agent.collect(steps)
        if device == "cuda":
            torch.cuda.synchronize()
        mid = time.perf_counter()
        update(net, optim, batch, device)
        if device == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        assert sum(map(len, batch)) == steps
        print(
            device,
            n,
            repeat,
            steps,
            round(mid - t, 4),
            round(end - mid, 4),
            round(steps / (end - t), 1),
            sep=",",
            flush=True,
        )
    agent.pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parallel", type=int, nargs="+", default=CONFIG["benchmark"]["parallel"])
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    p.add_argument("--steps", type=int, default=PPO["rollout"])
    args = p.parse_args()
    torch.set_num_threads(1)
    print("device,envs,repeat,steps,rollout_s,update_s,steps_per_s")
    for n in args.parallel:
        for device in args.devices:
            measure(n, device, args.steps)
