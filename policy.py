"""共享 LSTM 的 Actor-Critic 与按有效决策序列更新的 PPO。"""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from controller import CONFIG
from env import Insertion

MODEL, PPO, TRAIN = CONFIG["policy"], CONFIG["ppo"], CONFIG["training"]
OBS_DIM = 12  # 相对位移、欧拉角、力、力矩


class Policy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        units, width = MODEL["lstm_size"], MODEL["hidden_size"]
        self.lstm = nn.LSTM(OBS_DIM, units)

        def head(n):
            return nn.Sequential(
                nn.Linear(units, width),
                nn.Tanh(),
                nn.Linear(width, width),
                nn.Tanh(),
                nn.Linear(width, n),
            )

        self.actor = head(dim)
        self.critic = head(1)
        self.log_std = nn.Parameter(torch.full((dim,), math.log(MODEL["initial_std"])))
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, MODEL["orthogonal_gain"])
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.zeros_(self.actor[-1].weight)

    def forward(self, obs, state):
        # 时间 × 环境 × 特征；不在网络中读取 FSM、奖励或孔位姿
        features, state = self.lstm(obs, state)
        return self.actor(features), self.critic(features).squeeze(-1), state

    def distribution(self, mean):
        return Normal(mean, self.log_std.exp(), validate_args=False)

    def zeros(self, n):
        return tuple(self.log_std.new_zeros(1, n, self.lstm.hidden_size) for _ in range(2))

    def predict(self, envs, active, h, c):
        """确定性评估，仅推进参与本拍控制的环境的记忆。"""
        x = np.stack([envs[i].observation() for i in active])
        mean, _, state = self(torch.as_tensor(x[None], device=h.device), (h[:, active], c[:, active]))
        h[:, active], c[:, active] = state
        return dict(zip(active, mean[0].tanh().cpu().numpy()))


def gae(rewards, values, ends, bootstrap):
    gamma, lam = PPO["gamma"], PPO["gae_lambda"]
    # 任务内的失败截止时间属于终止。仅采样块边界截断时使用后继状态价值。
    advantage = np.empty(len(values), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(values))):
        keep = 1.0 - ends[t]
        delta = rewards[t] + gamma * keep * bootstrap - values[t]
        running = delta + gamma * lam * keep * running
        advantage[t] = running
        bootstrap = values[t]
    return advantage


class Sampler:
    def __init__(self, net, mode, pool):
        self.net, self.pool = net, pool
        n = TRAIN["envs"]
        seeds = np.random.SeedSequence(TRAIN["seed"]).spawn(n)
        self.envs = [Insertion(mode, seed) for seed in seeds]
        self.h, self.c = net.zeros(n)

    @torch.no_grad()
    def collect(self, budget, warm=False):
        """预热按完整回合数分配，之后只计算有效策略步。"""
        n = len(self.envs)
        remaining = np.full(n, budget // n)
        remaining[: budget % n] += 1
        episodes = []
        paths = [[] for _ in self.envs]
        while True:
            # 最后一个搜孔动作若触发转正，需等转正完成后再确定终止或自举。
            ids = [
                i
                for i, e in enumerate(self.envs)
                if remaining[i] > 0 or (not warm and e.fsm.name == "align")
            ]
            if not ids:
                break
            active = [i for i in ids if self.envs[i].active]
            actions = {}
            if active:
                x = np.stack([self.envs[i].observation() for i in active])
                h, c = self.h[:, active], self.c[:, active]
                mean, value, state = self.net(torch.as_tensor(x[None], device=h.device), (h, c))
                self.h[:, active], self.c[:, active] = state
                dist = self.net.distribution(mean[0])
                u = mean[0] if warm else dist.sample()
                # 保存 tanh 前的高斯动作，Jacobian 在 PPO 概率比中相消。
                logp = dist.log_prob(u).sum(-1)
                old = torch.cat((h[0], c[0], u, value[0, :, None], logp[:, None]), -1).cpu().numpy()
                if not warm:
                    actions = dict(zip(active, u.tanh().cpu().numpy()))
                    remaining[active] -= 1
                for j, i in enumerate(active):
                    paths[i].append([x[j], old[j], 0.0, False])

            results = self.pool.map(
                Insertion.train_step, (self.envs[i] for i in ids), (actions.get(i) for i in ids)
            )
            for i, result in zip(ids, results):
                if result is None:
                    continue
                reward, decisions = result
                self.h[:, i] = self.c[:, i] = 0
                if decisions and paths[i]:
                    paths[i][-1][2:] = [float(reward), True]
                episodes.append(reward)
                if warm:
                    remaining[i] -= 1

        sequences = []
        for i, path in enumerate(paths):
            if not path:
                continue
            bootstrap = 0.0
            if not path[-1][-1]:
                x = torch.as_tensor(self.envs[i].observation(), device=self.h.device)
                state = self.h[:, i : i + 1], self.c[:, i : i + 1]
                bootstrap = self.net(x[None, None], state)[1].item()
            obs, old, rewards, done = map(np.stack, zip(*path))
            adv = gae(rewards, old[:, -2], done, bootstrap)
            data = np.column_stack((obs, old, adv, adv + old[:, -2])).astype("f")
            start = 0
            for t, end in enumerate(done, 1):
                if end or t - start == PPO["sequence_length"] or t == len(done):
                    sequences.append(torch.from_numpy(data[start:t]))
                    start = t
        return sequences, episodes


def update(net, optimizer, sequences, warm=False):
    """只打乱序列，不打乱序列内部。填充位置不参与损失或优势归一化。"""
    device = net.log_std.device
    data = torch.nn.utils.rnn.pad_sequence(sequences).to(device)
    lengths = torch.tensor([len(s) for s in sequences], device=device)
    valid = torch.arange(data.size(0), device=device)[:, None] < lengths
    adv = data[:, :, -2][valid]
    data[:, :, -2] = (data[:, :, -2] - adv.mean()) / (adv.std(unbiased=False) + PPO["advantage_eps"])
    stats = []
    clip = PPO["clip"]
    # 每行依次为观测、h、c、原始高斯动作、旧价值、旧 logπ、优势和回报。
    h_end = OBS_DIM + net.lstm.hidden_size
    c_end = h_end + net.lstm.hidden_size
    for _ in range(PPO["epochs"]):
        for ids in torch.randperm(len(sequences), device=device).split(PPO["sequences_per_batch"]):
            seq, mask = data[:, ids], valid[:, ids]
            h, c = seq[:1, :, OBS_DIM:h_end].contiguous(), seq[:1, :, h_end:c_end].contiguous()
            mean, v, _ = net(seq[:, :, :OBS_DIM], (h, c))
            row = seq[mask]
            u, log_old, adv, target = row[:, c_end:-4], row[:, -3], row[:, -2], row[:, -1]
            dist = net.distribution(mean[mask])
            logratio = dist.log_prob(u).sum(-1) - log_old
            ratio = logratio.exp()
            pg = -torch.minimum(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
            vf = (v[mask] - target).square().mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = PPO["value_weight"] * vf
            if not warm:
                loss = pg + loss - PPO["entropy_weight"] * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), PPO["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - logratio).mean()
                clipped = ((ratio - 1).abs() > clip).float().mean()
                stats.append(torch.stack([pg, vf, entropy, kl, clipped]))
    keys = ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"]
    return dict(zip(keys, torch.stack(stats).mean(0).tolist()))
