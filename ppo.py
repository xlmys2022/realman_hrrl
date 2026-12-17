"""按环境保存有效决策序列。状态机关闭 RL 时不推进 LSTM，不伪造动作。"""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from env import Insertion
from policy import OBS_DIM
from settings import PPO


def optimizer_for(net):
    return torch.optim.Adam(net.parameters(), lr=PPO["learning_rate"], eps=PPO["adam_eps"])


def gae(rewards, values, ends, bootstrap, gamma=PPO["gamma"], lam=PPO["gae_lambda"]):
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


def batch_step(job):
    env, action = job
    env.tick(action)
    if env.reason:
        result = dict(
            success=int(env.reason == "success"),
            reason=env.reason,
            steps=env.count,
            ticks=env.ticks,
            peak_force=float(env.r.state[-2]),
            sigma_p=env.course.sigma[0],
            sigma_r=env.course.sigma[1],
        )
        env.course.update(result["success"])
        env.recover()
        env.reset()
        return result


class Sampler:
    def __init__(self, policy, mode, scenario, n, seed, device):
        self.net, self.device = policy, device
        self.pool = ThreadPoolExecutor(n)
        self.envs = [
            Insertion(mode, scenario, s, True) for s in np.random.SeedSequence(seed).spawn(n)
        ]
        self.h, self.c = policy.zeros(n)
        self.history = [[] for _ in range(n)]
        for e in self.envs:
            e.reset()

    def snapshot(self):
        # 保存尚未结束的回合输入，续训时从相同初态重放至同一物理步。
        envs = []
        for i, e in enumerate(self.envs):
            envs.append(
                dict(
                    rng=e.rng.bit_generator.state,
                    sigma=e.course.sigma.tolist(),
                    window=e.course.window,
                    hole=e.hole.tolist(),
                    R=e.rotation.tolist(),
                    actions=self.history[i],
                )
            )
        return dict(envs=envs, h=self.h, c=self.c)

    def restore(self, state):
        self.h, self.c = state["h"], state["c"]
        for i, (e, s) in enumerate(zip(self.envs, state["envs"], strict=True)):
            e.rng.bit_generator.state = s["rng"]
            e.course.sigma = np.array(s["sigma"])
            e.course.window = s["window"]
            e.reset((np.array(s["hole"]), np.array(s["R"])))
            self.history[i] = s["actions"]
            for action in self.history[i]:
                e.tick(None if action is None else np.array(action, dtype=np.float32))
            assert not e.reason

    @torch.no_grad()
    def collect(self, budget, warm=False):
        """常规 budget 为有效策略步，预热时为全局零残差回合数。"""
        n = len(self.envs)
        remaining = np.full(n, budget // n, dtype=int)
        remaining[: budget % n] += 1
        episodes = []
        paths = [[] for _ in range(n)]
        # 每行: 观测、采样前隐状态、原始高斯动作、价值、logπ、奖励、终止
        while True:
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
                state = (self.h[:, active], self.c[:, active])
                u, v, logp, new = self.net.act(torch.as_tensor(x, device=self.device), state, warm)
                self.h[:, active], self.c[:, active] = new
                action = torch.tanh(u).cpu().numpy()
                old = (
                    torch.cat((state[0][0], state[1][0], u, v[:, None], logp[:, None]), -1)
                    .cpu()
                    .numpy()
                )
                for j, i in enumerate(active):
                    actions[i] = action[j] if not warm else np.zeros_like(action[j])
                    paths[i].append([x[j], old[j], 0.0, False])
                    if not warm:
                        remaining[i] -= 1
            jobs = [(self.envs[i], actions.get(i)) for i in ids]
            for i, result in zip(ids, self.pool.map(batch_step, jobs)):
                if result is None:
                    a = actions.get(i)
                    self.history[i].append(None if a is None else a.tolist())
                    continue
                self.history[i] = []
                self.h[:, i] = 0
                self.c[:, i] = 0
                # 对齐期间若失败，终止接在最后一个搜孔动作上。未进入学习阶段的回合仅记日志。
                if result["steps"] and paths[i]:
                    paths[i][-1][2:] = [float(result["success"]), True]
                episodes.append(dict(env=i, **result))
                if warm:
                    remaining[i] -= 1
        sequences = []
        for i, path in enumerate(paths):
            if not path:
                continue
            bootstrap = 0.0
            if not path[-1][-1]:
                x = torch.as_tensor(self.envs[i].observation(), device=self.device)
                bootstrap = self.net(x[None, None], (self.h[:, i : i + 1], self.c[:, i : i + 1]))[
                    1
                ].item()
            obs, old, rewards, done = map(np.stack, zip(*path))
            adv = gae(rewards, old[:, -2], done, bootstrap)
            data = np.column_stack((obs, old, adv, adv + old[:, -2])).astype("f")
            start = 0
            for t, end in enumerate(done):
                if end or t + 1 - start == PPO["sequence_length"] or t == len(done) - 1:
                    sequences.append(torch.from_numpy(data[start : t + 1]))
                    start = t + 1
        return sequences, episodes


def update(net, optimizer, sequences, device, warm=False):
    """只打乱序列，不打乱序列内部。填充位置不参与损失或优势归一化。"""
    data = torch.nn.utils.rnn.pad_sequence(sequences).to(device)
    lengths = torch.tensor([len(s) for s in sequences], device=device)
    valid = torch.arange(data.size(0), device=device)[:, None] < lengths
    adv = data[:, :, -2][valid]
    data[:, :, -2] = (data[:, :, -2] - adv.mean()) / (
        adv.std(unbiased=False) + PPO["advantage_eps"]
    )
    stats = []
    clip = PPO["clip"]
    # 每行依次为观测、h、c、原始高斯动作、旧价值、旧 logπ、优势和回报。
    h_end = OBS_DIM + net.lstm.hidden_size
    c_end = h_end + net.lstm.hidden_size
    for epoch in range(PPO["epochs"]):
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
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), PPO["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                stats.append(
                    torch.stack(
                        [
                            pg,
                            vf,
                            entropy,
                            (ratio - 1 - logratio).mean(),
                            ((ratio - 1).abs() > clip).float().mean(),
                        ]
                    )
                )
    return dict(
        zip(
            ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"],
            torch.stack(stats).mean(0).tolist(),
        )
    )
