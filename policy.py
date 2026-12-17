"""论文 Fig. 5。Actor 和 Critic 使用相同的 12 维观测和共享 LSTM。"""

import math
import torch
from torch import nn
from torch.distributions import Normal
from settings import CONFIG

MODEL = CONFIG["policy"]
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

    @torch.no_grad()
    def act(self, obs, state, deterministic=False):
        mean, value, state = self(obs.unsqueeze(0), state)
        dist = self.distribution(mean[0])
        u = mean[0] if deterministic else dist.sample()
        # 环境执行 tanh(u)。PPO 保存原始 u，固定可逆变换的 Jacobian 在新旧比值中相消。
        logp = dist.log_prob(u).sum(-1)
        return u, value[0], logp, state

    def zeros(self, n):
        return tuple(self.log_std.new_zeros(1, n, self.lstm.hidden_size) for _ in range(2))
