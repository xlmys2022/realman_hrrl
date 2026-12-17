import torch
import numpy as np
from policy import Policy
from ppo import Sampler, update, gae


def test_advantage():
    actual = gae([0, 1, 0], [0.3, 0.1, 0.2], [False, True, False], 0.5, 1, 1)
    np.testing.assert_allclose(actual, [0.7, 0.9, 0.3])


def test_policy():
    torch.manual_seed(1)
    net = Policy(12)
    with torch.no_grad():
        x = torch.randn(5, 3, 12)
        mean, v, _ = net(x, net.zeros(3))
        assert mean.count_nonzero() == 0
        state = net.zeros(3)
        for i in range(5):
            _, value, state = net(x[i : i + 1], state)
            torch.testing.assert_close(value, v[i : i + 1])
    agent = Sampler(net, "hrrl", "both", 2, 1, "cpu")
    optim = torch.optim.Adam(net.parameters(), lr=3e-4)
    samples, episodes = agent.collect(2, warm=True)
    assert len(episodes) == 2
    update(net, optim, samples, "cpu", True)
    assert net.actor[-1].weight.count_nonzero() == 0
    samples, _ = agent.collect(100)
    assert sum(map(len, samples)) == 100
    stats = update(net, optim, samples, "cpu")
    assert net.actor[-1].weight.count_nonzero() > 0 and np.isfinite(list(stats.values())).all()
    copy = Sampler(net, "hrrl", "both", 2, 1, "cpu")
    copy.restore(agent.snapshot())
    for a, b in zip(agent.envs, copy.envs):
        np.testing.assert_array_equal(a.r.data.qpos, b.r.data.qpos)
        np.testing.assert_array_equal(a.r.state, b.r.state)
    agent.pool.shutdown()
    copy.pool.shutdown()
