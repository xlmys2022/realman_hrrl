"""配置应驱动原生控制器、学习网络和场景构建。"""

import xml.etree.ElementTree as ET
import numpy as np
from settings import CONFIG, PPO
from env import Insertion
from policy import Policy
from ppo import optimizer_for
from tools.build_scene import ASSETS, build


def test_scene_matches_yaml(tmp_path):
    # 在临时目录重建，并按数值比较 XML，允许 .001 与 0.001 两种写法。
    build(folder=tmp_path)
    for name in ("robot.xml", "hole.xml"):
        old = ET.parse(ASSETS / name).iter()
        new = ET.parse(tmp_path / name).iter()
        for a, b in zip(old, new, strict=True):
            assert a.tag == b.tag
            assert a.attrib.keys() == b.attrib.keys()
            for key, value in a.items():
                if value != b.get(key):
                    assert list(map(float, value.split())) == list(map(float, b.get(key).split()))


def test_config_reaches_cpp(monkeypatch):
    # 用可辨识的限速验证 Python 到 C++ 的参数通路，测试结束自动还原。
    monkeypatch.setitem(CONFIG["impedance"], "torque_step", [0.001] * 6)
    e = Insertion(scenario="none")
    e.reset()
    initial = e.r.data.ctrl.copy()
    e.r.dtau.fill(1.0)
    assert not e.r.step(1)
    np.testing.assert_allclose(e.r.data.ctrl - initial, 0.001, atol=1e-10)


def test_network_config(monkeypatch):
    monkeypatch.setitem(CONFIG["policy"], "lstm_size", 24)
    monkeypatch.setitem(PPO, "learning_rate", 0.0004)
    net = Policy(6)
    assert net.zeros(2)[0].shape == (1, 2, 24)
    assert optimizer_for(net).param_groups[0]["lr"] == 0.0004
