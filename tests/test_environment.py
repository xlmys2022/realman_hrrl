from concurrent.futures import ThreadPoolExecutor
import numpy as np
from env import Insertion, reward, NOMINAL, Curriculum
from controllers.residual import DIMS


def test_nominal():
    def run(i):
        e = Insertion(scenario="none", seed=1000 + i)
        e.reset(jitter=e.rng.normal(0, 0.002, 6))
        while not e.reason:
            e.tick()
        return int(e.reason == "success")

    with ThreadPoolExecutor(8) as pool:
        successes = sum(pool.map(run, range(100)))
    print("Nominal jitter successes / 100:", successes)
    assert successes >= 95


def test_zero_residual():
    traces = []
    for mode in DIMS:
        e = Insertion(mode, "none")
        e.reset()
        rows = []
        while not e.reason:
            active = e.active
            e.tick(np.zeros(DIMS[mode]) if active else np.ones(DIMS[mode]))
            rows.append(e.r.data.qpos.copy())
            assert not np.any(e.r.dtau) and not np.any(e.r.dq)
        assert e.count == e.stage_ticks["search"] + e.stage_ticks["insert"]
        assert abs(e.r.data.time - e.ticks * 0.025) < 1e-9
        traces.append(rows)
    np.testing.assert_array_equal(traces, np.broadcast_to(traces[0], np.shape(traces)))


def test_residual_and_isolation():
    # 在两种相距足够远的隐藏孔位姿下重放同一测量，改变真实目标不能改变控制输出。
    outputs = []
    for mode in DIMS:
        for dx in [0.0, 0.02]:
            e = Insertion(mode, "none")
            e.reset((NOMINAL + [dx, 0, 0], np.eye(3)))
            e.fsm.switch("search")
            e.fsm.contact = e.p.copy()
            obs = e.observation()
            q = e.r.data.qpos.copy()
            e.tick(np.full(DIMS[mode], 0.1))
            assert e.fsm.name == "search"
            assert np.any(e.r.dq) == (mode in ("rfl", "hrrl"))
            assert np.any(e.r.dtau) == (mode in ("rpl", "hrrl"))
            assert np.max(abs(q - e.r.data.qpos)) < 0.01
            outputs.append(np.r_[obs, e.r.data.ctrl, e.r.data.qpos])
        np.testing.assert_array_equal(*outputs[-2:])
    assert len(np.unique(outputs, axis=0)) == 4


def test_reward_curriculum():
    assert reward(np.zeros(3), np.array([0.00499, 0, 0])) == 1
    assert reward(np.zeros(3), np.array([0.005, 0, 0])) == 0
    for scenario in ["position", "orientation", "both"]:
        c = Curriculum(scenario, True)
        fixed = Curriculum(scenario, False)
        old = fixed.sigma.copy()
        init = c.sigma.copy()
        for hits in [14, 15, 12, 11]:
            for i in range(20):
                c.update(i < hits)
                fixed.update(True)
            np.testing.assert_allclose(
                c.sigma, init + np.array(c.increment) * int(hits in [15, 12])
            )
        np.testing.assert_array_equal(old, fixed.sigma)


def test_all_scenarios_and_effort_feedback():
    for mode, scenario in [("rpl", "orientation"), ("rfl", "position"), ("hrrl", "both")]:
        e = Insertion(mode, scenario)
        e.reset()
        if scenario == "orientation":
            np.testing.assert_array_equal(e.hole, NOMINAL)
        if scenario == "position":
            np.testing.assert_array_equal(e.rotation, np.eye(3))
        while not e.reason:
            e.tick(np.full(DIMS[mode], 0.05))
            np.testing.assert_array_equal(e.r.measured, e.r.data.ctrl)
            np.testing.assert_array_equal(e.r.measured, e.r.data.qfrc_actuator)
            if e.active:
                assert e.observation().shape == (12,)
        e.recover()
        assert not np.any(e.r.dq) and not np.any(e.r.dtau)


def test_sustained_drop(monkeypatch):
    from controllers.state_machine import FSM
    from settings import TASK

    cfg = TASK["search"]
    monkeypatch.setitem(cfg, "entry_step", 0.0008)
    monkeypatch.setitem(cfg, "entry_ticks", 3)
    sm = FSM()
    sm.switch("search")
    sm.contact = np.zeros(3)

    # 慢速滑坡、短促下沉后停住都不应触发。连续三次明显下沉才转正。
    for mm in [0.5, 1, 1.5, 2, 3, 4, 4, 5, 6]:
        sm.update(np.array([0., 0., -mm / 1000]), np.eye(3), np.zeros(6))
        assert sm.name == "search"
    sm.update(np.array([0., 0., -0.007]), np.eye(3), np.zeros(6))
    assert sm.name == "align"


def test_sustained_drop_support(monkeypatch):
    from controllers.state_machine import FSM
    from settings import TASK

    cfg = TASK["search"]
    monkeypatch.setitem(cfg, "entry_step", 0.0008)
    monkeypatch.setitem(cfg, "entry_ticks", 3)
    monkeypatch.setitem(cfg, "entry_max_force", 2.0)
    sm = FSM()
    sm.switch("search")
    sm.contact = np.zeros(3)
    # 斜面上仍有支撑，或低载期间支撑恢复，不能累积满三个周期。
    for i, fz in enumerate([5, 5, 5, 1, 1, 2, 1, 1, 1], 1):
        force = np.array([0, 0, fz, 0, 0, 0])
        sm.update(np.array([0, 0, -i / 1000]), np.eye(3), force)
        assert sm.name == ("search" if i < 9 else "align")
