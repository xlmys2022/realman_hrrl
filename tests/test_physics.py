"""只在独立诊断中使用外力、真实位姿和接触列表。"""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from controllers.impedance import Robot, NOMINAL, DOWN, ik, fk
from env import initial, Insertion


def mdh(q):
    # 来自 6FB 控制器的独立改进 DH 数据，机械零位偏置只加一次。
    a = [0, -0.086, 0.380, 0.069, 0, 0]
    d = [0.172, 0, 0, 0.405, 0, 0.1322]
    alpha = np.deg2rad([0, -90, 0, 90, -90, -90])
    theta = q + np.deg2rad([0, -90, 90, 0, 180, 180])
    T = np.eye(4)
    for x, z, rx, rz in zip(a, d, alpha, theta):
        c, s = np.cos(rx), np.sin(rx)
        u, v = np.cos(rz), np.sin(rz)
        T = T @ np.array(
            [[u, -v, 0, x], [c * v, c * u, -s, -z * s], [s * v, s * u, c, z * c], [0, 0, 0, 1]]
        )
    return T[:3, 3] + T[:3, 2] * 0.105, T[:3, :3]


def test_mdh_jacobian_dynamics():
    m = Robot().arm
    d = mj.MjData(m)
    rng = np.random.default_rng(1)
    assert m.nq == m.nv == m.nu == 6
    assert not m.actuator_biasprm.any() and not m.body_gravcomp.any()
    errors = []
    for _ in range(32):
        q = initial() + rng.uniform(-0.3, 0.3, 6)
        p, R = fk(m, d, q)
        x, A = mdh(q)
        J = np.empty((6, 6))
        mj.mj_jac(m, d, J[:3], J[3:], p, m.body("tool").id)
        delta = rng.normal(size=6) * 1e-7
        y, B = mdh(q + delta)
        velocity = np.r_[y - x, Rotation.from_matrix(B @ A.T).as_rotvec()] / 1e-7
        gravity = np.zeros(6)
        for i in range(1, m.nbody):
            jac = np.empty((3, 6))
            mj.mj_jacBodyCom(m, d, jac, None, i)
            gravity -= jac.T @ (m.opt.gravity * m.body_mass[i])
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        errors.append(
            [
                np.linalg.norm(x - p),
                np.linalg.norm(A - R),
                np.linalg.norm(J @ delta / 1e-7 - velocity),
                np.linalg.norm(gravity - d.qfrc_bias),
            ]
        )
        M = np.zeros((6, 6))
        mj.mj_fullM(m, d, M)
        assert np.linalg.eigvalsh(M).min() > 0
        np.testing.assert_allclose(M, M.T)
        if not d.ncon:
            d.qvel[:] = rng.normal(size=6) * 0.2
            d.ctrl[:] = rng.normal(size=6)
            mj.mj_forward(m, d)
            np.testing.assert_allclose(
                M @ d.qacc + d.qfrc_bias, d.qfrc_actuator + d.qfrc_passive, atol=1e-9
            )
    maximum = np.max(errors, 0)
    print("FK(m), R, Jacobian, gravity(Nm) max errors", maximum)
    assert (maximum < [1e-8, 1e-8, 3e-6, 1e-8]).all()


def test_torque():
    r = Robot()
    r.reset(initial(), NOMINAL, np.eye(3))
    assert not r.step(2000)
    np.testing.assert_allclose(r.data.qpos, initial(), atol=1e-9)
    m, d = r.m, r.data
    d.ctrl[:] = 0
    mj.mj_forward(m, d)
    assert np.linalg.norm(d.qacc) > 1
    for i in range(6):
        for sign in [1, -1]:
            d.ctrl[:] = d.qfrc_bias
            d.ctrl[i] += sign
            mj.mj_forward(m, d)
            assert d.qacc[i] * sign > 0
            d.ctrl[:] = sign * 100
            mj.mj_forward(m, d)
            np.testing.assert_allclose(d.qfrc_actuator, sign * np.array([60, 60, 30, 30, 10, 10]))


def test_wrist():
    r = Robot()
    errors = []
    for off in [0.0, 0.08, -0.08]:
        q = initial() + np.array([off, 0, -off, 0, off, 0])
        for i in range(7):
            r.reset(q, NOMINAL + [0, 0, -0.15], np.eye(3))
            force = np.zeros(6) if i == 6 else np.eye(6)[i] * (4 if i < 3 else 0.2)
            m, d = r.m, r.data
            b = m.body("tool").id
            p, R = r.pose()
            # 校验台给轴尖施加已知外载，并给关节施加反向广义力，保持静态平衡。
            F, M = R @ force[:3], R @ force[3:]
            d.xfrc_applied[b] = np.r_[F, M + np.cross(p - d.xipos[b], F)]
            mj.mj_applyFT(m, d, -F, -M, p, b, d.qfrc_applied)
            assert not r.step(160)
            errors.append(np.max(abs(r.force - force)))
    print("FT static max absolute error", max(errors))
    assert max(errors) < 1e-6


def test_clearance():
    r = Robot()
    for shift in (0, 0.00030, 0.00050):
        r.reset(ik(NOMINAL + [shift, 0, -0.032], DOWN), NOMINAL, np.eye(3))
        assert bool(r.data.ncon) == (shift > 0.0004)


def test_impedance_and_plane():
    r = Robot()
    r.reset(initial(), NOMINAL, np.eye(3))
    r.goal[0] += 0.005
    r.R[:] = Rotation.from_rotvec([0.03, 0, 0]).as_matrix() @ r.R
    k0 = r.actual_k.copy()
    assert not r.step(100)
    assert np.linalg.norm(r.ff) > 0 and np.linalg.norm(r.actual_k - k0) > 0
    assert not r.step(1000)
    p, R = r.pose()
    err = np.linalg.norm(r.goal - p)
    angle = Rotation.from_matrix(R @ r.R.T).magnitude()
    print("tracking m/rad", err, angle)
    assert err < 0.0002 and angle < np.deg2rad(0.2)
    r.reset(initial(), NOMINAL, np.eye(3))
    r.cmd.k[2] = 0
    r.cmd.wrench[2] = -5
    loads = []
    for _ in range(100):
        assert not r.step()
        loads.append((r.pose()[1] @ r.force[:3])[2])
    print("plane load mean N", np.mean(loads[-40:]))
    assert abs(np.mean(loads[-40:]) - 5) < 0.5


def test_nominal_contact():
    e = Insertion(scenario="none")
    e.reset()
    peak = 0
    step = e.r.step

    def sample():
        nonlocal peak
        for _ in range(25):
            assert not step(1)
            if e.r.data.ncon:
                peak = max(peak, -e.r.data.contact.dist.min())

    e.r.step = sample
    while not e.reason:
        e.tick()
    print("nominal peak penetration (mm)", peak * 1000, "stages", e.stage_ticks)
    assert peak < 0.0001 and e.reason == "success"
    assert len(e.stage_ticks) == 5
