import numpy as np
import pytest

from probabilisticnn.filtering.KalmanFilter import KalmanFilter

MODELS = {
    "1d_ar": dict(
        A=np.array([[0.9]]),
        H=np.array([[1.0]]),
        Q=np.array([[0.5]]),
        R=np.array([[1.0]]),
    ),
    "2d_constant_velocity": dict(
        A=np.array([[1.0, 1.0], [0.0, 1.0]]),
        H=np.array([[1.0, 0.0]]),
        Q=np.diag([0.1, 0.05]),
        R=np.array([[1.0]]),
    ),
}
T = 30


def _simulate(A, H, Q, R, rng):
    d = A.shape[0]
    x = np.zeros(d)
    ys = []
    for _ in range(T):
        x = A @ x + rng.multivariate_normal(np.zeros(d), Q)
        ys.append(H @ x + rng.multivariate_normal(np.zeros(H.shape[0]), R))
    return np.asarray(ys)


def _reference_rts(y, A, H, Q, R, m0, P0):
    """Textbook KF + RTS with explicit inverses, independent of the library."""
    m, P = m0, P0
    mp, Pp, mf, Pf = [], [], [], []
    for yk in y:
        m_minus = A @ m
        P_minus = A @ P @ A.T + Q
        S = H @ P_minus @ H.T + R
        K = P_minus @ H.T @ np.linalg.inv(S)
        m = m_minus + K @ (yk - H @ m_minus)
        P = P_minus - K @ S @ K.T
        mp.append(m_minus); Pp.append(P_minus); mf.append(m); Pf.append(P)
    ms, Ps = [None] * len(y), [None] * len(y)
    ms[-1], Ps[-1] = mf[-1], Pf[-1]
    for k in range(len(y) - 2, -1, -1):
        G = Pf[k] @ A.T @ np.linalg.inv(Pp[k + 1])
        ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return np.asarray(mf), np.asarray(Pf), np.asarray(ms), np.asarray(Ps)


def _make(model):
    d = model["A"].shape[0]
    kf = KalmanFilter(
        Q0=model["Q"], R0=model["R"], m0=np.zeros(d), P0=np.eye(d), A=model["A"], H=model["H"]
    )
    return kf


@pytest.fixture(params=list(MODELS))
def setup(request):
    model = MODELS[request.param]
    y = _simulate(model["A"], model["H"], model["Q"], model["R"], np.random.default_rng(0))
    return model, y


def test_shapes(setup):
    model, y = setup
    d = model["A"].shape[0]
    m, P = _make(model).smooth(y)
    assert m.shape == (T, d)
    assert P.shape == (T, d, d)


def test_matches_reference_rts(setup):
    model, y = setup
    d = model["A"].shape[0]
    m, P = _make(model).smooth(y)
    _, _, ms, Ps = _reference_rts(y, model["A"], model["H"], model["Q"], model["R"], np.zeros(d), np.eye(d))
    np.testing.assert_allclose(m, ms, atol=1e-10)
    np.testing.assert_allclose(P, Ps, atol=1e-10)


def test_last_step_equals_filter(setup):
    model, y = setup
    m, P = _make(model).smooth(y)
    kf = _make(model).fit(y)
    np.testing.assert_allclose(m[-1], kf.m_, atol=1e-12)
    np.testing.assert_allclose(P[-1], kf.P_, atol=1e-12)


def test_smoothed_covariance_not_larger_than_filtered(setup):
    model, y = setup
    d = model["A"].shape[0]
    _, P = _make(model).smooth(y)
    _, Pf, _, _ = _reference_rts(y, model["A"], model["H"], model["Q"], model["R"], np.zeros(d), np.eye(d))
    for k in range(T):
        assert np.all(np.linalg.eigvalsh(Pf[k] - P[k]) >= -1e-10)


def test_filter_state_after_smooth_equals_fit(setup):
    model, y = setup
    kf_s = _make(model)
    kf_s.smooth(y)
    kf_f = _make(model).fit(y)
    np.testing.assert_allclose(kf_s.m_, kf_f.m_)
    np.testing.assert_allclose(kf_s.P_, kf_f.P_)
    assert kf_s.t_ == kf_f.t_


def test_smooth_restarts_filter(setup):
    model, y = setup
    kf = _make(model)
    first = kf.smooth(y)
    second = kf.smooth(y)
    np.testing.assert_allclose(first[0], second[0])
    np.testing.assert_allclose(first[1], second[1])


def test_default_times_equal_unit_times(setup):
    model, y = setup
    m_def, P_def = _make(model).smooth(y)
    m_t, P_t = _make(model).smooth(y, t=np.arange(1, T + 1, dtype=float))
    np.testing.assert_allclose(m_def, m_t)
    np.testing.assert_allclose(P_def, P_t)


def test_time_dependent_A_uses_transition_into_next_step():
    # A depends on dt: irregular times must give a different answer than unit times,
    # and must match the reference RTS built with the per-step A(dt).
    Q = np.array([[0.1]]); R = np.array([[1.0]]); H = np.array([[1.0]])
    A = lambda t, dt: np.array([[np.exp(-0.5 * dt)]])
    times = np.cumsum(np.random.default_rng(1).uniform(0.2, 3.0, size=T))
    y = np.random.default_rng(2).normal(size=(T, 1))
    kf = KalmanFilter(Q0=Q, R0=R, m0=np.zeros(1), P0=np.eye(1), A=A, H=H)
    m, P = kf.smooth(y, t=times)

    dts = np.diff(np.concatenate([[0.0], times]))
    mm, PP = np.zeros(1), np.eye(1)
    mp, Pp, mf, Pf, As = [], [], [], [], []
    for yk, dt in zip(y, dts):
        Ak = A(None, dt)
        m_minus = Ak @ mm; P_minus = Ak @ PP @ Ak.T + Q
        S = H @ P_minus @ H.T + R
        K = P_minus @ H.T @ np.linalg.inv(S)
        mm = m_minus + K @ (yk - H @ m_minus); PP = P_minus - K @ S @ K.T
        mp.append(m_minus); Pp.append(P_minus); mf.append(mm); Pf.append(PP); As.append(Ak)
    ms = [None] * T; ms[-1] = mf[-1]
    for k in range(T - 2, -1, -1):
        G = Pf[k] @ As[k + 1].T @ np.linalg.inv(Pp[k + 1])
        ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
    np.testing.assert_allclose(m, np.asarray(ms), atol=1e-10)
