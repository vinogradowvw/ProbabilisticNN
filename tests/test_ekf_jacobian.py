"""Тесты численных якобианов EKF (Fx=None / Hx=None): сравнение с аналитическими.
"""
import numpy as np
import pytest

from probabilisticnn.filtering.ExtendedKalmanFilter import ExtendedKalmanFilter


DT = 0.1

# name -> (f, h, analytic Fx(m), analytic Hx(m), m0, measurement_size)
MODELS = {
    "1d_growth": (
        lambda x, t, dt: 0.5 * x + 25 * x / (1 + x**2) + 8 * np.cos(1.2 * t),
        lambda x, t, dt: x**2 / 20,
        lambda m: np.array([[0.5 + 25 * (1 - m[0] ** 2) / (1 + m[0] ** 2) ** 2]]),
        lambda m: np.array([[m[0] / 10]]),
        np.array([0.7]),
        1,
    ),
    "2d_pendulum": (
        lambda x, t, dt: np.stack([x[0] + DT * x[1], x[1] - DT * 9.8 * np.sin(x[0])]),
        lambda x, t, dt: np.sin(x[:1]),
        lambda m: np.array([[1.0, DT], [-DT * 9.8 * np.cos(m[0]), 1.0]]),
        lambda m: np.array([[np.cos(m[0]), 0.0]]),
        np.array([0.3, -0.2]),
        1,
    ),
    # h does not depend on some state components: zero entries in the jacobian
    "3d_to_2d_with_zero_derivatives": (
        lambda x, t, dt: np.stack([x[0] * x[1], np.sin(x[2]), x[0] + x[2] ** 2]),
        lambda x, t, dt: np.stack([x[0] + x[1], x[2] ** 3]),
        lambda m: np.array([[m[1], m[0], 0.0], [0.0, 0.0, np.cos(m[2])], [1.0, 0.0, 2 * m[2]]]),
        lambda m: np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 3 * m[2] ** 2]]),
        np.array([0.5, -1.0, 0.8]),
        2,
    ),
}


def _ekf(f, h, m0, measurement_size, Fx=None, Hx=None):
    d = m0.size
    return ExtendedKalmanFilter(
        Q0=0.5 * np.eye(d), R0=np.eye(measurement_size), m0=m0, P0=np.eye(d),
        f=f, h=h, Fx=Fx, Hx=Hx,
    )


@pytest.mark.parametrize("name", MODELS)
def test_numeric_jacobians_match_analytic(name):
    f, h, Fx, Hx, m0, ny = MODELS[name]
    ekf = _ekf(f, h, m0, ny)

    J_f = ekf._Fx(m0, 1.0, 1.0)
    J_h = ekf._Hx(m0, 1.0, 1.0)

    assert isinstance(J_f, np.ndarray) and isinstance(J_h, np.ndarray)
    assert J_f.shape == (m0.size, m0.size)
    assert J_h.shape == (ny, m0.size)
    np.testing.assert_allclose(J_f, Fx(m0), atol=1e-8)
    np.testing.assert_allclose(J_h, Hx(m0), atol=1e-8)


@pytest.mark.parametrize("name", MODELS)
def test_fit_with_numeric_jacobians_matches_analytic(name):
    f, h, Fx, Hx, m0, ny = MODELS[name]
    Y = np.random.default_rng(0).normal(size=(6, ny))

    numeric = _ekf(f, h, m0, ny).fit(Y)
    analytic = _ekf(f, h, m0, ny, Fx=lambda m, t, dt: Fx(m), Hx=lambda m, t, dt: Hx(m)).fit(Y)

    np.testing.assert_allclose(numeric.m_, analytic.m_, atol=1e-8)
    np.testing.assert_allclose(numeric.P_, analytic.P_, atol=1e-8)
