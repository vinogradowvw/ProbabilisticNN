from scipy.stats import multivariate_normal
"""Тесты форм выходов predict у фильтров: m — (n, state_size), P — (n, state_size, state_size).
"""
import numpy as np
import pytest

from probabilisticnn.filtering.ExtendedKalmanFilter import ExtendedKalmanFilter
from probabilisticnn.filtering.KalmanFilter import KalmanFilter
from probabilisticnn.filtering.ParticleFilter import ParticleFilter


def _constant_velocity(state_size):
    """Linear model x_k = A x_{k-1}, y_k = H x_k with the first state component observed."""
    A = np.eye(state_size)
    if state_size > 1:
        A[0, 1] = 1.0
    H = np.zeros((1, state_size))
    H[0, 0] = 1.0
    return A, H


def _make_filter(name, state_size):
    A, H = _constant_velocity(state_size)
    Q, R = 0.1 * np.eye(state_size), np.eye(1)
    m0, P0 = np.zeros(state_size), np.eye(state_size)
    # f and h work for one state (d,) and for a batch of particles (N, d)
    f = lambda x, t, dt: x @ A.T
    h = lambda x, t, dt: x @ H.T

    if name == "kf":
        return KalmanFilter(Q0=Q, R0=R, m0=m0, P0=P0, A=A, H=H)
    if name == "ekf":
        return ExtendedKalmanFilter(
            Q0=Q, R0=R, m0=m0, P0=P0, f=f, h=h,
            Fx=lambda m, t, dt: A, Hx=lambda m, t, dt: H,
        )
    if name == "pf":
        return ParticleFilter(x_noise=multivariate_normal, x_noise_params={"cov": Q}, y_noise=multivariate_normal, y_noise_params={"cov": R}, x0=m0, f=f, h=h, N_particles=200)
    raise ValueError(name)


@pytest.mark.parametrize("state_size", [1, 2, 3])
@pytest.mark.parametrize("name", ["kf", "ekf", "pf"])
def test_predict_output_shapes(name, state_size):
    np.random.seed(0)
    n_fit, n_predict = 3, 5
    flt = _make_filter(name, state_size).fit(np.zeros((n_fit, 1)))

    m, P = flt.predict(np.zeros((n_predict, 1)))

    assert m.shape == (n_predict, state_size)
    assert P.shape == (n_predict, state_size, state_size)
    # the last returned estimate is the filter's current state
    np.testing.assert_allclose(m[-1], flt.m_)
    np.testing.assert_allclose(P[-1], flt.P_)
    # every returned covariance is a symmetric matrix
    np.testing.assert_allclose(P, np.swapaxes(P, 1, 2), atol=1e-12)


@pytest.mark.parametrize("name", ["kf", "ekf", "pf"])
def test_predict_returns_one_covariance_per_step(name):
    """Covariances of different steps must not be merged: P[i] is the covariance after step i."""
    np.random.seed(0)
    flt = _make_filter(name, 2).fit(np.zeros((1, 1)))
    steps = []
    for _ in range(4):
        m_i, P_i = flt.filter_step(np.zeros(1))
        steps.append((m_i.copy(), P_i.copy()))

    np.random.seed(0)
    m, P = _make_filter(name, 2).fit(np.zeros((1, 1))).predict(np.zeros((4, 1)))

    for i, (m_i, P_i) in enumerate(steps):
        np.testing.assert_allclose(m[i], m_i)
        np.testing.assert_allclose(P[i], P_i)
