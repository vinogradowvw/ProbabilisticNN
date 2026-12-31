"""Тесты сглаживания ParticleFilter.smooth (FFBSi): сравнение с точным RTS-сглаживанием
на линейно-гауссовой модели.
"""
import numpy as np
from scipy.stats import multivariate_normal
import pytest

from probabilisticnn.filtering.ParticleFilter import ParticleFilter


T = 30
N_PARTICLES = 2000
N_TRAJECTORIES = 300

# name -> (A, H, Q, R): x_k = A x_{k-1} + q, y_k = H x_k + r
MODELS = {
    "1d_ar": (
        np.array([[0.9]]),
        np.array([[1.0]]),
        np.array([[0.5]]),
        np.array([[1.0]]),
    ),
    "2d_constant_velocity": (
        np.array([[1.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0]]),
        np.diag([0.1, 0.05]),
        np.array([[1.0]]),
    ),
}


def _simulate(A, H, Q, R, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(A.shape[0])
    ys = []
    for _ in range(T):
        x = A @ x + rng.multivariate_normal(np.zeros(len(Q)), Q)
        ys.append(H @ x + rng.multivariate_normal(np.zeros(len(R)), R))
    return np.array(ys)


def _kalman_rts(y, A, H, Q, R, m0, P0):
    """Exact Kalman filter means and Rauch-Tung-Striebel smoothed means."""
    m, P = m0, P0
    m_filt, P_filt, m_pred, P_pred = [], [], [], []
    for y_k in y:
        m_minus, P_minus = A @ m, A @ P @ A.T + Q
        S = H @ P_minus @ H.T + R
        K = P_minus @ H.T @ np.linalg.inv(S)
        m, P = m_minus + K @ (y_k - H @ m_minus), P_minus - K @ S @ K.T
        m_pred.append(m_minus)
        P_pred.append(P_minus)
        m_filt.append(m)
        P_filt.append(P)

    m_smooth = [None] * len(y)
    m_smooth[-1] = m_filt[-1]
    for k in range(len(y) - 2, -1, -1):
        G = P_filt[k] @ A.T @ np.linalg.inv(P_pred[k + 1])
        m_smooth[k] = m_filt[k] + G @ (m_smooth[k + 1] - m_pred[k + 1])
    return np.array(m_filt), np.array(m_smooth)


def _particle_filter(A, H, Q, R):
    return ParticleFilter(
        x_noise=multivariate_normal, x_noise_params={"cov": Q}, y_noise=multivariate_normal, y_noise_params={"cov": R}, x0=np.zeros(A.shape[0]),
        f=lambda x, t, dt: x @ A.T,
        h=lambda x, t, dt: x @ H.T,
        N_particles=N_PARTICLES,
    )


def _smooth(name, t=None, seed=1):
    A, H, Q, R = MODELS[name]
    y = _simulate(A, H, Q, R)
    pf = _particle_filter(A, H, Q, R)
    np.random.seed(seed)
    trajectories = pf.smooth(y, n_trajectories=N_TRAJECTORIES, t=t)
    return pf, y, trajectories


@pytest.mark.parametrize("name", MODELS)
def test_output_shapes(name):
    _, _, trajectories = _smooth(name)
    state_size = MODELS[name][0].shape[0]

    assert len(trajectories) == T
    for step in trajectories:
        assert np.shape(step) == (N_TRAJECTORIES, state_size)


@pytest.mark.parametrize("name", MODELS)
def test_smoothed_mean_matches_rts(name):
    """Smoothed means must be close to the exact RTS smoother, much closer than the filter is."""
    A, H, Q, R = MODELS[name]
    _, y, trajectories = _smooth(name)
    # the particle cloud starts as N(x0, Q) and is propagated once before the first update,
    # which is the Kalman filter started from m0 = x0, P0 = Q
    m_filt, m_rts = _kalman_rts(y, A, H, Q, R, m0=np.zeros(A.shape[0]), P0=Q)

    m_pf_smooth = np.array([step.mean(axis=0) for step in trajectories])

    error_smoother = np.abs(m_pf_smooth - m_rts).mean()
    error_filter = np.abs(m_filt - m_rts).mean()
    assert error_smoother < 0.25 * error_filter
    assert np.abs(m_pf_smooth - m_rts).max() < 0.3


@pytest.mark.parametrize("name", MODELS)
def test_last_step_matches_filter(name):
    """At the last measurement the smoothing and filtering distributions coincide."""
    pf, _, trajectories = _smooth(name)
    np.testing.assert_allclose(trajectories[-1].mean(axis=0), pf.m_, atol=0.2)


@pytest.mark.parametrize("name", MODELS)
def test_default_time_equals_explicit_unit_steps(name):
    """t=None means t0 + 1, t0 + 2, ...: same result as passing these times explicitly."""
    _, _, default = _smooth(name, t=None, seed=3)
    _, _, explicit = _smooth(name, t=np.arange(1, T + 1, dtype=float), seed=3)
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a, b)


def test_filter_state_after_smoothing_matches_fit():
    """smooth restarts the filter: afterwards it is in the same state as after fit on y."""
    name = "1d_ar"
    A, H, Q, R = MODELS[name]
    y = _simulate(A, H, Q, R)

    np.random.seed(5)
    fitted = _particle_filter(A, H, Q, R).fit(y)
    np.random.seed(5)
    smoothed = _particle_filter(A, H, Q, R)
    smoothed.smooth(y, n_trajectories=10)

    assert smoothed.t_ == fitted.t_ == float(T)
    np.testing.assert_allclose(smoothed.particles_, fitted.particles_)


@pytest.mark.parametrize("params", [
    {"cov": np.array([[0.5, 0.2], [0.2, 0.3]])},
    {"cov": np.array([0.5, 0.3]), "mean": np.array([0.1, -0.2])},
    {"cov": lambda t, dt: dt * np.eye(2)},
])
def test_gaussian_transition_kernel_matches_logpdf(params):
    """The matrix-product kernel for multivariate_normal equals logpdf up to a constant in each row."""
    rng = np.random.default_rng(0)
    pf = ParticleFilter(
        x_noise=multivariate_normal, x_noise_params=params, y_noise=multivariate_normal, y_noise_params={"cov": 1.0},
        x0=np.zeros(2), f=lambda x, t, dt: x, h=lambda x, t, dt: x, N_particles=10,
    )
    pf._init_filter()
    x_next = 100 + rng.normal(size=(7, 2))  # far from the origin: checks the expansion stays accurate
    fx = 100 + rng.normal(size=(11, 2))

    fast = pf._transition_log_kernel(x_next, fx, 3.0, 2.0)
    exact = pf._x_noise_logpdf(x_next[:, None, :] - fx[None, :, :], 3.0, 2.0)
    diff = fast - exact
    np.testing.assert_allclose(diff, diff[:, :1] * np.ones_like(diff), atol=1e-8)
