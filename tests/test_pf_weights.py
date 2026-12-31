"""Тесты весов ParticleFilter: численная устойчивость на выбросах.
"""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from probabilisticnn.filtering.ParticleFilter import ParticleFilter


def _pf(state_size, R_scale, N_particles=100):
    return ParticleFilter(
        x_noise=multivariate_normal, x_noise_params={"cov": np.eye(state_size)}, y_noise=multivariate_normal, y_noise_params={"cov": R_scale * np.eye(state_size)}, x0=np.zeros(state_size),
        f=lambda x, t, dt: x, h=lambda x, t, dt: x, N_particles=N_particles,
    )


def _weights(pf, y):
    """Weights of the predicted particles for measurement y, without resampling."""
    pf._init_filter()
    pf.filter_prediction()
    return pf._ParticleFilter__get_particle_w(y, pf.t_, pf.dt_)


@pytest.mark.parametrize("y", [np.array([50.0]), np.array([-1e3]), np.array([40.0, -40.0])])
def test_outlier_measurement_gives_valid_weights(y):
    """Measurement far from every particle: pdf underflows to 0 for all of them."""
    np.random.seed(0)
    pf = _pf(y.size, R_scale=0.01)
    w = _weights(pf, y)

    assert np.all(np.isfinite(w))
    assert np.all(w >= 0)
    np.testing.assert_allclose(w.sum(), 1.0)
    # the particle closest to the measurement gets the largest weight
    closest = np.argmin(np.linalg.norm(pf.particles_ - y, axis=1))
    assert np.argmax(w) == closest


def test_outlier_measurement_does_not_crash_filter_step():
    np.random.seed(0)
    pf = _pf(1, R_scale=0.01)
    m, P = pf.filter_step(np.array([50.0]))
    assert np.all(np.isfinite(m)) and np.all(np.isfinite(P))
    assert m[0] > 0  # moved towards the measurement


def test_weights_match_normalized_pdf_in_regular_case():
    np.random.seed(1)
    pf = _pf(1, R_scale=1.0)
    y = np.array([0.5])
    w = _weights(pf, y)

    expected = multivariate_normal.pdf(y - pf.particles_, mean=np.zeros(1), cov=np.eye(1))
    expected /= expected.sum()
    np.testing.assert_allclose(w, expected, atol=1e-12)
