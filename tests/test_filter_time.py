"""Тесты передачи времени (t, dt) в фильтры и сохранения последнего шага t_.
"""
import numpy as np
from scipy.stats import multivariate_normal
import pytest

from probabilisticnn.filtering.BaseFilter import resolve_time_step, validate_time
from probabilisticnn.filtering.ExtendedKalmanFilter import ExtendedKalmanFilter
from probabilisticnn.filtering.KalmanFilter import KalmanFilter
from probabilisticnn.filtering.ParticleFilter import ParticleFilter


class TimeRecorder:
    """Модельная функция / матрица, которая запоминает, с какими (t, dt) её вызвали."""

    def __init__(self, value=None):
        self.value = value
        self.calls = []

    def __call__(self, *args):
        *x, t, dt = args
        self.calls.append((t, dt))
        if x:  # f(x, t, dt) / h(x, t, dt)
            return x[0]
        return self.value  # A(t, dt) / H(t, dt)


def _ekf(f, t0=0.0):
    return ExtendedKalmanFilter(
        Q0=np.eye(1), R0=np.eye(1), m0=np.zeros(1), P0=np.eye(1),
        f=f, h=lambda x, t, dt: x,
        Fx=lambda m, t, dt: np.eye(1), Hx=lambda m, t, dt: np.eye(1),
        t0=t0,
    )


def _kf(A, t0=0.0):
    return KalmanFilter(
        Q0=np.eye(1), R0=np.eye(1), m0=np.zeros(1), P0=np.eye(1),
        A=A, H=np.eye(1), t0=t0,
    )


def _pf(f, t0=0.0):
    return ParticleFilter(
        x_noise=multivariate_normal, x_noise_params={"cov": np.eye(1)}, y_noise=multivariate_normal, y_noise_params={"cov": np.eye(1)}, x0=np.zeros(1),
        f=f, h=lambda x, t, dt: x, N_particles=50, t0=t0,
    )


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------

def test_resolve_time_step_defaults():
    assert resolve_time_step(0.0) == (1.0, 1.0)
    assert resolve_time_step(2.0, t=5.0) == (5.0, 3.0)
    assert resolve_time_step(2.0, dt=0.5) == (2.5, 0.5)


@pytest.mark.parametrize("t", [2.0, 1.0])
def test_resolve_time_step_rejects_non_increasing(t):
    with pytest.raises(ValueError):
        resolve_time_step(2.0, t=t)


@pytest.mark.parametrize(
    "t",
    [
        [1.0, 2.0],            # wrong length
        [1.0, 3.0, 2.0],       # not increasing
        [1.0, 1.0, 2.0],       # repeated time
        [0.0, 1.0, 2.0],       # does not start after t_prev
    ],
)
def test_validate_time_rejects_bad_t(t):
    with pytest.raises(ValueError):
        validate_time(t, 3, 0.0)


def test_validate_time_none_passthrough():
    assert validate_time(None, 3, 0.0) is None


# ------------------------------------------------------------------------------
# EKF / KF: fit + predict
# ------------------------------------------------------------------------------

def test_ekf_default_time_continues_from_fit_to_predict():
    f = TimeRecorder()
    ekf = _ekf(f).fit(np.zeros((3, 1)))
    assert ekf.t_ == 3.0
    ekf.predict(np.zeros((2, 1)))
    assert ekf.t_ == 5.0
    assert [t for t, _ in f.calls] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(dt == 1.0 for _, dt in f.calls)


def test_ekf_explicit_irregular_time():
    f = TimeRecorder()
    ekf = _ekf(f, t0=10.0).fit(np.zeros((3, 1)), t=[10.5, 12.0, 15.0])
    assert f.calls == [(10.5, 0.5), (12.0, 1.5), (15.0, 3.0)]
    ekf.predict(np.zeros((1, 1)), t=[16.0])
    assert f.calls[-1] == (16.0, 1.0)
    assert ekf.t_ == 16.0


def test_ekf_refit_resets_time():
    ekf = _ekf(TimeRecorder()).fit(np.zeros((4, 1)))
    ekf.fit(np.zeros((2, 1)))
    assert ekf.t_ == 2.0


def test_ekf_predict_rejects_time_before_last_step():
    ekf = _ekf(TimeRecorder()).fit(np.zeros((3, 1)))
    with pytest.raises(ValueError):
        ekf.predict(np.zeros((2, 1)), t=[3.0, 4.0])


def test_kf_passes_time_to_time_dependant_matrix():
    A = TimeRecorder(np.eye(1))
    kf = _kf(A).fit(np.zeros((2, 1)), t=[1.0, 3.0])
    kf.predict(np.zeros((2, 1)))
    assert A.calls == [(1.0, 1.0), (3.0, 2.0), (4.0, 1.0), (5.0, 1.0)]
    assert kf.t_ == 5.0


# ------------------------------------------------------------------------------
# ParticleFilter: filter_step + fit/predict
# ------------------------------------------------------------------------------

def test_pf_filter_step_default_and_explicit_time():
    np.random.seed(0)
    f = TimeRecorder()
    pf = _pf(f, t0=1.0)
    pf.filter_step(np.zeros(1))
    pf.filter_step(np.zeros(1), t=4.0)
    assert pf.t_ == 4.0
    assert f.calls == [(2.0, 1.0), (4.0, 2.0)]


def test_pf_fit_then_predict_continues_time():
    np.random.seed(0)
    f = TimeRecorder()
    pf = _pf(f).fit(np.zeros((2, 1)), t=[0.5, 1.0])
    assert pf.t_ == 1.0
    m, P = pf.predict(np.zeros((1, 1)))
    assert pf.t_ == 2.0
    assert f.calls == [(0.5, 0.5), (1.0, 0.5), (2.0, 1.0)]
    assert m.shape == (1, 1)


def test_pf_predict_continues_time():
    np.random.seed(0)
    f = TimeRecorder()
    pf = _pf(f)
    pf.predict(np.zeros((2, 1)))
    pf.predict(np.zeros((2, 1)), t=[5.0, 7.0])
    assert pf.t_ == 7.0
    assert f.calls == [(1.0, 1.0), (2.0, 1.0), (5.0, 3.0), (7.0, 2.0)]


# ------------------------------------------------------------------------------
# filter_prediction / filter_update on the internal state
# ------------------------------------------------------------------------------

FILTER_FACTORIES = {
    "kf": lambda: _kf(np.eye(1)).fit(np.zeros((1, 1))),
    "ekf": lambda: _ekf(lambda x, t, dt: x).fit(np.zeros((1, 1))),
    "pf": lambda: _pf(lambda x, t, dt: x).fit(np.zeros((1, 1))),
}


@pytest.mark.parametrize("name", FILTER_FACTORIES)
def test_prediction_without_update_forecasts_ahead(name):
    """Several predictions in a row (forecast / missing measurements) move time and grow uncertainty."""
    np.random.seed(0)
    flt = FILTER_FACTORIES[name]()
    _, P_prev = flt.filter_prediction()
    for expected_t in (3.0, 4.0):
        _, P = flt.filter_prediction()
        assert flt.t_ == expected_t
        assert flt.dt_ == 1.0
        assert P[0, 0] > P_prev[0, 0]
        P_prev = P


@pytest.mark.parametrize("name", FILTER_FACTORIES)
def test_update_does_not_move_time(name):
    np.random.seed(0)
    flt = FILTER_FACTORIES[name]()
    flt.filter_prediction(t=2.5)
    flt.filter_update(np.zeros(1))
    assert flt.t_ == 2.5
    assert flt.dt_ == 1.5


@pytest.mark.parametrize("name", FILTER_FACTORIES)
def test_filter_step_is_prediction_then_update(name):
    y = np.array([0.3])
    np.random.seed(1)
    flt_step = FILTER_FACTORIES[name]()
    m_step, P_step = flt_step.filter_step(y, t=3.0)
    np.random.seed(1)
    flt_split = FILTER_FACTORIES[name]()
    flt_split.filter_prediction(t=3.0)
    m_split, P_split = flt_split.filter_update(y)
    np.testing.assert_allclose(m_step, m_split)
    np.testing.assert_allclose(P_step, P_split)


def test_kf_one_step_matches_closed_form():
    """m0=0, P0=1, A=H=Q=R=1, y=2:  P- = 2, K = 2/3, m = 4/3, P = 2/3."""
    kf = _kf(np.eye(1))
    kf.fit(np.array([[2.0]]))
    np.testing.assert_allclose(kf.m_, [4 / 3])
    np.testing.assert_allclose(kf.P_, [[2 / 3]])


# ------------------------------------------------------------------------------
# time-dependant Q and R
# ------------------------------------------------------------------------------

def test_evaluate_matrix_constant_and_callable():
    from probabilisticnn.filtering.BaseFilter import evaluate_matrix

    M = np.eye(2)
    assert evaluate_matrix(M, 1.0, 1.0) is M
    np.testing.assert_allclose(evaluate_matrix(lambda t, dt: t * dt * M, 2.0, 3.0), 6 * M)


def test_ekf_evaluates_Q_and_R_at_step_time():
    Q, R = TimeRecorder(np.eye(1)), TimeRecorder(np.eye(1))
    ekf = ExtendedKalmanFilter(
        Q0=Q, R0=R, m0=np.zeros(1), P0=np.eye(1),
        f=lambda x, t, dt: x, h=lambda x, t, dt: x,
        Fx=lambda m, t, dt: np.eye(1), Hx=lambda m, t, dt: np.eye(1),
    )
    ekf.fit(np.zeros((2, 1)), t=[1.0, 3.0])
    assert Q.calls == [(1.0, 1.0), (3.0, 2.0)]
    assert R.calls == [(1.0, 1.0), (3.0, 2.0)]


def test_ekf_time_dependant_Q_changes_covariance():
    """A larger Q at a step must give a larger predicted covariance than a constant Q."""
    kw = dict(R0=np.eye(1), m0=np.zeros(1), P0=np.eye(1),
              f=lambda x, t, dt: x, h=lambda x, t, dt: x,
              Fx=lambda m, t, dt: np.eye(1), Hx=lambda m, t, dt: np.eye(1))
    const = ExtendedKalmanFilter(Q0=np.eye(1), **kw).fit(np.zeros((3, 1)))
    growing = ExtendedKalmanFilter(Q0=lambda t, dt: t * np.eye(1), **kw).fit(np.zeros((3, 1)))
    assert growing.P_[0, 0] > const.P_[0, 0]


def test_kf_evaluates_R_at_step_time():
    R = TimeRecorder(np.eye(1))
    kf = KalmanFilter(Q0=np.eye(1), R0=R, m0=np.zeros(1), P0=np.eye(1), A=np.eye(1), H=np.eye(1))
    kf.fit(np.zeros((2, 1)), t=[2.0, 2.5])
    assert R.calls == [(2.0, 2.0), (2.5, 0.5)]


def test_pf_evaluates_Q_and_R_at_step_time():
    np.random.seed(0)
    Q, R = TimeRecorder(np.eye(1)), TimeRecorder(np.eye(1))
    pf = ParticleFilter(x_noise=multivariate_normal, x_noise_params={"cov": Q}, y_noise=multivariate_normal, y_noise_params={"cov": R}, x0=np.zeros(1), f=lambda x, t, dt: x, h=lambda x, t, dt: x,
                        N_particles=20, t0=1.0)
    pf.predict(np.zeros((2, 1)), t=[2.0, 4.0])
    # first Q call is the initialisation of the particle cloud at t0
    assert Q.calls == [(1.0, 0.0), (2.0, 1.0), (4.0, 2.0)]
    assert R.calls == [(2.0, 1.0), (4.0, 2.0)]
