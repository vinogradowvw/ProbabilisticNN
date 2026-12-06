from probabilisticnn.types import TimeDependantMatrix
import numpy as np
from scipy.differentiate import jacobian
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter, evaluate_matrix, resolve_time_step, validate_time
from probabilisticnn.types import (
    AnyFloat,
    FilterModelFunction,
    FilterModelJacobian,
    Matrix,
    Vector,
)


class ExtendedKalmanFilter(BaseFilter):
    """Implementation of the Extended Kalman Filter
    for the non-linear dynamic model function and non-linear measurement model function.

    Model:
        x_k = f(x_{k-1}) + q_{k-1},      q_{k-1} ~ N(0, Q_{k-1})
        y_k = h(x_{k}) + r_k,            r_{k-1} ~ N(0, R_{k-1})

        p(x_k | y_{1:k}) ≃ N(x_k | m_k, P_k)

    Time: k is the step index; step k happens at time t_k and the model functions
    are called as f(x, t, dt), h(x, t, dt) with t = t_k, dt = t_k - t_{k-1}.
    Q and R may be constant matrices or functions Q(t, dt), R(t, dt) with the same t, dt.
    """

    def __init__(
        self,
        Q0: Matrix | TimeDependantMatrix,  # shape (state_size, state_size)
        R0: Matrix | TimeDependantMatrix,  # shape (measurement_size, measurement_size)
        m0: Vector,  # shape (state_size,)
        P0: Matrix,  # shape (state_size, state_size)
        f: FilterModelFunction,  # dynamic model function
        h: FilterModelFunction,  # measurement model function
        Fx: FilterModelJacobian | None = None,  # jacobian of f with respect to x
        Hx: FilterModelJacobian | None = None,  # jacobian of h with respect to x
        t0: float = 0.0,  # time of the initial state m0
    ) -> None:
        self.Q0 = Q0
        self.R0 = R0
        self.f = f
        self.h = h
        self.Fx = Fx
        self.Hx = Hx
        self.m0 = m0
        self.P0 = P0
        self.t0 = t0

    def _init_filter(self):
        self.m_ = self.m0
        self.P_ = self.P0
        self.t_ = float(self.t0)  # time of the last processed step
        self.dt_ = None  # length of the last prediction step

        self._initialized = True

    def _Q(
        self,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        """Process noise covariance of the transition into time t."""
        return evaluate_matrix(self.Q0, t, dt)

    def _R(
        self,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        """Measurement noise covariance at time t."""
        return evaluate_matrix(self.R0, t, dt)

    def _Fx(
        self,
        m: Vector,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        if self.Fx is not None:
            return self.Fx(m, t, dt)
        jac_res = jacobian(lambda x: self.f(x, t, dt), m)  # compute the jacobian numerically
        return jac_res.df

    def _Hx(
        self,
        m: Vector,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        if self.Hx is not None:
            return self.Hx(m, t, dt)
        jac_res = jacobian(lambda x: self.h(x, t, dt), m)  # compute the jacobian numerically
        return jac_res.df

    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
        t: Vector | None = None,  # (n_measurements,) measurement times; default t0+1, t0+2, ...
    ) -> "ExtendedKalmanFilter":
        """
        Fit and smooth the measurements sequence X
        """
        X = validate_data(self, X)
        self._init_filter()
        t = validate_time(t, len(X), self.t_)

        for i in range(len(X)):
            self.filter_step(X[i], t=None if t is None else t[i])

        return self

    def predict(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        t: Vector | None = None,  # (n_measurements,) measurement times; default continues from t_
    ) -> tuple[Matrix, Matrix]:
        if not getattr(self, "_initialized", False):
            self._init_filter()
        t = validate_time(t, len(X), self.t_)
        state_means = []
        state_covars = []
        for i in range(len(X)):
            m, P = self.filter_step(X[i], t=None if t is None else t[i])
            state_means.append(m)
            state_covars.append(P)
        return (
            np.asarray(state_means),
            np.asarray(state_covars)
        )

    def filter_step(
        self,
        y: Vector,  # shape (measurement_size,)
        t: float | None = None,  # time of the measurement y; default t_ + 1
        dt: float | None = None,  # time since the last step; default t - t_
    ) -> tuple[Vector, Matrix]:
        if not getattr(self, "_initialized", False):
            self._init_filter()
        self.filter_prediction(t, dt)
        return self.filter_update(y)

    def filter_prediction(
        self,
        t: AnyFloat | None = None,  # time to predict to; default t_ + 1
        dt: AnyFloat | None = None,  # time since the previous step; default t - t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        if not getattr(self, "_initialized", False):
            self._init_filter()
        t, dt = resolve_time_step(self.t_, t, dt)
        Fx_val = self._Fx(self.m_, t, dt)
        m = self.f(self.m_, t, dt)
        P = Fx_val @ self.P_ @ Fx_val.T + self._Q(t, dt)
        self.m_ = m
        self.P_ = P
        self.t_ = t
        self.dt_ = dt
        return (m, P)

    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,), taken at the current time t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        if not getattr(self, "_initialized", False):
            self._init_filter()
        t, dt = self.t_, self.dt_
        m, P = self.m_, self.P_
        Hx_val = self._Hx(m, t, dt)

        v = y - self.h(m, t, dt)
        S = Hx_val @ P @ Hx_val.T + self._R(t, dt)
        K = P @ Hx_val.T @ np.linalg.inv(S)
        m = m + K @ v
        P = P - K @ S @ K.T
        self.m_ = m
        self.P_ = P
        return (m, P)