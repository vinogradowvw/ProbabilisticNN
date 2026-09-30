from probabilisticnn.types import TimeDependantMatrix
import numpy as np
from scipy.differentiate import jacobian
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter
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
    ) -> None:
        self.Q0 = Q0
        self.R0 = R0
        self.f = f
        self.h = h
        self.Fx = Fx
        self.Hx = Hx
        self.m0 = m0
        self.P0 = P0

    def _init_filter(self):
        self.Q_ = self.Q0
        self.R_ = self.R0
        self.m_ = self.m0
        self.P_ = self.P0

        self._initialized = True

    def _Fx(
        self,
        m: Vector,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if self.Fx is not None:
            return self.Fx(m, k, d_k)
        return jacobian(lambda x: self.f(x, k, d_k), m, maxiter=100)  # compute the jacobian numerically

    def _Hx(
        self,
        m: Vector,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if self.Hx is not None:
            return self.Hx(m, k, d_k)
        return jacobian(lambda x: self.h(x, k, d_k), m, maxiter=100)  # compute the jacobian numerically



    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
    ) -> "ExtendedKalmanFilter":
        """
        Fit and smooth the measurements sequence X
        """
        X = validate_data(self, X)
        self._init_filter()

        for i in range(len(X)):
            y = X[i]  # measurement
            self.filter_step(X[i])

        return self

    def predict(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
    ) -> tuple[Matrix, Matrix]:
        state_means = []
        state_covars = []
        for i in range(len(X)):
            y = X[i]  # measurement
            m, P = self.filter_step(y)
            state_means.append(m)
            state_covars.append(P)
        return (
            np.vstack(state_means),
            np.vstack(state_covars)
        )

    def filter_step(
        self,
        y: Vector,  # shape (measurement_size,)
    ) -> tuple[Vector, Matrix]:
        if not getattr(self, "_initialized", False):
            self._init_filter()
        m_pred, P_pred = self.filter_prediction()
        m, P = self.filter_update(y, m_pred, P_pred)
        return (m, P)

    def filter_prediction(
        self,
        k: AnyFloat | None = None,  # time index
        d_k: AnyFloat | None = None,  # delta time
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        if not getattr(self, "_initialized", False):
            self._init_filter()
        Fx_val = self._Fx(self.m_, k, d_k)
        m = self.f(self.m_, k, d_k)
        P = Fx_val @ self.P_ @ Fx_val.T + self.Q_
        self.m_ = m
        self.P_ = P
        return (m, P)

    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,)
        m: Vector,
        P: Matrix,
        k: AnyFloat | None = None,  # time index
        d_k: AnyFloat | None = None,  # delta time
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        if not getattr(self, "_initialized", False):
            self._init_filter()
        Hx_val = self._Hx(m, k, d_k)

        v = y - self.h(m, k, d_k)
        S = Hx_val @ P @ Hx_val.T + self.R_
        K = P @ Hx_val.T @ np.linalg.inv(S)
        m = m + K @ v
        P = P - K @ S @ K.T
        self.m_ = m
        self.P_ = P
        return (m, P)