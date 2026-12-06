from probabilisticnn.types import AnyFloat
import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter, resolve_time_step, validate_time
from probabilisticnn.types import Matrix, TimeDependantMatrix, Vector


class KalmanFilter(BaseFilter):
    """Implementation of the Extended Kalman Filter
    for the non-linear dynamic model function and non-linear measurement model function.

    Model:
        x_k = A_{k-1} x_{k-1} + q_{k-1},                    q_{k-1} ~ N(0, Q_{k-1})
        y_k = H_{k-1} x_{k} + r_k,                          r_{k-1} ~ N(0, R_{k-1})

        p(x_k | y_{1:k-1}) = N(x_k | m_k^{-}, P_k^{-})      m_k^{-}, P_k^{-} stands for values after prediction state   
        p(x_k | y_{1:k})   = N(x_k | m_k, P_k)
        p(y_k | y_{1:k-1}) = N(y_k | H_k m_k^{-}, S_k)

    Time: k is the step index; step k happens at time t_k and time-dependant
    matrices are called as A(t, dt), H(t, dt) with t = t_k, dt = t_k - t_{k-1}.
    """

    def __init__(
        self,
        Q0: Matrix,  # shape (state_size, state_size)
        R0: Matrix,  # shape (measurement_size, measurement_size)

        m0: Vector,  # shape (state_size,)
        P0: Matrix,  # shape (state_size, state_size)

        A: Matrix | TimeDependantMatrix,     # dynamic model transfrom matrix 
        H: Matrix | TimeDependantMatrix,     # measurement model transform matrix
        t0: float = 0.0,                     # time of the initial state m0
    ) -> None:
        self.Q0 = Q0
        self.R0 = R0
        self.A = A
        self.H = H
        self.m0 = m0
        self.P0 = P0
        self.t0 = t0

    def H_(
        self,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.H, np.ndarray):
            return self.H
        return self.H(t, dt)

    def A_(
        self,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.A, np.ndarray):
            return self.A
        return self.A(t, dt)

    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
        t: Vector | None = None,  # (n_measurements,) measurement times; default t0+1, t0+2, ...
    ) -> "KalmanFilter":
        """
        Fit and smooth the measurements sequence X
        """
        X = validate_data(self, X)
        self.Q_ = self.Q0
        self.R_ = self.R0
        self.m_ = self.m0
        self.P_ = self.P0
        self.t_ = float(self.t0)  # time of the last processed step
        self.dt_ = None  # length of the last prediction step
        t = validate_time(t, len(X), self.t_)

        for i in range(len(X)):
            self.filter_step(X[i], t=None if t is None else t[i])

        return self

    def predict(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        t: Vector | None = None,  # (n_measurements,) measurement times; default continues from t_
    ) -> tuple[Matrix, Matrix]:
        check_is_fitted(self)
        t = validate_time(t, len(X), self.t_)
        state_means = []
        state_covars = []
        for i in range(len(X)):
            m, P = self.filter_step(X[i], t=None if t is None else t[i])
            state_means.append(m)
            state_covars.append(P)
        return (
            np.vstack(state_means),
            np.vstack(state_covars)
        )

    def filter_step(
        self,
        y: Vector,  # shape (measurement_size,)
        t: float | None = None,  # time of the measurement y; default t_ + 1
        dt: float | None = None,  # time since the last step; default t - t_
    ) -> tuple[Vector, Matrix]:
        check_is_fitted(self)
        self.filter_prediction(t, dt)
        return self.filter_update(y)

    def filter_prediction(
        self,
        t: AnyFloat | None = None,  # time to predict to; default t_ + 1
        dt: AnyFloat | None = None,  # time since the previous step; default t - t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        check_is_fitted(self)
        t, dt = resolve_time_step(self.t_, t, dt)
        A_k = self.A_(t, dt)
        m = A_k @ self.m_
        P = A_k @ self.P_ @ A_k.T + self.Q_  # Q_{t-1}for now, fixed - generally we need to have it dependant on time
        self.m_ = m
        self.P_ = P
        self.t_ = t
        self.dt_ = dt
        return (m, P)

    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,), taken at the current time t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        check_is_fitted(self)
        t, dt = self.t_, self.dt_
        m, P = self.m_, self.P_
        H_k = self.H_(t, dt)

        v = y - H_k @ m
        S =  H_k @ P @ H_k.T + self.R_
        K = P @ H_k.T @ np.linalg.inv(S)
        m = m + K @ v
        P = P - K @ S @ K.T
        self.m_ = m
        self.P_ = P
        return (m, P)

