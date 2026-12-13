from probabilisticnn.types import AnyFloat
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter, evaluate_matrix, resolve_time_step, validate_time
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
    matrices are called as A(t, dt), Q(t, dt), H(t, dt), R(t, dt) with t = t_k, dt = t_k - t_{k-1}.
    """

    def __init__(
        self,
        Q0: Matrix | TimeDependantMatrix,  # shape (state_size, state_size)
        R0: Matrix | TimeDependantMatrix,  # shape (measurement_size, measurement_size)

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
        return evaluate_matrix(self.H, t, dt)

    def A_(
        self,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ) -> Matrix:
        return evaluate_matrix(self.A, t, dt)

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

    def _init_filter(self):
        self.m_ = self.m0
        self.P_ = self.P0
        self.t_ = float(self.t0)  # time of the last processed step
        self.dt_ = None  # length of the last prediction step

        self._initialized = True

    def _check_initialized(self):
        # cheap per-step replacement for sklearn's check_is_fitted, which inspects every attribute
        if not getattr(self, "_initialized", False):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator."
            )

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
        check_is_fitted(self)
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
        self._check_initialized()
        self.filter_prediction(t, dt)
        return self.filter_update(y)

    def filter_prediction(
        self,
        t: AnyFloat | None = None,  # time to predict to; default t_ + 1
        dt: AnyFloat | None = None,  # time since the previous step; default t - t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        self._check_initialized()
        t, dt = resolve_time_step(self.t_, t, dt)
        A_k = self.A_(t, dt)
        m = A_k @ self.m_
        P = A_k @ self.P_ @ A_k.T + self._Q(t, dt)
        self.m_ = m
        self.P_ = P
        self.t_ = t
        self.dt_ = dt
        return (m, P)

    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,), taken at the current time t_
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        self._check_initialized()
        t, dt = self.t_, self.dt_
        m, P = self.m_, self.P_
        H_k = self.H_(t, dt)

        v = y - H_k @ m
        PHt = P @ H_k.T
        S = H_k @ PHt + self._R(t, dt)
        # K = P H^T S^{-1}, i.e. K S = P H^T; solve instead of an explicit inverse
        if S.shape == (1, 1):
            K = PHt / S
        else:
            K = np.linalg.solve(S.T, PHt.T).T
        m = m + K @ v
        P = P - K @ S @ K.T
        self.m_ = m
        self.P_ = P
        return (m, P)

    def smooth(
        self,
        y: Matrix,  # (n_measurements, measurement_size)
        t: Vector | None = None,  # (n_measurements,) measurement times; default t0+1, t0+2, ...
    ) -> tuple[Matrix, Matrix]:
        """Rauch-Tung-Striebel smoother: p(x_k | y_{1:T}) = N(x_k | m_k^s, P_k^s) for every step k.

        1. Filter the measurements ``y`` from the initial state ``m0``, ``P0`` and store the
           predicted (m_k^-, P_k^-) and filtered (m_k, P_k) moments of every step. Like ``fit``,
           this restarts the filter, so afterwards the filter is in the state after the last
           measurement.
        2. Going backwards from m_T^s = m_T, P_T^s = P_T:

               G_k   = P_k A_k^T (P_{k+1}^-)^{-1}
               m_k^s = m_k + G_k (m_{k+1}^s - m_{k+1}^-)
               P_k^s = P_k + G_k (P_{k+1}^s - P_{k+1}^-) G_k^T

           where A_k is the dynamic matrix of the transition from step k to step k + 1.

        Parameters
        ----------
        y : array of shape (n_measurements, measurement_size)
            Measurements.
        t : array of shape (n_measurements,), optional
            Measurement times, strictly increasing; by default ``t0 + 1, t0 + 2, ...``.

        Returns
        -------
        m_smooth : array of shape (n_measurements, state_size)
            Smoothed state means.
        P_smooth : array of shape (n_measurements, state_size, state_size)
            Smoothed state covariances.
        """
        y = validate_data(self, y)
        self._init_filter()  # restart the filter from the initial state, like fit
        t = validate_time(t, len(y), self.t_)

        m_pred, P_pred, m_filt, P_filt, A_next = [], [], [], [], []
        for i in range(len(y)):
            m_minus, P_minus = self.filter_prediction(t=None if t is None else t[i])
            # A of the transition into this step, as used by filter_prediction
            A_next.append(self.A_(self.t_, self.dt_))
            m, P = self.filter_update(y[i])
            m_pred.append(m_minus)
            P_pred.append(P_minus)
            m_filt.append(m)
            P_filt.append(P)

        n = len(y)
        m_smooth = [None] * n
        P_smooth = [None] * n
        m_smooth[-1], P_smooth[-1] = m_filt[-1], P_filt[-1]
        for k in range(n - 2, -1, -1):
            A_k = A_next[k + 1]  # transition k -> k + 1
            # G = P_k A^T (P_{k+1}^-)^{-1}; both covariances are symmetric, so G^T = solve(P_{k+1}^-, A P_k)
            G = np.linalg.solve(P_pred[k + 1], A_k @ P_filt[k]).T
            m_smooth[k] = m_filt[k] + G @ (m_smooth[k + 1] - m_pred[k + 1])
            P_smooth[k] = P_filt[k] + G @ (P_smooth[k + 1] - P_pred[k + 1]) @ G.T

        return np.asarray(m_smooth), np.asarray(P_smooth)

