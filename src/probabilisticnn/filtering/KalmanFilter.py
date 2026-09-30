from probabilisticnn.types import AnyFloat
import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter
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
    """

    def __init__(
        self,
        Q0: Matrix,  # shape (state_size, state_size)
        R0: Matrix,  # shape (measurement_size, measurement_size)

        m0: Vector,  # shape (state_size,)
        P0: Matrix,  # shape (state_size, state_size)

        A: Matrix | TimeDependantMatrix,     # dynamic model transfrom matrix 
        H: Matrix | TimeDependantMatrix      # measurement model transform matrix
    ) -> None:
        self.Q0 = Q0
        self.R0 = R0
        self.A = A
        self.H = H
        self.m0 = m0
        self.P0 = P0

    def H_(
        self,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.H, np.ndarray):
            return self.H
        return self.H(k, d_k)

    def A_(
        self,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.A, np.ndarray):
            return self.A
        return self.A(k, d_k)

    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
    ) -> "KalmanFilter":
        """
        Fit and smooth the measurements sequence X
        """
        X = validate_data(self, X)
        self.Q_ = self.Q0
        self.R_ = self.R0
        self.m_ = self.m0
        self.P_ = self.P0
        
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
        m_pred, P_pred = self.filter_prediction()
        m, P = self.filter_update(y, m_pred, P_pred)
        return (m, P)

    def filter_prediction(
        self,
        k: AnyFloat | None = None,  # time index
        d_k: AnyFloat | None = None,  # delta time
    ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
        check_is_fitted(self)
        A_k = self.A_(k, d_k)
        m = A_k @ self.m_
        P = A_k @ self.P_ @ A_k.T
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
        H_k = self.H_(k, d_k)

        v = y - H_k @ m
        S =  H_k @ P @ H_k.T + self.R_
        K = P @ H_k.T @ np.linalg.inv(S)
        m = m + K @ v
        P = P - K @ S @ K.T
        self.m_ = m
        self.P_ = P
        return (m, P)

