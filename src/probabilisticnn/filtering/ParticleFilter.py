import numpy as np
from scipy.stats import multivariate_normal
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter
from probabilisticnn.types import (
    AnyFloat,
    FilterModelFunction,
    TimeDependantMatrix,
    Matrix,
    Vector,
)


class ParticleFilter:

    def __init__(
        self,
        Q: Matrix | TimeDependantMatrix,  # shape (state_size, state_size)
        R: Matrix | TimeDependantMatrix,  # shape (measurement_size, measurement_size)
        x0: Vector,  # shape (state_size,)
        f: FilterModelFunction,  # dynamic model function
        h: FilterModelFunction,  # measurement model function
        N_particles: int,
    ) -> None:
        self.Q = Q
        self.R = R
        self.f = f
        self.h = h
        self.x0 = x0
        self.N_particles = N_particles

    def _init_filter(self):
        self._initialized = True

        state_size = self.x0.size
        self.state_size_ = state_size

        self.particles_ = np.random.multivariate_normal(
            mean=self.f(self.x0, 0.0, 0.0),  # pyrefly: ignore
            cov=self._Q(0.0, 0.0),  # pyrefly: ignore
            size=self.N_particles
        )
        self.w_ = np.array(np.ones((self.N_particles))) / self.N_particles

    def _Q(
        self,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.Q, np.ndarray):
            return self.Q
        return self.Q(k, d_k)

    def _R(
        self,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ) -> Matrix:
        if isinstance(self.R, np.ndarray):
            return self.R
        return self.R(k, d_k)

    @property
    def m_(self) -> Vector:
        return self.w_ @ self.particles_

    @property
    def P_(self) -> Matrix:
        m = self.m_
        d = self.particles_ - m
        return (self.w_[:, None] * d).T @ d

    def __get_particle_w(
        self,
        y,
        k,
        d_k
    ) -> Vector:
        R = self._R(k, d_k)
        
        residual = y - self.h(self.particles_, k, d_k)
        w_unnormalized = multivariate_normal.pdf(residual, mean=np.zeros_like(y), cov=R)

        return w_unnormalized / np.sum(w_unnormalized)
   
    def __sample_particles(
        self,
        y,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ):
        self.particles_ = (
            np.random.multivariate_normal(
                mean=np.zeros(self.state_size_),  # pyrefly: ignore
                cov=self._Q(k, d_k),  # pyrefly: ignore
                size=self.N_particles
            )
            + self.f(self.particles_, k, d_k)
        )
        
        self.w_ = self.__get_particle_w(y, k, d_k)

    def __resample(
        self,
        y,
        k: AnyFloat | None = None,
        d_k: AnyFloat | None = None,
    ):
        resampled_i = np.random.choice(range(self.N_particles), p=self.w_, size=self.N_particles)
        self.particles_ = self.particles_[resampled_i]
        self.w_ = np.ones((self.N_particles)) / self.N_particles

    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
    ) :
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
        k = None,
        d_k = None,
    ) -> tuple[Vector, Matrix]:
        if not getattr(self, "_initialized", False):
            self._init_filter()
        self.__sample_particles(y, k, d_k)
        self.__resample(y, k, d_k)
        return (self.m_, self.P_)

    # def filter_prediction(
    #     self,
    #     k: AnyFloat | None = None,  # time index
    #     d_k: AnyFloat | None = None,  # delta time
    # ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
    #     if not getattr(self, "_initialized", False):
    #         self._init_filter()
    #     Fx_val = self._Fx(self.m_, k, d_k)
    #     m = self.f(self.m_, k, d_k)
    #     P = Fx_val @ self.P_ @ Fx_val.T + self.Q_
    #     self.m_ = m
    #     self.P_ = P
    #     return (m, P)

    # def filter_update(
    #     self,
    #     y: Vector,  # shape (measurement_size,)
    #     m: Vector,
    #     P: Matrix,
    #     k: AnyFloat | None = None,  # time index
    #     d_k: AnyFloat | None = None,  # delta time
    # ) -> tuple[Vector, Matrix]:  # shape ((state_size,), (state_size, state_size))
    #     if not getattr(self, "_initialized", False):
    #         self._init_filter()
    #     Hx_val = self._Hx(m, k, d_k)

    #     v = y - self.h(m, k, d_k)
    #     S = Hx_val @ P @ Hx_val.T + self.R_
    #     K = P @ Hx_val.T @ np.linalg.inv(S)
    #     m = m + K @ v
    #     P = P - K @ S @ K.T
    #     self.m_ = m
    #     self.P_ = P
    #     return (m, P)
