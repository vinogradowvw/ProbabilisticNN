import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import multivariate_normal, rv_continuous
from sklearn.utils.validation import check_is_fitted, validate_data

from probabilisticnn.filtering.BaseFilter import BaseFilter, evaluate_matrix, resolve_time_step, validate_time
from probabilisticnn.types import (
    AnyFloat,
    FilterModelFunction,
    Matrix,
    Vector,
)


class ParticleFilter(BaseFilter):

    def __init__(
        self,
        x_noise, x_noise_params,  # scipy distribution classes and its parameters
        y_noise, y_noise_params,  
        x0: Vector,  # shape (state_size,)
        f: FilterModelFunction,  # dynamic model function
        h: FilterModelFunction,  # measurement model function
        N_particles: int,
        t0: float = 0.0,  # time of the initial state x0
        resample_threshold: float = 0.5,  # resample when ESS < resample_threshold * N_particles; 1.0 = every step
    ) -> None:
        self.x_noise, self.x_noise_params = x_noise, x_noise_params
        self.y_noise, self.y_noise_params = y_noise, y_noise_params
        self.f = f
        self.h = h
        self.x0 = x0
        self.N_particles = N_particles
        self.t0 = t0
        self.resample_threshold = resample_threshold

    def _noise_params(self, params, t, dt):
        return {k: evaluate_matrix(v, t, dt) for k, v in params.items()}

    def __noise_sample(self, distr, noise_params, size, dim, t, dt):
        """Draw ``size`` noise vectors of dimension ``dim``; always returns shape (size, dim)."""
        if not hasattr(distr, "rvs"):
            raise TypeError("Noise distribution must have rvs(size=..., **params) method for sampling")
        params = self._noise_params(noise_params, t, dt)
        if isinstance(distr, rv_continuous):
            # univariate distribution: independent noise for every component
            noise = distr.rvs(size=(size, dim), **params)
        else:
            # multivariate distribution: one joint draw per vector
            noise = distr.rvs(size=size, **params)
        # scipy squeezes axes of length 1 (dim == 1 or size == 1)
        return np.reshape(noise, (size, dim))

    def _x_noise_sample(self, size, t, dt):
        gaussian = self.__gaussian_x_noise(t, dt)
        if gaussian is not None:
            # multivariate_normal.rvs validates and decomposes the covariance on every call
            L, mean = gaussian
            return mean + np.random.standard_normal((size, self.state_size_)) @ L.T
        return self.__noise_sample(self.x_noise, self.x_noise_params, size, self.state_size_, t, dt)

    def _y_noise_sample(self, size, dim, t, dt):
        return self.__noise_sample(self.y_noise, self.y_noise_params, size, dim, t, dt)

    def __noise_logpdf(self, distr, noise_params, v, t, dt):
        """Log-density of noise vectors ``v`` of shape (..., dim); returns shape (...)."""
        if not hasattr(distr, "logpdf"):
            raise TypeError("Noise distribution must have logpdf(x, **params) method")
        params = self._noise_params(noise_params, t, dt)
        logp = np.asarray(distr.logpdf(v, **params))
        if isinstance(distr, rv_continuous):
            # independent components: joint log-density is the sum over components
            logp = logp.sum(axis=-1)
        # multivariate scipy distributions squeeze the output for a single vector
        return np.reshape(logp, np.shape(v)[:-1])

    def _x_noise_logpdf(self, x, t, dt):
        return self.__noise_logpdf(self.x_noise, self.x_noise_params, x, t, dt)

    def _y_noise_logpdf(self, y, t, dt):
        return self.__noise_logpdf(self.y_noise, self.y_noise_params, y, t, dt)

    def __gaussian_x_noise(self, t, dt):
        """Cholesky factor and mean of the process noise, if it is a plain ``multivariate_normal``.

        Returns ``(L, mean)`` with ``cov = L @ L.T`` when ``x_noise`` is ``scipy.stats.multivariate_normal``
        with array ``mean``/``cov`` parameters and a positive definite covariance, otherwise ``None``.
        """
        if self.x_noise is not multivariate_normal or not set(self.x_noise_params) <= {"mean", "cov"}:
            return None
        params = self._noise_params(self.x_noise_params, t, dt)
        d = self.state_size_
        try:
            cov = np.asarray(params.get("cov", 1.0), dtype=float)
            mean = np.broadcast_to(np.asarray(params.get("mean", 0.0), dtype=float), (d,))
            if cov.ndim == 0:  # same conventions as scipy: scalar -> c * I, vector -> diagonal
                cov = cov * np.eye(d)
            elif cov.ndim == 1:
                cov = np.diag(cov)
            L = np.linalg.cholesky(cov)
        except (TypeError, ValueError, np.linalg.LinAlgError):  # e.g. a scipy Covariance object or singular cov
            return None
        return L, mean

    def _transition_log_kernel(self, x_next, fx, t, dt):
        """Log-density ``log p(x_next[j] | x[i])`` of every pair, up to a constant in each row.

        x_next: (M, d) states at time t, fx: (N, d) values ``f(x, t, dt)`` of the particles at the
        previous step. Returns (M, N). For a Gaussian process noise the squared Mahalanobis distances
        are expanded into a matrix product, so no (M, N, d) array of residuals is built.
        """
        gaussian = self.__gaussian_x_noise(t, dt)
        if gaussian is None:
            return self._x_noise_logpdf(x_next[:, None, :] - fx[None, :, :], t, dt)
        L, mean = gaussian
        L_inv_T = solve_triangular(L, np.eye(len(L)), lower=True).T  # (d, d); cheaper than solving for M + N vectors
        c = fx.mean(axis=0)  # centering keeps the expansion accurate when the states are far from 0
        a = (x_next - mean - c) @ L_inv_T  # (M, d) whitened
        b = (fx - c) @ L_inv_T  # (N, d) whitened
        # -1/2 ||a_j - b_i||^2 = a_j . b_i - 1/2 ||b_i||^2 - 1/2 ||a_j||^2; the last term is constant in row j
        return a @ b.T - 0.5 * np.einsum("ij,ij->i", b, b)

    def _init_filter(self):
        self._initialized = True
        self.t_ = float(self.t0)  # time of the last processed step
        self.dt_ = None  # length of the last prediction step

        state_size = self.x0.size
        self.state_size_ = state_size

        self.particles_ = self.x0 + self._x_noise_sample(self.N_particles, self.t_, 0.0)
        self.w_ = np.array(np.ones((self.N_particles))) / self.N_particles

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
        t,
        dt
    ) -> Vector:
        """Posterior weights w_k ~ w_{k-1} * p(y | x_k), normalized."""
        residual = y - self.h(self.particles_, t, dt)
        with np.errstate(divide="ignore"):  # a weight that underflowed to 0 stays 0
            log_w_unnormalized = np.log(self.w_) + self._y_noise_logpdf(residual, t, dt)
        # shifting by the maximum is enough against overflow; cheaper than logsumexp
        w = np.exp(log_w_unnormalized - log_w_unnormalized.max())
        return w / w.sum()

    def __resample(
        self,
        y,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ):
        """Systematic resampling, done only when the effective sample size 1 / sum(w^2) is too small."""
        N = self.N_particles
        if 1.0 / np.sum(self.w_ ** 2) >= self.resample_threshold * N:
            return
        # one uniform shifted over N equal strata: O(N) and less resampling noise than multinomial
        positions = (np.random.random() + np.arange(N)) / N
        resampled_i = np.minimum(np.searchsorted(np.cumsum(self.w_), positions), N - 1)
        self.particles_ = self.particles_[resampled_i]
        self.w_ = np.full(N, 1.0 / N)

    def fit(
        self,
        X: Matrix,  # (n_measurements, measurement_size)
        y: None = None,
        t: Vector | None = None,  # (n_measurements,) measurement times; default t0+1, t0+2, ...
    ) :
        """
        Fit and filter the measurements sequence X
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
    ) -> tuple[Vector, Matrix]:
        """Propagate every particle through the dynamic model: x_k = f(x_{k-1}) + q."""
        if not getattr(self, "_initialized", False):
            self._init_filter()
        t, dt = resolve_time_step(self.t_, t, dt)
        self.particles_ = self.f(self.particles_, t, dt) + self._x_noise_sample(self.N_particles, t, dt)
        self.t_ = t
        self.dt_ = dt
        return (self.m_, self.P_)

    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,), taken at the current time t_
    ) -> tuple[Vector, Matrix]:
        """Weight the particles by the measurement likelihood p(y | x); resample if the weights degenerate."""
        if not getattr(self, "_initialized", False):
            self._init_filter()
        t, dt = self.t_, self.dt_
        self.w_ = self.__get_particle_w(y, t, dt)
        self.__resample(y, t, dt)
        return (self.m_, self.P_)

    def smooth(
        self,
        y: Matrix,  # (n_measurements, measurement_size)
        n_trajectories: int,
        t: Vector | None = None,  # (n_measurements,) measurement times; default t0+1, t0+2, ...
    ):
        """Particle smoother: sample state trajectories from p(x_{1:T} | y_{1:T}).

        Forward filtering - backward simulation (FFBSi):

        1. Filter the measurements ``y`` from the initial state ``x0`` and store the
           particles and weights of every step. Like ``fit``, this restarts the filter,
           so afterwards the filter is in the state after the last measurement.
        2. Draw ``n_trajectories`` states at the last step from the filtering weights.
        3. Going backwards, for every trajectory pick a particle of step k with probability
           proportional to ``w_k^i * p(x_{k+1} | x_k^i)``, where ``x_{k+1}`` is the state
           already chosen for that trajectory at step k + 1.

        Parameters
        ----------
        y : array of shape (n_measurements, measurement_size)
            Measurements.
        n_trajectories : int
            Number of smoothed trajectories to sample.
        t : array of shape (n_measurements,), optional
            Measurement times, strictly increasing; by default ``t0 + 1, t0 + 2, ...``.

        Returns
        -------
        list of n_measurements arrays of shape (n_trajectories, state_size)
            Element k holds the states of all trajectories at step k. The smoothed mean at
            step k is ``result[k].mean(axis=0)``.
        """
        filtered_particles = [None]*len(y)  # pairs of filtered (particles, weights) for each timestep in order 0 .. T
        smoothed_particles = [None]*len(y)  # pairs of smoothed trajectories for each timestep in order 0 .. T
        step_times = [None]*len(y)  # (t, dt) of each step, as resolved by the filter

        y = validate_data(self, y)
        self._init_filter()
        t = validate_time(t, len(y), self.t_)
        for i in range(len(y)):
            # filter_step, split up to keep the weighted cloud before resampling: its N particles
            # are distinct (resampled ones repeat) and it carries less Monte Carlo noise
            self.filter_prediction(t=None if t is None else t[i])
            self.w_ = self.__get_particle_w(y[i], self.t_, self.dt_)
            filtered_particles[i] = (self.particles_, self.w_)
            step_times[i] = (self.t_, self.dt_)
            self.__resample(y[i], self.t_, self.dt_)

        # sample the last step from the filtering distribution
        x_last, w_last = filtered_particles[-1]
        idx = np.random.choice(len(w_last), p=w_last, size=n_trajectories)
        smoothed_particles[-1] = x_last[idx]

        for i in range(len(y)-2, -1, -1):
            # pick particle i of step k with probability ~ w_k^i * p(x_{k+1} | x_k^i)
            x_fil_t, w_fil_t = filtered_particles[i]
            t_1, dt = step_times[i+1]

            x_sm = smoothed_particles[i+1]  # (n_trajectories, state_size)
            log_p_x_sm_given_x = self._transition_log_kernel(x_sm, self.f(x_fil_t, t_1, dt), t_1, dt)
            with np.errstate(divide="ignore"):  # weights that underflowed to 0 are never picked
                log_w_sm_unnormalized = log_p_x_sm_given_x + np.log(w_fil_t)

            # draw from the unnormalized weights: shifting by the row maximum is enough against overflow,
            # and comparing the cumulative sum with u * total replaces the normalization (no logsumexp)
            w_sm = np.exp(log_w_sm_unnormalized - log_w_sm_unnormalized.max(axis=-1, keepdims=True))
            cdf = np.cumsum(w_sm, axis=-1)
            u = np.random.random(size=(len(cdf), 1)) * cdf[:, -1:]
            idx = np.argmax(cdf > u, axis=-1)
            smoothed_particles[i] = x_fil_t[idx]

        return smoothed_particles