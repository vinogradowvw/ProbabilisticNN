import numpy as np
from scipy.special import logsumexp
from scipy.stats import rv_continuous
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
    ) -> None:
        self.x_noise, self.x_noise_params = x_noise, x_noise_params
        self.y_noise, self.y_noise_params = y_noise, y_noise_params
        self.f = f
        self.h = h
        self.x0 = x0
        self.N_particles = N_particles
        self.t0 = t0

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
        residual = y - self.h(self.particles_, t, dt)
        log_w_unnormalized = self._y_noise_logpdf(residual, t, dt)

        return np.exp(log_w_unnormalized - logsumexp(log_w_unnormalized))

    def __resample(
        self,
        y,
        t: AnyFloat | None = None,
        dt: AnyFloat | None = None,
    ):
        resampled_i = np.random.choice(range(self.N_particles), p=self.w_, size=self.N_particles)
        self.particles_ = self.particles_[resampled_i]
        self.w_ = np.ones((self.N_particles)) / self.N_particles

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
        """Weight the particles by the measurement likelihood p(y | x) and resample."""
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
            self.filter_step(y[i], t=None if t is None else t[i])
            p = self.particles_
            w = self.w_
            filtered_particles[i] = (p, w)
            step_times[i] = (self.t_, self.dt_)

        # sample for the latest timestep with the weights give by filter
        idx = np.random.choice(len(self.w_), p=self.w_, size=n_trajectories)
        x_sm = self.particles_[idx]
        smoothed_particles[-1] = x_sm

        for i in range(len(y)-2, -1, -1):
            # compute new weights as filtering_weight * p(x_sm_k+1 | x_k)
            x_fil_t, w_fil_t = filtered_particles[i]

            traces_i = []
            t_1, dt = step_times[i+1]

            x_sm = smoothed_particles[i+1]  # shape (n_traces, state_shape)
            residuals = x_sm[:, None, :] - self.f(x_fil_t, t_1, dt)[None, :, :]
            log_p_x_sm_given_x = self._x_noise_logpdf(residuals, t_1, dt)
            log_w_sm_unnormalized = log_p_x_sm_given_x + np.log(w_fil_t)
            w_sm = np.exp(log_w_sm_unnormalized - logsumexp(log_w_sm_unnormalized, axis=1, keepdims=True))

            # vectorized draw
            cdf = np.cumsum(w_sm, axis=-1)
            cdf[..., -1] = 1.0
            u = np.random.random(size=cdf.shape[:-1] + (1,))
            idx = (np.argmax(cdf > u, axis=-1))
            traces_i = (x_fil_t[idx])
            smoothed_particles[i] = traces_i

        return smoothed_particles