from probabilisticnn.types import AnyFloat
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator

from probabilisticnn.types import Matrix, Vector


def evaluate_matrix(
    M: Matrix | Callable[[float | None, float | None], Matrix],
    t: float | None = None,
    dt: float | None = None,
) -> Matrix:
    """Value of a model matrix (A, H, Q, R, ...) at a filter step.

    A matrix is either constant or a function of time ``M(t, dt)``. It is evaluated with
    the time ``t`` of the step it belongs to and the step length ``dt``:

    - ``A``, ``Q``: the transition from ``t - dt`` to ``t`` (A_{k-1}, Q_{k-1} in the model formulas);
    - ``H``, ``R``: the measurement taken at ``t`` (H_k, R_k).
    """
    return M(t, dt) if callable(M) else M


def resolve_time_step(
    t_prev: float,
    t: float | None = None,
    dt: float | None = None,
) -> tuple[float, float]:
    """Resolve the time of the next filter step.

    Time convention: the step that processes the measurement taken at time ``t``
    propagates the state from the previous time ``t_prev`` to ``t`` and calls the
    model functions as ``f(x, t, dt)`` with ``dt = t - t_prev``.

    - ``t`` omitted: ``t = t_prev + dt`` (``dt`` defaults to 1).
    - ``dt`` omitted: ``dt = t - t_prev``.
    """
    if t is None:
        t = t_prev + (1.0 if dt is None else dt)
    if dt is None:
        dt = t - t_prev
    if t <= t_prev:
        raise ValueError(
            f"Time must be strictly increasing: got t={t} after the last processed time {t_prev}."
        )
    return t, dt


def validate_time(
    t: Vector | None,
    n_measurements: int,
    t_prev: float,
) -> Vector | None:
    """Check the measurement times passed to ``fit``/``predict``.

    ``t`` must have one entry per measurement, be strictly increasing and start
    after the last processed time ``t_prev``. ``None`` is returned unchanged and means
    "continue from ``t_prev`` with unit steps".
    """
    if t is None:
        return None
    t = np.asarray(t, dtype=float)
    if t.shape != (n_measurements,):
        raise ValueError(
            f"t must have shape ({n_measurements},), one time per measurement, got {t.shape}."
        )
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing.")
    if t[0] <= t_prev:
        raise ValueError(
            f"t must start after the last processed time {t_prev}, got t[0]={t[0]}."
        )
    return t


class BaseFilter(ABC, BaseEstimator):
    """Common interface for Bayesian filters.

    A filter keeps its belief about the state internally: ``m_``/``P_`` for Kalman-style
    filters, the particle cloud for the particle filter. ``t_`` is the time the belief
    refers to, and ``dt_`` is the length of the last prediction step.

    - ``filter_prediction(t, dt)`` moves the belief forward in time to ``t``:
      p(x_{k-1} | y_{1:k-1}) -> p(x_k | y_{1:k-1}). Call it several times
      without updates to forecast, or to skip a missing measurement.
    - ``filter_update(y)`` conditions the belief on the measurement ``y`` taken at
      the current time ``t_``: p(x_k | y_{1:k-1}) -> p(x_k | y_{1:k}).
    - ``filter_step(y, t, dt)`` is a prediction followed by an update.

    All three return the current state mean and covariance ``(m, P)``.
    """

    @abstractmethod
    def filter_prediction(
        self,
        t: AnyFloat | None = None,  # time to predict to; default t_ + 1
        dt: AnyFloat | None = None,  # time since the previous step; default t - t_
    ) -> tuple[Vector, Matrix]:
        pass

    @abstractmethod
    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,), taken at the current time t_
    ) -> tuple[Vector, Matrix]:
        pass
