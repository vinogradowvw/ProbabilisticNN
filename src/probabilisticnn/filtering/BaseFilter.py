from probabilisticnn.types import AnyFloat
from abc import ABC, abstractmethod

import numpy as np
from sklearn.base import BaseEstimator

from probabilisticnn.types import Matrix, Vector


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
    """Common interface for Kalman-style filters."""

    @abstractmethod
    def filter_prediction(
        self,
        t: AnyFloat | None = None,  # time of the step
        dt: AnyFloat | None = None,  # time since the previous step
    ) -> tuple[Vector, Matrix]:
        pass

    @abstractmethod
    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,)
        **kwargs,
    ) -> tuple[Vector, Matrix]:
        pass
