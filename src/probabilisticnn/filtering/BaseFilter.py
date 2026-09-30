from probabilisticnn.types import AnyFloat
from abc import ABC, abstractmethod

from sklearn.base import BaseEstimator

from probabilisticnn.types import Matrix, Vector


class BaseFilter(ABC, BaseEstimator):
    """Common interface for Kalman-style filters."""

    @abstractmethod
    def filter_prediction(
        self,
        k: AnyFloat | None = None,  # time index
        d_k: AnyFloat | None = None,  # delta time
    ) -> tuple[Vector, Matrix]:
        pass

    @abstractmethod
    def filter_update(
        self,
        y: Vector,  # shape (measurement_size,)
        **kwargs,
    ) -> tuple[Vector, Matrix]:
        pass
