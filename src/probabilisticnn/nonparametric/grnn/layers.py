import numpy as np

from probabilisticnn.nonparametric.base.types import Matrix, Vector


class SummationLayer:

    def fit(self, y: Vector) -> "SummationLayer":
        self.y_ = y
        return self

    def transform(self, K: Matrix) -> Vector:
        denom = np.sum(K, axis=1)
        nom = np.matmul(K, self.y_)
        out = np.divide(nom, denom, out=np.zeros_like(nom, dtype=K.dtype), where=denom > 0)
        return out
