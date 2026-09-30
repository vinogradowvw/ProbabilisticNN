from typing import Literal

from probabilisticnn.nonparametric.base.utils import cast_to_dtype
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import validate_data, check_is_fitted

from probabilisticnn.nonparametric.base.types import ComputeDtype, IntVector, Matrix, Vector


class SummationLayer(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        super().__init__()

    def fit(self, X: Matrix, y: Vector) -> "SummationLayer":
        X, y = validate_data(self, X, y)
        self.classes_, self.y_encoded_, self.counts_ = np.unique(y, return_inverse=True, return_counts=True)

        n_train = X.shape[0]
        self.n_classes_ = len(self.classes_)
        self.n_train_ = n_train

        self.class_mask_ = np.zeros((n_train, self.n_classes_), dtype=X.dtype)
        self.class_mask_[np.arange(n_train), self.y_encoded_] = 1.0
        return self

    def transform(self, K: Matrix) -> Matrix:
        check_is_fitted(self, ["classes_", "class_mask_", "n_train_"])

        if K.shape[1] != self.n_train_:
            raise ValueError(
                f"K has {K.shape[1]} columns, but expected {self.n_train_} train samples."
            )

        f_unnormalized = np.matmul(K, self.class_mask_)

        f = f_unnormalized / self.n_classes_
        self.last_f_ = f
        return f


class OutputLayer:
    def __init__(
        self,
        losses: Literal["uniform"] | Vector | list[float],
        compute_dtype: ComputeDtype,
    ) -> None:
        self.losses = losses
        self.compute_dtype = compute_dtype

    def fit(self, y: Vector) -> "OutputLayer":
        self.classes_, self.y_encoded_, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.n_classes_ = len(self.classes_)
        self.prior_ = cast_to_dtype(counts / counts.sum(), self.compute_dtype)

        if isinstance(self.losses, str) and self.losses == "uniform":
            losses = cast_to_dtype(np.ones(self.n_classes_), self.compute_dtype)
        elif isinstance(self.losses, np.ndarray) or isinstance(self.losses, list):
            losses = cast_to_dtype(self.losses, self.compute_dtype)
            if losses.shape[0] != self.n_classes_ or losses.ndim != 1:
                raise ValueError("`losses` must have one value per class.")
        else:
            raise ValueError(f"Unknown losses={self.losses!r}.")

        self.likelihood_multiplier_ = self.prior_ * losses
        return self

    def transform_encoded(self, f: Matrix) -> IntVector:
        """Predict encoded class indices from class densities.

        Предсказывает закодированные индексы классов по значениям плотности.
        """
        likelihood_multiplier = np.asarray(self.likelihood_multiplier_, dtype=f.dtype)
        posterior = f * likelihood_multiplier
        return np.argmax(posterior, axis=1)

    def transform(self, f: Matrix) -> Vector:
        classes_enc = self.transform_encoded(f)
        classes = self.classes_[classes_enc]
        return classes

    def posteriori(self, f: Matrix) -> Matrix:
        prior = np.asarray(self.prior_, dtype=f.dtype)
        nom = prior * f
        denom = np.sum(nom, axis=1, keepdims=True)
        fallback = np.broadcast_to(prior, nom.shape).copy()
        return np.divide(nom, denom, out=fallback, where=denom > 0)
