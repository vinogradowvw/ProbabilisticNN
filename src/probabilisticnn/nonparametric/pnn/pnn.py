from typing import Any, Literal

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import validate_data, check_is_fitted
from sklearn.utils.multiclass import unique_labels

from probabilisticnn.nonparametric.common.pattern_layer import PatternLayer, AdaptivePatternLayer
from probabilisticnn.nonparametric.pnn.layers import OutputLayer, SummationLayer
from probabilisticnn.nonparametric.base.optim import BandwidthOptimizer
from probabilisticnn.nonparametric.base.utils import normalize_l2
from probabilisticnn.nonparametric.base.utils import cast_to_dtype
from probabilisticnn.nonparametric.base.utils import validate_backend
from probabilisticnn.nonparametric.base.types import (
    Backend,
    BandwidthSharing,
    ComputeDtype,
    IntVector,
    KernelName,
    Matrix,
    PNNLossName,
    SolverName,
    Vector,
)


class PNN(ClassifierMixin, BaseEstimator):
    """Classic Probabilistic Neural Network classifier with a fixed scalar bandwidth."""

    def __init__(
        self,
        bandwidth: float | Matrix | Vector = 0.5,
        kernel: KernelName = "gaussian",
        losses: Literal["uniform"] | Vector | list[float] = "uniform",
        normalize: bool = True,
        backend: Backend = "numpy",
        compute_dtype: ComputeDtype = "auto",
    ) -> None:
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.losses = losses
        self.normalize = normalize
        self.backend = backend
        self.compute_dtype = compute_dtype

    def fit(self, X: Matrix, y: Vector) -> "PNN":
        """Store training patterns and fit all PNN layers."""
        validate_backend(self.backend)
        X, y = validate_data(self, X, y)
        X = cast_to_dtype(X, self.compute_dtype)
        self.bandwidth_ = cast_to_dtype(self.bandwidth, self.compute_dtype)
        self.classes_ = unique_labels(y)
        self.y_ = y
        self.pattern_layer_ = PatternLayer(
            bandwidth=self.bandwidth_,
            kernel=self.kernel,
            normalize=self.normalize,
            backend=self.backend
        ).fit(X)

        self.summation_layer_ = SummationLayer().fit(X, y)
        self.output_layer_ = OutputLayer(self.losses, self.compute_dtype).fit(y)

        return self

    def predict(self, X: Matrix) -> IntVector:
        """Predict class labels for input samples."""
        check_is_fitted(
            self,
            ["classes_", "y_", "pattern_layer_", "summation_layer_", "output_layer_"],
        )

        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        if self.backend == "numba":
                from probabilisticnn.nonparametric.numba_backend import pnn_jit_inference

                X_transformed = normalize_l2(X) if self.normalize else X
                y_pred_encoded = pnn_jit_inference(
                    kernel=self.kernel,
                    X=X_transformed,
                    W=self.pattern_layer_.patterns_,
                    y_encoded=self.summation_layer_.y_encoded_,
                    n_classes=self.summation_layer_.n_classes_,
                    likelihood_multiplier=self.output_layer_.likelihood_multiplier_,
                    bandwidth=self.pattern_layer_.bandwidth_,
                    bandwidth_sharing="scalar",
                    normalized=self.normalize,
                )
                return self.output_layer_.classes_[y_pred_encoded]

        K = self.pattern_layer_.transform(X)
        f = self.summation_layer_.transform(K)
        return self.output_layer_.transform(f)

    def predict_proba(self, X: Matrix) -> Matrix:
        """Predict posterior class probabilities for input samples."""
        check_is_fitted(
            self,
            ["classes_", "y_", "pattern_layer_", "summation_layer_", "output_layer_"],
        )

        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        K = self.pattern_layer_.transform(X)
        f = self.summation_layer_.transform(K)
        posteriori = self.output_layer_.posteriori(f)
        return posteriori


class AdaptivePNN(PNN):
    """PNN with bandwidth parameters optimized via LOO loss minimization.

    Bandwidth can be shared per feature, per class, or per class per feature.
    """
    def __init__(
        self,
        kernel: KernelName = "gaussian",
        losses: Literal["uniform"] | Vector | list[float] = "uniform",
        loss: PNNLossName | Any = "correct_class_probability",
        bandwidth_sharing: BandwidthSharing = "per_feature",
        max_iter: int = 100,
        solver: SolverName = "auto",
        solver_options: dict[str, Any] | None = None,
        normalize: bool = True,
        backend: Backend = "numpy",
        compute_dtype: ComputeDtype = "auto",
    ) -> None:
        super().__init__(
            bandwidth=0,
            kernel=kernel,
            losses=losses,
            normalize=normalize,
            backend=backend,
            compute_dtype=compute_dtype,
        )
        self.loss = loss
        self.bandwidth_sharing = bandwidth_sharing
        self.max_iter = max_iter
        self.normalize = normalize
        self.solver = solver
        self.solver_options = solver_options
        self.backend = backend
        self.compute_dtype = compute_dtype

    def fit(self, X: Matrix, y: Vector) -> "AdaptivePNN":
        """Fit AdaptivePNN layers and optimize bandwidth parameters."""
        validate_backend(self.backend)
        X, y = validate_data(self, X, y)
        X = cast_to_dtype(X, self.compute_dtype)
        self.classes_ = unique_labels(y)
        self.y_ = y

        self.pattern_layer_ = AdaptivePatternLayer(
            kernel=self.kernel,
            bandwidth_sharing=self.bandwidth_sharing,
            normalize=self.normalize,
            backend=self.backend,
            compute_dtype=self.compute_dtype,
        ).fit(X, y)
        self.summation_layer_ = SummationLayer().fit(X, y)
        self.output_layer_ = OutputLayer(self.losses, self.compute_dtype).fit(y)

        self.optimizer_ = BandwidthOptimizer(
            model=self,
            loss=self.loss,
            max_iter=self.max_iter,
            solver=self.solver,
            solver_options=self.solver_options,
        ).optimize()
        self.bandwidth_ = self.optimizer_.bandwidth_
        self.n_iter_ = self.optimizer_.n_iter_
        self.converged_ = self.optimizer_.converged_

        return self

    def _forward_train(
        self,
        bandwidth: float | Matrix | Vector | None = None,
        return_proba: bool = False,
        return_encoded: bool = False,
    ) -> Matrix | IntVector:
        """Run Leave-One-Out forward pass on the training set."""
        if return_proba and return_encoded:
            raise ValueError("`return_proba` and `return_encoded` cannot both be True.")

        K_loo = self.pattern_layer_._loo(bandwidth)
        f = self.summation_layer_.transform(K_loo)
        if return_proba:
            out = self.output_layer_.posteriori(f)
        elif return_encoded:
            out = self.output_layer_.transform_encoded(f)
        else:
            out = self.output_layer_.transform(f)

        return out

    def predict_proba(self, X: Matrix) -> Matrix:
        """Predict posterior class probabilities with optimized bandwidths."""
        check_is_fitted(
            self,
            [
                "classes_",
                "y_",
                "pattern_layer_",
                "summation_layer_",
                "output_layer_",
            ],
        )

        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        K = self.pattern_layer_.transform(X)
        f = self.summation_layer_.transform(K)
        posteriori = self.output_layer_.posteriori(f)
        return posteriori

    def predict(self, X: Matrix) -> IntVector:
        """Predict class labels with optimized bandwidths."""
        check_is_fitted(
            self,
            [
                "classes_",
                "y_",
                "pattern_layer_",
                "summation_layer_",
                "output_layer_",
                "optimizer_",
            ],
        )

        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        if self.backend == "numba":
            from probabilisticnn.nonparametric.numba_backend import pnn_jit_inference

            X_transformed = normalize_l2(X) if self.normalize else X
            bandwidth = self.pattern_layer_._prepare_bandwidth(self.pattern_layer_.bandwidth_)
            y_pred_encoded = pnn_jit_inference(
                kernel=self.kernel,
                X=X_transformed,
                W=self.pattern_layer_.patterns_,
                y_encoded=self.summation_layer_.y_encoded_,
                n_classes=self.summation_layer_.n_classes_,
                likelihood_multiplier=self.output_layer_.likelihood_multiplier_,
                bandwidth=bandwidth,
                bandwidth_sharing=self.pattern_layer_.bandwidth_sharing,
                normalized=self.normalize,
            )
            return self.output_layer_.classes_[y_pred_encoded]

        K = self.pattern_layer_.transform(X)
        f = self.summation_layer_.transform(K)
        return self.output_layer_.transform(f)
