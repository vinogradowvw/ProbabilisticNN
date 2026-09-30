import numpy as np

from probabilisticnn.nonparametric.base.optim import BandwidthOptimizer
from probabilisticnn.nonparametric.common import AdaptivePatternLayer
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data
from probabilisticnn.nonparametric.common.pattern_layer import PatternLayer
from probabilisticnn.nonparametric.grnn.layers import SummationLayer
from probabilisticnn.nonparametric.base.utils import normalize_l2
from probabilisticnn.nonparametric.base.utils import cast_to_dtype
from probabilisticnn.nonparametric.base.utils import validate_backend
from probabilisticnn.nonparametric.base.types import (
    Backend,
    BandwidthSharing,
    ComputeDtype,
    GRNNLossName,
    KernelName,
    Matrix,
    SolverName,
    Vector,
)
from typing import Any


class GRNN(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        bandwidth: float | Matrix | Vector = 1.0,
        kernel: KernelName = "gaussian",
        backend: Backend = "numpy",
        compute_dtype: ComputeDtype = "auto",
        normalize: bool = False,
    ) -> None:
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.backend = backend
        self.compute_dtype = compute_dtype
        self.normalize = normalize

    def fit(self, X: Matrix, y: Vector) -> "GRNN":
        validate_backend(self.backend)
        X, y = validate_data(self, X, y)
        X = cast_to_dtype(X, self.compute_dtype)
        y = cast_to_dtype(y, self.compute_dtype)
        self.bandwidth_ = cast_to_dtype(self.bandwidth, self.compute_dtype)

        self.pattern_layer_ = PatternLayer(
            self.bandwidth_,
            self.kernel,
            normalize=self.normalize,
            backend=self.backend,
        ).fit(X)

        self.summation_layer_ = SummationLayer().fit(y)

        return self

    def predict(self, X: Matrix) -> Vector:
        check_is_fitted(self, ["pattern_layer_", "summation_layer_"])
        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        if self.backend == "numba":
            from probabilisticnn.nonparametric.numba_backend import grnn_jit_inference

            X_transformed = normalize_l2(X) if self.pattern_layer_.normalize else X
            out = grnn_jit_inference(
                kernel=self.kernel,
                X=X_transformed,
                W=self.pattern_layer_.patterns_,
                y=self.summation_layer_.y_,
                bandwidth=self.pattern_layer_.bandwidth_,
                bandwidth_sharing="scalar",
                normalized=self.pattern_layer_.normalize,
            )
            return out

        K = self.pattern_layer_.transform(X)
        out = self.summation_layer_.transform(K)
        return out


class AdaptiveGRNN(GRNN):

    bandwidth_sharing: BandwidthSharing = "per_feature"

    def __init__(
        self,
        kernel: KernelName = "gaussian",
        loss: GRNNLossName | Any = "mse",
        max_iter: int = 100,
        solver: SolverName = "auto",
        solver_options: dict[str, Any] | None = None,
        normalize: bool = False,
        backend: Backend = "numpy",
        compute_dtype: ComputeDtype = "auto",
    ) -> None:
        self.loss = loss
        self.kernel = kernel
        self.max_iter = max_iter
        self.normalize = normalize
        self.solver = solver
        self.solver_options = solver_options
        self.backend = backend
        self.compute_dtype = compute_dtype

    def fit(self, X: Matrix, y: Vector) -> "AdaptiveGRNN":
        validate_backend(self.backend)
        X, y = validate_data(self, X, y)
        X = cast_to_dtype(X, self.compute_dtype)
        y = cast_to_dtype(y, self.compute_dtype)

        self.pattern_layer_ = AdaptivePatternLayer(
            kernel=self.kernel,
            bandwidth_sharing=self.bandwidth_sharing,
            normalize=self.normalize,
            backend=self.backend,
            compute_dtype=self.compute_dtype,
        ).fit(X)
        self.summation_layer_ = SummationLayer().fit(y)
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
    
    def predict(self, X: Matrix) -> Vector:
        check_is_fitted(self, ["bandwidth_", "pattern_layer_", "summation_layer_", "optimizer_"])
        X = validate_data(self, X, reset=False)
        X = cast_to_dtype(X, self.compute_dtype)

        if self.backend == "numba":
            from probabilisticnn.nonparametric.numba_backend import grnn_jit_inference
            X_transformed = normalize_l2(X) if self.pattern_layer_.normalize else X
            bandwidth = self.pattern_layer_._prepare_bandwidth(self.pattern_layer_.bandwidth_)
            out = grnn_jit_inference(
                kernel=self.kernel,
                X=X_transformed,
                W=self.pattern_layer_.patterns_,
                y=self.summation_layer_.y_,
                bandwidth=bandwidth,
                bandwidth_sharing=self.pattern_layer_.bandwidth_sharing,
                normalized=self.normalize,
            )
            return out

        K = self.pattern_layer_.transform(X)
        out = self.summation_layer_.transform(K)
        return out

    def _forward_train(self, bandwidth: float | Matrix | Vector | None = None) -> Vector:
        K_loo = self.pattern_layer_._loo(bandwidth)
        out = self.summation_layer_.transform(K_loo)
        return out

    def grad(
        self,
        X: Matrix,
        y: Vector,
        bandwidth: float | Matrix | Vector | None = None,
        loo: bool = False,
        K: Matrix | None = None,
    ) -> Matrix:
        """Compute gradient of the models function.
        returns shape (n_samples, n_features)
        """
        if K is not None:
            X_for_grad = self.pattern_layer_.patterns_
        elif loo:
            X_for_grad = self.pattern_layer_.patterns_
            K = self.pattern_layer_._loo(bandwidth)
        else:
            X_for_grad = X
            K = self.pattern_layer_.transform(X)

        pred = self.summation_layer_.transform(K)  # shape (n_samples,)

        K_sum = K.sum(axis=1, keepdims=True)

        w = np.divide(
            K,
            K_sum,
            out=np.zeros_like(K),
            where=K_sum != 0,
        )  # shape (n_samples, n_patterns)

        y_patterns = self.summation_layer_.y_  # shape (n_patterns,)

        # coef[i, c] = p_ic * (y_c - f_i)
        coef = w * (y_patterns[None, :] - pred[:, None])

        if loo:
            if K.shape[0] != K.shape[1]:
                raise ValueError("LOO gradient expects square K: n_samples == n_patterns.")
            idx = np.arange(K.shape[0])
            coef[idx, idx] = 0.0

        if bandwidth is None:
            bandwidth = self.pattern_layer_.bandwidth_params

        # chunked computation to avoid materialising (n_samples, n_patterns, n_features).
        from probabilisticnn.nonparametric.base.utils import _log_grad_block_size
        n_samples = X_for_grad.shape[0]
        n_patterns = self.pattern_layer_.patterns_.shape[0]
        n_features = X_for_grad.shape[1]
        block = _log_grad_block_size(n_samples, n_patterns, n_features)
        result = np.empty((n_samples, n_features), dtype=X_for_grad.dtype)
        for start in range(0, n_samples, block):
            end = min(start + block, n_samples)
            lg = self.pattern_layer_.kernel_.log_grad(
                X_for_grad[start:end],
                self.pattern_layer_.patterns_,
                bandwidth=bandwidth,
                bandwidth_sharing=self.pattern_layer_.bandwidth_sharing,
                normalized=self.pattern_layer_.normalize,
            )
            result[start:end] = np.einsum("ic,ick->ik", coef[start:end], lg)
        return result