import math

import numpy as np
import pytest

from probabilisticnn.nonparametric.base.kernels import ExponentialKernel
from probabilisticnn.nonparametric.base.kernels import GaussianKernel
from probabilisticnn.nonparametric.base.kernels import LaplacianKernel
from probabilisticnn.nonparametric.base.kernels import resolve_kernel


KERNELS = {
    "gaussian": GaussianKernel(),
    "laplacian": LaplacianKernel(),
    "exponential": ExponentialKernel(),
}
FLOAT_DTYPES = (np.float32, np.float64)


def _normalization_constant(kernel_name: str, bandwidth, sharing: str, n_features: int):
    if sharing not in {"per_class", "per_class_per_feature"}:
        return 1.0

    if sharing == "per_class":
        bandwidth_factor = np.power(bandwidth, -n_features)
    else:
        bandwidth_factor = 1.0 / np.prod(bandwidth, axis=1)

    if kernel_name == "gaussian":
        return np.power(2.0 * np.pi, -0.5 * n_features) * bandwidth_factor
    if kernel_name == "laplacian":
        return np.power(2.0, -n_features) * bandwidth_factor
    if kernel_name == "exponential":
        return (
            math.gamma(0.5 * n_features)
            / (2.0 * np.power(np.pi, 0.5 * n_features) * math.gamma(n_features))
            * bandwidth_factor
        )
    raise ValueError(f"Unsupported kernel for test helper: {kernel_name!r}")


def _make_bandwidth(sharing: str, dtype=np.float64):
    dtype = np.dtype(dtype)

    if sharing == "scalar":
        return dtype.type(0.75)
    if sharing == "per_feature":
        return np.array([0.5, 1.25], dtype=dtype)
    if sharing == "per_class":
        return np.array([0.5, 1.0, 1.5], dtype=dtype)
    if sharing == "per_class_per_feature":
        return np.array(
            [
                [0.5, 1.25],
                [1.0, 0.75],
                [1.5, 0.6],
            ],
            dtype=dtype,
        )
    raise ValueError(f"Unsupported sharing mode for test helper: {sharing!r}")


def _reference_kernel(kernel_name: str, X, W, bandwidth, sharing: str):
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    out = np.empty((X.shape[0], W.shape[0]), dtype=np.float64)
    n_features = X.shape[1]

    for i, x in enumerate(X):
        for j, w in enumerate(W):
            if sharing == "scalar":
                local_bandwidth = float(bandwidth)
            elif sharing == "per_feature":
                local_bandwidth = np.asarray(bandwidth, dtype=np.float64)
            elif sharing == "per_class":
                local_bandwidth = float(np.asarray(bandwidth, dtype=np.float64)[j])
            elif sharing == "per_class_per_feature":
                local_bandwidth = np.asarray(bandwidth, dtype=np.float64)[j]
            else:
                raise ValueError(f"Unsupported sharing mode for test helper: {sharing!r}")

            diff = x - w
            if kernel_name == "gaussian":
                if sharing in {"scalar", "per_class"}:
                    scaled_distance = np.dot(diff, diff) / (2.0 * (local_bandwidth ** 2))
                else:
                    scaled_distance = np.sum((diff ** 2) / (2.0 * (local_bandwidth ** 2)))
            elif kernel_name == "laplacian":
                if sharing in {"scalar", "per_class"}:
                    scaled_distance = np.abs(diff).sum() / local_bandwidth
                else:
                    scaled_distance = np.sum(np.abs(diff) / local_bandwidth)
            elif kernel_name == "exponential":
                if sharing in {"scalar", "per_class"}:
                    scaled_distance = np.linalg.norm(diff) / local_bandwidth
                else:
                    scaled_distance = np.sqrt(np.sum((diff / local_bandwidth) ** 2))
            else:
                raise ValueError(f"Unsupported kernel for test helper: {kernel_name!r}")

            normalization = 1.0
            if sharing in {"per_class", "per_class_per_feature"}:
                normalization = _normalization_constant(kernel_name, bandwidth, sharing, n_features)[j]

            out[i, j] = normalization * np.exp(-max(float(scaled_distance), 0.0))

    return out


def _assert_close_for_dtype(actual, expected, dtype):
    dtype = np.dtype(dtype)
    if dtype == np.float32:
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


class TestKernelMathematicalProperties:
    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize(
        "sharing",
        [
            "scalar",
            "per_feature",
            "per_class",
            "per_class_per_feature",
        ],
    )
    def test_matches_reference_implementation(self, kernel_name, dtype, sharing):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [2.0, -1.0]], dtype=dtype)
        W = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 2.0]], dtype=dtype)
        bandwidth = _make_bandwidth(sharing, dtype=dtype)

        expected = _reference_kernel(kernel_name, X, W, bandwidth, sharing)
        actual = kernel(X, W, bandwidth, sharing, normalized=False)

        _assert_close_for_dtype(actual, expected, dtype)
        assert actual.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize(
        "sharing",
        [
            "scalar",
            "per_feature",
            "per_class",
            "per_class_per_feature",
        ],
    )
    def test_identical_vectors_produce_expected_self_similarity(self, kernel_name, dtype, sharing):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [1.5, -0.5], [-1.0, 2.0]], dtype=dtype)
        bandwidth = _make_bandwidth(sharing, dtype=dtype)

        actual = kernel(X, X, bandwidth, sharing, normalized=False)

        expected_diag = np.ones(X.shape[0], dtype=np.float64)
        if sharing in {"per_class", "per_class_per_feature"}:
            expected_diag = _normalization_constant(kernel_name, bandwidth, sharing, X.shape[1])

        np.testing.assert_allclose(np.diag(actual), expected_diag, atol=1e-12)
        assert actual.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize("sharing", ["scalar", "per_feature"])
    def test_shared_bandwidth_kernels_are_symmetric_on_self_comparison(self, kernel_name, dtype, sharing):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [1.5, -0.5], [-1.0, 2.0]], dtype=dtype)
        bandwidth = _make_bandwidth(sharing, dtype=dtype)

        actual = kernel(X, X, bandwidth, sharing, normalized=False)

        np.testing.assert_allclose(actual, actual.T, rtol=1e-10, atol=1e-12)
        assert actual.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_similarity_decreases_with_distance_for_scalar_bandwidth(self, kernel_name, dtype):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 0.0]], dtype=dtype)
        W = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=dtype)

        actual = kernel(X, W, 1.0, "scalar", normalized=False)[0]

        assert actual[0] > actual[1] > actual[2]
        assert actual.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", ["gaussian", "exponential"])
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_normalized_scalar_matches_euclidean_formula_on_unit_vectors(self, kernel_name, dtype):
        kernel = KERNELS[kernel_name]
        X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        W = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=dtype)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        bandwidth = np.dtype(dtype).type(0.8)

        normalized = kernel(X, W, bandwidth, "scalar", normalized=True)
        euclidean = kernel(X, W, bandwidth, "scalar", normalized=False)

        _assert_close_for_dtype(normalized, euclidean, dtype)
        assert normalized.dtype == np.dtype(dtype)
        assert euclidean.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", ["gaussian", "exponential"])
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize("sharing", ["per_class", "per_class_per_feature"])
    def test_normalized_per_class_variants_match_euclidean_formula_on_unit_vectors(
        self,
        kernel_name,
        dtype,
        sharing,
    ):
        kernel = KERNELS[kernel_name]
        X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        W = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, -1.0]], dtype=dtype)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        bandwidth = _make_bandwidth(sharing, dtype=dtype)

        normalized = kernel(X, W, bandwidth, sharing, normalized=True)
        euclidean = kernel(X, W, bandwidth, sharing, normalized=False)

        _assert_close_for_dtype(normalized, euclidean, dtype)
        assert normalized.dtype == np.dtype(dtype)
        assert euclidean.dtype == np.dtype(dtype)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_per_class_per_feature_uses_its_own_bandwidth_row_for_three_classes(self, kernel_name, dtype):
        kernel = KERNELS[kernel_name]

        # One sample compared against three class prototypes with identical geometry.
        # The only thing that changes across columns is the per-class-per-feature bandwidth.
        X = np.array([[1.0, 2.0]], dtype=dtype)
        W = np.zeros((3, 2), dtype=dtype)
        bandwidth = np.array(
            [
                [1.0, 1.0],
                [2.0, 2.0],
                [0.5, 0.5],
            ],
            dtype=dtype,
        )

        actual = kernel(X, W, bandwidth, "per_class_per_feature", normalized=False)
        expected = _reference_kernel(
            kernel_name,
            X,
            W,
            bandwidth,
            "per_class_per_feature",
        )

        _assert_close_for_dtype(actual, expected, dtype)
        assert np.argmax(actual[0]) == np.argmax(expected[0])
        assert np.argmin(actual[0]) == np.argmin(expected[0])
        assert actual.dtype == np.dtype(dtype)


class TestKernelApiContract:
    @pytest.mark.parametrize("name", ["gaussian", "GAUSSIAN", "Gaussian"])
    def test_resolve_kernel_is_case_insensitive(self, name):
        assert isinstance(resolve_kernel(name), GaussianKernel)

    def test_resolve_kernel_rejects_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown kernel"):
            resolve_kernel("unknown")

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize(
        "bandwidth",
        [
            0.0,
            -1.0,
            np.array([0.5, 0.0]),
            np.array([0.5, -1.0]),
        ],
    )
    def test_rejects_non_positive_bandwidth(self, kernel_name, bandwidth):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [2.0, -1.0]], dtype=np.float64)
        W = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 2.0]], dtype=np.float64)

        with pytest.raises(ValueError, match="strictly positive"):
            kernel(X, W, bandwidth, "scalar", normalized=False)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    def test_rejects_unknown_bandwidth_sharing(self, kernel_name):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [2.0, -1.0]], dtype=np.float64)
        W = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 2.0]], dtype=np.float64)

        with pytest.raises(ValueError, match="Unknown bandwidth_sharing"):
            kernel(X, W, 0.75, "unsupported", normalized=False)

    @pytest.mark.parametrize("kernel_name", list(KERNELS))
    @pytest.mark.parametrize(
        ("sharing", "bandwidth"),
        [
            ("scalar", np.array([0.5, 1.0], dtype=np.float64)),
            ("per_feature", np.array([0.5, 1.0, 1.5], dtype=np.float64)),
            ("per_class", np.array([0.5, 1.0], dtype=np.float64)),
            (
                "per_class_per_feature",
                np.array([[0.5, 1.0], [1.0, 0.5]], dtype=np.float64),
            ),
        ],
    )
    def test_invalid_bandwidth_shapes_raise(self, kernel_name, sharing, bandwidth):
        kernel = KERNELS[kernel_name]
        X = np.array([[0.0, 1.0], [2.0, -1.0]], dtype=np.float64)
        W = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 2.0]], dtype=np.float64)

        with pytest.raises(ValueError):
            kernel(X, W, bandwidth, sharing, normalized=False)
