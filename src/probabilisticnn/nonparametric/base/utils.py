import numpy as np

from probabilisticnn.nonparametric.base.types import Backend, BandwidthSharing, ComputeDtype, Matrix, Vector


def normalize_l2(X: Matrix) -> Matrix:
    """Normalize each sample to unit L2 norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return X / norms


def cast_to_dtype(
    X: np.ndarray | np.generic | float | int,
    dtype: ComputeDtype,
) -> np.ndarray | np.floating:
    """Cast arrays or scalars to a specified floating dtype."""

    if dtype == "auto":
        arr = np.asarray(X)

        if isinstance(arr, np.ndarray):
            if arr.dtype == np.float32 or arr.dtype == np.float64:
                if not arr.flags.c_contiguous:
                    arr = np.ascontiguousarray(arr)
                return arr

            arr = np.asarray(arr, dtype=np.float64)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            return arr

        return np.float64(arr)

    if dtype == "float64":
        target_dtype = np.float64
    elif dtype == "float32":
        target_dtype = np.float32
    else:
        raise ValueError(f"Invalid dtype={dtype!r}. Supported: 'float64', 'float32'.")

    if isinstance(X, np.ndarray):
        X = np.asarray(X, dtype=target_dtype)
        if not X.flags.c_contiguous:
            X = np.ascontiguousarray(X)
        return X

    if np.isscalar(X):
        return target_dtype(X)

    raise TypeError("cast_to_dtype supports numpy arrays and scalar numeric values.")


def as_bandwidth_array(
    bandwidth: float | Matrix | Vector,
    dtype: np.dtype | None = None,
) -> np.floating | Matrix:
    """Return scalar bandwidths as scalars and vector bandwidths as arrays."""
    arr = np.asarray(bandwidth, dtype=dtype)
    if arr.ndim == 0:
        return arr[()]
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr


_LOG_GRAD_BYTES_TARGET = 256 * 1024 * 1024  # 256 MB


def _log_grad_block_size(n_samples: int, n_patterns: int, n_features: int, itemsize: int = 8) -> int:
    """Row block size that keeps a (block, n_patterns, n_features) chunk under 256 MB."""
    elements = max(1, _LOG_GRAD_BYTES_TARGET // (n_patterns * n_features * itemsize))
    return min(elements, n_samples)


def pattern_block_size(
    n_patterns: int,
    n_features: int,
    bandwidth_sharing: BandwidthSharing,
) -> int:
    if n_patterns <= 128:
        return n_patterns

    target_work = 65536

    if bandwidth_sharing == "per_class_per_feature":
        target_work //= 2
    elif bandwidth_sharing == "scalar":
        target_work *= 2

    block = target_work // max(n_features, 1)

    ladder = (64, 128, 256, 512, 1024)
    block = max(64, min(block, 1024))

    block = max(v for v in ladder if v <= block)
    return min(block, n_patterns)


def validate_backend(backend: Backend) -> None:
    if backend not in {"numpy", "numba"}:
        raise ValueError(f"Unknown backend={backend!r}. Available: 'numpy', 'numba'.")
    if backend == "numba":
        try:
            from probabilisticnn.nonparametric.numba_backend import pnn_jit_inference, grnn_jit_inference
        except ImportError as exc:
            raise ImportError(
                "Numba backend is not available. Install it with "
                "`pip install probabilisticnn[numba]`. "
                f"Original import error: {exc}"
            ) from exc
