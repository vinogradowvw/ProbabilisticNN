"""Base utilities, kernels, and optimization helpers."""

__all__ = [
    "BandwidthOptimizer",
    "KERNEL_REGISTRY",
    "KernelCallable",
    "normalize_l2",
]


def __getattr__(name):
    if name in {"KERNEL_REGISTRY"}:
        from probabilisticnn.nonparametric.base.kernels import KERNEL_REGISTRY

        exports = {
            "KERNEL_REGISTRY": KERNEL_REGISTRY,
        }
        return exports[name]

    if name == "BandwidthOptimizer":
        from probabilisticnn.nonparametric.base.optim import BandwidthOptimizer

        return BandwidthOptimizer

    if name == "KernelCallable":
        from probabilisticnn.nonparametric.base.types import KernelCallable

        return KernelCallable

    if name == "normalize_l2":
        from probabilisticnn.nonparametric.base.utils import normalize_l2

        return normalize_l2

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
