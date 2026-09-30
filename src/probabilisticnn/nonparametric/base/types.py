"""Type aliases for the nonparametric submodule.

Reuses the package-wide numeric aliases from :mod:`probabilisticnn.types` and
adds ``Literal`` aliases for the string-enum parameters accepted throughout
``nonparametric`` (kernel names, bandwidth sharing modes, backends, ...).
"""

import numpy as np
from collections.abc import Callable
from typing import Literal

from probabilisticnn.types import AnyFloat, Matrix, Vector, IntVector

__all__ = [
    "AnyFloat",
    "Matrix",
    "Vector",
    "IntVector",
    "KernelCallable",
    "KernelName",
    "BandwidthSharing",
    "Backend",
    "ComputeDtype",
    "SolverName",
    "PNNLossName",
    "GRNNLossName",
]


type KernelName = Literal["gaussian", "laplacian", "exponential"]

type BandwidthSharing = Literal[
    "scalar",
    "per_feature",
    "per_class",
    "per_class_per_feature",
]

type Backend = Literal["numpy", "numba"]

type ComputeDtype = Literal["auto", "float32", "float64"]

type SolverName = Literal[
    "auto",
    "lbfgs",
    "l_bfgs_b",
    "bfgs",
    "cg",
    "newton_cg",
    "slsqp",
    "tnc",
    "nelder_mead",
    "powell",
    "cobyla",
    "cobyqa",
]

type PNNLossName = Literal[
    "log_likelihood_ratio",
    "correct_class_probability",
    "bce",
    "cross_entropy",
]

type GRNNLossName = Literal["mse", "mae", "huber"]


KernelCallable = Callable[
    [
        np.ndarray,  # X
        np.ndarray,  # W
        np.ndarray,  # bandwidth
        str,  # bandwidth_sharing
        bool,  # normalized
    ],
    np.ndarray,
]
