"""Type aliases for the filtering submodule.

Re-exports the package-wide numeric aliases from :mod:`probabilisticnn.types`
so existing imports of ``probabilisticnn.filtering.types`` keep working.
"""

from probabilisticnn.types import AnyFloat, Matrix, Vector, TimeDependantMatrix

__all__ = [
    "AnyFloat",
    "Matrix",
    "Vector",
    "TimeDependantMatrix",
]
