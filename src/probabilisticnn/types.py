"""Shared numpy-array type aliases used across the package's submodules."""

from collections.abc import Callable
from numpy import ndarray, floating, integer, dtype
from typing import Any


type AnyFloat = dtype[floating[Any]]

type AnyInt = dtype[integer[Any]]

type Matrix = ndarray[tuple[Any, Any], AnyFloat]

type Vector = ndarray[tuple[Any], AnyFloat]

type IntVector = ndarray[tuple[Any], AnyInt]



# ------------------------------------------------------------------------------
# Filtering - specific types
# ------------------------------------------------------------------------------

type TimeDependantMatrix = Callable[[AnyFloat | None, AnyFloat | None], Matrix]

# Non-linear dynamic model functions and measurement model functions
type FilterModelFunction = Callable[[Vector, AnyFloat | None, AnyFloat | None], Vector]
type FilterModelJacobian = Callable[[Vector, AnyFloat | None, AnyFloat | None], Matrix]
type FilterModelHessian = FilterModelJacobian