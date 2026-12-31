[![PyPI Downloads](https://static.pepy.tech/personalized-badge/probabilisticnn?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/probabilisticnn)
# ProbabilisticNN

`ProbabilisticNN` is a Python library for Probabilistic Neural Networks and General Regression Neural Networks with an sklearn-like interface.

At the current stage, the library is published on TestPyPI and supports:

- `PNN` for classification;
- `AdaptivePNN` with kernel bandwidth parameter tuning;
- `GRNN` for regression;
- `AdaptiveGRNN` with kernel bandwidth optimization;
- `KalmanFilter`, `ExtendedKalmanFilter` and `ParticleFilter` for state estimation in linear and non-linear state-space models;
- execution using the standard `numpy` implementation;
- accelerated inference via `numba`.

## Main Features

- sklearn-like interface: `fit`, `predict`, `predict_proba`;
- several kernel functions:
  - `gaussian`;
  - `laplacian`;
  - `exponential`;
- several kernel bandwidth parameterization schemes for `AdaptivePNN`:
  - `per_feature`;
  - `per_class`;
  - `per_class_per_feature`;
- accelerated `numba` backend for the computationally heavy part of inference;
- testing via `pytest` and `tox`.

## Requirements

- Python `3.12+`
- `numpy`
- `scipy`
- `scikit-learn`

For the accelerated backend, `numba` is additionally required.

## Installation

For regular usage without `numba`:

```bash
python -m pip install ProbabilisticNN
```

For installation with the `numba` backend:

```bash
python -m pip install "ProbabilisticNN[numba]"
```

For development and testing:

```bash
python -m pip install "ProbabilisticNN[dev]"
```

### Local Installation from the Repository

This requires `setuptools`.

```bash
python -m build
python -m pip install -e ".[dev]"
```

## Quick Start

### Classification with `PNN`

```python
import numpy as np

from probabilisticnn.nonparametric.pnn import PNN

X_train = np.array([
    [0.0, 0.0],
    [0.0, 0.2],
    [1.0, 1.0],
    [1.0, 1.2],
])
y_train = np.array(["class_a", "class_a", "class_b", "class_b"])

X_test = np.array([
    [0.0, 0.1],
    [1.0, 1.1],
])

model = PNN(
    bandwidth=0.25,
    kernel="gaussian",
    normalize=False,
)

model.fit(X_train, y_train)

labels = model.predict(X_test)
proba = model.predict_proba(X_test)

print(labels)
print(proba)
```

### Classification with `AdaptivePNN`

```python
import numpy as np

from probabilisticnn.nonparametric.pnn import AdaptivePNN

X_train = np.array([
    [0.0, 0.0],
    [0.0, 0.2],
    [1.0, 1.0],
    [1.0, 1.2],
])
y_train = np.array([0, 0, 1, 1])

model = AdaptivePNN(
    kernel="gaussian",
    bandwidth_sharing="per_feature",
    loss="correct_class_probability",
    solver="auto",
    normalize=False,
)

model.fit(X_train, y_train)

print(model.predict(X_train))
print(model.predict_proba(X_train))
print(model.bandwidth_)
```

### Regression with `GRNN`

```python
import numpy as np

from probabilisticnn.nonparametric.grnn import GRNN

X_train = np.array([
    [0.0, 0.0],
    [0.0, 0.2],
    [1.0, 1.0],
    [1.0, 1.2],
])
y_train = np.array([1.0, 1.1, 3.0, 3.1])

X_test = np.array([
    [0.0, 0.1],
    [1.0, 1.1],
])

model = GRNN(
    bandwidth=0.5,
    kernel="gaussian",
    normalize=False,
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

print(pred)
```

### Regression with `AdaptiveGRNN`

```python
import numpy as np

from probabilisticnn.nonparametric.grnn import AdaptiveGRNN

X_train = np.array([
    [0.0, 0.0],
    [0.0, 0.2],
    [1.0, 1.0],
    [1.0, 1.2],
])
y_train = np.array([1.0, 1.1, 3.0, 3.1])

model = AdaptiveGRNN(
    kernel="gaussian",
    loss="mse",
    solver="auto",
    normalize=False,
)

model.fit(X_train, y_train)

print(model.predict(X_train))
print(model.bandwidth_)
```

### State estimation with `KalmanFilter`

Track position and velocity from noisy position measurements (constant-velocity model):

```python
import numpy as np

from probabilisticnn.filtering.KalmanFilter import KalmanFilter

A = np.array([[1.0, 1.0],    # x_k = A x_{k-1} + q,  q ~ N(0, Q)
              [0.0, 1.0]])
H = np.array([[1.0, 0.0]])   # y_k = H x_k + r,      r ~ N(0, R)

kf = KalmanFilter(
    Q0=0.01 * np.eye(2),
    R0=np.array([[1.0]]),
    m0=np.zeros(2),
    P0=np.eye(2),
    A=A,
    H=H,
)

y = np.array([[0.9], [2.1], [2.9], [4.2], [5.0]])  # (n_measurements, measurement_size)
kf.fit(y)                                           # filter the measurements y_1..y_5

m, P = kf.predict(np.array([[6.1], [6.8]]))         # continue filtering with new measurements
print(m.shape, P.shape)                             # (2, 2) (2, 2, 2)
```

### Non-linear models with `ExtendedKalmanFilter` and `ParticleFilter`

```python
import numpy as np
from scipy.stats import multivariate_normal

from probabilisticnn.filtering.ExtendedKalmanFilter import ExtendedKalmanFilter
from probabilisticnn.filtering.ParticleFilter import ParticleFilter


def f(x, t, dt):  # dynamic model
    return 0.5 * x + 25 * x / (1 + x**2) + 8 * np.cos(1.2 * t)


def h(x, t, dt):  # measurement model
    return x**2 / 20


y = np.array([[0.4], [3.1], [1.2], [0.2]])
t = np.array([1.0, 2.0, 3.0, 4.0])  # measurement times, optional

ekf = ExtendedKalmanFilter(Q0=np.eye(1), R0=np.eye(1), m0=np.zeros(1), P0=np.eye(1), f=f, h=h)
ekf.fit(y, t=t)

pf = ParticleFilter(
    x_noise=multivariate_normal, x_noise_params={"cov": np.eye(1)},  # process noise
    y_noise=multivariate_normal, y_noise_params={"cov": np.eye(1)},  # measurement noise
    x0=np.zeros(1), f=f, h=h, N_particles=1000,
)
pf.fit(y, t=t)
```

`ExtendedKalmanFilter` computes the jacobians of `f` and `h` numerically unless `Fx` and `Hx` are given.
`ParticleFilter` calls `f` and `h` with all particles at once, so they must accept an array of shape `(N_particles, state_size)`.
Its noise can be any `scipy.stats` distribution with `rvs` and `logpdf`, given together with a dict of its parameters.

## Acceleration with `numba`

For `PNN`, `AdaptivePNN`, `GRNN`, and `AdaptiveGRNN`, you can choose:

- `backend="numpy"` — the main option;
- `backend="numba"` — the accelerated option.

Example:

```python
from probabilisticnn.nonparametric.pnn import PNN

model = PNN(
    bandwidth=0.25,
    kernel="gaussian",
    backend="numba",
    normalize=False,
)
```

Important:

- the first `predict` call for the `numba` branch may be slower because of JIT compilation;
- the main speed gain is achieved during the computation of kernel function values;
- if `numba` is not installed, the `numba` backend will be unavailable.

## Public Interface

Models should be imported like this:

```python
from probabilisticnn.nonparametric.pnn import PNN, AdaptivePNN
from probabilisticnn.nonparametric.grnn import GRNN, AdaptiveGRNN

from probabilisticnn.filtering.KalmanFilter import KalmanFilter
from probabilisticnn.filtering.ExtendedKalmanFilter import ExtendedKalmanFilter
from probabilisticnn.filtering.ParticleFilter import ParticleFilter
```

## Model Parameters

### `PNN`

Main parameters:

- `bandwidth` — fixed kernel bandwidth;
- `kernel` — kernel type;
- `losses` — class weighting scheme / misclassification cost for classes;
- `normalize` — whether to use L2 normalization of inputs;
- `backend` — `numpy` or `numba`;
- `compute_dtype` — `auto`, `float32`, `float64`.

### `AdaptivePNN`

Additionally supports:

- `loss` — optimization objective function;
- `bandwidth_sharing` — method for defining bandwidth parameters;
- `max_iter` — maximum number of optimization steps;
- `solver` — optimization method;
- `solver_options` — additional optimizer parameters.

### `GRNN`

Main parameters:

- `bandwidth`;
- `kernel`;
- `backend`;
- `compute_dtype`;
- `normalize`.

### `AdaptiveGRNN`

Additionally supports:

- `loss` — loss function for regression;
- `max_iter`;
- `solver`;
- `solver_options`;
- `normalize`.

`AdaptiveGRNN` optimizes the kernel bandwidth using the `per_feature` scheme.

### Filters: `KalmanFilter`, `ExtendedKalmanFilter`, `ParticleFilter`

Common interface:

- `fit(X, t=None)` — filter the measurements `X` of shape `(n_measurements, measurement_size)` from the initial state;
- `predict(X, t=None)` — continue filtering from the current state; returns the state means `(n, state_size)`
  and covariances `(n, state_size, state_size)` after each measurement;
- `filter_prediction(t=None, dt=None)` — move the state forward in time without a measurement (forecast, missing data);
- `filter_update(y)` — condition the state on a measurement `y` taken at the current time;
- `filter_step(y, t=None, dt=None)` — prediction followed by update.

Time:

- `t` — measurement times, strictly increasing; by default `t0 + 1, t0 + 2, ...`, and `predict` continues from the last processed time `t_`;
- `t0` — time of the initial state (default `0`);
- model functions and time-dependent matrices are called with the time of the step and the time since the previous step:
  `f(x, t, dt)`, `h(x, t, dt)`, `A(t, dt)`, `H(t, dt)`, `Q(t, dt)`, `R(t, dt)`.
  `A`, `H`, `Q`, `R` can also be constant matrices.

Model parameters:

- `KalmanFilter` — `A`, `H` (dynamic and measurement matrices), `Q0`, `R0` (noise covariances), `m0`, `P0` (initial state);
- `ExtendedKalmanFilter` — `f`, `h` (model functions), optional `Fx`, `Hx` (their jacobians), `Q0`, `R0`, `m0`, `P0`;
- `ParticleFilter` — `f`, `h`, `Q`, `R`, `x0` (initial state), `N_particles`.

## Testing

Preferred way to run tests:

```bash
tox
```

Or run a specific test file:

```bash
pytest tests/test_pnn.py
```

Since the tests import the installed package, it is most convenient to run them in a prepared environment after installing the dependencies.

## Performance

The repository contains separate materials for measuring performance:

- [benchmarks/inference_bemchmarks.py](benchmarks/inference_bemchmarks.py)
- [benchmarks/benchmarking.ipynb](benchmarks/benchmarking.ipynb)

## Examples

An additional usage example is located at:

- [examples/basic_usage.ipynb](examples/basic_usage.ipynb)

## License

The project is distributed under the MIT license. See the [LICENCE](LICENCE) file.
