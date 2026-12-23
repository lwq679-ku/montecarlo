# Monte Carlo Uncertainty Propagation Package

## Why this exists

This package simplifies the uncertainty of propagation using Monte Carlo
simulations. Users can define uncertain inputs, evaluate functions and 
investigate the output distributions.

Because of the class-based design it is possible to introduce new
distributions without making any changes to the propagation function.

## Installation

Clone the repository and install the package in your conda environment:

```bash
git clone https://github.com/lwq679-ku/montecarlo.git
cd montecarlo
conda activate datf
python -m pip install -e .
```

## Main API

The RandomInput class defines the common structure for inputs.
Where each input has a sample(rng) method that gives one value.

The package has the following classes:

- Constant(value): Returns a fixed value.
- Empirical(values): Samples from observations with replacement.
- Model(function): Samples using a user-defined function.
- Normal(mean, std): Samples from a normal distribution.
- Uniform(low, high): Samples from a uniform distribution.
- Poisson(lam): Samples from a Poisson distribution.

The propagate(rng, inputs, f, n_samples) function samples the
inputs repeatedly, then evaluates the function f and returns the
simulated results as a NumPy array.

## Minimal Example

```python
import numpy as np
from montecarlo import Normal, Constant, propagate

rng = np.random.default_rng(42)

inputs = [
    Normal(10.0, 1.0),
    Constant(5.0)
]

def add(x: float, y: float) -> float:
    """Returns the sum of two values."""
    return x + y

results = propagate(rng, inputs, add, 10000)

print("Mean:", np.mean(results))
print("Standard deviation:", np.std(results))
```

The expected mean is approximately 15 and the expected standard
deviation is approximately 1.