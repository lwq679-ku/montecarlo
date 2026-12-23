from collections.abc import Callable
from typing import Any
import numpy as np
from .kinds import RandomInput


def propagate(
    rng: np.random.Generator,
    inputs: list[RandomInput],
    f: Callable[..., Any],
    n_samples: int
) -> np.ndarray:
    """Propagates the uncertain inputs using Monte Carlo sampling.

    Args:
        rng: Random number generator.
        inputs: A list of random input objects.
        f: A function to evaluate using the sampled inputs.
        n_samples: Number of simulations.

    Returns:
        An array that contains the simulated output values.
    """
    results = []

    for _ in range(n_samples):
        sampled_inputs = [variable.sample(rng) for variable in inputs]
        results.append(f(*sampled_inputs))

    return np.asarray(results)