import numpy as np
from collections.abc import Callable



def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    f: Callable[..., np.ndarray],
    n_samples: int
) -> np.ndarray:
    """Propagate uncertain inputs through a function using Monte Carlo sampling.

    Args:
        rng: Random number generator used for sampling.
        inputs: List of tuples describing the input distributions
            and their parameters.
        f: Function that evaluates the sampled inputs using NumPy arrays.
        n_samples: Number of samples to generate for each input.

    Returns:
        An array containing the propagated output values.

    Raises:
        ValueError: If an unsupported distribution type is given.
    """
    sampled_inputs = []

    for distribution in inputs:
        distribution_type = distribution[0]

        if distribution_type == "constant":
            samples = np.full(n_samples, distribution[1])

        elif distribution_type == "normal":
            samples = rng.normal(
                distribution[1],
                distribution[2],
                size=n_samples
            )

        elif distribution_type == "poisson":
            samples = rng.poisson(
                distribution[1],
                size=n_samples
            )

        elif distribution_type == "empirical":
            samples = rng.choice(
                distribution[1],
                size=n_samples,
                replace=True
            )

        elif distribution_type == "uniform":
            samples = rng.uniform(
                distribution[1],
                distribution[2],
                size=n_samples
                    )

        else:
            raise ValueError(
                f"Unknown distribution: {distribution_type}"
            )

        sampled_inputs.append(samples)

    return np.asarray(f(*sampled_inputs))