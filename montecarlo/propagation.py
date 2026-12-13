import numpy as np
from collections.abc import Callable



def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    f: Callable[..., np.ndarray],
    n_samples: int
) -> np.ndarray:
    """Propagate uncertain inputs with a function using Monte Carlo sampling.

    Args:
        rng: Random number generator that is used for sampling.
        inputs: A list of tuples that describe the input distributions
            and their parameters.
        f: A function that evaluates the inputs using NumPy arrays.
        n_samples: The number of samples that are generated for each input.

    Returns:
        An array that contains the propagated output values.

    Raises:
        ValueError: If a distribution type that is not recognized is given.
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