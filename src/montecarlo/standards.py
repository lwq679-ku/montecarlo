import numpy as np
from .kinds import RandomInput


class Normal(RandomInput):
    """Represents a normal distribution."""

    def __init__(self, mean: float, std: float) -> None:
        """Stores the mean and the standard deviation."""
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        """Draws one normally distributed value."""
        return rng.normal(self.mean, self.std)


class Uniform(RandomInput):
    """Represents a uniform distribution."""

    def __init__(self, low: float, high: float) -> None:
        """Stores the lower and the upper bounds."""
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        """Draws one uniformly distributed value."""
        return rng.uniform(self.low, self.high)


class Poisson(RandomInput):
    """Represents a Poisson distribution."""

    def __init__(self, lam: float) -> None:
        """Stores the expected number of events."""
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> int:
        """Draws one Poisson-distributed value."""
        return int(rng.poisson(self.lam))