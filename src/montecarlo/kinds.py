from collections.abc import Callable, Iterable
from typing import Any
import numpy as np


class RandomInput:
    """Base class for representing the random inputs."""

    def sample(self, rng: np.random.Generator) -> Any:
        """Generate one sample from the input."""
        raise NotImplementedError

class Constant(RandomInput):
    """Represents an input that has a fixed value."""

    def __init__(self, value: Any) -> None:
        """Stores the constant value."""
        self.value = value

    def sample(self, rng: np.random.Generator) -> Any:
        """Return the constant value."""
        return self.value


class Empirical(RandomInput):
    """Represents an input based the observed values."""

    def __init__(self, values: Iterable[Any]) -> None:
        """Store the provided observations."""
        self.values = list(values)

        if not self.values:
            raise ValueError("No observations provided")

    def sample(self, rng: np.random.Generator) -> Any:
        """Randomly selects one observation with replacement."""
        index = rng.integers(len(self.values))
        return self.values[index]


class Model(RandomInput):
    """Represents an input that is defined by a function."""

    def __init__(
        self,
        model: Callable[[np.random.Generator], Any]
    ) -> None:
        """Stores the given model function."""
        self.model = model

    def sample(self, rng: np.random.Generator) -> Any:
        """Generates a sample by using the model function."""
        return self.model(rng)