"""Define exponential growth of a population.

The population grows at a constant per capita rate.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression

from shared.biology.populations._growth import GrowthInteraction
from skcomplex.core.types import Role


class ExponentialGrowthInteraction(GrowthInteraction):
    """Growth at a constant per capita rate, `dx/dt = r x`.

    It is the exponential form of a growth without harvest.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or group whose population grows.

        r:
            The per capita growth rate, negative for decay.

        state:
            The name of the state of the target that holds the population.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: float = 1.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label, target=target, r=r, form='exponential', state=state)

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the growth `r x`, with no harvest.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the namespace of the target.

        Returns:
            rate:
                The rate of the population.
        """
        return self._get_growth(namespace)
