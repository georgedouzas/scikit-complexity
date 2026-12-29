"""Define replicator dynamics.

Every share of a group grows by its fitness above the mean fitness.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Role


class ReplicatorInteraction(Interaction):
    """Replicator equation of the shares of a group, with a fitness `f`.

    The shares follow `dx_i/dt = x_i (f_i - sum_j x_j f_j)`.

    Every member of the group holds the share of a type, such as a strategy or a molecule. Its share grows with its
    fitness above the mean fitness of the group, so the total of the shares stays constant.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of types.

        fitness:
            The function of the namespace that returns the fitness of a member, such as
            `lambda s: reduction(s.get_value('types.x'), weights=payoff)` for the payoff of a strategy against the
            others in the group `'types'`.

        state:
            The name of the state of the members that holds the share.

    Raises:
        ValidationError:
            The fitness is not callable, raised by `prepare`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        fitness: Callable[[SimpleNamespace], object] | None = None,
        state: str = 'x',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.fitness = fitness

    def _check_fitness(self) -> None:
        """Raise an error for a fitness that is not callable.

        It is the hook a subclass that derives its fitness overrides.
        """
        if not callable(self.fitness):
            error_msg = f'The fitness of {self.label!r} is {self.fitness!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a state, functions, or a fitness the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or the fitness is not callable.
        """
        super()._check()
        self._check_fitness()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(f'{self.target}.{self.state}'), rate=self._get_rate(context)),
        ]

    def _get_fitness(self, namespace: SimpleNamespace) -> Expression:
        """Return the fitness of a member.

        It is the hook a subclass overrides to derive it from its constants.
        """
        fitness = self.fitness
        if fitness is None:
            error_msg = f'The fitness of {self.label!r} is missing. Give a function of the namespace.'
            raise ValidationError(error_msg)
        value: Expression = fitness(namespace)
        return value

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the replicator rate `x_i (f_i - sum_j x_j f_j)`.

        Args:
            namespace:
                The view of the interaction, which reads the values of the target by path.

        Returns:
            rate:
                The rate of the share.
        """
        share = namespace.get_value(f'{self.target}.{self.state}')

        fitness = self._get_fitness(namespace)
        rate: Expression = share * (fitness - reduction(share * fitness))
        return rate
