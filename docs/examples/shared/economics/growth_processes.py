"""The firms of Gibrat growth and the size observables that several growth processes share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.solvers import SystemView
from skcomplex.errors import ValidationError
from skcomplex.types import Observable, Role


class GibratFirmView(AgentViewProtocol, Protocol):
    """Firm of Gibrat's process as the rules see it, with its size `x` and its `previous` size."""

    x: float
    previous: float


class GibratFirmElement(Element):
    """Firm whose size is multiplied every step by a normal growth factor.

    The factor is independent, `x = lambda x`.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial size.

        previous:
            The size before the last step.

        n_members:
            The number of members, or `None` for one.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        x: object = 100.0,
        previous: object = 100.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.previous = previous


class GibratGrowthInteraction(Interaction):
    """Growth of the sizes of firms by independent random factors, `x = lambda x`.

    Every step every firm first keeps its size as `previous`, and then multiplies it by a factor drawn from a normal
    distribution of mean `mu` and deviation `sigma`. With `factors`, the factor is drawn from them instead, each with
    its weight, and `mu` and `sigma` are unused.

    Args:
        label:
            The label of the interaction.

        target:
            The firms, with their sizes `x` and `previous`.

        mu:
            The mean of the normal growth factor.

        sigma:
            The standard deviation of the normal growth factor.

        factors:
            The values of a discrete law of the factor, or `None` for the normal law.

        weights:
            The probabilities of the factors, which sum to 1, or `None` for equal probabilities.

    Raises:
        ValidationError:
            The weights come without factors, differ in number from them, are negative, or do not sum to 1.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'firms',
        mu: float = 1.02,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        factors: tuple[float, ...] | None = None,
        weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.sigma = sigma
        self.factors = factors
        self.weights = weights

    def _check(self) -> None:
        """Raise an error for weights that are no discrete law of the factors.

        Raises:
            ValidationError:
                The weights come without factors, differ in number from them, are negative, or do not sum to 1.
        """
        super()._check()
        if self.weights is None:
            return
        if self.factors is None or len(self.weights) != len(self.factors):
            error_msg = f'The weights of {self.label!r} are {self.weights!r}. Give one weight per factor of `factors`.'
            raise ValidationError(error_msg)
        weights = np.asarray(self.weights, dtype=float)
        if (weights < 0).any() or not np.isclose(weights.sum(), 1):
            error_msg = f'The weights of {self.label!r} are {self.weights!r}. Give nonnegative weights that sum to 1.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the memory of the sizes and their growth as the rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context, update=self._remember),
            DynamicLaw(target=context, update=self._grow),
        ]

    def _remember(self, system: SystemView) -> None:
        """Keep the size of every firm as its previous size."""
        for firm in cast(list[GibratFirmView], system.get_agents('target')):
            firm.previous = firm.x

    def _grow(self, system: SystemView) -> None:
        """Multiply the size of every firm by a growth factor of the normal or the discrete law."""
        firms = cast(list[GibratFirmView], system.get_agents('target'))
        if self.factors is None:
            mu, sigma = system.get_parameter('mu'), system.get_parameter('sigma')
            factors = [float(system.random_state.normal(mu, sigma)) for _ in firms]
        else:
            factors = system.random_state.choice(self.factors, size=len(firms), p=self.weights).tolist()
        sizes = [firm.x * factor for firm, factor in zip(firms, factors, strict=True)]
        for firm, size in zip(firms, sizes, strict=True):
            firm.x = size


def _get_size_observables() -> list[Observable]:
    """Return the mean and the largest size of the firms."""
    return [
        Observable('mean_size', group='firms', variable='x'),
        Observable('max_size', group='firms', kind='max', variable='x'),
    ]


OBSERVABLES = tuple(_get_size_observables())


__all__: list[str] = [
    'OBSERVABLES',
    'GibratFirmElement',
    'GibratFirmView',
    'GibratGrowthInteraction',
]
