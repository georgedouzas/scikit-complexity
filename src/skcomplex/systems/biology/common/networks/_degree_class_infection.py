"""Define the infection of the degree classes of a network in heterogeneous mean field."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from .....core.components.interactions import Interaction
from .....core.components.laws import RateLaw
from .....core.components.laws.utils import reduction
from .....core.errors import ValidationError
from .....core.types import PerMember, Role

COMPARTMENTS = ('sis', 'sir')


class DegreeClassInfectionInteraction(Interaction):
    """Infection of the degree classes of an uncorrelated network, in heterogeneous mean field.

    A susceptible node of degree `k` meets an infected neighbour through one of its `k` edges, and an edge ends at a
    node of degree `k'` with the probability `k' P(k') / <k>`. Under `'sis'` the classes hold the infected density
    `rho`, and `d rho_k / dt = beta k (1 - rho_k) Theta` with `Theta = sum_k' k' P(k') rho_k' / <k>`. Under `'sir'`
    they hold the densities `s` and `i`, an infected neighbour of degree `k'` has `k' - 1` contacts left to infect
    through, and `d i_k / dt = -d s_k / dt = beta k s_k sum_k' (k' - 1) P(k') i_k' / <k>`. The degree `k` and its
    probability `P` are one value per class.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of degree classes.

        beta:
            The rate of transmission along one edge.

        k:
            The degree of every class.

        P:
            The probability `P(k)` of the degree of every class.

        compartments:
            `'sis'` for classes that hold `rho`, or `'sir'` for classes that hold `s` and `i`.

    Raises:
        ValidationError:
            The compartments are unknown.

    Examples:
        >>> from skcomplex.systems.biology.common.networks import DegreeClassInfectionInteraction
        >>> DegreeClassInfectionInteraction('infection', target='network', k=[1.0, 2.0], P=[0.5, 0.5]).compartments
        'sis'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        P: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        compartments: str = 'sis',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.k = k
        self.P = P
        self.compartments = compartments

    def _check(self) -> None:
        """Raise an error for unknown compartments.

        Raises:
            ValidationError:
                The compartments are unknown.
        """
        super()._check()
        if self.compartments not in COMPARTMENTS:
            error_msg = (
                f'The compartments of {type(self).__name__} {self.label!r} are {self.compartments!r}. Use one of '
                f'{", ".join(COMPARTMENTS)}.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the infection of every degree class by the classes its edges end at.

        Args:
            context:
                The namespace of the classes and the parameters.
        """
        super()._prepare(context)
        member = context.target
        weight = context.k * context.P
        if self.compartments == 'sis':
            share = reduction(weight * member.rho, over=member) / reduction(weight, over=member)
            self.laws_ = [RateLaw(member.rho, context.beta * context.k * (1 - member.rho) * share)]
            return
        share = reduction(weight * (context.k - 1) * member.i / context.k, over=member) / reduction(weight, over=member)
        infection = context.beta * context.k * member.s * share
        self.laws_ = [RateLaw(member.i, infection), RateLaw(member.s, -infection)]
