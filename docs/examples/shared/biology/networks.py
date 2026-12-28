"""Network realizations shared by the biology packages.

They cover weighted edges, infected hosts, degree classes, and Boolean nodes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from sage.symbolic.expression import Expression

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, neighbors, reduction, where
from skcomplex.components.spaces import BaseSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction
from skcomplex.types import Array, PerMember, Role


class BooleanNodeElement(Element):
    """Node of a Boolean network, a gene or protein that is on or off.

    Args:
        label:
            The label of the node.

        x:
            The initial value, 0 or 1.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0,
    ) -> None:
        super().__init__(label)
        self.x = x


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
    """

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
                The namespace of the classes and the constants.
        """
        super()._prepare(context)
        member = context.get_value(self.target)
        weight = context.get_value('k') * context.get_value('P')
        if self.compartments == 'sis':
            share = reduction(weight * member.rho, over=member) / reduction(weight, over=member)
            self.laws_ = [
                DynamicLaw(
                    target=member.rho,
                    rate=context.get_value('beta') * context.get_value('k') * (1 - member.rho) * share,
                ),
            ]
            return
        share = reduction(
            weight * (context.get_value('k') - 1) * member.i / context.get_value('k'),
            over=member,
        ) / reduction(weight, over=member)
        infection = context.get_value('beta') * context.get_value('k') * member.s * share
        self.laws_ = [DynamicLaw(target=member.i, rate=infection), DynamicLaw(target=member.s, rate=-infection)]


class EdgeDrawInteraction(Interaction):
    """First draw of the weight of every new edge of a network.

    The weights of the other edges drift at random.

    Every step of discrete time an edge marked `fresh` draws its weight uniformly from `[low, high]` and loses its mark,
    and every other edge adds `noise` times a standard normal draw to its weight, or keeps it without noise.

    Args:
        label:
            The label of the interaction.

        among:
            The path of the group on the nodes of the network. The weight and the mark are values of the group on its
            edges.

        noise:
            The standard deviation of the drift of a weight in a step, 0 for none.

        low:
            The least weight of a new edge.

        high:
            The largest weight of a new edge.

        state:
            The name of the state of the edges that holds the weight.

        along:
            The edges the laws run on, `'edges'` for the edges of the network the group lives on, of the layer of
            `along_params`.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        low: float = -1.0,
        high: float = 1.0,
        state: str = 'w',
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.noise = noise
        self.low = low
        self.high = high
        self.state = state

    def _get_name(self, draw: str) -> str:
        """Return the name of a random draw of the interaction."""
        return re.sub(r'\W', '_', f'{draw}_{self.label}')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw or the drift of the weight of an edge, and the removal of the mark of the edge.

        Args:
            context:
                The namespace of an edge, with the member `context.edge` of the group on the edges.
        """
        super()._prepare(context)
        edge = context.edge
        weight = getattr(edge, self.state)
        drawn = draw(self._get_name('draw'), 'uniform', loc=self.low, scale=self.high - self.low)
        kept = weight + context.noise * draw(self._get_name('drift'), 'norm') if self.noise else weight
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=weight, update=where(edge.fresh > 1 / 2, drawn, kept)),
            DynamicLaw(target=edge.fresh, update=0),
        ]


class HostElement(Element):
    """Node of a network that is susceptible or infected, in continuous time.

    It is susceptible at `i = 0` and infected at `i = 1`.

    A `SpreadingInteraction` infects and recovers it, and a rewiring interaction may rewire its edges at a rate of its
    own.

    Args:
        label:
            The label of the node or of the group of nodes.

        i:
            Whether the node is infected.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    def __init__(
        self,
        label: str,
        *,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.i = i


FORMS = ('number', 'fraction')


class SpreadingInteraction(Interaction):
    """Spreading of the active value of a discrete state to neighbours.

    The neighbours are along the edges of a network or the bonds of a lattice.

    An inactive member becomes active at the rate `beta` times the number of its active neighbours, or times their
    fraction of its neighbours. An active member recovers at the rate `gamma`, to the inactive value, or to the removed
    value when there is one, and a removed member returns to the inactive value at the rate `omega`. Every move is a
    jump at a rate, so the state changes by random events in continuous time.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group on the nodes or sites.

        state:
            The name of the discrete state of the members.

        beta:
            The rate of spreading from one active neighbour, or from all neighbours when they are all active.

        gamma:
            The rate of recovery of an active member.

        omega:
            The rate at which a removed member returns to the inactive value.

        inactive:
            The value of the state of an inactive member.

        active:
            The value of the state of an active member.

        removed:
            The value of the state of a recovered member, or `None` for members that recover to the inactive value.

        form:
            `'number'` for a rate proportional to the number of active neighbours, or `'fraction'` for one
            proportional to their fraction of the neighbours.

        layer:
            The layer of the network whose edges the spreading runs on, or `None` for the graph of the network or the
            neighbourhood of the lattice.

    Raises:
        ValidationError:
            The form is unknown, or the values of the state are not distinct.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'state',
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        inactive: float = 0.0,
        active: float = 1.0,
        removed: float | None = None,
        form: str = 'number',
        layer: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.beta = beta
        self.gamma = gamma
        self.omega = omega
        self.inactive = inactive
        self.active = active
        self.removed = removed
        self.form = form
        self.layer = layer

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The form is unknown, or the values of the state are not distinct.
        """
        super()._check()
        if self.form not in FORMS:
            error_msg = f'The form of spreading is {self.form!r}. Use one of {", ".join(FORMS)}.'
            raise ValidationError(error_msg)
        values = [self.inactive, self.active, *([] if self.removed is None else [self.removed])]
        if len(set(values)) < len(values):
            error_msg = (
                f'The inactive, active, and removed values of spreading are {values}. Give each a distinct value.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the spreading, the recovery, and the return of every member.

        The spreading comes from the active neighbours.

        Args:
            context:
                The namespace of the group, with `context.target`.
        """
        super()._prepare(context)
        member = context.get_value(self.target)
        value = getattr(member, self.state)
        over = None if self.layer is None else Neighborhood('adjacency', {'layer': self.layer})
        reduce = 'mean' if self.form == 'fraction' else 'sum'
        held = neighbors(where(getattr(member.other, self.state) == self.active, 1, 0), kind=reduce, neighborhood=over)
        recovered = self.inactive if self.removed is None else self.removed
        laws: list[DynamicLaw] = [
            self._get_jump(value, self.inactive, self.active, context.get_value('beta') * held),
            self._get_jump(value, self.active, recovered, context.get_value('gamma')),
        ]
        if self.removed is not None:
            laws.append(self._get_jump(value, self.removed, self.inactive, context.get_value('omega')))
        self.laws_ = laws

    @staticmethod
    def _get_jump(value: Expression, source: float, destination: float, rate: Expression) -> DynamicLaw:
        """Return the jump of the state from a source value to the destination at a rate."""
        return DynamicLaw(
            jumps={'jump': {'frequency': rate * where(value == source, 1, 0), 'change': {value: destination - source}}},
        )


class WeightedEdgeElement(Element):
    """Edge of a network with a weight `w`.

    The weight is such as the strength of an influence or a coupling between two species.

    A new edge is marked `fresh` until an `EdgeDrawInteraction` draws its weight.

    Args:
        label:
            The label of the edge or of the group of edges.

        w:
            The weight.

        fresh:
            Whether the edge has not drawn its weight yet, 1 or 0.

        space:
            The network whose edges hold one member each, or `None` for one edge.

        on:
            `'edges'` for one member per edge of the network, or `None` for one per node.
    """

    def __init__(
        self,
        label: str,
        *,
        w: float | Array = 0.0,
        fresh: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.w = w
        self.fresh = fresh


__all__: list[str] = [
    'BooleanNodeElement',
    'DegreeClassInfectionInteraction',
    'EdgeDrawInteraction',
    'HostElement',
    'SpreadingInteraction',
    'WeightedEdgeElement',
]
