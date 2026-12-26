"""Define the transfer network and the terms of its feedback loops."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass, field

from sage.all__sagemath_symbolics import Expression

from ._reference import Reference


@dataclass(frozen=True)
class LoopTerm:
    """A term of the feedback graph of a system, a flow or a rate.

    The feedback graph shows which values drive which, so loops that reinforce or balance themselves can be found, such
    as a population whose growth rate reads its own size. Every node is a flow between stocks or a rate law outside
    flows, with the expression it computes, and the stocks a flow drains and fills. It finds the loops of a population,
    an economy, and a climate model.

    Read more in the user guide, under Analyse.

    Args:
        kind:
            `'flow'`, or `'rate'` for a rate law outside flows.

        path:
            The node of a flow, or the state a rate law targets.

        expression:
            The expression.

        references:
            The references of the expression's symbols.

        source:
            The state a flow drains, or `None`.

        sink:
            The state a flow fills, or `None`.

    See Also:
        TransferNetwork: Holds the terms of the feedback graph.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, constants={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> term = system.prepare().simulate(horizon=0).problem.transfer_network.terms[0]
        >>> term.kind, term.path
        ('rate', 'population.x')
    """

    kind: str
    path: str
    expression: Expression
    references: Mapping[Expression, Reference]
    source: str | None = None
    sink: str | None = None


@dataclass(frozen=True)
class _CompiledDelay:
    """Delay or smoothing of a compiled system.

    It holds its call in the laws and its output, read from hidden states.
    """

    call: Expression
    output: Expression
    references: Mapping[Expression, Reference]


@dataclass(frozen=True)
class _CompiledFlow:
    """Transfer of a compiled system between two holders."""

    path: str
    source: str | None
    sink: str | None
    source_label: str
    sink_label: str
    quantity: str | None


@dataclass(frozen=True)
class _Recorded:
    """Expression a trajectory records at every frame.

    It holds the references of its symbols.
    """

    path: str
    expression: Expression
    references: Mapping[Expression, Reference]


@dataclass(frozen=True)
class TransferNetwork:
    """A network of the flows between the stocks of a system.

    A system of stocks and flows, such as water that drains from one tank into another, keeps the quantities every flow
    moves, the flows themselves, the values a trajectory records, and the terms of its feedback graph. Analyses read it
    to check that a quantity is conserved and to find feedback loops. It holds the flows of water between tanks, money
    between accounts, and people between the compartments of an epidemic.

    Read more in the user guide, under Analyse.

    Args:
        quantities:
            The names of the states that hold each quantity.

        flows:
            The flows.

        recorded:
            The flows and the running values of objectives that trajectories record.

        boundary:
            The hidden state that accumulates the net inflow from the environment of each quantity with boundary flows.

        terms:
            The terms of the feedback graph.

        discrete:
            Whether flow amounts are per step rather than rates.

        delays:
            The delays and smoothings of the laws, in the order the compiler replaced them by hidden states.

    See Also:
        LoopTerm: One term of the feedback graph.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, constants={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> network = system.prepare().simulate(horizon=0).problem.transfer_network
        >>> network.discrete, network.terms[0].path
        (False, 'population.x')
    """

    quantities: Mapping[str, tuple[str, ...]]
    flows: tuple[_CompiledFlow, ...] = ()
    recorded: tuple[_Recorded, ...] = ()
    boundary: Mapping[str, str] = field(default_factory=dict)
    terms: tuple[LoopTerm, ...] = ()
    discrete: bool = False
    delays: tuple[_CompiledDelay, ...] = ()
