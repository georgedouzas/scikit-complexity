"""Innovation systems: technologies that improve by redesign or combination.

They redesign their components or combine logic circuits.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

NAND = (2, 0b0111)
FALSE = (0, 0)
TRUE = (0, 1)
OBSERVABLES = (Observable('total_cost', group='components', kind='sum', variable='cost'),)


class TechnologyView(AgentViewProtocol, Protocol):
    """Technology as the invention sees it.

    It holds its `arity`, its truth `table`, and its `cost` in NAND gates.
    """

    arity: float
    table: float
    cost: float


class PartView(AgentViewProtocol, Protocol):
    """Part of a technology as the redesign sees it: its unit `cost`."""

    cost: float


class PartElement(Element):
    """PartElement of a technology, described by its unit cost.

    Args:
        label:
            The label of the agent or group.

        cost:
            The initial unit cost.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.innovation import PartElement
        >>> PartElement('components', cost=0.5, n_members=5).n_members
        5
    """

    def __init__(
        self,
        label: str,
        *,
        cost: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.cost = cost


def _truth_table(arity: int, function: Callable[..., bool]) -> int:
    """Return the truth table of a Boolean function.

    Bit `r` holds its value on the input bits of row `r`.
    """
    rows = range(2**arity)
    return sum(int(function(*(bool(row >> pin & 1) for pin in range(arity)))) << row for row in rows)


GOALS = frozenset(
    (arity, _truth_table(arity, function))
    for arity, function in (
        (1, lambda a: not a),
        (2, lambda a, b: a and b),
        (2, lambda a, b: a or b),
        (2, lambda a, b: a != b),
        (2, lambda a, b: not (a or b)),
        (2, lambda a, b: a == b),
        (2, lambda a, b: (not a) or b),
        (3, lambda a, b, c: a and b and c),
        (3, lambda a, b, c: a or b or c),
        (3, lambda a, b, c: (a != b) != c),
        (3, lambda a, b, c: (a and b) or (a and c) or (b and c)),
    )
)


class InventionInteraction(Interaction):
    """Random wiring of technologies of the pool into a circuit.

    The circuit is kept if it computes a wanted function more cheaply. A circuit has between one and `max_inputs` inputs
    and wires between two and `max_components` technologies in a row, each pin to an input or to the output of an
    earlier technology. The output of the last one is the circuit's output. A circuit that computes a wanted function
    joins the pool, or replaces the technology of that function when it uses fewer NAND gates.

    Args:
        label:
            The label of the interaction.

        technologies:
            The path of the group of technologies.

        max_components:
            The largest number of technologies in a circuit.

        max_inputs:
            The largest number of inputs of a circuit.

    Examples:
        >>> from skcomplex.systems.economics.innovation import InventionInteraction
        >>> InventionInteraction('invention', technologies='technologies', max_components=6).max_components
        6
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        technologies: Role,
        max_components: Annotated[float, RealSet.open(0, oo)] = 12,
        max_inputs: Annotated[float, RealSet.open(0, oo)] = 3,
    ) -> None:
        super().__init__(label)
        self.technologies = technologies
        self.max_components = max_components
        self.max_inputs = max_inputs

    def _wire(self, pool: list[TechnologyView], system: SystemView) -> tuple[int, int, int]:
        """Return the arity, the truth table, and the cost of a random circuit.

        The circuit wires technologies of the pool.
        """
        rng = system.random_state
        n_inputs = int(rng.integers(1, int(system.get_parameter('max_inputs')) + 1))
        n_parts = int(rng.integers(2, int(system.get_parameter('max_components')) + 1))
        signals, cost = InventionInteraction._get_input_signals(n_inputs), 0
        for _ in range(n_parts):
            part = pool[int(rng.integers(len(pool)))]
            pins = [signals[int(rng.integers(len(signals)))] for _ in range(int(part.arity))]
            signals.append(InventionInteraction._apply(int(part.table), int(part.arity), pins, n_inputs))
            cost += int(part.cost)
        return n_inputs, signals[-1], cost

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._invent)]

    def _invent(self, system: SystemView) -> None:
        """Wire a random circuit and add it to the pool if it is better.

        It is better when it computes a wanted function better.

        Args:
            system:
                The system.
        """
        pool = cast(list[TechnologyView], system.get_agents('technologies'))
        arity, table, cost = self._wire(pool, system)
        if (arity, table) not in GOALS:
            return
        known = [technology for technology in pool if (technology.arity, technology.table) == (arity, table)]
        if not known:
            system.create('technologies', arity=arity, table=table, cost=cost)
        elif cost < known[0].cost:
            known[0].cost = cost

    @staticmethod
    def _get_input_signals(n_inputs: int) -> list[int]:
        """Return the truth tables of the primary inputs of a circuit."""
        rows = range(2**n_inputs)
        return [sum(1 << row for row in rows if row >> pin & 1) for pin in range(n_inputs)]

    @staticmethod
    def _apply(table: int, arity: int, signals: Sequence[int], n_inputs: int) -> int:
        """Return the truth table of a gate with a table and an arity.

        The gate is wired to the signals of a circuit.
        """
        output = 0
        for row in range(2**n_inputs):
            index = sum((signal >> row & 1) << pin for pin, signal in enumerate(signals[:arity]))
            output |= (table >> index & 1) << row
        return output


class RedesignInteraction(Interaction):
    """Attempt to cut the cost of a technology by redesigning its components.

    It redesigns a random component and the components that depend on it. The redesigned components get new costs drawn
    uniformly from `[0, 1]`, and the redesign is kept only if the total cost falls. `dependencies[i][j]` is 1 when a
    change of component `j` requires a change of component `i`.

    Args:
        label:
            The label of the interaction.

        components:
            The path of the group of components.

        dependencies:
            The design structure matrix.

    Examples:
        >>> from skcomplex.systems.economics.innovation import RedesignInteraction
        >>> RedesignInteraction('redesign', components='components', dependencies=[[1.0]]).dependencies
        [[1.0]]
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        components: Role,
        dependencies: Sequence[Sequence[float]] = (),
    ) -> None:
        super().__init__(label)
        self.components = components
        self.dependencies = dependencies

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._redesign)]

    def _redesign(self, system: SystemView) -> None:
        """Propose new costs for a random component and its dependents.

        They are kept if the total cost falls.

        Args:
            system:
                The system.
        """
        components = sorted(cast(list[PartView], system.get_agents('components')), key=lambda component: component.id)
        cost = np.array([component.cost for component in components])
        proposal, changed = RedesignInteraction._get_components(
            cost,
            np.asarray(self.dependencies, dtype=float),
            system.random_state,
        )
        if proposal.sum() >= cost.sum():
            return
        for index in changed:
            components[index].cost = float(proposal[index])

    @staticmethod
    def _get_components(
        cost: Array,
        dependencies: Array,
        rng: np.random.Generator,
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        """Return the proposed costs of a redesign of a random component.

        They include the components that depend on it.
        """
        changed = np.flatnonzero(dependencies[:, int(rng.integers(len(cost)))])
        proposal = cost.copy()
        proposal[changed] = rng.random(len(changed))
        return proposal, changed


class TechnologyElement(Element):
    """Logic circuit in the pool of technologies.

    It is described by the truth table of the function it computes. Bit `r` of the table is the output on the inputs
    whose bits form `r`, with the first input as the lowest bit.

    Args:
        label:
            The label of the agent or group.

        arity:
            The number of inputs.

        table:
            The truth table.

        cost:
            The number of NAND gates in the circuit.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.innovation import TechnologyElement
        >>> TechnologyElement('technologies', arity=[2, 0, 0], table=[7, 0, 1], n_members=3).n_members
        3
    """

    def __init__(
        self,
        label: str,
        *,
        arity: Annotated[object, NN] = 2,
        table: Annotated[object, NN] = NAND[1],
        cost: Annotated[object, NN] = 1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.arity = arity
        self.table = table
        self.cost = cost


class NkTechnologySystem(BaseSystem):
    """McNerney's system of technological improvement.

    Its cost falls as a power of the cumulative production. Every step is one unit of production and one attempt to
    redesign a random component together with the components that depend on it. Redesigns are kept only when they cut
    the total cost, which falls like Wright's law, more slowly for designs whose components depend on more others. The
    system has the group `components` and the total cost `total_cost`.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        n_components:
            The number of components.

        d:
            The number of components that a redesign of one component changes, itself included.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Thurner et al. 2018
        - McNerney et al. 2011

    Examples:
        >>> from skcomplex.systems.economics.innovation import NkTechnologySystem
        >>> NkTechnologySystem(n_components=5, d=1).prepare().system_.interactions[0].dependencies[0]
        (1.0, 0.0, 0.0, 0.0, 0.0)
    """

    _horizon = 200.0

    _topics = ('innovation', 'technology', 'learning curve', 'agents')

    def __init__(
        self,
        *,
        n_components: int = 10,
        d: int = 2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_components = n_components
        self.d = d

    @staticmethod
    def _get_design_structure(n_components: int, d: int, rng: np.random.Generator) -> Array:
        """Return a design structure matrix.

        A change of a component changes it and `d - 1` other ones.
        """
        matrix = np.eye(n_components)
        for column in range(n_components):
            others = rng.choice([row for row in range(n_components) if row != column], d - 1, replace=False)
            matrix[others, column] = 1.0
        return matrix

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        dependencies = self._get_design_structure(self.n_components, self.d, rng)
        components = PartElement('components', cost=rng.random(self.n_components), n_members=self.n_components)
        return System(
            self.label,
            elements=[components],
            interactions=[
                RedesignInteraction(
                    'redesign',
                    components='components',
                    dependencies=tuple(map(tuple, dependencies.tolist())),
                ),
            ],
        )


class ArthurPolakSystem(BaseSystem):
    """Arthur and Polak's evolution of technology.

    It builds logic functions from NAND gates. The pool starts with the NAND gate and the constants 0 and 1. Every step
    wires a random circuit from the pool and keeps it when it computes a wanted function, negation, two-input and, or,
    exclusive or, nor, equivalence, and implication, or three-input and, or, parity, and majority, so simple inventions
    become the building blocks of complex ones. The system has the pool `technologies`, whose size is the reporter
    `technologies.count`.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        max_components:
            The largest number of technologies in a circuit.

        max_inputs:
            The largest number of inputs of a circuit.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Thurner et al. 2018
        - Arthur and Polak 2006

    Examples:
        >>> from skcomplex.systems.economics.innovation import ArthurPolakSystem
        >>> ArthurPolakSystem().prepare().system_.elements[0].n_members
        3
    """

    _horizon = 200.0

    _topics = ('innovation', 'technology', 'combinatorial evolution', 'agents')

    def __init__(
        self,
        *,
        max_components: int = 12,
        max_inputs: int = 3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.max_components = max_components
        self.max_inputs = max_inputs

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        primitives = (NAND, FALSE, TRUE)
        technologies = TechnologyElement(
            'technologies',
            arity=[float(arity) for arity, _ in primitives],
            table=[float(table) for _, table in primitives],
            cost=[1.0, 0.0, 0.0],
            n_members=len(primitives),
        )
        invention = InventionInteraction(
            'invention',
            technologies='technologies',
            max_components=float(self.max_components),
            max_inputs=float(self.max_inputs),
        )
        return System(self.label, elements=[technologies], interactions=[invention])
