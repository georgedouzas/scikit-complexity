"""
# Arthur-Polak technology evolution

Arthur and Polak's computer experiment on the evolution of technology: starting from a NAND gate and the constants,
random circuits are wired from the existing technologies, and a circuit is kept when it computes a useful logic
function. Each invention becomes a building block for the next, so simple functions such as negation appear first and
complex ones, which would be hopeless to find from NAND gates alone, follow in bursts as their components become
available.
"""

# %%
# The pool starts with three technologies and tries one random circuit of up to twelve components and three inputs
# per step, for 3000 steps. The blueprint shows the size of the pool, which grows in rare jumps, sampled every twenty
# steps.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

NAND = (2, 0b0111)
FALSE = (0, 0)
TRUE = (0, 1)


class TechnologyView(AgentViewProtocol, Protocol):
    """Technology as the invention sees it.

    It holds its `arity`, its truth `table`, and its `cost` in NAND gates.
    """

    arity: float
    table: float
    cost: float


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


class ArthurPolakSystem(BaseSystem):
    """Arthur and Polak's evolution of technology.

    It builds logic functions from NAND gates. The pool starts with the NAND gate and the constants 0 and 1. Every step
    wires a random circuit from the pool and keeps it when it computes a wanted function, negation, two-input and, or,
    exclusive or, nor, equivalence, and implication, or three-input and, or, parity, and majority, so simple inventions
    become the building blocks of complex ones. The system has the pool `technologies`, whose size is the reporter
    `technologies.count`.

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
    """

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


SYSTEM = 'arthur_polak'
STEPS, SEEDS = 3000, 12

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters',
        contents=['/reporters/technologies.count'],
        name='technologies',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = ArthurPolakSystem(random_state=0).prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Complexity and the time of invention
# ------------------------------------
# The cost of a technology is the number of NAND gates it expands to. Over twelve runs, the step at which each
# invention enters the pool should grow with its cost: cheap functions are found within a few hundred steps, and the
# expensive three-input functions only after the intermediate inventions they are built from.

fig, (pools, invention) = plt.subplots(1, 2, figsize=(10, 4))
for seed in range(SEEDS):
    trajectory = ArthurPolakSystem(random_state=seed).prepare().simulate(horizon=STEPS)
    count = trajectory.get_values('technologies.count')
    pools.step(trajectory.times, count, where='post', color='C0', alpha=0.4)
    costs = trajectory.get_agents('technologies', len(trajectory.times) - 1).values['cost']
    found = [int(np.argmax(count > index)) for index in range(3, int(count[-1]))]
    invention.loglog(costs[3:], np.maximum(found, 1), 'o', color='C1', alpha=0.6)
pools.set_xlabel('step')
pools.set_ylabel('technologies in the pool')
pools.set_title(f'Pool growth in {SEEDS} runs')
invention.set_xlabel('cost of the invention (NAND gates)')
invention.set_ylabel('step of invention')
invention.set_title('Complex inventions come later')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and the pool grows from the primitives and holds only correct circuits of
# wanted functions.

check_system(ArthurPolakSystem(random_state=0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


trajectory = _run(ArthurPolakSystem(), 1000)
pool = _agents(trajectory, 'technologies', 1000)
wanted = {
    (1, _truth_table(1, lambda a: not a)),
    *(
        (2, _truth_table(2, function))
        for function in (
            lambda a, b: a and b,
            lambda a, b: a or b,
            lambda a, b: a != b,
            lambda a, b: not (a or b),
            lambda a, b: a == b,
            lambda a, b: (not a) or b,
        )
    ),
    *(
        (3, _truth_table(3, function))
        for function in (
            lambda a, b, c: a and b and c,
            lambda a, b, c: a or b or c,
            lambda a, b, c: (a != b) != c,
            lambda a, b, c: (a and b) or (a and c) or (b and c),
        )
    ),
}
inventions = set(zip(pool['arity'][3:].astype(int).tolist(), pool['table'][3:].astype(int).tolist(), strict=True))
assert len(inventions) == len(pool['arity']) - 3 > 0
assert inventions <= wanted
assert np.all(np.diff(trajectory.get_values('technologies.count')) >= 0)
