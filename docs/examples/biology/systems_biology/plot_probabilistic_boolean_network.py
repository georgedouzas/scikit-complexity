"""
# Probabilistic Boolean network

Three genes switch on and off as every gene draws one of its candidate functions at every step. From the same start,
some runs end with all genes on and others with all genes off, the two attractors of the network.
"""

# %%
# The network follows the three-gene example of Shmulevich et al., in which `x1` and `x3` have two candidate functions
# and `x2` one, and starts with `x1` and `x3` on. In this run the network alternates between `101` and `110` before it
# falls into the attractor `000`. The blueprint shows the three genes over 30 steps.

import math
from collections.abc import Mapping, Sequence
from math import prod
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, SR, Expression
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

SHMULEVICH_INPUTS = ('x1', 'x2', 'x3')


SHMULEVICH_NETWORK: dict[str, tuple[tuple[tuple[int, ...], float], ...]] = {
    'x1': (((0, 1, 1, 1, 0, 1, 1, 1), 0.6), ((0, 0, 0, 1, 0, 1, 1, 1), 0.4)),
    'x2': (((0, 1, 1, 0, 0, 1, 0, 1), 1.0),),
    'x3': (((0, 0, 0, 1, 0, 1, 1, 1), 0.5), ((0, 0, 0, 0, 0, 0, 0, 1), 0.5)),
}


class ProbabilisticNodeElement(Element):
    """Node of a probabilistic Boolean network, on or off.

    It holds the index of the function that set it last.

    Args:
        label:
            The label of the node.

        x:
            The initial value, 0 or 1.

        function:
            The index of the candidate function of the last update, 0 at the start.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0,
        function: Annotated[float, NN] = 0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.function = function


class ProbabilisticFunctionInteraction(Interaction):
    """Synchronous map of a node by one of several truth tables.

    The table is drawn with given probabilities at every step.

    Each table of `2^k` entries reads the `k` inputs as the bits of a binary number, from the most significant, and
    gives the next value `x` of the target. A second update of the same step records the index of the drawn table in
    the state `function` of the target, from the same draw.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the updated node, a `ProbabilisticNodeElement`.

        inputs:
            The paths of the input nodes, in the order of the bits of the tables.

        tables:
            The candidate truth tables.

        probabilities:
            The probability of every table.

    Raises:
        ValidationError:
            The tables and the probabilities differ in number, or a table does not have one entry per pattern.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        inputs: tuple[Role, ...],
        tables: Sequence[Sequence[int]] = ((0,),),
        probabilities: Sequence[float] = (1.0,),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.tables = tables
        self.probabilities = probabilities

    def _get_pattern(self, inputs: Sequence[Expression], index: int) -> Expression:
        """Return the product that is 1 when the inputs spell an index.

        The inputs are read as bits from the most significant.
        """
        bits = [(index >> (len(inputs) - 1 - position)) & 1 for position in range(len(inputs))]
        return prod((value if bit else 1 - value for value, bit in zip(inputs, bits, strict=True)), start=SR(1))

    def _get_table_value(self, inputs: list[Expression], table: Sequence[int]) -> Expression:
        """Return the value of one truth table of the inputs."""
        return sum((self._get_pattern(inputs, index) for index, entry in enumerate(table) if entry), start=SR(0))

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The tables and the probabilities differ in number, or a table does not have one entry per pattern.
        """
        super()._check()
        if len(self.tables) != len(self.probabilities):
            error_msg = (
                f'ProbabilisticFunction {self.label} has {len(self.tables)} tables and {len(self.probabilities)} '
                'probabilities. Give one probability per table.'
            )
            raise ValidationError(error_msg)
        patterns = 2 ** len(self.inputs)
        if any(len(table) != patterns for table in self.tables):
            error_msg = (
                f'ProbabilisticFunction {self.label} reads {len(self.inputs)} inputs, which take {patterns} '
                'patterns, but one of its tables has another number of entries.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the target by the drawn table and the record of the drawn index.

        The tables and the probabilities are invalid when they differ in number, or a table has the wrong size.

        Args:
            context:
                The namespace of the target and its inputs.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target.x, self._get_drawn_value(context)),
            UpdateLaw(context.target.function, self._get_draw()),
        ]

    def _get_draw(self) -> Expression:
        """Return the index of the table drawn in a step.

        One draw serves the value and its record.
        """
        return draw('function', 'categorical', weights=list(self.probabilities))

    def _get_drawn_value(self, namespace: SimpleNamespace) -> Expression:
        """Return the value of the drawn truth table of the inputs."""
        inputs = [item.x for item in namespace.inputs]
        chosen = self._get_draw()
        values = [self._get_table_value(inputs, table) for table in self.tables]
        value = values[-1]
        for index in range(len(values) - 2, -1, -1):
            value = where(chosen == index, values[index], value)
        return value


type Candidates = Sequence[tuple[Sequence[int], float]]


class ProbabilisticBooleanNetworkSystem(BaseSystem):
    """A probabilistic Boolean network.

    Its nodes draw one of their candidate functions at every step.

    Every node has candidate truth tables of the inputs, each with a probability, and at every step every node draws one
    of its tables independently and takes its value, all nodes together. The default network follows the three-gene
    example of Shmulevich et al., in which `x1` and `x3` have two candidate functions and `x2` one. From one initial
    state the network reaches different attractors in different runs. The system has the values `<node>.x` and the
    indices of the drawn functions `<node>.function`.

    Args:
        network:
            A mapping from node name to its candidate tables with their probabilities, or `None` for the three-gene
            example.

        inputs:
            The nodes every table reads, in the order of its bits, from the most significant.

        active:
            The nodes that are on at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Shmulevich et al. 2002
        - Raman 2021
    """

    _topics = ('boolean network', 'gene regulation', 'discrete map', 'stochastic')

    def __init__(
        self,
        *,
        network: Mapping[str, Candidates] | None = None,
        inputs: Sequence[str] = SHMULEVICH_INPUTS,
        active: Sequence[str] = ('x1',),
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
        self.network = network
        self.inputs = inputs
        self.active = active

    def _build_system(self) -> System:
        """Return the system of a probabilistic Boolean network."""
        chosen = SHMULEVICH_NETWORK if self.network is None else self.network
        nodes = [ProbabilisticNodeElement(name, x=int(name in self.active)) for name in chosen]
        functions = [
            ProbabilisticFunctionInteraction(
                f'functions_{name}',
                target=name,
                inputs=tuple(self.inputs),
                tables=tuple(tuple(table) for table, _ in candidates),
                probabilities=tuple(probability for _, probability in candidates),
            )
            for name, candidates in chosen.items()
        ]
        return System(self.label, elements=nodes, interactions=functions)


SYSTEM = 'probabilistic_boolean_network'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/x1/x', '/x2/x', '/x3/x'],
        name='genes',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    ProbabilisticBooleanNetworkSystem(active=('x1', 'x3'))
    .set_params(random_state=4)
    .prepare()
    .simulate(observers=[observer], horizon=30)
)

# %%
# Attractors reached from one start
# ---------------------------------
# The states `000` and `111` are fixed by every candidate function, so every run ends in one of them. Iterating the
# compiled update of the network 2000 times from the start `101` shows the share of runs in each attractor over the
# steps, which should settle near the absorption probabilities 1/3 for `000` and 2/3 for `111` that the probabilities
# of the tables give, and the share of runs in which `x1` used its first function, which should be its probability
# 0.6 at every step.

problem = ProbabilisticBooleanNetworkSystem(active=('x1', 'x3')).prepare().system_.simulate(horizon=0).problem
rng = np.random.default_rng(0)
names = problem.states.names
values = [names.index(f'{gene}.x') for gene in ('x1', 'x2', 'x3')]
states = np.tile(problem.initial_state, (2000, 1))
shares, first = [], []
for step in range(15):
    states = np.array([problem.update(float(step), state, problem.initial_parameters, rng) for state in states])
    codes = states[:, values] @ np.array([4, 2, 1])
    shares.append([np.mean(codes == 0), np.mean(codes == 7)])
    first.append(np.mean(states[:, names.index('x1.function')] == 0))
fig, (attractors, functions) = plt.subplots(1, 2, figsize=(10, 4))
attractors.plot(range(1, 16), np.array(shares), 'o-', label=['all off, 000', 'all on, 111'])
attractors.axhline(1 / 3, linestyle='--', color='black', label='absorption probabilities')
attractors.axhline(2 / 3, linestyle='--', color='black')
attractors.set_xlabel('step')
attractors.set_ylabel('share of runs')
attractors.set_title('Runs from 101 end in two attractors')
attractors.legend()
functions.plot(range(1, 16), first, 'o-', label='simulation')
functions.axhline(0.6, linestyle='--', color='black', label='probability 0.6')
functions.set_ylim(0.5, 0.7)
functions.set_xlabel('step')
functions.set_ylabel('share of runs')
functions.set_title('x1 uses its first function')
functions.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its runs follow the probabilities of its functions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _series(system, until):
    """Return the trajectory of the composite of a system with frames at every step and its observables."""
    composite = system.prepare().system_
    observables = list(system.observables)
    composite.set_params(random_state=0, **({'observables': observables} if observables else {}))
    return composite.prepare().simulate(_horizon(until, 1))


check_system(ProbabilisticBooleanNetworkSystem(active=('x1', 'x3')))

# A node with two functions of probabilities 0.7 and 0.3 uses the first in 70 percent of the steps.
network = {
    'x1': (((0, 1, 1, 1, 0, 1, 1, 1), 0.7), ((0, 0, 0, 1, 0, 1, 1, 1), 0.3)),
    'x2': (((0, 1, 1, 0, 0, 1, 0, 1), 1.0),),
    'x3': (((0, 0, 0, 1, 0, 1, 1, 1), 0.5), ((0, 0, 0, 0, 0, 0, 0, 1), 0.5)),
}
used = _series(ProbabilisticBooleanNetworkSystem(network=network), 20000).get_values('x1.function')[1:]
error = np.sqrt(0.7 * 0.3 / used.size)
assert abs(np.mean(used == 0) - 0.7) < 3 * error
