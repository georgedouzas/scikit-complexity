"""
# Random Boolean network

A Kauffman network of genes switched on and off by random logical functions of two other genes runs through a
transient and then falls onto a cycle of states that it repeats for ever, an attractor, which Kauffman read as a cell
type.
"""

# %%
# The example builds `RandomBooleanNetworkSystem` with twenty nodes of two inputs each, the critical wiring. The
# observer saves every step with the default blueprint, whose primary view is the time series of the node values.

import time
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend, NumpyBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Call, IntArray, Observable, Role, check_random_state

BOOLEAN = FiniteEnumeratedSet([0, 1])


UPDATES = ('synchronous', 'asynchronous')


class RandomBooleanNodeElement(Element):
    """Nodes of a random Boolean network, each 0 or 1.

    `TruthTablesInteraction` holds the inputs and the truth table of every node.

    Args:
        label:
            The label of the group of nodes.

        x:
            The value of every node, 0 or 1.

        n_members:
            The number of nodes, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, BOOLEAN] = 0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class TruthTablesInteraction(Interaction):
    """Update of every node of a group by its own truth table of its inputs.

    Node `i` takes the entry of its table at the pattern of its `k` inputs, read as the bits of a binary number from the
    most significant. A synchronous update sets all nodes at once from the values at the start of the step. An
    asynchronous update draws one node uniformly and sets it from the current values, `n` times per step for `n` nodes,
    so one unit of time holds `n` single updates. An annealed network draws new inputs and tables at every step, `k`
    distinct inputs per node and entries that are 1 with probability `bias`, instead of reading `inputs` and `table`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of nodes.

        k:
            The number of inputs per node.

        update:
            `'synchronous'` to set all nodes at once or `'asynchronous'` to set one random node at a time.

        annealed:
            Whether to draw new inputs and tables at every step.

        bias:
            The probability that an entry of a drawn table is 1.

        inputs:
            The indices of the `k` nodes every node reads, one row per node, or `None` for a network that draws them
            anew at every step.

        table:
            The next value of every node for each of the `2^k` patterns of its inputs, read as the bits of a binary
            number from the most significant, one row per node, or `None` for a network that draws them anew at every
            step.

    Raises:
        ValidationError:
            The update is neither synchronous nor asynchronous, or a quenched network has no inputs or no table.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'nodes',
        k: int = 2,
        update: str = 'synchronous',
        annealed: bool = False,
        bias: float = 0.5,
        inputs: tuple[tuple[int, ...], ...] | None = None,
        table: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.update = update
        self.annealed = annealed
        self.bias = bias
        self.inputs = inputs
        self.table = table

    def _check(self) -> None:
        """Raise an error for an update the interaction cannot take, or a quenched network without tables.

        Raises:
            ValidationError:
                The update is neither synchronous nor asynchronous, or a quenched network has no inputs or no table.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r} of {self.label!r}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)
        if not self.annealed and (self.inputs is None or self.table is None):
            error_msg = f'{self.label!r} is quenched but has no inputs or no table. Give both, or set annealed=True.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next values of the nodes by their tables.

        The tables are those of the interaction, or drawn tables for an annealed network.

        Args:
            context:
                The namespace of the group of nodes.
        """
        super()._prepare(context)
        nodes = context.target
        random = self.annealed or self.update == 'asynchronous'
        call = Call(self._get_next, (nodes.x,), random=random, vectorized=True)
        self.laws_: list[BaseLaw] = [UpdateLaw(nodes.x, call)]

    def _get_next(
        self,
        t: float,
        x: npt.ArrayLike,
        random_state: np.random.Generator | None = None,
    ) -> IntArray:
        """Return the next values of the nodes.

        The values may come with leading axes of configurations, which a synchronous update keeps.
        """
        values = np.asarray(x).astype(np.int64)
        size = values.shape[-1]
        if self.annealed and random_state is not None:
            inputs, table = self._draw(size, random_state)
        else:
            inputs = np.asarray(self.inputs, dtype=np.int64)
            table = np.asarray(self.table, dtype=np.int64)
        weights = 2 ** np.arange(self.k - 1, -1, -1)
        if self.update == 'synchronous' or random_state is None:
            return table[np.arange(size), values[..., inputs] @ weights]
        values = values.copy()
        for node in random_state.integers(size, size=(size,)):
            values[node] = table[node, values[inputs[node]] @ weights]
        return values

    def _draw(self, size: int, rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        """Return `k` distinct inputs and a table per node, drawn anew.

        Rows with a repeated input are drawn again, or the inputs are a random order of all nodes when `k` is above half
        of them.
        """
        table = (rng.random((size, 2**self.k)) < self.bias).astype(np.int64)
        if 2 * self.k > size:
            return rng.random((size, size)).argsort(axis=1)[:, : self.k], table
        inputs = np.empty((size, self.k), dtype=np.int64)
        repeated = np.full(size, True)
        while repeated.any():
            inputs[repeated] = rng.integers(size, size=(int(repeated.sum()), self.k))
            repeated = (np.diff(np.sort(inputs, axis=1), axis=1) == 0).any(axis=1)
        return inputs, table


class RandomBooleanNetworkSystem(BaseSystem):
    """A Kauffman random Boolean network.

    Its nodes are updated by random functions of `k` random inputs.

    Each node reads `k` distinct nodes, possibly itself, through a truth table whose entries are 1 with probability
    `bias`. The quenched network keeps its inputs and tables, so its finite state space makes every synchronous run end
    on a cycle. With `k = 2` and `bias = 0.5` the network is critical, between frozen and chaotic. An asynchronous
    update sets one node drawn uniformly at a time, `n_nodes` single updates per unit of time. An annealed network draws
    new inputs and tables at every step, the mean field of Derrida and Pomeau. The system has the group `nodes` with the
    state `nodes.x` of shape `(n_nodes,)`, and the inputs `functions.inputs` and tables `functions.table` of a
    quenched network.

    Args:
        n_nodes:
            The number of nodes.

        k:
            The number of inputs per node, at most the number of nodes.

        bias:
            The probability that an entry of a truth table is 1.

        update:
            `'synchronous'` to set all nodes at once or `'asynchronous'` to set one random node at a time.

        annealed:
            Whether to draw new inputs and tables at every step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the wiring, the tables, and the initial values.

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

    Raises:
        ValidationError:
            `k` is not between 1 and the number of nodes, or the update is neither synchronous nor asynchronous.

    References:
        - Kauffman 1969
        - Derrida and Pomeau 1986
        - Gros 2015
    """

    _topics = ('boolean network', 'gene regulation', 'discrete map', 'criticality')

    def __init__(
        self,
        *,
        n_nodes: int = 20,
        k: int = 2,
        bias: float = 0.5,
        update: str = 'synchronous',
        annealed: bool = False,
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
        self.n_nodes = n_nodes
        self.k = k
        self.bias = bias
        self.update = update
        self.annealed = annealed

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if not 1 <= self.k <= self.n_nodes:
            error_msg = (
                f'RandomBooleanNetworkSystem {self.label!r}: k = {self.k} inputs per node must be between 1 and '
                f'the number of nodes, n_nodes = {self.n_nodes}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a Kauffman random Boolean network.

        Returns:
            system:
                The system of the random Boolean network.

        Raises:
            ValidationError:
                `k` is not between 1 and the number of nodes.
        """
        rng = check_random_state(self.random_state)
        x = rng.integers(2, size=self.n_nodes)
        nodes = RandomBooleanNodeElement('nodes', x=x, n_members=self.n_nodes)
        inputs = table = None
        if not self.annealed:
            drawn = [rng.choice(self.n_nodes, size=self.k, replace=False) for _ in range(self.n_nodes)]
            inputs = tuple(tuple(int(item) for item in row) for row in drawn)
            entries = rng.random((self.n_nodes, 2**self.k)) < self.bias
            table = tuple(tuple(int(item) for item in row) for row in entries)
        functions = TruthTablesInteraction(
            'functions',
            target='nodes',
            k=self.k,
            update=self.update,
            annealed=self.annealed,
            bias=self.bias,
            inputs=inputs,
            table=table,
        )
        return System(self.label, elements=[nodes], interactions=[functions], backend=NumpyBackend())


SYSTEM = 'random_boolean_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RandomBooleanNetworkSystem(n_nodes=20, k=2, random_state=4)
    .prepare()
    .simulate(horizon=np.arange(51), observers=[observer])
)

# %%
# Transient and attractor
# -----------------------
# The state space is finite and the update deterministic, so the run must revisit a state and repeat from it. The
# first repeated state marks the end of the transient, and the gap to its earlier visit is the length of the cycle.

states = trajectory.get_values('nodes.x').astype(int)
seen = {}
for step, state in enumerate(map(tuple, states)):
    if state in seen:
        transient, cycle = seen[state], step - seen[state]
        break
    seen[state] = step
fig, ax = plt.subplots(figsize=(9, 4))
ax.imshow(states.T, aspect='auto', cmap='Greys', interpolation='nearest')
ax.axvline(transient - 0.5, color='tab:red', label=f'end of the transient, step {transient}')
ax.set_xlabel('step')
ax.set_ylabel('node')
ax.set_title(f'The network settles on a cycle of length {cycle}')
ax.legend(loc='upper right')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it follows its tables, and its damage follows its phase.


def _damage(k, seed, n_nodes=100, steps=40):
    """Return the Hamming distance after `steps` updates between a random Boolean network and a copy with one flip."""
    system = RandomBooleanNetworkSystem(n_nodes=n_nodes, k=k, random_state=seed).prepare().system_
    problem = PassCompiler().prepare(system).apply().problem_
    start = problem.initial_state.copy()
    flipped = start.copy()
    flipped[0] = 1 - flipped[0]
    finals = []
    for initial in (start, flipped):
        state = initial
        for step in range(steps):
            state = problem.update(float(step), state, problem.initial_parameters)
        finals.append(state)
    return float(np.abs(finals[0] - finals[1]).sum())


check_system(RandomBooleanNetworkSystem(n_nodes=20, k=2, random_state=4))

# A random Boolean network returns to a state it visited, so it settles on an attractor.
states = RandomBooleanNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(61.0)).states
seen = {tuple(row) for row in states[:30]}
assert tuple(states[-1]) in seen or len({tuple(row) for row in states}) < len(states)

# Every node reads eight distinct nodes through a table of 256 entries, and the network runs.
system = RandomBooleanNetworkSystem(n_nodes=12, k=8, random_state=0).prepare().system_
params = system.get_params()
assert all(len(set(row)) == 8 for row in params['functions__inputs'])
assert np.shape(params['functions__table']) == (12, 256)
assert len(system.prepare().simulate(horizon=np.arange(51.0)).times) == 51

# A quenched network whose tables are set to all ones turns every node on in one step.
system = RandomBooleanNetworkSystem(n_nodes=6, k=2, random_state=0).prepare().system_
system.set_params(functions__table=((1, 1, 1, 1),) * 6)
states = system.prepare().simulate(horizon=np.arange(2.0)).states
assert states[-1].tolist() == [1.0] * 6

# A network of 10_000 nodes with four inputs each runs 50 steps in seconds on one state of nodes.
start = time.perf_counter()
values = (
    RandomBooleanNetworkSystem(n_nodes=10_000, k=4, random_state=3)
    .prepare()
    .simulate(horizon=np.arange(51))
    .get_values('nodes.x')
)
assert time.perf_counter() - start < 30
assert values.shape == (51, 10_000)

# Every synchronous step sets each node to the entry of its table at the pattern of its inputs.
system = RandomBooleanNetworkSystem(n_nodes=50, k=3, random_state=1).prepare().system_
inputs, table = np.asarray(system.get_params()['functions__inputs']), np.asarray(
    system.get_params()['functions__table'],
)
values = system.prepare().simulate(horizon=np.arange(6.0)).get_values('nodes.x').astype(int)
codes = values[:-1][:, inputs] @ np.array([4, 2, 1])
np.testing.assert_array_equal(values[1:], table[np.arange(50), codes])

# N single updates of negating nodes flip the nodes drawn an odd number of times, near 43 percent.
size = 20_000
nodes = RandomBooleanNodeElement('nodes', x=0, n_members=size)
interaction = TruthTablesInteraction(
    'functions',
    target='nodes',
    k=1,
    update='asynchronous',
    inputs=tuple((index,) for index in range(size)),
    table=((1, 0),) * size,
)
system = System('negations', elements=[nodes], interactions=[interaction], backend=NumpyBackend(), random_state=0)
values = system.prepare().simulate(horizon=np.arange(2.0)).get_values('nodes.x')
assert np.allclose(np.mean(values[-1]), (1 - np.exp(-2)) / 2, rtol=0, atol=0.01)

# Two copies of an annealed network share its draws and their distance follows Derrida and Pomeau.
size, steps = 20_000, 8
system = RandomBooleanNetworkSystem(n_nodes=size, k=2, annealed=True, random_state=0).prepare().system_
start = np.asarray(system.elements[0].x)
flipped = start.copy()
flipped[: size // 5] = 1 - flipped[: size // 5]
runs = [
    system.set_params(nodes__x=initial, random_state=4)
    .prepare()
    .simulate(horizon=np.arange(0.0, steps + 1 / 2, 1))
    .get_values('nodes.x')
    for initial in (start, flipped)
]
distances = np.mean(runs[0] != runs[1], axis=1)
expected = [0.2]
for _ in range(steps):
    expected.append(0.5 * (1 - (1 - expected[-1]) ** 2))
np.testing.assert_allclose(distances, expected, atol=0.015)

# The update of the truth tables is synchronous or asynchronous.
with expect_error(ValidationError, r"Unknown update 'random'"):
    RandomBooleanNetworkSystem(update='random', random_state=0).prepare()

# A node cannot read more inputs than the network has nodes.
with expect_error(ValidationError, r'k = 5 .*n_nodes = 4'):
    RandomBooleanNetworkSystem(n_nodes=4, k=5, random_state=0).prepare()

# One flip dies out at in-degree 1, stays near constant at 2, and spreads at 3.
damage = {k: np.mean([_damage(k, seed) for seed in range(12)]) for k in (1, 2, 3)}
assert damage[1] < 1.0
assert damage[2] < 5.0
assert damage[3] > 8.0
assert damage[1] < damage[2] < damage[3]
