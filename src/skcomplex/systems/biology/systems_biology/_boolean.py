"""Systems biology systems: Boolean gene regulatory networks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend, NumpyBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Call, IntArray, Observable, Role, check_random_state
from ..common.networks import BooleanNodeElement

BOOLEAN = FiniteEnumeratedSet([0, 1])
UPDATES = ('synchronous', 'asynchronous')
YEAST_NODES = ('Cln3', 'MBF', 'SBF', 'Cln1_2', 'Cdh1', 'Swi5', 'Cdc20', 'Clb5_6', 'Sic1', 'Clb1_2', 'Mcm1')
YEAST_INPUTS = {
    'Cln3': (),
    'MBF': (('Cln3', 1), ('Clb1_2', -1)),
    'SBF': (('Cln3', 1), ('Clb1_2', -1)),
    'Cln1_2': (('SBF', 1),),
    'Cdh1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1)),
    'Swi5': (('Clb1_2', -1), ('Mcm1', 1), ('Cdc20', 1)),
    'Cdc20': (('Clb1_2', 1), ('Mcm1', 1)),
    'Clb5_6': (('MBF', 1), ('Cdc20', -1), ('Sic1', -1)),
    'Sic1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1), ('Swi5', 1)),
    'Clb1_2': (('Clb5_6', 1), ('Mcm1', 1), ('Cdc20', -1), ('Cdh1', -1), ('Sic1', -1)),
    'Mcm1': (('Clb5_6', 1), ('Clb1_2', 1)),
}
YEAST_DECAYING = ('Cln3', 'Cln1_2', 'Swi5', 'Cdc20', 'Mcm1')
YEAST_START = ('Cln3', 'Cdh1', 'Sic1')


class ThresholdFunctionInteraction(Interaction):
    """Synchronous update of a node by the sign of the weighted sum of its active inputs.

    The update follows Li et al.

    The node turns on when the sum `w_0 x_0 + w_1 x_1 + ...` over its inputs is positive and off when it is negative.
    When the sum is zero, a node that decays turns off and any other node keeps its value.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the updated node.

        inputs:
            The paths of the input nodes.

        weights:
            The weight of every input, positive for activation and negative for inhibition.

        decays:
            Whether the node turns off without net input.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import ThresholdFunctionInteraction
        >>> ThresholdFunctionInteraction('sic1', target='Sic1', inputs=['Swi5', 'Cln1_2'], weights=[1.0, -1.0]).weights
        [1.0, -1.0]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        inputs: tuple[Role, ...],
        weights: Sequence[float] = (),
        decays: bool = False,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.weights = weights
        self.decays = decays

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of a node from its weighted input.

        The value is 1 for a positive weighted input, 0 for a negative one, and the held or decayed value for none.

        Args:
            context:
                The namespace of the node and its inputs.
        """
        super()._prepare(context)
        weights = context.weights if self.inputs else ()
        total = sum((weight * item.x for weight, item in zip(weights, context.inputs, strict=True)), start=SR(0))
        unchanged = 0 if self.decays else context.target.x
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target.x, where(total > 0, 1, where(total < 0, 0, unchanged))),
        ]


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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import RandomBooleanNodeElement
        >>> RandomBooleanNodeElement('nodes', x=[0, 1], n_members=2).x
        [0, 1]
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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import TruthTablesInteraction
        >>> TruthTablesInteraction('functions', target='nodes', k=3, update='asynchronous', annealed=True).update
        'asynchronous'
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

    `simulate()` runs to time 50 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import RandomBooleanNetworkSystem
        >>> system = RandomBooleanNetworkSystem(n_nodes=10, k=3, random_state=0).prepare().system_
        >>> system.elements[0].n_members, len(system.get_params()['functions__table'][0])
        (10, 8)
    """

    _horizon = np.arange(51.0)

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


class YeastCellCycleSystem(BaseSystem):
    """The Boolean network of the budding yeast cell cycle of Li et al.

    It holds eleven proteins and their regulation.

    Every protein turns on or off with the sign of the summed activations and inhibitions by the active proteins, and
    the proteins Cln3, Cln1,2, Swi5, Cdc20, and Mcm1 decay without input. Started from the G1 state with Cln3 on, the
    cell size signal, the network runs through the phases of the cycle into the stationary G1 state. The system has the
    values `<protein>.x`.

    `simulate()` runs to time 15 in frames 1 apart by default.

    Args:
        active:
            The proteins that are on at the start, among `Cln3`, `MBF`, `SBF`, `Cln1_2`, `Cdh1`, `Swi5`, `Cdc20`,
            `Clb5_6`, `Sic1`, `Clb1_2`, and `Mcm1`.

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
        - Li et al. 2004
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import YeastCellCycleSystem
        >>> [node.label for node in YeastCellCycleSystem().prepare().system_.elements if node.x]
        ['Cln3', 'Cdh1', 'Sic1']
    """

    _horizon = np.arange(16.0)

    _topics = ('boolean network', 'gene regulation', 'discrete map', 'cell cycle')

    def __init__(
        self,
        *,
        active: Sequence[str] = YEAST_START,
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
        self.active = active

    def _build_system(self) -> System:
        """Return the system of the Boolean network of the yeast cell cycle of Li et al."""
        nodes = [BooleanNodeElement(name, x=int(name in self.active)) for name in YEAST_NODES]
        functions = [
            ThresholdFunctionInteraction(
                f'regulation_{name}',
                target=name,
                inputs=tuple(source for source, _ in YEAST_INPUTS[name]),
                weights=[float(weight) for _, weight in YEAST_INPUTS[name]],
                decays=name in YEAST_DECAYING,
            )
            for name in YEAST_NODES
        ]
        return System(self.label, elements=nodes, interactions=functions)
