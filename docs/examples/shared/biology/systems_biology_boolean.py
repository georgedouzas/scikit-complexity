"""The Boolean functions that the Boolean network scripts of systems biology share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Callable, Mapping, Sequence
from math import prod
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression

from shared.biology.networks import BooleanNodeElement
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

type Rule = Callable[..., bool]


THREE_GENE_RULES: dict[str, tuple[tuple[str, ...], Rule]] = {
    'g1': (('g2', 'g3'), lambda g2, g3: g2 and not g3),
    'g2': (('g1',), lambda g1: not g1),
    'g3': (('g2', 'g3'), lambda g2, g3: not g3 or g2),
}


class BooleanFunctionInteraction(Interaction):
    """Synchronous update of a node by a truth table of any number of input nodes.

    A table of `2^k` entries reads the `k` inputs as the bits of a binary number, from the most significant, and gives
    the next value of the target. The update is the sum, over the patterns whose entry is 1, of the product that is 1
    exactly on that pattern.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the updated node.

        inputs:
            The paths of the input nodes, in the order of the bits of the table.

        table:
            The next value of the target for each of the `2^k` input patterns.

    Raises:
        ValidationError:
            The table does not have one entry per pattern of the inputs.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        inputs: tuple[Role, ...],
        table: tuple[int, ...] = (0,),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.table = table

    def _get_pattern(self, inputs: Sequence[Expression], index: int) -> Expression:
        """Return the product that is 1 when the inputs spell an index.

        The inputs are read as bits from the most significant.
        """
        bits = [(index >> (len(inputs) - 1 - position)) & 1 for position in range(len(inputs))]
        return prod((value if bit else 1 - value for value, bit in zip(inputs, bits, strict=True)), start=SR(1))

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The table does not have one entry per pattern of the inputs.
        """
        super()._check()
        if len(self.table) != 2 ** len(self.inputs):
            error_msg = (
                f'BooleanFunction {self.label} reads {len(self.inputs)} inputs, which take {2 ** len(self.inputs)} '
                f'patterns, but its table has {len(self.table)} entries.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of the target by the truth table.

        Args:
            context:
                The namespace of the target and the inputs.
        """
        super()._prepare(context)
        inputs = [item.x for item in context.inputs]
        terms = [self._get_pattern(inputs, index) for index, entry in enumerate(self.table) if entry]
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target.x, sum(terms, start=SR(0)))]


class ThreeGeneBooleanNetworkSystem(BaseSystem):
    """The three-gene Boolean network of Raman, updated synchronously.

    The genes follow `g1* = g2 AND NOT g3`, `g2* = NOT g1`, and `g3* = NOT g3 OR g2`. Its eight states fall into two
    basins: the point attractor `011` and the cycle `001 -> 010 -> 111` of period three, which the state `100` enters.
    The system has the values `g1.x`, `g2.x`, and `g3.x`.

    Args:
        x:
            The initial values of `g1`, `g2`, and `g3`.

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
        - Raman 2021
    """

    _topics = ('boolean network', 'gene regulation', 'discrete map', 'attractors')

    @staticmethod
    def _get_truth_table(rule: Rule, arity: int) -> tuple[int, ...]:
        """Return the next value of a rule for every pattern of its inputs.

        The patterns are read as bits from the most significant.
        """
        return tuple(int(bool(rule(*pattern))) for pattern in itertools.product((0, 1), repeat=arity))

    @staticmethod
    def _get_rule_network(
        label: str,
        rules: dict[str, tuple[tuple[str, ...], Rule]],
        active: Sequence[str],
        knockouts: Sequence[str] = (),
    ) -> System:
        """Return the labelled Boolean network of rules.

        The active nodes are on and the knocked-out nodes kept off.
        """
        unknown = sorted((set(active) | set(knockouts)) - set(rules))
        if unknown:
            error_msg = f'Unknown nodes {unknown}. Use names among {list(rules)}.'
            raise ValidationError(error_msg)
        nodes = [BooleanNodeElement(name, x=int(name in active and name not in knockouts)) for name in rules]
        functions = [
            BooleanFunctionInteraction(
                f'function_{name}',
                target=name,
                inputs=tuple(inputs),
                table=(
                    (0,) * 2 ** len(inputs)
                    if name in knockouts
                    else ThreeGeneBooleanNetworkSystem._get_truth_table(rule, len(inputs))
                ),
            )
            for name, (inputs, rule) in rules.items()
        ]
        return System(label, elements=nodes, interactions=functions)

    def __init__(
        self,
        *,
        x: Sequence[int] = (1, 0, 0),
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
        self.x = x

    def _build_system(self) -> System:
        """Return the system of the three-gene Boolean network of Raman."""
        active = [name for name, value in zip(THREE_GENE_RULES, self.x, strict=True) if value]
        return ThreeGeneBooleanNetworkSystem._get_rule_network(self.label, THREE_GENE_RULES, active)
