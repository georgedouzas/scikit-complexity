"""
# Generalized logical network

Multi-valued variables step one level at a time towards the focal levels their regulators set, as random asynchronous
events. A negative circuit runs around a cycle of its state graph, a sustained oscillation, while a positive circuit
stops in one of two stable states.
"""

# %%
# The example builds `GeneralizedLogicalNetworkSystem` with the negative circuit, and the observer saves every frame
# with the default blueprint, whose primary view is the time series of the levels.

import collections
import itertools
import math
from collections.abc import Mapping, Sequence
from itertools import product
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, SR, Expression

from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, JumpLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

NEGATIVE_CIRCUIT: Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]] = {
    'x': (('y',), (1,), {(False,): 2, (True,): 0}),
    'y': (('x',), (2,), {(False,): 0, (True,): 1}),
}


type Regulations = Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]]


class LogicalVariableElement(Element):
    """Variable of a generalised logical network.

    It is a discrete level from zero to its largest level.

    The levels stand for qualitative concentrations, such as absent, basal, medium, or high, cut at the thresholds at
    which the variable acts on its targets.

    Args:
        label:
            The label of the variable.

        level:
            The initial level.
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.level = level


class LogicalRegulationInteraction(Interaction):
    """Regulation of a logical variable.

    It steps one level at a time towards the focal level its regulators set.

    In the formalism of Thomas, every regulator acts when its level reaches its threshold. The logical parameters map
    every combination of acting regulators, a tuple of truth values in the order of the regulators, to the focal level
    of the target. The target rises or falls by one level towards its focal level at the unit rate, so the transitions
    of all variables are asynchronous random events.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the regulated variable.

        regulators:
            The paths of the regulating variables.

        thresholds:
            The level at which every regulator acts, in the order of the regulators.

        parameters:
            The focal level of the target for every combination of acting regulators.
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        regulators: tuple[Role, ...] = (),
        thresholds: Sequence[int] = (),
        parameters: Mapping[tuple[bool, ...], int] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.regulators = regulators
        self.thresholds = thresholds
        self.parameters = parameters

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the steps of the target up and down towards its focal level.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        level = s.target.level
        focal = self._get_focal(s.regulators)
        self.laws_ = [
            DynamicLaw(jumps={'jump': {'frequency': where(focal > level, 1, 0), 'change': {level: 1}}}),
            DynamicLaw(jumps={'jump': {'frequency': where(focal < level, 1, 0), 'change': {level: -1}}}),
        ]

    def _get_focal(self, regulators: Sequence[SimpleNamespace]) -> Expression:
        """Return the focal level of the target.

        It is the logical parameter of the regulators that act.
        """
        parameters = self.parameters or {}
        focal: Expression = SR(0)
        for acting in product((False, True), repeat=len(regulators)):
            indicator: Expression = SR(1)
            for regulator, threshold, active in zip(regulators, self.thresholds, acting, strict=True):
                indicator *= (
                    where(regulator.level >= threshold, 1, 0) if active else where(regulator.level < threshold, 1, 0)
                )
            focal += parameters.get(acting, 0) * indicator
        return focal


class GeneralizedLogicalNetworkSystem(BaseSystem):
    """A generalised logical network of Thomas.

    Its variables step asynchronously towards focal levels.

    Every variable takes discrete levels, and each of its regulators acts once its level reaches a threshold. The
    logical parameters give the focal level of the variable for every combination of acting regulators, and the variable
    rises or falls one level at a time towards it, each step a random event, so the dynamics explores the asynchronous
    state transition graph. The default is the negative circuit of a three-level `x` that activates `y` at its second
    threshold and a Boolean `y` that represses `x`, whose state graph is a cycle, a sustained oscillation. A positive
    circuit, two mutual repressors, has two stable states instead. The system has the levels `<variable>.level`.

    Args:
        regulations:
            For every variable, its regulators, their thresholds, and the logical parameters of its focal level, or
            `None` for the negative circuit.

        levels:
            The initial level of every variable, or `None` for 0.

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
        - Thomas 1991
        - Raman 2021
    """

    _topics = ('logical network', 'multi-valued', 'asynchronous', 'thomas', 'jumps')

    def __init__(
        self,
        *,
        regulations: Regulations | None = None,
        levels: Mapping[str, int] | None = None,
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
        self.regulations = regulations
        self.levels = levels

    def _build_system(self) -> System:
        """Return the system of a generalised logical network of Thomas."""
        network = NEGATIVE_CIRCUIT if self.regulations is None else self.regulations
        start = self.levels or {}
        return System(
            self.label,
            elements=[LogicalVariableElement(name, level=float(start.get(name, 0))) for name in network],
            interactions=[
                LogicalRegulationInteraction(
                    f'{name}_regulation',
                    target=name,
                    regulators=tuple(regulators),
                    thresholds=tuple(thresholds),
                    parameters=dict(parameters),
                )
                for name, (regulators, thresholds, parameters) in network.items()
            ],
        )


POSITIVE_CIRCUIT: Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]] = {
    'x': (('y',), (1,), {(False,): 2, (True,): 0}),
    'y': (('x',), (1,), {(False,): 1, (True,): 0}),
}

SYSTEM = 'generalized_logical_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    GeneralizedLogicalNetworkSystem()
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.25, observers=[observer])
)

# %%
# The asynchronous state graph
# ----------------------------
# The transitions between consecutive frames should trace a cycle through the states of `x` and `y`.

states = list(
    zip(trajectory.get_values('x.level').astype(int), trajectory.get_values('y.level').astype(int), strict=True),
)
moves = collections.Counter((a, b) for a, b in itertools.pairwise(states) if a != b)
fig, ax = plt.subplots(figsize=(6, 4.5))
for (start, end), count in moves.items():
    ax.annotate('', xy=end, xytext=start, arrowprops={'arrowstyle': '->', 'lw': 0.5 + count / 3})
visits = collections.Counter(states)
ax.scatter(*np.array(list(visits)).T, s=[20 * count for count in visits.values()], zorder=3)
ax.set_xticks([0, 1, 2])
ax.set_yticks([0, 1])
ax.set_xlabel('level of x')
ax.set_ylabel('level of y')
ax.set_title('Visited states and transitions of the negative circuit')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a negative circuit cycles and a positive one settles, and the
# shared nonnegative element holds.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(GeneralizedLogicalNetworkSystem())

# Test Thomas's rules: a negative circuit keeps cycling through its states, a positive one stops in a state.
cycle = GeneralizedLogicalNetworkSystem().set_params(random_state=0).prepare().simulate(horizon=_horizon(100, 0.5))
levels = np.c_[cycle.get_values('x.level'), cycle.get_values('y.level')]
assert levels.min() == 0
assert levels[:, 0].max() == 2
assert levels[:, 1].max() == 1
assert len({tuple(state) for state in levels[100:]}) >= 3
switch = (
    GeneralizedLogicalNetworkSystem(regulations=POSITIVE_CIRCUIT)
    .prepare()
    .system_.set_params(random_state=0)
    .prepare()
    .simulate(horizon=_horizon(50, 0.5))
)
final = switch
assert (final.get_values('x.level')[-20:] == final.get_values('x.level')[-1]).all()
assert (final.get_values('x.level')[-1], final.get_values('y.level')[-1]) in {(0.0, 1.0), (2.0, 0.0)}


def test_nonnegative_lists_its_value_and_its_members() -> None:
    """Test that a nonnegative element lists its label, its value `x`, and its members."""
    assert NonnegativeElement('S', x=990).get_params() == {'label': 'S', 'x': 990, 'n_members': None, 'space': None}


def test_nonnegative_value_is_a_state_when_a_law_changes_it() -> None:
    """Test that the value `x` is a state under a decay and a parameter without laws."""
    decay = ReactionInteraction('decay', reactants={('S', 'x'): 1}, k=1.0)
    changed = System(elements=[NonnegativeElement('S', x=1.0)], interactions=[decay]).prepare()
    kept = System(elements=[NonnegativeElement('S', x=1.0)]).prepare()
    assert changed.states_ == ('S.x',)
    assert kept.parameters_ == ('S.x',)


def test_nonnegative_rejects_a_negative_value() -> None:
    """Test that preparing rejects an element whose value is outside the nonnegative numbers."""
    with expect_error(ValidationError):
        System(elements=[NonnegativeElement('S', x=-1.0)]).prepare()


def test_nonnegative_members_form_a_distribution_over_classes() -> None:
    """Test that a nonnegative element on a lattice of classes has one value per class."""
    distribution = NonnegativeElement('distribution', x=np.full(5, 0.2), space=LatticeSpace(5, boundary='fixed'))
    decay = ReactionInteraction('decay', target='distribution', reactants={'x': 1}, k=1.0)
    trajectory = System(elements=[distribution], interactions=[decay]).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_lattice('distribution.x')[-1], 0.2 * np.exp(-1.0), rtol=1e-4)


# The shared nonnegative element of the general concepts lists its value, becomes a state under a law, rejects a
# negative value, and spreads over the classes of a lattice.
test_nonnegative_lists_its_value_and_its_members()
test_nonnegative_value_is_a_state_when_a_law_changes_it()
test_nonnegative_rejects_a_negative_value()
test_nonnegative_members_form_a_distribution_over_classes()
