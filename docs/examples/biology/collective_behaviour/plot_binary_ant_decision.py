"""
# Binary ant decision

Ants that reach two equal branches to a food source follow the marks of earlier ants, and every ant reinforces the
branch it takes. A random early lead on one branch is amplified until most of the colony uses it, the symmetry
breaking of the double bridge experiment.
"""

# %%
# The system runs as a stochastic process of single ants arriving at the fork. The observer saves every step with the
# default blueprint, whose primary view is the time series of the ants on each branch.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import CompartmentElement
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction, Stoichiometry
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class BranchElement(CompartmentElement):
    """Branch of a path that ants can take, holding its number `x` of pheromone marks.

    The marks are the ones left by the ants that took the branch.

    Args:
        label:
            The label of the branch.

        x:
            The initial number of marks.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label, x=x)


class TrailChoiceInteraction(ReactionInteraction):
    """Choice of a branch by arriving ants, with Deneubourg's probability.

    The probability is `(k + x)^h / ((k + x)^h + (k + x')^h)`.

    Ants arrive at the fork at rate `flux`, and each takes the chosen branch with a probability that grows with its
    marks `x` against the marks `x'` of the other branch, and marks it. It is a `ReactionInteraction` that produces one
    mark on the chosen branch at that propensity and reads the other branch as a modifier, a rate equation, or in
    stochastic mode a random event per ant.

    Args:
        label:
            The label of the interaction.

        chosen:
            The path of the branch this choice marks.

        other:
            The path of the competing branch.

        flux:
            The rate at which ants arrive at the fork.

        k:
            The attractiveness of an unmarked branch.

        h:
            The nonlinearity of the choice.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        chosen: Role,
        other: Role,
        flux: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        h: Annotated[float, RealSet.open(0, oo)] = 2.0,
        mode: str = 'jump',
    ) -> None:
        super().__init__(label)
        self.chosen = chosen
        self.other = other
        self.flux = flux
        self.k = k
        self.h = h
        self.mode = mode

    def _get_products(self) -> Stoichiometry:
        """Return the marks `x` of the chosen branch.

        Every choice adds one to them.
        """
        return {(self.chosen, 'x'): 1}

    def _get_modifiers(self) -> Stoichiometry:
        """Return the marks `x` of the other branch.

        The choice reads them.
        """
        return {(self.other, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the rate of ants that choose the branch.

        The rate is `flux` times Deneubourg's probability.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the chosen and the other branch.

        Returns:
            rate:
                The propensity of the marking.
        """
        s = namespace
        attraction = (s.get_value('k') + s.get_value(f'{self.chosen}.x')) ** s.get_value('h')
        propensity: Expression = (
            s.get_value('flux')
            * attraction
            / (attraction + (s.get_value('k') + s.get_value(f'{self.other}.x')) ** s.get_value('h'))
        )
        return propensity


class BinaryAntDecisionSystem(BaseSystem):
    """Ants that choose between two equal branches to a food source.

    The ants follow the marks of earlier ants.

    Every ant reinforces the branch it takes, so the first random fluctuations grow and most ants end up on one branch,
    the symmetry breaking of the double bridge experiment. The deterministic mode stays symmetric. The system has the
    marks `left.x` and `right.x`.

    Args:
        flux:
            The rate at which ants arrive at the fork.

        k:
            The attractiveness of an unmarked branch.

        h:
            The nonlinearity of the choice.

        evaporation:
            The rate at which each mark evaporates.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Deneubourg et al. 1990
        - Gros 2015
    """

    _topics = ('stigmergy', 'collective decision', 'symmetry breaking', 'jump process')

    def __init__(
        self,
        *,
        flux: float = 1.0,
        k: float = 20.0,
        h: float = 2.0,
        evaporation: float = 0.0,
        mode: str = 'jump',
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
        self.flux = flux
        self.k = k
        self.h = h
        self.evaporation = evaporation
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of ants that choose between two equal branches to food.

        The branches lead to a food source.
        """
        branches = [BranchElement(label) for label in ('left', 'right')]
        evaporations = [
            ReactionInteraction(
                f'evaporation_{label}',
                reactants={(label, 'x'): 1},
                k=self.evaporation,
                mode=self.mode,
            )
            for label in ('left', 'right')
        ]
        choices = [
            TrailChoiceInteraction(
                f'choice_{chosen}',
                chosen=chosen,
                other=other,
                flux=self.flux,
                k=self.k,
                h=self.h,
                mode=self.mode,
            )
            for chosen, other in (('left', 'right'), ('right', 'left'))
        ]
        return System(self.label, components=[*branches, *evaporations, *choices])


SYSTEM = 'binary_ant_decision'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    BinaryAntDecisionSystem(mode='jump', random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Symmetry breaking across colonies
# ---------------------------------
# Both branches are equal, so the chosen branch differs from colony to colony, but each colony should end with a
# majority on one branch: the share of the left branch should split into two humps on either side of one half, while
# the deterministic mode stays exactly at one half.

shares = []
for seed in range(40):
    trajectory = BinaryAntDecisionSystem(mode='jump', random_state=seed).prepare().simulate(horizon=np.arange(201))
    left, right = trajectory.get_values('left.x')[-1], trajectory.get_values('right.x')[-1]
    shares.append(left / (left + right))
deterministic = BinaryAntDecisionSystem(mode='rate').prepare().simulate(horizon=np.arange(201))
even = deterministic.get_values('left.x')[-1] / (
    deterministic.get_values('left.x')[-1] + deterministic.get_values('right.x')[-1]
)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(shares, bins=np.linspace(0, 1, 21))
ax.axvline(even, color='black', linestyle='--', label=f'deterministic mode: {even:.2f}')
ax.set_xlabel('share of ants on the left branch after 200 steps')
ax.set_ylabel('colonies')
ax.set_title('Forty colonies each pick one branch')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the ants pick one branch in most stochastic runs while the
# deterministic mode stays symmetric.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BinaryAntDecisionSystem(mode='jump', random_state=0))

shares = []
for seed in range(5):
    state = (
        BinaryAntDecisionSystem()
        .prepare()
        .system_.set_params(random_state=seed)
        .prepare()
        .simulate(horizon=_frames(1000, 10))
        .states[-1]
    )
    shares.append(state.max() / state.sum())
assert sum(share > 0.75 for share in shares) >= 4
state = BinaryAntDecisionSystem(mode='rate').prepare().system_.prepare().simulate(horizon=_frames(1000, 10)).states[-1]
assert abs(state[0] - state[1]) <= 1e-6 * abs(state[1]) + 1e-12
