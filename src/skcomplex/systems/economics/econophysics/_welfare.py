"""Econophysics systems: the kinetic theory of wealth classes.

Welfare policies act on the encounters.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction
from ....core.components.laws.utils import moment, reduction
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.elements import NonnegativeElement
from ...general.kinetics import EncounterInteraction


class WealthDensityElement(NonnegativeElement):
    """Value `x` of the density of agents at one wealth class.

    A wealth distribution is this element on a lattice of wealth classes, with one value per class, and the exchanges
    and the welfare policy change it. The element has no laws of its own.

    Args:
        label:
            The label of the element, unique among the components of its system.

        x:
            The initial density, a nonnegative number.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, such as a lattice of classes, or `None` for none.

    Examples:
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.systems.economics.econophysics import WealthDensityElement
        >>> classes = LatticeSpace(5, boundary='fixed')
        >>> WealthDensityElement('wealth', x=[0.2] * 5, space=classes).x
        [0.2, 0.2, 0.2, 0.2, 0.2]
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, n_members=n_members, space=space)


def exchange_table(classes: int, cooperation: object, competition: object) -> npt.NDArray[np.object_]:
    """Return the transition table of encounters between wealth classes, `A[h, k, i]`.

    A candidate of class `h` that meets a richer field particle moves one class up with probability `cooperation`
    and one class down with probability `competition`. One that meets a poorer field particle moves one class up with
    probability `competition` and one class down with probability `cooperation`. So competition makes the rich richer
    and the poor poorer, and cooperation does the opposite. A move past the poorest or the richest class is not made.

    Args:
        classes:
            The number of wealth classes.

        cooperation:
            The probability of the move that narrows the gap between the two classes, a number or a parameter.

        competition:
            The probability of the move that widens it, a number or a parameter.

    Returns:
        table:
            The transition probabilities, which sum to one over the outcomes.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import exchange_table
        >>> exchange_table(3, 0.2, 0.3)[0, 2].astype(float).tolist()
        [0.8, 0.2, 0.0]
    """
    table = np.zeros((classes, classes, classes), dtype=object)
    for candidate in range(classes):
        for field in range(classes):
            gap = int(np.sign(field - candidate))
            moves = {candidate + gap: cooperation, candidate - gap: competition} if gap else {}
            for outcome, probability in moves.items():
                if 0 <= outcome < classes:
                    table[candidate, field, outcome] += probability
            table[candidate, field, candidate] += 1.0 - table[candidate, field].sum()
    return table


class WealthExchangeInteraction(EncounterInteraction):
    """Conservative encounters between wealth classes.

    They include cooperation and competition. A candidate of class `h` meets a field particle of class `k` at the rate
    `eta` and moves by the transition table of `exchange_table`.

    Args:
        label:
            The label of the interaction.

        candidate:
            The path of the distribution over wealth classes whose particles move.

        field:
            The path of the distribution over wealth classes they meet, the candidate again.

        classes:
            The number of wealth classes.

        eta:
            The encounter rate.

        cooperation:
            The probability of the move that narrows the gap between the classes of an encounter.

        competition:
            The probability of the move that widens it.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import WealthExchangeInteraction
        >>> WealthExchangeInteraction('exchange', candidate='wealth', field='wealth').competition
        0.3
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: str,
        field: str,
        classes: Annotated[int, RealSet.open(0, oo)] = 9,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        cooperation: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        competition: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label, candidate=candidate, field=field, rate=self._get_rate, kernel=self._get_kernel)
        self.classes = classes
        self.eta = eta
        self.cooperation = cooperation
        self.competition = competition

    def _get_rate(self, s: SimpleNamespace) -> Expression:
        """Return the encounter rate `eta`."""
        return s.eta

    def _get_kernel(self, s: SimpleNamespace) -> npt.NDArray[np.object_]:
        """Return the transition table of the encounters.

        It uses the cooperation and competition parameters.
        """
        return exchange_table(int(self.classes), s.cooperation, s.competition)


def policy_table(classes: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the rate pattern and the transition table of a welfare policy.

    The policy taxes the rich and helps the poor. The policy moves a candidate of the richest third of the classes one
    class down, and a candidate of the poorest third one class up, and leaves the middle classes alone.

    Args:
        classes:
            The number of wealth classes.

    Returns:
        pattern:
            The rate pattern `eta[h, 0]`, 1 for the classes the policy acts on and 0 for the others.

        table:
            The transition table `A[h, 0, i]` of the policy.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import policy_table
        >>> policy_table(3)[0].ravel().tolist()
        [1.0, 0.0, 1.0]
    """
    pattern = np.zeros((classes, 1))
    table = np.zeros((classes, 1, classes))
    third = max(1, classes // 3)
    for candidate in range(classes):
        outcome = candidate + 1 if candidate < third else candidate - 1 if candidate >= classes - third else candidate
        pattern[candidate, 0] = float(outcome != candidate)
        table[candidate, 0, outcome] = 1.0
    return pattern, table


class WelfarePolicyInteraction(EncounterInteraction):
    """Welfare policy that taxes the richest classes and helps the poorest.

    It is a micro-scale external action. The policy is an encounter whose field role binds a group with a fixed density,
    so it acts on the transitions of the population at the rate `tax` times that density, by the pattern and the table
    of `policy_table`.

    Args:
        label:
            The label of the interaction.

        candidate:
            The path of the distribution over wealth classes.

        field:
            The path of the group of one member whose fixed density is the strength of the policy.

        classes:
            The number of wealth classes.

        tax:
            The rate at which the policy moves the richest classes down and the poorest up.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import WelfarePolicyInteraction
        >>> WelfarePolicyInteraction('welfare', candidate='wealth', field='state').tax
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: str,
        field: str,
        classes: Annotated[int, RealSet.open(0, oo)] = 9,
        tax: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label, candidate=candidate, field=field, rate=self._get_rate, kernel=self._get_kernel)
        self.classes = classes
        self.tax = tax

    def _get_rate(self, s: SimpleNamespace) -> npt.NDArray[np.object_]:
        """Return the rate pattern of the policy times the tax."""
        pattern, _ = policy_table(int(self.classes))
        return pattern * s.tax

    def _get_kernel(self, s: SimpleNamespace) -> npt.NDArray[np.float64]:
        """Return the transition table of the policy."""
        _, table = policy_table(int(self.classes))
        return table


def wealth_classes(classes: int) -> npt.NDArray[np.float64]:
    """Return the wealth of every class.

    The wealth is evenly spaced from 0 for the poorest to 1 for the richest.

    Args:
        classes:
            The number of wealth classes.

    Returns:
        wealth:
            The wealth of every class.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import wealth_classes
        >>> wealth_classes(3).tolist()
        [0.0, 0.5, 1.0]
    """
    return np.linspace(0.0, 1.0, classes)


def gini_coefficient(s: SimpleNamespace, wealth: npt.NDArray[np.float64]) -> Expression:
    """Return the Gini coefficient of a distribution over wealth classes.

    Every member of its group reads it. The coefficient is `sum_ij f_i f_j |w_i - w_j| / (2 F M)`, with the density `F`
    and the total wealth `M`.

    Args:
        s:
            The namespace of one member of the distribution.

        wealth:
            The wealth of every class.

    Returns:
        gini:
            The coefficient as an expression of reductions.
    """
    spread = reduction(s.x, weights=np.abs(wealth[:, None] - wealth[None, :]))
    return reduction(s.x * spread) / (2 * moment(s.x, 0, wealth) * moment(s.x, 1, wealth))


def wealth_density(s: SimpleNamespace, wealth: npt.NDArray[np.float64]) -> Expression:
    """Return the density of a distribution over wealth classes, its order-0 moment.

    Args:
        s:
            The namespace of one member of the distribution.

        wealth:
            The wealth of every class.

    Returns:
        density:
            The order-0 moment.
    """
    return moment(s.x, 0, wealth)


def mean_wealth(s: SimpleNamespace, wealth: npt.NDArray[np.float64]) -> Expression:
    """Return the mean wealth of a distribution over wealth classes.

    Args:
        s:
            The namespace of one member of the distribution.

        wealth:
            The wealth of every class.

    Returns:
        mean:
            The normalized first moment.
    """
    return moment(s.x, 1, wealth, normalized=True)


def wealth_observables(classes: int) -> list[Observable]:
    """Return the density, the mean wealth, and the Gini coefficient of a distribution.

    The distribution is `wealth`, over wealth classes.

    Args:
        classes:
            The number of wealth classes.

    Returns:
        observables:
            The observables, each reading the moments of the distribution.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import wealth_observables
        >>> [item.label for item in wealth_observables(9)]
        ['density', 'mean_wealth', 'gini']
    """
    wealth = wealth_classes(classes)
    return [
        Observable('density', partial(wealth_density, wealth=wealth), group='wealth'),
        Observable('mean_wealth', partial(mean_wealth, wealth=wealth), group='wealth'),
        Observable('gini', partial(gini_coefficient, wealth=wealth), group='wealth'),
    ]


class KineticWealthWelfareSystem(BaseSystem):
    """The kinetic theory of wealth classes.

    A positive tax adds a welfare policy. The population is a distribution over wealth classes, a site group on a
    lattice of the classes. Encounters between classes move particles one class up or down, with cooperation narrowing
    the gaps and competition widening them, so the total density stays constant. When competition wins, wealth polarises
    toward the poorest and the richest classes, and the Gini coefficient grows. A welfare policy is an encounter with a
    group of fixed density, which moves the richest third of the classes down and the poorest third up and lowers the
    stationary Gini coefficient.

    The system has the distribution `wealth`, the encounters `exchange`, and with a tax the group `state` and the policy
    `welfare`. Its standard observables are the density, the mean wealth, and the Gini coefficient of `wealth`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        n_classes:
            The number of wealth classes.

        cooperation:
            The probability of the move that narrows the gap between the classes of an encounter.

        competition:
            The probability of the move that widens it.

        eta:
            The encounter rate.

        tax:
            The rate of the welfare policy, 0 for none.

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
        - Bellomo et al. 2017
        - Dolfin and Lachowicz 2014
        - Bertotti and Delitala 2008

    Examples:
        >>> from skcomplex.systems.economics.econophysics import KineticWealthWelfareSystem
        >>> [item.label for item in KineticWealthWelfareSystem(tax=0.2).prepare().system_.interactions]
        ['exchange', 'welfare']
    """

    _horizon = np.arange(101.0)

    _topics = ('wealth', 'kinetic', 'distribution', 'welfare')

    @staticmethod
    def _get_classes_of(system: System) -> int:
        """Return the number of wealth classes of a system, the size of its distribution."""
        return int(np.size(next(item.x for item in system.elements if item.label == 'wealth')))

    def __init__(
        self,
        *,
        n_classes: int = 9,
        cooperation: float = 0.2,
        competition: float = 0.3,
        eta: float = 1.0,
        tax: float = 0.0,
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
        self.n_classes = n_classes
        self.cooperation = cooperation
        self.competition = competition
        self.eta = eta
        self.tax = tax

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        initial = np.exp(-((wealth_classes(self.n_classes) - 0.5) ** 2) / 0.05)
        components = [
            WealthDensityElement(
                'wealth',
                x=initial / initial.sum(),
                space=LatticeSpace(self.n_classes, boundary='fixed'),
            ),
        ]
        interactions: list[BaseInteraction] = [
            WealthExchangeInteraction(
                'exchange',
                candidate='wealth',
                field='wealth',
                classes=self.n_classes,
                eta=self.eta,
                cooperation=self.cooperation,
                competition=self.competition,
            ),
        ]
        if self.tax > 0:
            components.append(WealthDensityElement('state', x=[1.0], n_members=1))
            interactions.append(
                WelfarePolicyInteraction(
                    'welfare',
                    candidate='wealth',
                    field='state',
                    classes=self.n_classes,
                    tax=self.tax,
                ),
            )
        system = System(
            self.label,
            elements=components,
            interactions=interactions,
            space=LatticeSpace(self.n_classes, boundary='fixed'),
        )
        classes = KineticWealthWelfareSystem._get_classes_of(system)
        return system.set_params(observables=tuple(wealth_observables(classes)))
