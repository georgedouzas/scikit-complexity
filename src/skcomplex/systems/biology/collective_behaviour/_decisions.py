"""Collective decisions through stigmergy and contagion."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.reactions import ReactionInteraction
from ...general.reactions.types import Stoichiometry
from ..common.kinetics import CompartmentElement


class BranchElement(CompartmentElement):
    """Branch of a path that ants can take, holding its number `x` of pheromone marks.

    The marks are the ones left by the ants that took the branch.

    Args:
        label:
            The label of the branch.

        x:
            The initial number of marks.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import BranchElement
        >>> BranchElement('left', x=5.0).x
        5.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label, x=x)


class RatsElement(CompartmentElement):
    """Rats in one behavioural state, calm or nervous, counted by the state `x`.

    Args:
        label:
            The label of the state.

        x:
            The initial number of rats.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import RatsElement
        >>> RatsElement('calm', x=90.0).x
        90.0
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

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.collective_behaviour import BranchElement, TrailChoiceInteraction
        >>> choice = TrailChoiceInteraction('choice', chosen='left', other='right', mode='rate')
        >>> system = System(
        ...     elements=[BranchElement('left'), BranchElement('right')], interactions=[choice])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(21) * 0.1)
        >>> round(float(trajectory.get_values('left.x')[-1]), 3)
        1.025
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
        attraction = (s.k + s.chosen.x) ** s.h
        propensity: Expression = s.flux * attraction / (attraction + (s.k + s.other.x) ** s.h)
        return propensity


class AlarmInteraction(ReactionInteraction):
    """Calm rats that turn nervous on their own or by meeting nervous rats.

    They turn nervous at the alarm propensity.

    A calm rat turns nervous at rate `spontaneous + contagion * nervous / N`, where `N` is the total number of rats, so
    the propensity of the reaction calm to nervous is that rate times the calm rats. It is a `ReactionInteraction` that
    moves one rat from the calm to the nervous rats, a rate equation, or in stochastic mode a random event per rat.

    Args:
        label:
            The label of the interaction.

        calm:
            The path of the calm rats.

        nervous:
            The path of the nervous rats.

        spontaneous:
            The rate at which a calm rat turns nervous on its own.

        contagion:
            The rate at which a calm rat turns nervous when all others are nervous.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.collective_behaviour import AlarmInteraction, RatsElement
        >>> alarm = AlarmInteraction('alarm', calm='calm', nervous='nervous', mode='rate')
        >>> rats = [RatsElement('calm', x=90.0), RatsElement('nervous', x=10.0)]
        >>> system = System(elements=rats, interactions=[alarm])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(51) * 0.1)
        >>> round(float(trajectory.get_values('calm.x')[-1] + trajectory.get_values('nervous.x')[-1]), 6)
        100.0
    """

    def __init__(
        self,
        label: str,
        *,
        calm: Role,
        nervous: Role,
        spontaneous: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        contagion: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        mode: str = 'jump',
    ) -> None:
        super().__init__(label)
        self.calm = calm
        self.nervous = nervous
        self.spontaneous = spontaneous
        self.contagion = contagion
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the calm rats `x`.

        Every alarm takes one from them.
        """
        return {(self.calm, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the nervous rats `x`.

        Every alarm adds one to them.
        """
        return {(self.nervous, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the alarm propensity.

        The propensity is the rate at which a calm rat turns nervous times the calm rats.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the calm and the nervous rats.

        Returns:
            rate:
                The propensity of the alarm.
        """
        s = namespace
        calm, nervous = s.calm.x, s.nervous.x
        propensity: Expression = (s.spontaneous + s.contagion * nervous / (calm + nervous)) * calm
        return propensity


class BinaryAntDecisionSystem(BaseSystem):
    """Ants that choose between two equal branches to a food source.

    The ants follow the marks of earlier ants.

    Every ant reinforces the branch it takes, so the first random fluctuations grow and most ants end up on one branch,
    the symmetry breaking of the double bridge experiment. The deterministic mode stays symmetric. The system has the
    marks `left.x` and `right.x`.

    `simulate()` runs to time 200 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import BinaryAntDecisionSystem
        >>> [branch.label for branch in BinaryAntDecisionSystem().prepare().system_.elements]
        ['left', 'right']
    """

    _horizon = np.arange(201.0)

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
        return System(self.label, elements=branches, interactions=[*evaporations, *choices])


class RatsSystem(BaseSystem):
    """A colony of calm and nervous rats, a mean-field contagion of nervousness.

    Nervousness spreads by contact and fades on its own, by three reactions of single rats among `N` well-mixed rats:
    a calm rat turns nervous on its own at the rate `spontaneous`, the spontaneous alarm, and by contagion at the rate
    `contagion * nervous / N`, proportional to the nervous share, and a nervous rat calms down at the rate `calming`.
    The reactions are rate equations, or random events of single rats in the mode `'jump'`.

    Without spontaneous alarm the colony has a phase transition at `contagion = calming`: below it every rat calms down,
    and above it a share `1 - calming / contagion` of the rats stays nervous. The system has the numbers `calm.x` and
    `nervous.x`.

    It is not the nervous rats of Gros (2015, Sec. 4.3.1), whose rats keep a comfort zone of area `a` in an area `A`:
    there a calm rat turns nervous when any nervous rat enters its comfort zone, at the probability
    `1 - exp(-n a)` for the density `n` of nervous rats, and a nervous rat calms down only when its comfort zone is
    empty, at the probability `exp(-rho a)` for the density `rho` of all rats, so the transition sits at the critical
    number of rats per comfort zone `rho a = 0.567`, not at a ratio of rates. This system keeps only the contagion and
    the calming of that model.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        n_rats:
            The number of rats.

        nervous:
            The initial number of nervous rats.

        spontaneous:
            The rate at which a calm rat turns nervous on its own.

        contagion:
            The rate at which a calm rat turns nervous when all others are nervous.

        calming:
            The rate at which a nervous rat calms down.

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
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import RatsSystem
        >>> [group.x for group in RatsSystem().prepare().system_.elements]
        [95.0, 5.0]
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('contagion', 'phase transition', 'jump process')

    def __init__(
        self,
        *,
        n_rats: int = 100,
        nervous: int = 5,
        spontaneous: float = 0.01,
        contagion: float = 2.0,
        calming: float = 1.0,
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
        self.n_rats = n_rats
        self.nervous = nervous
        self.spontaneous = spontaneous
        self.contagion = contagion
        self.calming = calming
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of a colony of calm and nervous rats."""
        groups = [
            RatsElement('calm', x=float(self.n_rats - self.nervous)),
            RatsElement('nervous', x=float(self.nervous)),
        ]
        alarm = AlarmInteraction(
            'alarm',
            calm='calm',
            nervous='nervous',
            spontaneous=self.spontaneous,
            contagion=self.contagion,
            mode=self.mode,
        )
        calming_reaction = ReactionInteraction(
            'calming',
            reactants={('nervous', 'x'): 1},
            products={('calm', 'x'): 1},
            k=self.calming,
            mode=self.mode,
        )
        return System(self.label, elements=groups, interactions=[alarm, calming_reaction])
