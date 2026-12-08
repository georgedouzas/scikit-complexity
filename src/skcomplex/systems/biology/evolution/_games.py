"""Evolution systems: evolutionary games.

The strategies spread with their payoff.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.populations import ReplicatorInteraction

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})
STRATEGIES = 3


class CyclicSpeciesElement(Element):
    """Site of a lattice of rock, paper, and scissors, 0, 1, and 2.

    Each strategy beats the one before it.

    The sites update one at a time in random order by a `CyclicInvasionInteraction`, and a site adopts the strategy of a
    random neighbour that beats it.

    Args:
        label:
            The label of the site or the lattice group.

        strategy:
            The initial strategy, 0, 1, or 2, one per site or shared.

        space:
            The lattice whose sites hold one strategy each, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.biology.evolution import CyclicSpeciesElement
        >>> CyclicSpeciesElement('site', strategy=2).strategy
        2
    """

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[float | Array, NN] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy


class StrategyElement(Element):
    """Strategy of an evolutionary game, with the share `x` of players.

    The share is the one of the population that plays the strategy.

    Args:
        label:
            The label of the strategy or of the group of strategies.

        x:
            The initial share, one per strategy or shared.

        n_members:
            The number of strategies, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.evolution import StrategyElement
        >>> StrategyElement('hawks', x=0.4).x
        0.4
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ReplicatorDynamicsSystem(BaseSystem):
    """The replicator dynamics of a game, by default hawks and doves.

    Hawks and doves settle at a share `V / C` of hawks.

    Every strategy is a member of the group `population`, and it grows with its payoff above the mean payoff. The hawks
    and doves game has the payoff matrix `((V - C) / 2, V), (0, V / 2)` with hawks first. When the cost of a fight `C`
    exceeds the value `V`, hawks and doves coexist with `V / C` hawks, and otherwise hawks take over. A payoff matrix
    gives any other game, such as the prisoner's dilemma or rock, paper, scissors. The system has the shares
    `population.x` of the strategies, hawks first.

    `simulate()` runs to time 30 in frames 0.1 apart by default.

    Args:
        x:
            The initial shares of the strategies, or `None` for equal shares.

        payoff:
            The payoff matrix of another game, one row per strategy, or `None` for hawks and doves.

        V:
            The value of the resource contested by hawks and doves.

        C:
            The cost of a fight between hawks.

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
        - Taylor and Jonker 1978
        - Maynard Smith 1982
        - Gros 2015
        - Szabó and Fáth 2007

    Examples:
        >>> from skcomplex.systems.biology.evolution import ReplicatorDynamicsSystem
        >>> system = ReplicatorDynamicsSystem(payoff=((0, -1, 1), (1, 0, -1), (-1, 1, 0))).prepare().system_
        >>> system.elements[0].n_members
        3
    """

    _horizon = np.arange(301) * 0.1

    _topics = ('evolutionary game', 'replicator', 'ode', 'game theory')

    def __init__(
        self,
        *,
        x: Sequence[float] | None = None,
        payoff: Sequence[Sequence[float]] | None = None,
        V: float = 2.0,
        C: float = 3.0,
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
        self.payoff = payoff
        self.V = V
        self.C = C

    def _build_system(self) -> System:
        """Return the system of replicator dynamics of a game."""
        matrix = (
            (((self.V - self.C) / 2, self.V), (0.0, self.V / 2))
            if self.payoff is None
            else tuple(tuple(row) for row in self.payoff)
        )
        strategies = len(matrix)
        shares = [1 / strategies] * strategies if self.x is None else list(self.x)
        population = StrategyElement('population', x=shares, n_members=strategies)
        weights = np.asarray(matrix, dtype=float)
        replication = ReplicatorInteraction(
            'replication',
            target='population',
            fitness=lambda s: reduction(s.target.x, weights=weights),
        )
        return System(self.label, elements=[population], interactions=[replication])


class CyclicInvasionInteraction(Interaction):
    """Invasion of the sites of rock, paper, and scissors by a random neighbour that beats them.

    The sites update one at a time in a random order, and each adopts the strategy of a random von Neumann neighbour
    when that strategy beats its own, rock 0 beaten by paper 1, paper by scissors 2, and scissors by rock.

    Args:
        label:
            The label of the interaction.

        target:
            The sites whose state `strategy` the rule updates.

    Examples:
        >>> from skcomplex.systems.biology.evolution import CyclicInvasionInteraction
        >>> CyclicInvasionInteraction('invasion', target='lattice').target
        'lattice'
    """

    def __init__(self, label: str, *, target: Role = 'lattice') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _invade(strategy: Array, *around: Array, random: Array, **kwargs: object) -> Array:
        """Return the strategy of every site after invasion.

        A random neighbour that beats a site invades it.
        """
        choice = np.minimum((random * len(around)).astype(int), len(around) - 1)
        neighbor = np.choose(choice, np.stack(around))
        beaten = neighbor == np.mod(strategy + 1, STRATEGIES)
        return np.where(beaten, neighbor, strategy)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the invasion of the sites as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        strategy = context.target.strategy
        self.laws_: list[BaseLaw] = [
            UpdateLaw(
                strategy,
                self._invade,
                neighborhood=NEAREST,
                schedule='random-sequential',
                label=self.label,
                stochastic=True,
            ),
        ]


class RockPaperScissorsSystem(BaseSystem):
    """Rock, paper, and scissors on a lattice.

    Cyclic invasions keep the three strategies coexisting.

    Starting from random strategies, the strategies chase each other in domains and fronts, and each keeps about a third
    of the lattice. The system has the strategies `lattice.strategy`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial strategies.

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
        - Szabó and Fáth 2007
        - Reichenbach, Mobilia, and Frey 2007

    Examples:
        >>> from skcomplex.systems.biology.evolution import RockPaperScissorsSystem
        >>> RockPaperScissorsSystem(shape=(10, 10), random_state=0).prepare().system_.elements[0].strategy.shape
        (10, 10)
    """

    _horizon = np.arange(101.0)

    _topics = ('evolutionary game', 'lattice', 'cyclic dominance', 'spirals', 'stochastic')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (60, 60),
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
        self.shape = shape

    def _build_system(self) -> System:
        """Return the system of rock, paper, and scissors on a lattice."""
        strategies = check_random_state(self.random_state).integers(0, STRATEGIES, size=tuple(self.shape)).astype(float)
        return System(
            self.label,
            elements=[
                CyclicSpeciesElement('lattice', strategy=strategies, space=LatticeSpace(tuple(self.shape))),
            ],
            interactions=[
                CyclicInvasionInteraction('invasion', target='lattice'),
            ],
        )
