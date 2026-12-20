"""
# Evolutionary dynamics with game transitions

Su, McAvoy, Wang, and Nowak let the game on every edge of a graph depend on the actions played on it. Mutual
cooperation keeps a valuable donation game, and any defection moves the edge to a less valuable one. The transitions
make defection costly in the future and lower the benefit-to-cost ratio that cooperation needs.
"""

# %%
# A hundred players on a random regular graph of degree four play donation games of benefits `b1 = 3.5` and
# `b2 = 2.6` at cost 1, under death-birth updating with weak selection. The default blueprint shows the strategies.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, IntArray, Observable, Role, check_random_state

UPDATES = ('death-birth', 'pairwise')


MUTUAL_COOPERATION = 2


class DonorView(AgentViewProtocol, Protocol):
    """View of a player of the game transitions system, with its states as attributes."""

    strategy: float
    payoff: float


class DonorElement(Element):
    """Player of donation games on the edges of a graph.

    It is a cooperator at 1 and a defector at 0.

    Args:
        label:
            The label of the player or the group.

        strategy:
            The strategy, 1 to cooperate and 0 to defect.

        payoff:
            The payoff accumulated over the games with every neighbour in the last time step.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'strategy', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        payoff: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.strategy = strategy
        self.payoff = payoff


class GameTransitionsInteraction(Interaction):
    """Evolutionary dynamics with game transitions.

    The game on every edge follows the actions played on it. Every edge of the graph carries game 1 or game 2, donation
    games where a cooperator pays `c` to give its partner `b1` or `b2`, and every edge starts with game 1. In every time
    step every player plays the game of every edge with its neighbour and accumulates the payoff `pi`, of fitness
    `1 - delta + delta pi`. Under death-birth updating a uniformly drawn player dies and its neighbours compete for the
    site in proportion to their fitness, and under pairwise comparison a uniformly drawn player copies a random
    neighbour with the probability `1 / (1 + exp(-delta (pi_j - pi_i)))`. The games then change: an edge goes to game 2
    with the probability `after_cooperation` after mutual cooperation, with `after_defection` after one defection, and
    surely after mutual defection, and to game 1 otherwise. The newcomer of a site plays the games of its prior
    occupant. Every step of the system has one time step per player, and the share of edges with game 1 is reported as
    `game_one`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of players on the nodes of a network.

        first_benefit:
            The benefit `b1` of the more valuable game 1.

        second_benefit:
            The benefit `b2` of game 2.

        cost:
            The cost `c` of cooperating.

        selection:
            The intensity `delta` of selection.

        after_cooperation:
            The probability `p` of game 2 after mutual cooperation.

        after_defection:
            The probability `q` of game 2 after one cooperation and one defection.

        transitions:
            Whether the games change, or every edge plays game 1 throughout.

        update:
            `'death-birth'` or `'pairwise'`.

    Raises:
        ValidationError:
            The update is unknown, raised by `prepare`.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('game_one',)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        first_benefit: float = 3.5,
        second_benefit: float = 2.6,
        cost: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        selection: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        after_cooperation: Annotated[float, RealSet.closed(0, 1)] = 0.0,
        after_defection: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        transitions: bool = True,
        update: str = 'death-birth',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.first_benefit = first_benefit
        self.second_benefit = second_benefit
        self.cost = cost
        self.selection = selection
        self.after_cooperation = after_cooperation
        self.after_defection = after_defection
        self.transitions = transitions
        self.update = update

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The update is unknown.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the evolution rule.

        Args:
            s:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._evolve)]

    def _get_edges(self, players: list[DonorView]) -> tuple[IntArray, IntArray]:
        """Return the two ends of every edge, as indices of the players."""
        index = {player.id: position for position, player in enumerate(players)}
        pairs = sorted(
            {
                (min(index[player.id], index[other.id]), max(index[player.id], index[other.id]))
                for player in players
                for other in player.get_neighbors()
                if other.group == player.group
            },
        )
        ends = np.array(pairs, dtype=int).reshape(-1, 2)
        return ends[:, 0], ends[:, 1]

    def _get_payoffs(self, strategies: Array, games: Array, first: IntArray, second: IntArray) -> Array:
        """Return the payoff of every player over the games of all its edges."""
        benefits = np.where(games == 1, self.first_benefit, self.second_benefit)
        gains = benefits * strategies[second] - self.cost * strategies[first]
        returns = benefits * strategies[first] - self.cost * strategies[second]
        return np.bincount(first, gains, strategies.size) + np.bincount(second, returns, strategies.size)

    def _replace(self, strategies: Array, payoffs: Array, neighbors: list[IntArray], rng: np.random.Generator) -> None:
        """Replace the strategy of one uniformly drawn player.

        The replacement is by death-birth or pairwise comparison.
        """
        player = int(rng.integers(strategies.size))
        around = neighbors[player]
        if around.size == 0:
            return
        if self.update == 'pairwise':
            other = int(around[rng.integers(around.size)])
            exponent = np.clip(-self.selection * (payoffs[other] - payoffs[player]), -500.0, 500.0)
            if rng.random() < 1 / (1 + np.exp(exponent)):
                strategies[player] = strategies[other]
            return
        fitness = np.maximum(1 - self.selection + self.selection * payoffs[around], 1e-12)
        strategies[player] = strategies[around[rng.choice(around.size, p=fitness / fitness.sum())]]

    def _evolve(self, system: SystemView) -> None:
        """Run one time step per player.

        The step plays the games, replaces one player, and changes the games.

        Args:
            system:
                The system.
        """
        players = cast(list[DonorView], system.get_agents(self.target))
        storage = system.storage
        if 'first' not in storage:
            sources, targets = self._get_edges(players)
            storage['first'], storage['second'] = sources, targets
            storage['games'] = np.ones(sources.size)
            storage['neighbors'] = [
                np.concatenate([targets[sources == node], sources[targets == node]]) for node in range(len(players))
            ]
        first, second, games = storage['first'], storage['second'], storage['games']
        neighbors = storage['neighbors']
        if not isinstance(first, np.ndarray) or not isinstance(second, np.ndarray) or not isinstance(games, np.ndarray):
            return
        if not isinstance(neighbors, list):
            return
        rng = system.random_state
        strategies = np.array([player.strategy for player in players])
        payoffs = np.zeros(len(players))
        for _ in range(len(players)):
            payoffs = self._get_payoffs(strategies, games, first, second)
            actions = strategies[first] + strategies[second]
            self._replace(strategies, payoffs, neighbors, rng)
            if self.transitions:
                second_game = np.where(actions == MUTUAL_COOPERATION, self.after_cooperation, self.after_defection)
                second_game = np.where(actions == 0, 1.0, second_game)
                games[:] = np.where(rng.random(games.size) < second_game, 2.0, 1.0)
        for player, strategy, payoff in zip(players, strategies.tolist(), payoffs.tolist(), strict=True):
            player.strategy = strategy
            player.payoff = payoff
        system.report('game_one', float(np.mean(games == 1)) if games.size else 1.0)


class GameTransitionsSystem(BaseSystem):
    """Evolutionary dynamics with game transitions on a random regular graph.

    It follows Su, McAvoy, Wang, and Nowak. Every edge carries a donation game, game 1 of benefit `b1` or game 2 of
    benefit `b2 < b1`, at the same cost `c`. Players accumulate the payoffs of the games with all their neighbours, one
    player is replaced every time step by death-birth updating or pairwise comparison, and the game of every edge
    changes with the actions played on it: with the default transitions mutual cooperation leads to game 1 and every
    other outcome to game 2 (arXiv 1905.10269 section 2 and section 3.1). Under weak selection and death-birth updating
    on a `k`-regular graph, cooperation is favoured if `b1 / c > k - xi (b1 - b2) / c` with `xi = (k - 1) / 2`, lowered
    from the rule `b1 / c > k` of a single game, and with the probabilities `p` and `q` of game 2 after mutual
    cooperation and after one defection, `xi = (k - 1) q / 2 - (k + 1) p / 2` (Eq. 1 and Eq. 3). Under pairwise
    comparison cooperation is favoured if `(b1 - b2) / (2 c) > 1` (Eq. 2), whatever `b1`, and never with a single game.
    The defaults `b1 = 3.5`, `b2 = b1 - 0.9`, and `k = 4` lie in the range of Fig. 2 where transitions favour
    cooperation, since `3.5 > 4 - 1.5 * 0.9`, and game 1 alone does not, since `3.5 < 4`.

    The system has the group `players` on the nodes of the graph, and the reporter `evolution.game_one`.

    Args:
        n_players:
            The number of players.

        degree:
            The number `k` of neighbours of every player.

        first_benefit:
            The benefit `b1` of game 1.

        second_benefit:
            The benefit `b2` of game 2.

        cost:
            The cost `c` of cooperating.

        selection:
            The intensity `delta` of selection.

        after_cooperation:
            The probability `p` of game 2 after mutual cooperation.

        after_defection:
            The probability `q` of game 2 after one cooperation and one defection.

        transitions:
            Whether the games change, or every edge plays game 1 throughout.

        update:
            `'death-birth'` or `'pairwise'`.

        share:
            The share of cooperators at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Su, McAvoy, Wang, and Nowak 2019
    """

    _topics = ('network', 'games', 'cooperation', 'game transitions', 'evolution')

    def __init__(
        self,
        *,
        n_players: int = 100,
        degree: int = 4,
        first_benefit: float = 3.5,
        second_benefit: float = 2.6,
        cost: float = 1.0,
        selection: float = 0.1,
        after_cooperation: float = 0.0,
        after_defection: float = 1.0,
        transitions: bool = True,
        update: str = 'death-birth',
        share: float = 0.5,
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
        self.n_players = n_players
        self.degree = degree
        self.first_benefit = first_benefit
        self.second_benefit = second_benefit
        self.cost = cost
        self.selection = selection
        self.after_cooperation = after_cooperation
        self.after_defection = after_defection
        self.transitions = transitions
        self.update = update
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = nx.random_regular_graph(self.degree, self.n_players, seed=int(rng.integers(2**31)))
        players = DonorElement(
            'players',
            strategy=(rng.random(self.n_players) < self.share).astype(float),
            n_members=self.n_players,
        )
        evolution = GameTransitionsInteraction(
            'evolution',
            target='players',
            first_benefit=self.first_benefit,
            second_benefit=self.second_benefit,
            cost=self.cost,
            selection=self.selection,
            after_cooperation=self.after_cooperation,
            after_defection=self.after_defection,
            transitions=self.transitions,
            update=self.update,
        )
        return System(self.label, elements=[players], interactions=[evolution], space=NetworkSpace(graph))


SYSTEM = 'game_transitions'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = GameTransitionsSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Transitions against a single game
# ---------------------------------
# Under pairwise comparison with strong selection cooperation is favoured when `b1 - b2 > 2 c`. With `b1 = 6` and
# `b2 = 2`, cooperators should take over with transitions and die out with game 1 alone, while the share of edges of
# game 1 follows the mutual cooperation.

settings = {'update': 'pairwise', 'selection': 1.0, 'first_benefit': 6.0, 'second_benefit': 2.0}
fig, (strategies, games) = plt.subplots(1, 2, figsize=(10, 4))
for name, transitions in (('with transitions', True), ('game 1 only', False)):
    system = GameTransitionsSystem(transitions=transitions, **settings, random_state=0)
    trajectory = system.prepare().simulate(horizon=50)
    share = [np.mean(trajectory.get_agents('players', frame).values['strategy']) for frame in range(51)]
    strategies.plot(trajectory.times, share, label=name)
    games.plot(trajectory.times[1:], trajectory.get_values('evolution.game_one')[1:], label=name)
strategies.set_xlabel('generations')
strategies.set_ylabel('share of cooperators')
strategies.set_title('Transitions favour cooperation')
strategies.legend()
games.set_xlabel('generations')
games.set_ylabel('share of edges with game 1')
games.set_title('The valuable game follows cooperation')
games.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, transitions between games let cooperation win under pairwise
# comparison and keep the valuable game once everyone cooperates, and an unknown update is rejected.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the run of a system with the seed 0, unless it holds a seed, until a time and every `dt` if given."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _cooperation(trajectory):
    """Return the final share of cooperators."""
    return float(np.mean(_values(trajectory, 'players', 'strategy')))


check_system(GameTransitionsSystem(random_state=0))
settings = {'update': 'pairwise', 'selection': 1.0, 'first_benefit': 6.0, 'second_benefit': 2.0}
assert _cooperation(_run(GameTransitionsSystem(**settings, random_state=0), 50)) == 1.0
assert _cooperation(_run(GameTransitionsSystem(**settings, transitions=False, random_state=0), 50)) == 0.0
pairwise = _run(GameTransitionsSystem(**settings, random_state=0), 50)
assert pairwise.get_values('evolution.game_one')[-1] == 1.0
assert pairwise.get_values('evolution.game_one')[1] < 1.0
with expect_error(ValidationError, 'Unknown update'):
    _run(GameTransitionsSystem(update='birth-death', random_state=0), 1)
