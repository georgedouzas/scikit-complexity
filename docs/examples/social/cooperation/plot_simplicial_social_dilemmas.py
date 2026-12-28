"""
# Social dilemmas on a simplicial complex

Players of a growing network of triangles play one game along the links of a plain triangle and, in a 2-simplex, a
milder game against a member when the third member shares their strategy. Every player copies a random neighbour with
the Fermi probability of their payoffs, so the share of 2-simplices changes how much cooperation survives.
"""

# %%
# Five hundred players start half as cooperators on a network where half of the triangles are 2-simplices. The default
# blueprint shows the strategies on the network.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import ImitationInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges, reduction, where
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

PAIR = 2


CLIQUE = 5


class DilemmaElement(Element):
    """Player of the social dilemmas on a simplicial complex, with its payoff.

    It is a cooperator at 1 and a defector at 0. The play is a `SimplicialDilemmaInteraction` of the network, and the
    imitation an `ImitationInteraction` that reads the payoffs of the same step, which `SimplicialSocialDilemmasSystem`
    adds.

    Args:
        label:
            The label of the player or the group.

        strategy:
            The initial strategy, 1 or 0.

        payoff:
            The payoff of the last play, the mean payoff of the player over the links of its triangles.

        triangles:
            The number of triangles of the network that hold the player.

        space:
            The space with one member per site, or `None` for one member.
    """

    _visual = ('sites', {'states': ['strategy'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        payoff: object = 0.0,
        triangles: Annotated[object, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy
        self.payoff = payoff
        self.triangles = triangles


class SimplicialDilemmaInteraction(Interaction):
    """Play of two-player games along the links of the triangles of a complex.

    The complex is simplicial. The play sets the payoffs, summed over the hyperedges of the network around every player,
    a cooperator at 1 and a defector at 0. Every game pays 1 for mutual cooperation, 0 for mutual
    defection, and the sucker's payoff `S` and the temptation `T` when the strategies differ. A triangle of three links
    is three hyperedges of two members, along which the players play game 1 of `S1` and `T1`. A triangle filled as a
    2-simplex is one hyperedge of three members, where a player plays each other member while the third looks on: game 2
    of `S2` and `T2` when the third member shares the player's strategy, and game 3 of `S3` and `T3` otherwise. The
    payoff of a player is the sum over the two links of every triangle around it divided by twice its number of
    triangles, a constant of the players.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the players on the network.

        sucker:
            The payoff `S1` of a cooperator against a defector along a link.

        temptation:
            The payoff `T1` of a defector against a cooperator along a link.

        sucker_allied:
            The payoff `S2` in a 2-simplex whose third member shares the player's strategy.

        temptation_allied:
            The payoff `T2` in a 2-simplex whose third member shares the player's strategy.

        sucker_opposed:
            The payoff `S3` in a 2-simplex whose third member holds the other strategy.

        temptation_opposed:
            The payoff `T3` in a 2-simplex whose third member holds the other strategy.

        phase:
            The phase of the step the play runs in, or `''` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        sucker: float = -0.2,
        temptation: float = 1.2,
        sucker_allied: float = 0.5,
        temptation_allied: float = 0.8,
        sucker_opposed: float = -0.2,
        temptation_opposed: float = 1.2,
        phase: str = '',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.sucker = sucker
        self.temptation = temptation
        self.sucker_allied = sucker_allied
        self.temptation_allied = temptation_allied
        self.sucker_opposed = sucker_opposed
        self.temptation_opposed = temptation_opposed
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the payoff, the games over the triangles of a player divided by twice their number, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        member = context.get_value(self.target)
        games = hyperedges(self._get_games(context, member))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=member.payoff, update=games / (PAIR * member.triangles), label=self.phase),
        ]

    @staticmethod
    def _get_games(s: SimpleNamespace, member: SimpleNamespace) -> Expression:
        """Return the payoff of a member from the games along its links in one hyperedge.

        The hyperedge has two or three members. In a link a cooperator earns 1 or `S1` and a defector `T1` or 0 against
        a cooperator or a defector. In a 2-simplex with `c` cooperating others a cooperator earns 2, `1 + S2`, or `2
        S3`, and a defector `2 T3`, `T2`, or 0, for `c` of 2, 1, or 0.
        """
        own = member.strategy
        others = reduction(member.members.strategy, over=member.members) - own
        link = own * (others + (1 - others) * s.get_value('sucker')) + (1 - own) * others * s.get_value('temptation')
        cooperator = where(
            others == PAIR,
            PAIR,
            where(others == 1, 1 + s.get_value('sucker_allied'), PAIR * s.get_value('sucker_opposed')),
        )
        defector = where(
            others == PAIR,
            PAIR * s.get_value('temptation_opposed'),
            where(others == 1, s.get_value('temptation_allied'), 0),
        )
        simplex = own * cooperator + (1 - own) * defector
        return where(reduction(1, kind='count', over=member.members) == PAIR, link, simplex)


class SimplicialSocialDilemmasSystem(BaseSystem):
    """The social dilemmas of Guo et al. on a simplicial complex.

    They are played on the links and the 2-simplices of the complex. The network grows from a complete graph on five
    nodes, every new node joining both ends of a random link, which forms one new triangle. A share `simplices` of the
    triangles, drawn at random, are 2-simplices, and the others are three links. Players play game 1 along the links of
    a plain triangle, and in a 2-simplex game 2 against a member when the third member shares their strategy and game 3
    otherwise, every game paying 1 for mutual cooperation, 0 for mutual defection, and `S` and `T` to a cooperator and a
    defector that meet. The payoff of a player is the mean over the two links of every triangle around it. Every step
    has two phases: in `play` every player takes its payoff, and in `imitate` every player copies a random neighbour
    with the Fermi probability `1 / (1 + exp((P_own - P_other) / K))` at the noise `K`.

    The review of Majhi et al. writes the payoff as a mean over the links of a player of the mean over the triangles of
    each link, and picks game 2 when `s_ki = s_kj`. This system takes the mean over the links of the triangles, which
    counts a link once per triangle, and reads the condition as the third member sharing the strategy of the player. The
    system has the strategies `players.strategy` and the payoffs `players.payoff`.

    Args:
        n_nodes:
            The number of players.

        simplices:
            The share of the triangles that are 2-simplices.

        sucker:
            The sucker's payoff `S1` of game 1.

        temptation:
            The temptation `T1` of game 1.

        sucker_allied:
            The sucker's payoff `S2` of game 2.

        temptation_allied:
            The temptation `T2` of game 2.

        sucker_opposed:
            The sucker's payoff `S3` of game 3, or `None` for `S1`.

        temptation_opposed:
            The temptation `T3` of game 3, or `None` for `T1`.

        noise:
            The noise of the Fermi imitation.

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
        - Guo et al. 2021
        - Majhi et al. 2022
    """

    _topics = ('simplicial complex', 'games', 'cooperation', 'social dilemmas')

    def __init__(
        self,
        *,
        n_nodes: int = 500,
        simplices: float = 0.5,
        sucker: float = -0.2,
        temptation: float = 1.2,
        sucker_allied: float = 0.5,
        temptation_allied: float = 0.8,
        sucker_opposed: float | None = None,
        temptation_opposed: float | None = None,
        noise: float = 0.1,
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
        self.n_nodes = n_nodes
        self.simplices = simplices
        self.sucker = sucker
        self.temptation = temptation
        self.sucker_allied = sucker_allied
        self.temptation_allied = temptation_allied
        self.sucker_opposed = sucker_opposed
        self.temptation_opposed = temptation_opposed
        self.noise = noise
        self.share = share

    @staticmethod
    def _get_triangle_attachment(n_nodes: int, rng: np.random.Generator) -> tuple[nx.Graph, list[tuple[int, ...]]]:
        """Return a network grown from a complete graph on five nodes.

        Each new node joins both ends of a link.
        """
        graph = nx.complete_graph(CLIQUE)
        triangles: list[tuple[int, ...]] = list(itertools.combinations(range(CLIQUE), 3))
        edges = list(graph.edges)
        for node in range(CLIQUE, n_nodes):
            first, second = edges[rng.integers(len(edges))]
            graph.add_edges_from([(node, first), (node, second)])
            edges.extend([(node, first), (node, second)])
            triangles.append((min(first, second), max(first, second), node))
        return graph, triangles

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        rng = check_random_state(self.random_state)
        graph, triangles = self._get_triangle_attachment(self.n_nodes, rng)
        filled = rng.random(len(triangles)) < self.simplices
        hyperedges: list[tuple[int, ...]] = []
        for triangle, simplex in zip(triangles, filled, strict=True):
            hyperedges.extend([triangle] if simplex else itertools.combinations(triangle, PAIR))
        held = np.bincount(np.asarray(triangles).ravel(), minlength=self.n_nodes).astype(float)
        players = DilemmaElement(
            'players',
            strategy=(rng.random(self.n_nodes) < self.share).astype(float),
            triangles=held,
            space=NetworkSpace(graph, hyperedges=hyperedges),
        )
        play = SimplicialDilemmaInteraction(
            'play',
            target='players',
            sucker=self.sucker,
            temptation=self.temptation,
            sucker_allied=self.sucker_allied,
            temptation_allied=self.temptation_allied,
            sucker_opposed=self.sucker if self.sucker_opposed is None else self.sucker_opposed,
            temptation_opposed=self.temptation if self.temptation_opposed is None else self.temptation_opposed,
            phase='play',
        )
        imitation = ImitationInteraction(
            'imitation',
            target='players',
            state='strategy',
            rule='fermi',
            probability=1.0,
            intensity=1 / self.noise,
            phase='imitate',
        )
        return System(
            self.label,
            components=[players, play, imitation],
            solver=IterationSolver(phases={'play': {'laws': ['play']}, 'imitate': {'laws': ['imitate']}}),
        )


SYSTEM = 'simplicial_social_dilemmas'
ROUNDS = 100

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = SimplicialSocialDilemmasSystem(random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=ROUNDS)

# %%
# Cooperation against the share of 2-simplices
# --------------------------------------------
# The share of 2-simplices sets how many triangles play the milder game, so the share of cooperators at the end of runs
# should rise with it.


def cooperators(simplices):
    """Return the share of cooperators at the end of a run."""
    run = SimplicialSocialDilemmasSystem(simplices=simplices, random_state=0).prepare().simulate(horizon=ROUNDS)
    return np.asarray(run.get_values('players.strategy'))[-1].mean()


shares = np.linspace(0.0, 1.0, 6)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(shares, [cooperators(share) for share in shares], 'o-')
ax.set_xlabel('share of the triangles that are 2-simplices')
ax.set_ylabel(f'share of cooperators after {ROUNDS} rounds')
ax.set_title('Higher-order games change cooperation')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the payoffs of a step follow the games of the links and the
# 2-simplices on both backends, an allied harmony game on 2-simplices saves the cooperators that plain triangles lose,
# and the network holds one triangle per new node besides the ten of the first clique.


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


GAMES = {
    'sucker': -0.2,
    'temptation': 1.2,
    'sucker_allied': 0.5,
    'temptation_allied': 0.8,
    'sucker_opposed': -0.3,
    'temptation_opposed': 1.1,
}


def _cooperation(trajectory):
    """Return the share of cooperators at every frame of a game."""
    return trajectory.get_values('players.strategy').mean(axis=1)


def _first_payoffs(system, backend):
    """Return the payoffs of the play of the first step."""
    trajectory = system.set_params(backend=backend, random_state=0).prepare().simulate(horizon=np.arange(2.0))
    return trajectory.get_values('players.payoff')[1]


def _game(own, other, sucker, temptation):
    """Return the payoff of a two-player game of reward 1 and punishment 0."""
    return own * other + own * (1 - other) * sucker + (1 - own) * other * temptation


check_system(SimplicialSocialDilemmasSystem(random_state=0))
for backend in (NumpyBackend(), NumbaBackend()):
    built = SimplicialSocialDilemmasSystem(n_nodes=40, random_state=3, **GAMES).prepare().system_
    players = built.components[0]
    strategies, triangles = players.strategy, players.triangles
    expected = np.zeros(40)
    for hyperedge in players.space.prepare().hyperedges_:
        for own in hyperedge:
            for other in hyperedge:
                if other == own:
                    continue
                games = (GAMES['sucker'], GAMES['temptation'])
                if len(hyperedge) == 3:
                    (third,) = set(hyperedge) - {own, other}
                    allied = strategies[third] == strategies[own]
                    games = (GAMES['sucker_allied'], GAMES['temptation_allied'])
                    if not allied:
                        games = (GAMES['sucker_opposed'], GAMES['temptation_opposed'])
                expected[own] += _game(strategies[own], strategies[other], *games)
    np.testing.assert_allclose(_first_payoffs(built, backend), expected / (2 * triangles), atol=1e-12)
plain = _cooperation(_run(SimplicialSocialDilemmasSystem(simplices=0.0, random_state=0), 100, dt=1))
filled = _run(
    SimplicialSocialDilemmasSystem(simplices=1.0, temptation_allied=0.5, sucker_allied=0.5, random_state=0),
    100,
    dt=1,
)
assert plain[-1] == 0
assert _cooperation(filled)[-10:].mean() > 0.3
players = SimplicialSocialDilemmasSystem(n_nodes=50, simplices=1.0, random_state=0).prepare().system_.components[0]
assert players.triangles.sum() == 3 * (10 + 45)
assert len(players.space.prepare().hyperedges_) == 55
