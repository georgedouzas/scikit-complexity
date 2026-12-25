"""
# Public goods game on a hypergraph

Every hyperedge of a random hypergraph is a group that plays the public goods game. A cooperator pays 1 in each of its
groups, the pot is multiplied by the synergy and shared by the members, and every player copies a random neighbour with
the Fermi probability of their payoffs. Cooperation needs a synergy near the sizes of the hyperedges.
"""

# %%
# Four hundred players form hyperedges of sizes 3 and 5, half of them start as cooperators, and the synergy is 4. The
# default blueprint shows the strategies on the network.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import xgi
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import ImitationInteraction
from shared.social.cooperation import ContributorElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import hyperedges, reduction
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state


class PlayerElement(ContributorElement):
    """Contributor of the hypergraph public goods game, drawn by its strategy."""

    _visual = ('sites', {'states': ['strategy'], 'low': 0.0, 'high': 1.0})


class HyperedgeGoodsInteraction(Interaction):
    """Play of the public goods game in every hyperedge around a player.

    The play sets the payoffs, summed over the hyperedges of the network around every player, a cooperator at 1 and a
    defector at 0. In every hyperedge of `m` members a cooperator pays 1, and the pot multiplied
    by `synergy` is shared by the `m` members, so the payoff of a player is the sum over its hyperedges of its share
    minus its contribution.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the players on the network.

        synergy:
            The factor that multiplies the contributions of a hyperedge.

        phase:
            The phase of the step the play runs in, or `''` for the default phase.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        synergy: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        phase: str = '',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.synergy = synergy
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the payoff, the shares of the pots of the hyperedges of a player minus its contributions, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        member = context.target
        pot = context.synergy * reduction(member.members.strategy, over=member.members)
        share = pot / reduction(1, kind='count', over=member.members) - member.strategy
        self.laws_: list[BaseTerm] = [DynamicLaw(target=member.payoff, update=hyperedges(share), label=self.phase)]


class HypergraphPublicGoodsSystem(BaseSystem):
    """The public goods game on a hypergraph, played in every hyperedge.

    The imitation follows the Fermi rule. Every hyperedge is a group that plays the public goods game: a cooperator pays
    1, and the pot multiplied by `synergy` is shared by the members. Every step has two phases. In the phase `play`
    every player takes the sum of its shares minus its contributions over the hyperedges around it, and in the phase
    `imitate` every player copies a random neighbour, a member of one of its hyperedges, with the Fermi probability
    `1 / (1 + exp((P_own - P_other) / K))` of the payoffs of the same step, at the noise `K`. In a well-mixed population
    defection wins in a group of `m` for `synergy < m`, so cooperation needs a synergy near the sizes of the hyperedges.

    The system has the strategies `players.strategy` and the payoffs `players.payoff`.

    Args:
        n_nodes:
            The number of players.

        sizes:
            The sizes of the hyperedges.

        hyperdegree:
            The mean number of hyperedges of every size around a player, whose members are drawn at random.

        synergy:
            The factor that multiplies the contributions of a hyperedge.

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
        - Alvarez-Rodriguez et al. 2021
        - Majhi et al. 2022
    """

    _topics = ('hypergraph', 'games', 'cooperation', 'public goods')

    def __init__(
        self,
        *,
        n_nodes: int = 400,
        sizes: Sequence[int] = (3, 5),
        hyperdegree: float = 2.0,
        synergy: float = 4.0,
        noise: float = 0.5,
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
        self.sizes = sizes
        self.hyperdegree = hyperdegree
        self.synergy = synergy
        self.noise = noise
        self.share = share

    @staticmethod
    def _get_hypergraph(
        n_nodes: int,
        sizes: Sequence[int],
        hyperdegree: float,
        rng: np.random.Generator,
    ) -> xgi.Hypergraph:
        """Return a hypergraph of hyperedges of random members.

        On average a node has `hyperdegree` hyperedges of every size around it.
        """
        hypergraph = xgi.Hypergraph()
        hypergraph.add_nodes_from(range(n_nodes))
        for size in sizes:
            number = round(n_nodes * hyperdegree / size)
            hypergraph.add_edges_from(rng.choice(n_nodes, size, replace=False).tolist() for _ in range(number))
        return hypergraph

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        hypergraph = self._get_hypergraph(self.n_nodes, self.sizes, self.hyperdegree, rng)
        graph = xgi.to_graph(hypergraph)
        strategies = (rng.random(self.n_nodes) < self.share).astype(float)
        players = PlayerElement(
            'players',
            strategy=strategies,
            space=NetworkSpace(graph, hyperedges=hypergraph),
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
            elements=[players],
            interactions=[
                HyperedgeGoodsInteraction('play', target='players', synergy=self.synergy, phase='play'),
                imitation,
            ],
            solver=IterationSolver(phases={'play': {'laws': ['play']}, 'imitate': {'laws': ['imitate']}}),
        )


SYSTEM = 'hypergraph_public_goods'
ROUNDS = 100

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = HypergraphPublicGoodsSystem(random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=ROUNDS)

# %%
# Cooperation against the synergy
# -------------------------------
# In a well-mixed population defection wins in a group of `m` for a synergy below `m`. The share of cooperators at the
# end of runs should rise with the synergy across the sizes of the hyperedges.


def cooperators(synergy):
    """Return the share of cooperators at the end of a run."""
    run = HypergraphPublicGoodsSystem(synergy=synergy, random_state=0).prepare().simulate(horizon=ROUNDS)
    return np.asarray(run.get_values('players.strategy'))[-1].mean()


synergies = np.linspace(1.0, 7.0, 7)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(synergies, [cooperators(synergy) for synergy in synergies], 'o-')
ax.set_xlabel('synergy')
ax.set_ylabel(f'share of cooperators after {ROUNDS} rounds')
ax.set_title('Synergy sustains cooperation on a hypergraph')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the payoffs of a step are the shares of the pots of every
# hyperedge minus the contributions on both backends, and cooperation dies out below the sizes of the hyperedges and
# takes over above them.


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


def _cooperation(trajectory):
    """Return the share of cooperators at every frame of a game."""
    return trajectory.get_values('players.strategy').mean(axis=1)


def _first_payoffs(system, backend):
    """Return the payoffs of the play of the first step."""
    trajectory = system.set_params(backend=backend, random_state=0).prepare().simulate(horizon=np.arange(2.0))
    return trajectory.get_values('players.payoff')[1]


check_system(HypergraphPublicGoodsSystem(random_state=0))
for backend in (NumpyBackend(), NumbaBackend()):
    built = HypergraphPublicGoodsSystem(n_nodes=60, synergy=3.5, random_state=2).prepare().system_
    players = built.elements[0]
    strategies = players.strategy
    expected = np.zeros(60)
    for hyperedge in players.space.prepare().hyperedges_:
        members = list(hyperedge)
        expected[members] += 3.5 * strategies[members].sum() / len(members) - strategies[members]
    np.testing.assert_allclose(_first_payoffs(built, backend), expected, atol=1e-12)
assert _cooperation(_run(HypergraphPublicGoodsSystem(synergy=2.0, random_state=0), 100, dt=1))[-1] < 0.05
assert _cooperation(_run(HypergraphPublicGoodsSystem(synergy=6.0, random_state=0), 100, dt=1))[-1] > 0.95
