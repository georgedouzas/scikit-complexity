"""
# Naming game

Agents with empty inventories invent names for one object and teach them to each other in pairs. A success wipes both
inventories down to the agreed word, a failure adds the word to the hearer's inventory. Inventories first swell with
competing words, then collapse onto a single shared name.
"""

# %%
# Fifty agents play one game each per step on average. The default blueprint shows the mean number of words in an
# inventory, which climbs above two as invented words spread and then falls to exactly one at consensus.

import math
from collections.abc import Mapping, Sequence
from typing import Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system
from shared.social.opinion_dynamics import RandomPairsInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable


class NamerView(AgentViewProtocol, Protocol):
    """View of an agent of the naming game.

    Its states and parameters are attributes.
    """

    words: Array


class NamerElement(Element):
    """Agent of the naming game, with an inventory of the words it knows.

    The words name one object. The inventory is an indicator vector over the lexicon, with one slot per agent for the
    word that agent invents when it first speaks with an empty inventory.

    Args:
        label:
            The label of the agent or group.

        words:
            The initial inventory, 1 for every known word and 0 otherwise.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        words: npt.ArrayLike = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.words = words


class NamingGamesInteraction(RandomPairsInteraction):
    """Pairwise games of the minimal naming game, as many per step as there are agents.

    A random speaker says a random word of its inventory to a random hearer. When the hearer knows it, both keep that
    word alone, and otherwise the hearer adds it. A speaker with an empty inventory first invents a word that no agent
    knows.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of namers.

        phase:
            The phase of the step the games run in, or `None` for the default phase.
    """

    def _invent(self, words: Array, system: SystemView) -> None:
        """Mark a new word in an inventory.

        The new word is the first slot of the lexicon that no agent knows.
        """
        known = np.zeros_like(words)
        for agent in cast(list[NamerView], system.get_agents('target')):
            known += np.asarray(agent.words, dtype=np.float64)
        words[int(np.flatnonzero(known == 0)[0])] = 1.0

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Play one naming game between the first member and the second.

        The first member is the speaker, and the second the hearer.

        Args:
            members:
                The speaker and the hearer.

            system:
                The system view of the rule.
        """
        speaker, hearer = cast(list[NamerView], members)
        spoken = np.array(speaker.words, dtype=np.float64)
        heard = np.array(hearer.words, dtype=np.float64)
        if not spoken.any():
            self._invent(spoken, system)
        known = np.flatnonzero(spoken)
        name = known[int(system.random_state.integers(len(known)))]
        if heard[name]:
            spoken[:] = heard[:] = 0.0
            spoken[name] = heard[name] = 1.0
        else:
            heard[name] = 1.0
        speaker.words, hearer.words = spoken, heard


class NamingGameSystem(BaseSystem):
    """The minimal naming game, where agents with empty inventories agree on one word.

    The system has the group `namers`.

    Args:
        n_agents:
            The number of agents.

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
        - Baronchelli et al. 2006
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('opinion', 'agents', 'language', 'consensus')

    def __init__(
        self,
        *,
        n_agents: int = 50,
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
        self.n_agents = n_agents

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        namers = NamerElement('namers', words=np.zeros((self.n_agents, self.n_agents)), n_members=self.n_agents)
        return System(
            self.label,
            elements=[namers],
            interactions=[NamingGamesInteraction('games', target='namers')],
        )


SYSTEM = 'naming_game'

system = NamingGameSystem(n_agents=50, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=40)

# %%
# Time to consensus
# -----------------
# Consensus is reached when every inventory holds the same single word. On the complete graph the number of games
# until consensus should grow as `N^1.5`, a slope of 1.5 on logarithmic axes, since every step plays about `N` games
# and the number of steps grows as `N^0.5`.


def consensus_games(n_agents, seed):
    """Return the number of games, steps times agents, until every inventory holds the same single word."""
    run = NamingGameSystem(n_agents=n_agents, random_state=seed).prepare().simulate(horizon=200)
    trajectory = run
    for frame in range(1, len(trajectory.times)):
        words = trajectory.get_agents('namers', frame).values['words']
        if np.all(words.sum(axis=1) == 1) and np.count_nonzero(words.sum(axis=0)) == 1:
            return frame * n_agents
    return np.nan


sizes = np.array([25, 50, 100, 200])
games = np.array([[consensus_games(size, seed) for seed in range(3)] for size in sizes])
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(sizes, np.nanmean(games, axis=1), 'o', label='simulated, mean of 3 runs')
ax.loglog(sizes, np.nanmean(games[0]) * (sizes / sizes[0]) ** 1.5, '--', color='black', label='slope 1.5')
ax.set_xlabel('number of agents N')
ax.set_ylabel('games until consensus')
ax.set_title('Consensus takes about N^1.5 games')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and every agent ends with the same single word.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(NamingGameSystem(n_agents=50, random_state=0))

# The naming game ends with every agent knowing the same single word.
words = _values(_run(NamingGameSystem(n_agents=30), 200), 'namers', 'words')
assert words.sum(axis=1).tolist() == [1.0] * 30
assert len(set(words.argmax(axis=1).tolist())) == 1
