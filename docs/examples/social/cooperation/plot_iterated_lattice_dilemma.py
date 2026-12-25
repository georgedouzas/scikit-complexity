"""
# Iterated prisoner's dilemma on a lattice

Argun's evolutionary game: players on a lattice play a seven-round prisoner's dilemma with their four neighbours,
counting years in prison. A strategy cooperates for a number of rounds and then defects, and the best reply to a
strategy is to defect one round earlier. Players copy the best strategy around them and mutate now and then, so
cooperative and defecting strategies chase each other across the lattice.
"""

# %%
# A 30 by 30 lattice with every strategy from 0 to 7 runs for 200 steps at `R = 0.6`, `S = 1.5`, and a mutation rate
# of 1%. The default blueprint shows the strategies on the lattice.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.social.cooperation import ORIGIN
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Pair, Role, check_random_state

REACH = 2


HALF = 0.5


VON_NEUMANN: tuple[Pair, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


DIAMOND = Neighborhood(
    'lattice',
    {
        'offsets': tuple(
            (dx, dy) for dx in range(-REACH, REACH + 1) for dy in range(-REACH, REACH + 1) if abs(dx) + abs(dy) <= REACH
        ),
    },
)


class IteratedPrisonerElement(Element):
    """Player of the lattice iterated prisoner's dilemma.

    It cooperates for a number of rounds and then defects. The strategy `n` of a player is the number of rounds it
    intends to cooperate, until round `n` included or until its opponent defects, after which it defects for the rest of
    the game. The payoffs are years in prison, so lower is better. The play, the revision, and the mutation are an
    `IteratedDilemmaInteraction` of the lattice, which `IteratedLatticeDilemmaSystem` adds, and which holds the rounds,
    the payoffs, and the mutation.

    Args:
        label:
            The label of the player or the lattice group.

        strategy:
            The number `n` of intended cooperation rounds, from 0, always defect, to `N`, always cooperate.

        space:
            The space with one member per site, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, NN] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy


class IteratedDilemmaInteraction(Interaction):
    """Play of the iterated prisoner's dilemma between neighbours.

    The play is followed by revision to the best strategy, and mutation. It is a stochastic local rule of the
    strategies over the cells within two von Neumann steps of a player. Every step each player plays the `N`-round
    prisoner's dilemma with its four von Neumann neighbours and sums its years in prison. A player of strategy `n`
    against one of strategy `m < n` gets `m R + S + (N - m - 1) P`, the other `m R + T + (N - m - 1) P`, and two players
    of strategy `n` get `n R + (N - n) P`. Every player then adopts the strategy of the lowest score among itself and
    its four neighbours, a random one of them on ties, and finally mutates to a uniformly drawn strategy with the
    probability `mu`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the players on the lattice.

        rounds:
            The number `N` of rounds of a game.

        reward:
            The punishment `R` of mutual cooperation.

        sucker:
            The punishment `S` of a cooperator who is betrayed.

        temptation:
            The punishment `T` of a defector who betrays.

        punishment:
            The punishment `P` of mutual defection.

        mutation:
            The probability `mu` that a player mutates to a random strategy at the end of a step.

        extremes:
            1 to allow only the strategies `0` and `N`, and 0 to allow every strategy from 0 to `N`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rounds: Annotated[int, NN] = 7,
        reward: Annotated[float, RealSet.closed_open(0, oo)] = 0.72,
        sucker: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        temptation: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        punishment: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mutation: Annotated[float, RealSet.closed(0, 1)] = 0.01,
        extremes: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rounds = rounds
        self.reward = reward
        self.sucker = sucker
        self.temptation = temptation
        self.punishment = punishment
        self.mutation = mutation
        self.extremes = extremes

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the play, the revision, and the mutation of the strategies as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        strategy = context.target.strategy
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=strategy,
                update=self._play,
                update_params={'neighborhood': DIAMOND, 'stochastic': True},
                label=self.label,
            ),
        ]

    @staticmethod
    def _get_years(
        own: Array,
        other: Array,
        *,
        rounds: float | Array,
        reward: float | Array,
        sucker: float | Array,
        temptation: float | Array,
        punishment: float | Array,
    ) -> Array:
        """Return the years in prison of a player of strategy `n` against strategy `m`.

        The game has `N` rounds.

        Args:
            own:
                The strategies `n` of the players.

            other:
                The strategies `m` of their opponents.

            rounds:
                The number `N` of rounds.

            reward:
                The punishment `R` of mutual cooperation.

            sucker:
                The punishment `S` of a betrayed cooperator.

            temptation:
                The punishment `T` of a defector who betrays.

            punishment:
                The punishment `P` of mutual defection.

        Returns:
            years:
                The years in prison of every player.
        """
        first = np.minimum(own, other)
        betrayal = np.where(own < other, temptation, sucker)
        mixed = first * reward + betrayal + (rounds - first - 1) * punishment
        return np.where(own == other, own * reward + (rounds - own) * punishment, mixed)

    def _play(
        self,
        *values: Array,
        rounds: float | Array,
        reward: float | Array,
        sucker: float | Array,
        temptation: float | Array,
        punishment: float | Array,
        mutation: float | Array,
        extremes: float | Array,
        random: Array,
        **kwargs: object,
    ) -> Array:
        """Return the strategies after the play, the revision, and the mutation.

        The play is against the neighbours.
        """
        cells = dict(zip(cast(tuple[Pair, ...], DIAMOND._get_setting('offsets')), values, strict=True))
        payoffs = {'rounds': rounds, 'reward': reward, 'sucker': sucker, 'temptation': temptation}

        def score(center: Pair) -> Array:
            own = cells[center]
            return sum(
                (
                    IteratedDilemmaInteraction._get_years(
                        own,
                        cells[center[0] + dx, center[1] + dy],
                        punishment=punishment,
                        **payoffs,
                    )
                    for dx, dy in VON_NEUMANN
                ),
                start=np.zeros_like(own),
            )

        candidates = (ORIGIN, *VON_NEUMANN)
        scores = np.stack([score(offset) for offset in candidates])
        strategies = np.stack([cells[offset] for offset in candidates])
        tied = np.isclose(scores, scores.min(axis=0))
        mutation = np.broadcast_to(mutation, random.shape)
        choice = np.clip((random - mutation) / np.maximum(1 - mutation, 1e-12), 0.0, 1.0 - 1e-12)
        rank = (choice * tied.sum(axis=0)).astype(int)
        picked = np.argmax(np.cumsum(tied, axis=0) > rank, axis=0)
        revised = np.take_along_axis(strategies, picked[None], axis=0)[0]
        draw = random / np.maximum(mutation, 1e-12)
        mutant = np.where(
            np.broadcast_to(extremes, random.shape) > 0,
            np.where(draw < HALF, 0.0, rounds),
            np.minimum(np.floor(draw * (np.asarray(rounds) + 1)), rounds),
        )
        return np.where(random < mutation, mutant, revised)


class IteratedLatticeDilemmaSystem(BaseSystem):
    """Argun's evolutionary iterated prisoner's dilemma on a lattice.

    Its strategies are of `n` cooperation rounds. The payoffs are years in prison, `T < R < P < S`, so lower is better.
    A strategy `n` cooperates until round `n` or until the opponent defects, and defects afterwards, so `n = 0` always
    defects and `n = N` always cooperates. Against a strategy `m` the best reply is `n = m - 1`. Every step each player
    plays the `N`-round game with its four von Neumann neighbours, adopts the strategy of the lowest total among itself
    and its neighbours, random on ties, and mutates to a random strategy with the probability `mu` (Argun et al. 2021
    sections 13.2 and 13.3). With every strategy allowed and `S = 1.5`, cooperative strategies prevail for `R` below
    about 0.5, all strategies coexist and cycle between about 0.5 and 0.75, and defecting strategies dominate above, so
    the default `R = 0.6` lies in the middle of the cycling regime, where a finite lattice is not absorbed by defection.
    With only the two extreme strategies, `extremes=True`, cooperation dominates at `R = 0.82`, coexists with defection
    at `R = 0.84`, and vanishes at `R = 0.86` (Exercise 13.3).

    The system has the strategies `players.strategy`.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        rounds:
            The number `N` of rounds of a game.

        reward:
            The punishment `R` of mutual cooperation.

        sucker:
            The punishment `S` of a betrayed cooperator.

        temptation:
            The punishment `T` of a defector who betrays.

        punishment:
            The punishment `P` of mutual defection.

        mutation:
            The probability `mu` of a mutation to a random strategy per player and step.

        extremes:
            Whether only the strategies 0, always defect, and `N`, always cooperate, are allowed.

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
        - Argun et al. 2021
        - Axelrod and Hamilton 1981
    """

    _topics = ('lattice', 'games', 'cooperation', 'iterated', 'mutation')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (30, 30),
        rounds: int = 7,
        reward: float = 0.6,
        sucker: float = 1.5,
        temptation: float = 0.0,
        punishment: float = 1.0,
        mutation: float = 0.01,
        extremes: bool = False,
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
        self.rounds = rounds
        self.reward = reward
        self.sucker = sucker
        self.temptation = temptation
        self.punishment = punishment
        self.mutation = mutation
        self.extremes = extremes

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        if self.extremes:
            strategies = self.rounds * rng.integers(2, size=tuple(self.shape)).astype(float)
        else:
            strategies = rng.integers(self.rounds + 1, size=tuple(self.shape)).astype(float)
        players = IteratedPrisonerElement(
            'players',
            strategy=strategies,
            space=LatticeSpace(tuple(self.shape), metric='manhattan'),
        )
        play = IteratedDilemmaInteraction(
            'play',
            target='players',
            rounds=self.rounds,
            reward=self.reward,
            sucker=self.sucker,
            temptation=self.temptation,
            punishment=self.punishment,
            mutation=self.mutation,
            extremes=float(self.extremes),
        )
        return System(self.label, elements=[players], interactions=[play])


SYSTEM = 'iterated_lattice_dilemma'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = IteratedLatticeDilemmaSystem(random_state=0).prepare().simulate(observers=[observer], horizon=200)

# %%
# Cycles of strategies and the regimes of two strategies
# ------------------------------------------------------
# With every strategy the shares should rise and fall in turn, as in Fig. 13.7. With only always-cooperate and
# always-defect, cooperation should dominate at `R = 0.82`, coexist at `R = 0.84`, and vanish at `R = 0.86`, as in
# Exercise 13.3.

strategies = trajectory.get_values('players.strategy').reshape(201, -1)
shares = np.array([np.bincount(row.astype(int), minlength=8) / row.size for row in strategies])
fig, (cycles, regimes) = plt.subplots(1, 2, figsize=(10, 4))
cycles.stackplot(trajectory.times, shares.T, labels=[f'n = {n}' for n in range(8)])
cycles.set_xlabel('steps')
cycles.set_ylabel('share of the strategy')
cycles.set_title('Strategies emerge, grow, and vanish')
cycles.legend(fontsize='small', ncol=2)
for reward in (0.82, 0.84, 0.86):
    system = IteratedLatticeDilemmaSystem(reward=reward, extremes=True, random_state=0)
    values = system.prepare().simulate(horizon=np.arange(101)).get_values('players.strategy')
    regimes.plot(np.mean(values.reshape(101, -1) == 7, axis=1), label=f'R = {reward}')
regimes.set_xlabel('steps')
regimes.set_ylabel('share of cooperators')
regimes.set_title('Two strategies, three regimes')
regimes.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the best reply to a strategy is to defect one round earlier,
# two strategies show three regimes as the reward grows, every strategy together cycles, and the play holds the reward
# that `set_params` changes.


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


check_system(IteratedLatticeDilemmaSystem(random_state=0))
for opponent in range(1, 11):
    years = IteratedDilemmaInteraction._get_years(
        np.arange(11.0),
        np.full(11, float(opponent)),
        rounds=10,
        reward=0.5,
        sucker=1.5,
        temptation=0.0,
        punishment=1.0,
    )
    assert int(np.argmin(years)) == opponent - 1
two_shares = {}
for reward in (0.82, 0.84, 0.86):
    built = IteratedLatticeDilemmaSystem(reward=reward, extremes=True, random_state=0).prepare().system_
    played = built.set_params(random_state=0).prepare().simulate(horizon=100).get_values('players.strategy')
    two_shares[reward] = np.mean(played[-20:] == 7)
    assert set(np.unique(played)) <= {0.0, 7.0}
assert two_shares[0.82] > 0.8
assert 0.3 < two_shares[0.84] < 0.8
assert two_shares[0.86] < 0.2
built = IteratedLatticeDilemmaSystem(random_state=0).prepare().system_
played = built.set_params(random_state=0).prepare().simulate(horizon=200).get_values('players.strategy')
means = played.reshape(len(played), -1).mean(axis=1)
assert means[50:].max() - means[50:].min() > 2.0
assert len(np.unique(played[-1])) > 3
iterated = IteratedLatticeDilemmaSystem(extremes=True, random_state=0).prepare().system_
assert iterated.get_params()['play__reward'] == 0.6
played = _run(iterated.set_params(play__reward=0.86), 100, dt=1).get_values('players.strategy')
assert np.mean(played[-20:] == 7) < 0.2
