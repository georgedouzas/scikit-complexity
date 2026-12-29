"""
# Public goods game

Players on a lattice contribute to the public goods of five overlapping groups, each formed by a player and its four
neighbours, and every group multiplies its contributions by a synergy factor and shares them equally. Free riders
always earn more within a group, yet cooperators survive in compact clusters once the synergy is high enough, and the
share of cooperators rises from zero to one over a window of synergies.
"""

# %%
# On a 50 by 50 periodic lattice, half the players start as cooperators, the synergy factor is `r = 4.5`, and players
# copy a random neighbour with the Fermi probability at the noise `K = 0.5`. The blueprint shows the lattice,
# cooperators in yellow and defectors in purple, after 200 rounds, when cooperators hold most of the lattice and the
# defectors survive in scattered patches.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import ImitationInteraction
from shared.social.cooperation import ContributorElement, SpatialPrisonersDilemmaSystem
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import CellSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, IterationSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable


class PublicGoodsInteraction(Interaction):
    """Play of the public goods game in the groups of a player and its neighbours.

    The groups hold a player and its four neighbours, and the play sets the payoffs, a cooperator at 1 and a defector at
    0. Every player joins five groups, the one centred on itself and those centred on its four neighbours. In each group
    a cooperator pays 1, and the pot multiplied by `synergy` is shared by the members, so the payoff of a player is the
    sum of its shares minus its contributions.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        synergy:
            The factor that multiplies the contributions of a group.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='neighborhoods')`.

        phase:
            The phase of the step the play runs in, or `''` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        synergy: Annotated[float, RealSet.closed_open(0, oo)] = 4.5,
        space: CellSpace | None = None,
        phase: str = '',
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.synergy = synergy
        self.phase = phase

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='neighborhoods')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the payoff of every player to its share of the pot of a group, less its contribution.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        pot = context.get_value('synergy') * reduction(
            context.get_value(f'{self.group}.strategy', at='members'),
            over=context.get_value(self.group, at='members'),
        )
        share = pot / reduction(1, kind='count', over=context.get_value(self.group, at='members')) - context.get_value(
            f'{self.group}.strategy',
            at='member',
        )
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.group}.payoff', at='member'), update=share, label=self.phase),
        ]


class PublicGoodsGameSystem(BaseSystem):
    """The spatial public goods game in groups of five neighbours.

    The imitation follows the Fermi rule. Every step has two phases. In the phase `play` every player takes the payoff
    of its five groups, and in the phase `imitate` every player copies a random neighbour with the Fermi probability
    `1 / (1 + exp((P_own - P_other) / K))` of the payoffs of the same step, at the noise `K`. The system has the
    strategies `players.strategy` and the payoffs `players.payoff`.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        synergy:
            The factor that multiplies the contributions of a group.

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
        - Szabó and Hauert 2002
        - Szabó and Fáth 2007
    """

    _topics = ('lattice', 'games', 'cooperation', 'public goods')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        synergy: float = 4.5,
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
        self.shape = shape
        self.synergy = synergy
        self.noise = noise
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        strategies = SpatialPrisonersDilemmaSystem._get_random_strategies(self.shape, self.share, self.random_state)
        players = ContributorElement(
            'players',
            strategy=strategies,
            space=LatticeSpace(tuple(self.shape), metric='manhattan'),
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
            components=[
                players,
                PublicGoodsInteraction('play', group='players', synergy=self.synergy, phase='play'),
                imitation,
            ],
            solver=IterationSolver(phases={'play': {'laws': ['play']}, 'imitate': {'laws': ['imitate']}}),
        )


SYSTEM = 'public_goods_game'
ROUNDS = 200

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = PublicGoodsGameSystem(synergy=4.5, noise=0.5, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=ROUNDS)

# %%
# Cooperation against the synergy
# -------------------------------
# In a well-mixed population defection dominates for every synergy below the group size 5. On the lattice, Szolnoki,
# Perc, and Szabo found that cooperators survive above `r ~ 3.74` and take the whole lattice above `r ~ 5.49` at this
# noise. The share of cooperators at the end of runs at a range of synergies should rise between these thresholds,
# blurred by the finite lattice and run length.


def cooperators(synergy):
    """Return the share of cooperators after every round."""
    run = PublicGoodsGameSystem(synergy=synergy, noise=0.5, random_state=0).prepare().simulate(horizon=ROUNDS)
    return run.get_values('players.strategy').reshape(ROUNDS + 1, -1).mean(axis=1)


synergies = np.linspace(3.0, 6.5, 8)
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
finals = []
for synergy in synergies:
    shares = cooperators(synergy)
    finals.append(shares[-20:].mean())
    series.plot(shares, label=f'r = {synergy:.1f}')
series.set_xlabel('round')
series.set_ylabel('share of cooperators')
series.set_title('Cooperation over time')
series.legend(fontsize=7, ncol=2)
sweep.plot(synergies, finals, 'o-')
for threshold in (3.74, 5.49):
    sweep.axvline(threshold, color='grey', linestyle='--', lw=0.8)
sweep.set_xlabel('synergy factor r')
sweep.set_ylabel('share of cooperators, last 20 rounds')
sweep.set_title('Cooperators survive above r ~ 3.74')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, cooperation dies out at synergy 2 and takes over at synergy 6,
# and the play holds the synergy that `set_params` changes.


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
    """Return the share of cooperators at every frame of a lattice game."""
    strategies = trajectory.get_values('players.strategy')
    return strategies.reshape(len(strategies), -1).mean(axis=1)


check_system(PublicGoodsGameSystem(synergy=4.5, noise=0.5, random_state=0))
assert _cooperation(_run(PublicGoodsGameSystem(synergy=2.0, random_state=0), 50, dt=1))[-1] == 0
assert _cooperation(_run(PublicGoodsGameSystem(synergy=6.0, random_state=0), 50, dt=1))[-1] > 0.9
goods = PublicGoodsGameSystem(random_state=0).prepare().system_
assert goods.get_params()['play__synergy'] == 4.5
assert _cooperation(_run(goods.set_params(play__synergy=2.0), 50, dt=1))[-1] == 0
