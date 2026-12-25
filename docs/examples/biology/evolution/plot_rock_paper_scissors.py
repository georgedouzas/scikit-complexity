"""
# Rock, paper, scissors

On a lattice where rock beats scissors, scissors beat paper, and paper beats rock, no strategy can win: each one
invades its prey and is invaded by its predator. Starting from a random mixture, the three strategies form domains
that chase each other, and each keeps about a third of the lattice.
"""

# %%
# The example builds `RockPaperScissorsSystem` on a periodic lattice of 60 by 60 sites with random strategies. The
# observer saves every step with the default blueprint, whose primary view is the image of the strategies.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, LatticeSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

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


class CyclicInvasionInteraction(Interaction):
    """Invasion of the sites of rock, paper, and scissors by a random neighbour that beats them.

    The sites update one at a time in a random order, and each adopts the strategy of a random von Neumann neighbour
    when that strategy beats its own, rock 0 beaten by paper 1, paper by scissors 2, and scissors by rock.

    Args:
        label:
            The label of the interaction.

        target:
            The sites whose state `strategy` the rule updates.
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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=strategy,
                update=self._invade,
                update_params={'neighborhood': NEAREST, 'stochastic': True},
                label=self.label,
            ),
        ]


class RockPaperScissorsSystem(BaseSystem):
    """Rock, paper, and scissors on a lattice.

    Cyclic invasions keep the three strategies coexisting.

    Starting from random strategies, the strategies chase each other in domains and fronts, and each keeps about a third
    of the lattice. The system has the strategies `lattice.strategy`.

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
    """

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
            solver=LatticeSolver(schedules={'invasion': 'random-sequential'}),
        )


SYSTEM = 'rock_paper_scissors'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RockPaperScissorsSystem(shape=(60, 60), random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101), observers=[observer])
)

# %%
# Coexistence of the three strategies
# -----------------------------------
# The share of each strategy should fluctuate around one third without any of them dying out, while the domains of
# the last snapshot show the cyclic fronts.

strategies = trajectory.get_lattice('lattice.strategy')
values = np.unique(strategies[0])
shares = np.array([[np.mean(frame == value) for value in values] for frame in strategies])
fig, (snapshot, series) = plt.subplots(1, 2, figsize=(11, 4.5))
snapshot.imshow(strategies[-1], cmap='brg', interpolation='nearest')
snapshot.set_title(f'Strategies at step {trajectory.times[-1]:.0f}')
snapshot.set_xlabel('column')
snapshot.set_ylabel('row')
for value, share in zip(values, shares.T, strict=True):
    series.plot(trajectory.times, share, label=f'strategy {value:g}')
series.axhline(1 / 3, color='black', linestyle='--', label='one third')
series.set_ylim(0, 1)
series.set_xlabel('step')
series.set_ylabel('share of the lattice')
series.set_title('All three strategies coexist')
series.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and cyclic invasion on a lattice keeps the three strategies.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(RockPaperScissorsSystem(shape=(60, 60), random_state=0))
assert '\nReferences:\n' in str(RockPaperScissorsSystem.__doc__)
run = _run_until(RockPaperScissorsSystem(shape=(40, 40), random_state=0), 30, dt=1, random_state=0)
final = run.get_values('lattice.strategy')[-1]
assert (np.bincount(final.astype(int), minlength=3) / final.size).min() > 0.1
assert not np.array_equal(final, run.get_values('lattice.strategy')[0])
