"""
# Zombie outbreak

A single zombie in a town of 500 humans bites its way through the population. Humans destroy zombies, but the dead
rise again, so whatever the humans do the outbreak ends in the doomsday state where no human is left.
"""

# %%
# The example builds `ZombieOutbreakSystem` with the parameters of Munz et al. (2009), and the observer saves every
# other frame with the default blueprint, whose primary view is the time series of the three compartments.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.epidemiology_factories import InfectionInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction, ReactionNetworkSystem
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable


class ZombieOutbreakSystem(ReactionNetworkSystem):
    """The outbreak of zombies of Munz et al.

    The dead rise again and humans are eventually overrun.

    Humans `S` are born at the rate `birth` and die naturally at the rate `delta`. A zombie `Z` bites a human at the
    rate `beta S Z`, and humans destroy zombies at the rate `alpha S Z`. The dead and destroyed `R` rise as zombies at
    the rate `zeta`. Without births the total `S + Z + R` is conserved, and with resurrection the only stable state is
    the doomsday state without humans, whatever the initial numbers, whenever `beta > alpha`. The system has the
    compartments `S`, `Z`, and `R`.

    Args:
        susceptible:
            The initial number of humans.

        zombies:
            The initial number of zombies.

        removed:
            The initial number of dead and destroyed.

        birth:
            The birth rate of humans.

        beta:
            The rate at which zombies turn humans.

        alpha:
            The rate at which humans destroy zombies.

        delta:
            The rate of natural death of humans.

        zeta:
            The rate at which the removed rise as zombies.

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
        - Munz et al. 2009
        - Raman 2021
    """

    _topics = ('compartments', 'ode', 'jump', 'outbreak', 'zombies')

    def __init__(
        self,
        *,
        susceptible: float = 500.0,
        zombies: float = 1.0,
        removed: float = 0.0,
        birth: float = 0.0,
        beta: float = 0.0095,
        alpha: float = 0.005,
        delta: float = 0.0001,
        zeta: float = 0.0001,
        mode: str = 'rate',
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
            label=label,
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
        self.susceptible = susceptible
        self.zombies = zombies
        self.removed = removed
        self.birth = birth
        self.beta = beta
        self.alpha = alpha
        self.delta = delta
        self.zeta = zeta
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of humans, zombies, and removed."""
        return {'S': self.susceptible, 'Z': self.zombies, 'R': self.removed}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the interactions of the outbreak.

        They are the bites, the destruction, the deaths, the resurrections, and the births.

        Returns:
            interactions:
                The reactions of the outbreak.
        """
        mode = self.mode
        return [
            InfectionInteraction(
                'bites',
                susceptible='S',
                infected='Z',
                beta=self.beta,
                mode=self.mode,
            ),
            ReactionInteraction(
                'destruction',
                reactants={('Z', 'x'): 1},
                products={('R', 'x'): 1},
                modifiers={('S', 'x'): 1},
                k=self.alpha,
                mode=mode,
            ),
            ReactionInteraction(
                'death',
                reactants={('S', 'x'): 1},
                products={('R', 'x'): 1},
                k=self.delta,
                mode=mode,
            ),
            ReactionInteraction(
                'resurrection',
                reactants={('R', 'x'): 1},
                products={('Z', 'x'): 1},
                k=self.zeta,
                mode=mode,
            ),
            ReactionInteraction('birth', products={('S', 'x'): 1}, k=self.birth, mode=mode),
        ]


SYSTEM = 'zombie_outbreak'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = ZombieOutbreakSystem().prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# Doomsday and the conserved total
# --------------------------------
# Without births every event moves an individual between compartments, so the total `S + Z + R` should stay at 501,
# while the humans fall to zero and the zombies take over.

times = trajectory.times
fig, ax = plt.subplots(figsize=(7, 4.5))
for label, name in (('S.x', 'humans'), ('Z.x', 'zombies'), ('R.x', 'removed')):
    ax.plot(times, trajectory.get_values(label), label=name)
total = trajectory.get_values('S.x') + trajectory.get_values('Z.x') + trajectory.get_values('R.x')
ax.plot(times, total, '--', color='black', label='total')
ax.set_xlabel('time (days)')
ax.set_ylabel('individuals')
ax.set_title('Zombies overrun the humans, the total is conserved')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and without births it conserves the total while the humans
# vanish, the doomsday state.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(ZombieOutbreakSystem())
for mode in ('rate', 'jump'):
    run = _run_until(ZombieOutbreakSystem(zombies=5.0, mode=mode), 10, dt=0.5, random_state=1)
    total = run.get_values('S.x') + run.get_values('Z.x') + run.get_values('R.x')
    np.testing.assert_allclose(total, 505.0, rtol=1e-9)
    assert run.get_values('S.x')[-1] < 1.0
    assert run.get_values('Z.x')[-1] > 200.0
