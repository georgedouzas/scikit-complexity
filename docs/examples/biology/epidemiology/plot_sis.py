"""
# SIS

An infection that leaves no immunity becomes endemic: the infected grow along an S-shaped curve and level off where
new infections balance recoveries, at `N - gamma / beta`. Every infection and recovery is a random event of one
individual, so the level fluctuates.
"""

# %%
# The system runs as a jump process from ten infected in a population of 1000. The observer saves every day with the
# default blueprint, whose primary view is the time series of both compartments.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.epidemiology_factories import InfectionInteraction, RecoveryInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction, ReactionNetworkSystem
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable


class SISSystem(ReactionNetworkSystem):
    """An infection without immunity, where the recovered become susceptible again.

    The disease is endemic.

    Above the threshold `beta N > gamma`, the infected settle at `I = N - gamma / beta`, and below it they die out. The
    system has the compartments `S` and `I`.

    Args:
        susceptible:
            The initial number of susceptible individuals.

        infected:
            The initial number of infected individuals.

        beta:
            The infection rate per susceptible-infected pair.

        gamma:
            The recovery rate.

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
        - Kermack and McKendrick 1932
        - Argun et al. 2021
        - Datseris and Parlitz 2022
    """

    _topics = ('compartments', 'ode', 'jump', 'endemic')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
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
        self.infected = infected
        self.beta = beta
        self.gamma = gamma
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of susceptible and infected individuals."""
        return {'S': self.susceptible, 'I': self.infected}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the infection and the recovery to susceptible.

        They are the interactions of an infection without immunity.

        Returns:
            interactions:
                The infection and the recovery.
        """
        return [
            InfectionInteraction(
                'infection',
                susceptible='S',
                infected='I',
                beta=self.beta,
                mode=self.mode,
            ),
            RecoveryInteraction('recovery', infected='I', recovered='S', gamma=self.gamma, mode=self.mode),
        ]


SYSTEM = 'sis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SISSystem(mode='jump', random_state=0).prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Logistic growth of the infected
# -------------------------------
# With `S = N - I`, the infected follow the logistic law `dI/dt = (beta N - gamma) I (1 - I / I*)` with
# `I* = N - gamma / beta`. The random run should follow the deterministic curve and fluctuate around `I*`.

beta, gamma, total, i0 = 0.0003, 0.1, 1000.0, 10.0
rate, level = beta * total - gamma, total - gamma / beta
logistic = level / (1 + (level / i0 - 1) * np.exp(-rate * trajectory.times))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trajectory.times, trajectory.get_values('I.x'), label='infected, random run')
ax.plot(trajectory.times, logistic, '--', color='black', label='logistic solution')
ax.axhline(level, color='grey', linestyle=':', label=f'endemic level {level:.0f}')
ax.set_xlabel('time')
ax.set_ylabel('infected')
ax.set_title(f'Mean of the last 30 days: {trajectory.get_values("I.x")[-30:].mean():.0f} infected')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and it settles at the endemic equilibrium
# `I = N - gamma / beta`, in mean for random events.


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


check_system(SISSystem(mode='jump', random_state=0))
for mode in ('rate', 'jump'):
    run = _run_until(SISSystem(mode=mode), 300, dt=1.0, random_state=0)
    assert abs(run.get_values('I.x')[100:].mean() - (1000 - 0.1 / 0.0003)) <= 0.05 * (1000 - 0.1 / 0.0003)
    assert abs(run.get_values('S.x')[-1] + run.get_values('I.x')[-1] - 1000) <= 1e-6 * 1000
assert '\nReferences:\n' in str(SISSystem.__doc__)
