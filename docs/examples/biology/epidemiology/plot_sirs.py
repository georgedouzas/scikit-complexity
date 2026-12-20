"""
# SIRS

When immunity wanes, the recovered return to the susceptibles and the disease comes back. After a first large
outbreak, ever smaller waves follow until the infection settles at an endemic level.
"""

# %%
# The example builds `SIRSSystem` with its default rates, an immunity that lasts 50 days on average, and runs it for
# 300 days. The observer saves every second day with the default blueprint, whose primary view is the time series of
# the three compartments.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.epidemiology_factories import InfectionInteraction, RecoveryInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction, ReactionNetworkSystem, Stoichiometry
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable, Role


class ImmunityLossInteraction(ReactionInteraction):
    """Loss of immunity, the reaction `R -> S` at the rate `xi R`.

    The reaction moves individuals from recovered back to susceptible.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        recovered:
            The path of the recovered compartment.

        susceptible:
            The path of the susceptible compartment.

        xi:
            The rate at which immunity wanes.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        recovered: Role,
        susceptible: Role,
        xi: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.recovered = recovered
        self.susceptible = susceptible
        self.xi = xi
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.recovered, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.susceptible, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `xi`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.xi)


class SIRSSystem(ReactionNetworkSystem):
    """An epidemic whose immunity wanes.

    The epidemic returns in damped waves to an endemic equilibrium.

    The equilibrium has `S = gamma / beta` susceptible and `I = xi (N - S) / (gamma + xi)` infected. The system has the
    compartments `S`, `I`, and `R`.

    Args:
        susceptible:
            The initial number of susceptible individuals.

        infected:
            The initial number of infected individuals.

        recovered:
            The initial number of recovered individuals.

        beta:
            The infection rate per susceptible-infected pair.

        gamma:
            The recovery rate.

        xi:
            The rate at which immunity wanes.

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
    """

    _topics = ('compartments', 'ode', 'jump', 'endemic', 'waning immunity')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        recovered: float = 0.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
        xi: float = 0.02,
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
        self.recovered = recovered
        self.beta = beta
        self.gamma = gamma
        self.xi = xi
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of susceptible, infected, and recovered individuals."""
        return {'S': self.susceptible, 'I': self.infected, 'R': self.recovered}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the infection, the recovery, and the loss of immunity.

        They are the interactions of an epidemic whose immunity wanes.

        Returns:
            interactions:
                The infection, the recovery, and the loss of immunity.
        """
        return [
            InfectionInteraction(
                'infection',
                susceptible='S',
                infected='I',
                beta=self.beta,
                mode=self.mode,
            ),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=self.gamma, mode=self.mode),
            ImmunityLossInteraction('waning', recovered='R', susceptible='S', xi=self.xi, mode=self.mode),
        ]


SYSTEM = 'sirs'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = SIRSSystem().prepare().simulate(horizon=np.arange(301), observers=[observer])

# %%
# Damped waves to the endemic equilibrium
# ---------------------------------------
# The endemic equilibrium has `S = gamma / beta` susceptibles and `I = xi (N - S) / (gamma + xi)` infected. In the
# `(S, I)` plane the trajectory should spiral into that point.

susceptible, infected = trajectory.get_values('S.x'), trajectory.get_values('I.x')
beta, gamma, xi, total = 0.0003, 0.1, 0.02, 1000.0
s_star = gamma / beta
i_star = xi * (total - s_star) / (gamma + xi)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(susceptible, infected, label='trajectory')
ax.plot(s_star, i_star, 'o', color='black', label=f'endemic equilibrium ({s_star:.0f}, {i_star:.0f})')
ax.set_xlabel('susceptible')
ax.set_ylabel('infected')
ax.set_title(f'Final state ({susceptible[-1]:.0f}, {infected[-1]:.0f})')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and it settles at `S = gamma / beta` and `I = xi (N - S) /
# (gamma + xi)`.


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


check_system(SIRSSystem())
run = _run_until(SIRSSystem(), 1000, dt=1.0)
susceptible = 0.1 / 0.0003
assert abs(run.get_values('S.x')[-1] - susceptible) <= 1e-3 * susceptible
infected = 0.02 * (1000 - susceptible) / 0.12
assert abs(run.get_values('I.x')[-1] - infected) <= 1e-3 * infected
assert '\nReferences:\n' in str(SIRSSystem.__doc__)
