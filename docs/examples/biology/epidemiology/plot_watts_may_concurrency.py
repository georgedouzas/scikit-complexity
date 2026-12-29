"""
# Watts-May concurrency

An infection that spreads along sexual partnerships passes not only to new partners but also to current partners of
someone who turns infectious during the partnership. Partnerships that last longer give everyone more current
partners, so the same partner and infection rates spread the epidemic faster.
"""

# %%
# The example builds `WattsMayConcurrencySystem` with partnerships of mean duration 3, and the observer saves every
# other frame with the default blueprint, whose primary view is the time series of the compartments.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

FRACTION = RealSet.closed(0, 1)


class PartnershipEpidemicElement(Element):
    """Population of Watts and May, as fractions of susceptible, exposed, infectious, and removed people.

    The infection memory `J` is the infection by current partners who turned infectious after the partnership formed.

    Args:
        label:
            The label of the population.

        S:
            The initial fraction of susceptible people.

        E:
            The initial fraction of exposed people.

        I:
            The initial fraction of infectious people.

        R:
            The initial fraction of people who developed the disease.

        J:
            The initial infection memory of current partnerships.

        constants:
            Further values by name, such as the infectious before the start `'I[-1]'`.
    """

    def __init__(
        self,
        label: str,
        *,
        S: Annotated[float, FRACTION] = 0.99,
        E: Annotated[float, FRACTION] = 0.0,
        I: Annotated[float, FRACTION] = 0.01,
        R: Annotated[float, FRACTION] = 0.0,
        J: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.S = S
        self.E = E
        self.I = I
        self.R = R
        self.J = J


class PartnershipInfectionInteraction(Interaction):
    """Infection of Watts and May along lasting partnerships, with a fixed exposed period.

    Susceptible people `S` acquire new partners at the rate `c`, each infecting with the probability `beta` over the
    partnership, and are infected at the rate `pi = c beta (I / A + J)` with the active population `A = S + E + I`. The
    first term is the infection by a new partner who is infectious, and the memory `J` is the infection by a current
    partner who turned infectious after the partnership formed, `dJ/dt = pi(t - T) S(t - T) / A - J / tau`, where
    partnerships last a mean time `tau`. The exposed `E` turn infectious after the fixed time `T`, and the infectious
    `I` develop the disease, which ends their sexual activity, at the rate `nu`, into `R`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population.

        c:
            The rate of acquiring new partners.

        beta:
            The probability of infection by an infectious partner over a partnership.

        tau:
            The mean duration of a partnership.

        T:
            The duration of the exposed period.

        nu:
            The rate at which the infectious develop the disease.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        beta: Annotated[float, FRACTION] = 0.2,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
        T: Annotated[float, RealSet.open(0, oo)] = 0.5,
        nu: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.beta = beta
        self.tau = tau
        self.T = T
        self.nu = nu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the infection by new and current partners, the exposed period, and the progression.

        Args:
            context:
                The namespace of the population.
        """
        super()._prepare(context)
        s, t = context.get_value(self.target), context.get_value('time')
        S, E, I, R, J = s.S, s.E, s.I, s.R, s.J
        active = S + E + I
        infection = context.get_value('c') * context.get_value('beta') * (I / active + J) * S
        past = [state(t=t - context.get_value('T')) for state in (S, E, I, J)]
        past_active = past[0] + past[1] + past[2]
        matured = context.get_value('c') * context.get_value('beta') * (past[2] / past_active + past[3]) * past[0]
        self.laws_ = [
            DynamicLaw(target=S.diff(t), rate=-infection),
            DynamicLaw(target=E.diff(t), rate=infection - matured),
            DynamicLaw(target=I.diff(t), rate=matured - context.get_value('nu') * I),
            DynamicLaw(target=R.diff(t), rate=context.get_value('nu') * I),
            DynamicLaw(target=J.diff(t), rate=matured / active - J / context.get_value('tau')),
        ]


class WattsMayConcurrencySystem(BaseSystem):
    """The SEIR epidemic of Watts and May.

    Partnerships that last longer spread the infection faster.

    A susceptible person is infected at the rate `pi(t) = c beta [I / (S + E + I) + int exp(-(t - t') / tau) pi(t' - T)
    S(t' - T) / (S + E + I)(t') dt']`, by a new partner who is infectious or by a current partner who turned infectious
    during the partnership. The mean number of current partners is `c tau`, so a longer partnership raises the mean
    degree of the momentary network, and the infection rate grows with `tau` at fixed `c` and `beta`. The system has the
    fractions `population.S`, `population.E`, `population.I`, `population.R`, and the infection memory `population.J`.

    Args:
        infected:
            The initial fraction of infectious people.

        c:
            The rate of acquiring new partners.

        beta:
            The probability of infection by an infectious partner over a partnership.

        tau:
            The mean duration of a partnership.

        T:
            The duration of the exposed period.

        nu:
            The rate at which the infectious develop the disease.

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
        - Watts and May 1992
        - Masuda, Miller, and Holme 2021
    """

    _topics = ('concurrency', 'partnerships', 'seir', 'delay', 'hiv')

    def __init__(
        self,
        *,
        infected: float = 0.01,
        c: float = 2.0,
        beta: float = 0.2,
        tau: float = 1.0,
        T: float = 0.5,
        nu: float = 0.1,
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
        self.infected = infected
        self.c = c
        self.beta = beta
        self.tau = tau
        self.T = T
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the SEIR epidemic of Watts and May."""
        population = PartnershipEpidemicElement(
            'population',
            S=1 - self.infected,
            I=self.infected,
            constants={'I[-1]': 0.0, 'J[-1]': 0.0},
        )
        infection = PartnershipInfectionInteraction(
            'infection',
            target='population',
            c=self.c,
            beta=self.beta,
            tau=self.tau,
            T=self.T,
            nu=self.nu,
        )
        return System(self.label, components=[population, infection])


SYSTEM = 'watts_may_concurrency'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = WattsMayConcurrencySystem(tau=3.0).prepare().simulate(horizon=np.arange(161) * 0.25, observers=[observer])

# %%
# Longer partnerships spread faster
# ---------------------------------
# The infection rate of Watts and May grows with the mean duration `tau` of partnerships, so the infectious fraction
# should rise earlier and peak higher for longer partnerships.

fig, ax = plt.subplots(figsize=(7, 4.5))
for tau in (0.25, 1.0, 3.0):
    run = WattsMayConcurrencySystem(tau=tau).prepare().simulate(horizon=np.arange(161) * 0.25)
    ax.plot(run.times, run.get_values('population.I'), label=f'tau = {tau}')
ax.set_xlabel('time (years)')
ax.set_ylabel('infectious fraction I')
ax.set_title('The epidemic grows faster with longer partnerships')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, it keeps its total, longer partnerships raise the early
# infections, and nobody turns infectious before the exposed period ends.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


check_system(WattsMayConcurrencySystem(tau=3.0))
short = _run_precise(WattsMayConcurrencySystem(tau=0.5), 10, dt=0.5)
long = _run_precise(WattsMayConcurrencySystem(tau=3.0), 10, dt=0.5)
total = sum(long.get_values(f'population.{state}') for state in 'SEIR')
np.testing.assert_allclose(total, 1.0, atol=1e-8)
assert long.get_values('population.I')[-1] > 1.5 * short.get_values('population.I')[-1]
exposed = _run_precise(WattsMayConcurrencySystem(T=2.0, nu=0.0), 2.0, dt=0.25)
np.testing.assert_allclose(exposed.get_values('population.I'), 0.01, rtol=1e-6)
