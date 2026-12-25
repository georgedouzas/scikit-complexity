"""
# Contact process

Infected sites recover at rate one and infect each neighbour at rate `lambda / 4`. Above the critical rate
`lambda_c = 1.65` of the square lattice the infection survives forever at a steady density, below it dies out into
the absorbing healthy state. Close above `lambda_c`, as here, the infected sites (yellow) gather into sparse,
irregular clusters that keep splitting, merging, and dying out. The view shows a 128 x 128 lattice at `lambda = 1.75`.
"""

# %%
# The example builds `ContactProcessSystem` with half of the sites infected at the start and a time slice
# `tau = 0.1` per step. The observer saves every second step with the default blueprint, whose primary view is the
# image of the infections.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class ContactSiteElement(Element):
    """Sites of the contact process.

    Every site is infected at 1 or healthy at 0, and `ContactInfectionInteraction` infects and heals it.

    Args:
        label:
            The label of the site or the lattice of sites.

        infected:
            The initial state, 1 for infected and 0 for healthy, or one state per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, infected: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.infected = infected


class ContactInfectionInteraction(Interaction):
    """Infection and recovery of the contact process.

    A site infects a neighbour at the rate `rate / 4` and recovers at rate 1. One step is a time slice `tau`, in which
    an infected site recovers with probability `1 - exp(-tau)` and a healthy site is infected with probability
    `1 - exp(-rate tau f)`, where `f` is the fraction of its infected neighbours. It is an epidemic on a grid of
    villages, the spread of a plant across a field, or a rumour among neighbours.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value is `infected`.

        rate:
            The infection rate, fixed during a run.

        tau:
            The time slice of one step, fixed during a run.

    Raises:
        ValidationError:
            The rate is negative, or the time slice is not positive.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, rate: float = 3.0, tau: float = 0.1) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate
        self.tau = tau

    def _check(self) -> None:
        """Raise an error for a negative rate or a time slice that is not positive.

        Raises:
            ValidationError:
                The rate or the time slice is invalid, named in the message.
        """
        super()._check()
        if not self.rate >= 0:
            error_msg = f'The rate of {self._get_owner()} is {self.rate!r}. Give a rate of at least 0.'
            raise ValidationError(error_msg)
        if not self.tau > 0:
            error_msg = f'The tau of {self._get_owner()} is {self.tau!r}. Give a positive time slice.'
            raise ValidationError(error_msg)

    def _spread(self, infected: Array, *around: Array, random: Array, **kwargs: object) -> Array:
        """Return the next infections of the contact process over a time slice `tau`."""
        share = sum(around) / len(around)
        infects = random < -np.expm1(-self.rate * self.tau * share)
        recovers = random < -np.expm1(-self.tau)
        return np.where(infected == 1, np.where(recovers, 0.0, 1.0), np.where(infects, 1.0, 0.0))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the stochastic infection and recovery of the sites.

        Args:
            context:
                The namespace of the target and the time `t`.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.target.infected,
                update=self._spread,
                update_params={'neighborhood': NEAREST, 'stochastic': True},
            ),
        ]


class ContactProcessSystem(BaseSystem):
    """The contact process on a periodic lattice.

    The process survives above a critical infection rate near 1.65.

    Below the critical rate the infection dies out and the lattice falls into the absorbing healthy state. Every step
    updates all sites at once over a time slice `tau`, so the critical rate depends on `tau`. It approaches the value
    1.64872 of the contact process in continuous time on the square lattice as `tau` shrinks. Locate it for a given
    `tau` as the rate at which the density of infected sites, started from a full lattice, decays as a power law of
    time, `t^(-0.451)` in two dimensions, while it bends down below that rate and levels off above it. Fit the
    exponents of the transition with that rate. The system has the infections `lattice.infected`.

    Args:
        shape:
            The number of rows and columns.

        rate:
            The infection rate.

        tau:
            The time slice of one step, which shifts the critical rate.

        infected:
            The initial fraction of infected sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial infections.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Harris 1974
        - Marro and Dickman 1999
        - Pastor-Satorras et al. 2015
    """

    _topics = ('lattice', 'stochastic', 'absorbing state', 'phase transition', 'epidemics')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        rate: float = 3.0,
        tau: float = 0.1,
        infected: float = 0.5,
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
        self.rate = rate
        self.tau = tau
        self.infected = infected

    def _build_system(self) -> System:
        """Return the contact process on a lattice, with random infected sites at the start."""
        shape = tuple(self.shape)
        states = (check_random_state(self.random_state).random(shape) < self.infected).astype(float)
        lattice = ContactSiteElement(
            'lattice',
            infected=states.ravel(),
            space=LatticeSpace(shape),
        )
        infection = ContactInfectionInteraction('infection', target='lattice', rate=self.rate, tau=self.tau)
        return System(self.label, elements=[lattice], interactions=[infection])


SYSTEM = 'contact_process'

system = ContactProcessSystem(shape=(128, 128), rate=1.75, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=500)

# %%
# Absorbing-state transition
# --------------------------
# The steady density of infected sites on a 64 x 64 lattice should vanish below `lambda_c = 1.65` and grow
# continuously above it. The mean-field density `1 - 1 / lambda` ignores the correlations between neighbours and
# puts the transition at `lambda = 1`, so the simulation should lie below it, with a transition shifted to the
# right.

rates = np.linspace(1.0, 4.0, 16)
densities = []
for rate in rates:
    run = ContactProcessSystem(shape=(64, 64), rate=rate, random_state=1).prepare().simulate(horizon=1500)
    densities.append(run.get_values('lattice.infected')[1000:].mean())
grid = np.linspace(1.0, 4.0, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(rates, densities, 'o-', label='simulation, 64 x 64')
ax.plot(grid, 1 - 1 / grid, color='black', linestyle=':', label='mean field, 1 - 1 / lambda')
ax.axvline(1.65, color='gray', linestyle='--', label='lambda_c = 1.65')
ax.set_xlabel('infection rate lambda')
ax.set_ylabel('steady density of infected sites')
ax.set_title('The infection survives above lambda_c')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the infection dies out below the critical rate and
# persists above it.

check_system(ContactProcessSystem(shape=(128, 128), rate=1.75, random_state=0))
for rate, survives in [(0.5, False), (4.0, True)]:
    run = ContactProcessSystem(shape=(32, 32), rate=rate, random_state=0).prepare().simulate(horizon=300)
    assert (run.get_lattice('lattice.infected')[-1].mean() > 0.3) == survives
